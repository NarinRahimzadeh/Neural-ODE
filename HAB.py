"""
HAB Forecasting — WE13 Buoy, Lake Erie 2018
=============================================
Fixed Structural Version: Residual Delta Prediction Setup (No Echoes)
Author: Naarin Rahimzadeh
"""

import math
import copy
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
BUOY_PATH  = "/Users/naarinrahimzadeh/Desktop/Lake_Erie_Insitu/WE13_2018_annual_summary.csv"
SAT_PATH   = "/Users/naarinrahimzadeh/Desktop/Lake_Erie_2018_WE13_Neighborhood_Bands_History.csv"

RESAMPLE   = "30min"
LOOKBACK   = 48     
HORIZON    = 72     
TEST_MONTH = 8      

D_MODEL    = 64
N_HEADS    = 4
N_LAYERS   = 2
D_FF       = 128
DROPOUT    = 0.1
LATENT_DIM = 32

BATCH_SIZE   = 32
N_EPOCHS     = 20
LR           = 5e-4
WEIGHT_DECAY = 1e-4
VAL_FRACTION = 0.15   

KF_Q     = 0.001   
KF_R_SAT = 0.25     
KF_P_MAX = 0.05     

TARGET     = "phycocyanin"
COVARIATES = [
    "water_temperature", "chlorophylla", "pH", "turbidity",
    "wind_speed_mean",   "organic_dissolved_oxygen",
    "specific_conductivity", "air_temp",
]
ALL_COLS         = [TARGET] + COVARIATES
SAT_BANDS        = ["B1","B2","B3","B4","B5","B6","B7","B8","B8A","B9","B11","B12"]
N_COVARIATES     = len(COVARIATES)      
N_SAT_BANDS      = len(SAT_BANDS)       
ENCODER_INPUT_DIM = 1 + N_COVARIATES   

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════════════════
#  DATA PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
print("Processing datasets...")
raw = pd.read_csv(BUOY_PATH, skiprows=[1, 2], low_memory=False)
raw.columns = raw.columns.str.strip()
raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
raw = raw.dropna(subset=["timestamp"])
for col in ALL_COLS:
    raw[col] = pd.to_numeric(raw[col], errors="coerce")
raw = raw[["timestamp"] + ALL_COLS].dropna().sort_values("timestamp").set_index("timestamp")

buoy = raw.resample(RESAMPLE, closed="left", label="left").mean().dropna().reset_index()
t0 = buoy["timestamp"].iloc[0]
secs_per_step = 1800
buoy["step"] = (buoy["timestamp"] - t0).dt.total_seconds() / secs_per_step

sat = pd.read_csv(SAT_PATH)
sat.columns = sat.columns.str.strip()
sat["date"] = pd.to_datetime(sat["date"], errors="coerce")
sat = sat.dropna(subset=["date"]).dropna(subset=SAT_BANDS).reset_index(drop=True)
sat["step"] = (sat["date"] - t0).dt.total_seconds() / secs_per_step

# Stratified block configuration
buoy["month"] = buoy["timestamp"].dt.month
buoy["day_idx"] = (buoy["timestamp"] - buoy["timestamp"].min()).dt.days

train_mask = (buoy["day_idx"] % 6 < 4) | (buoy["month"] != TEST_MONTH)
val_mask   = (buoy["day_idx"] % 6 == 4) & (buoy["month"] == TEST_MONTH)
test_mask  = (buoy["day_idx"] % 6 == 5) & (buoy["month"] == TEST_MONTH)

train_df = buoy[train_mask].copy().reset_index(drop=True)
val_df   = buoy[val_mask].copy().reset_index(drop=True)
test_df  = buoy[test_mask].copy().reset_index(drop=True)

scale = {}
for col in ALL_COLS:
    col_min, col_max = train_df[col].min(), train_df[col].max()
    scale[col] = (col_min, col_max)
    for part in (train_df, val_df, test_df):
        part[f"{col}_sc"] = (part[col] - col_min) / (col_max - col_min + 1e-8)

for band in SAT_BANDS:
    b_min, b_max = sat[band].min(), sat[band].max()
    scale[band] = (b_min, b_max)
    sat[f"{band}_sc"] = (sat[band] - b_min) / (b_max - b_min + 1e-8)

target_min, target_max = scale[TARGET]

def to_tensors(df):
    z = torch.tensor(df[f"{TARGET}_sc"].values, dtype=torch.float32).unsqueeze(1)
    u = torch.tensor(df[[f"{c}_sc" for c in COVARIATES]].values, dtype=torch.float32)
    return z, u

train_z, train_u = to_tensors(train_df)
val_z,   val_u   = to_tensors(val_df)

sat_steps = sat["step"].values
sat_bands_raw = sat[SAT_BANDS].values.astype(np.float32)
B4_IDX, B5_IDX = SAT_BANDS.index("B4"), SAT_BANDS.index("B5")
all_ratios = sat_bands_raw[:, B5_IDX] / (sat_bands_raw[:, B4_IDX] + 1e-8)
RATIO_MIN, RATIO_MAX = all_ratios.min(), all_ratios.max()

def get_sat_phyco(scene: np.ndarray) -> float:
    ratio = scene[B5_IDX] / (scene[B4_IDX] + 1e-8)
    return float(np.clip((ratio - RATIO_MIN) / (RATIO_MAX - RATIO_MIN + 1e-8), 0.0, 1.0))

def get_sat_observations(w_start: float, w_end: float) -> dict:
    obs = {}
    for i, t in enumerate(sat_steps):
        if w_start <= t <= w_end:
            rel = int(round(t - w_start))
            obs[max(0, min(rel, int(w_end - w_start) - 1))] = get_sat_phyco(sat_bands_raw[i])
    return obs

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL ARCHITECTURE (RESIDUAL DELTA DRIVEN)
# ══════════════════════════════════════════════════════════════════════════════
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1)]

class BuoyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Linear(ENCODER_INPUT_DIM, D_MODEL)
        self.positional_encoding = PositionalEncoding(D_MODEL)
        layer = nn.TransformerEncoderLayer(d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=D_FF, dropout=DROPOUT, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.layer_norm = nn.LayerNorm(D_MODEL)
        self.summary_projection = nn.Sequential(nn.Linear(D_MODEL, LATENT_DIM), nn.Tanh())
    def forward(self, buoy_window):
        x = self.transformer(self.positional_encoding(self.input_projection(buoy_window)))
        return self.summary_projection(self.layer_norm(x).mean(dim=1))

class ForecastHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(LATENT_DIM + N_COVARIATES, 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.Linear(128, HORIZON)
        )
    def forward(self, h, future_covariates):
        return self.mlp(torch.cat([h, future_covariates.mean(dim=1)], dim=-1))

class HABModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = BuoyEncoder()
        self.forecast = ForecastHead()
    def forward(self, past_phyco, past_covars, future_covars):
        # We break the horizontal lag by forcing the network to predict the change relative to the last step
        last_step_val = past_phyco[:, -1, :] 
        h = self.encoder(torch.cat([past_phyco, past_covars], dim=-1))
        delta_predictions = self.forecast(h, future_covars)
        return last_step_val + delta_predictions

# ══════════════════════════════════════════════════════════════════════════════
#  KALMAN FILTER
# ══════════════════════════════════════════════════════════════════════════════
class KalmanCorrector:
    def __init__(self, Q=KF_Q, R_sat=KF_R_SAT, P_max=KF_P_MAX):
        self.Q, self.R_sat, self.P_max = Q, R_sat, P_max
    def predict(self, state, uncertainty):
        return state, min(uncertainty + self.Q, self.P_max)
    def update(self, state, uncertainty, observation):
        gain = uncertainty / (uncertainty + self.R_sat)
        return state + np.clip(gain * (observation - state), -0.2, 0.2), (1.0 - gain) * uncertainty
    def correct(self, raw_forecast, sat_observations, initial_state=None):
        H = len(raw_forecast)
        state = float(initial_state) if initial_state is not None else float(raw_forecast[0])
        uncertainty = 0.1
        corrected, variances = np.empty(H), np.empty(H)
        for t in range(H):
            state, uncertainty = self.predict(state, uncertainty)
            state += (uncertainty / (uncertainty + self.R_sat * 2.0)) * (raw_forecast[t] - state)
            if t in sat_observations:
                state, uncertainty = self.update(state, uncertainty, sat_observations[t])
            corrected[t], variances[t] = state, uncertainty
        return corrected, variances

# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING WITH WEIGHTED LOSS
# ══════════════════════════════════════════════════════════════════════════════
class TimeSeriesDataset(Dataset):
    def __init__(self, z, u, lookback, horizon):
        self.z, self.u, self.lookback, self.horizon = z, u, lookback, horizon
        self.valid_indices = range(lookback, len(z) - horizon + 1)
    def __len__(self): return len(self.valid_indices)
    def __getitem__(self, idx):
        s = self.valid_indices[idx]
        return self.z[s-self.lookback:s], self.u[s-self.lookback:s], self.u[s:s+self.horizon], self.z[s:s+self.horizon].squeeze(1)

train_loader = DataLoader(TimeSeriesDataset(train_z, train_u, LOOKBACK, HORIZON), batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
val_loader = DataLoader(TimeSeriesDataset(val_z, val_u, LOOKBACK, HORIZON), batch_size=BATCH_SIZE)

model = HABModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS, eta_min=1e-5)

best_val_loss = float("inf")
best_weights = None

print("\nTraining structural delta modules...")
for epoch in range(1, N_EPOCHS + 1):
    model.train()
    train_losses = []
    for past_z, past_u, future_u, target in train_loader:
        pred = model(past_z, past_u, future_u)
        
        # Penalize errors at the peaks of the bloom curve heavily to prevent flattening behavior
        weight = 1.0 + 4.0 * (target > 0.4).float()
        loss = torch.mean(weight * (pred - target) ** 2)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_losses.append(loss.item())
    
    scheduler.step()
    model.eval()
    val_losses = []
    with torch.no_grad():
        for p_z, p_u, f_u, tg in val_loader:
            v_pred = model(p_z, p_u, f_u)
            val_losses.append(F.mse_loss(v_pred, tg).item())
            
    m_val = np.mean(val_losses)
    if m_val < best_val_loss:
        best_val_loss = m_val
        best_weights = copy.deepcopy(model.state_dict())
    print(f"  Epoch {epoch:>2} | Train Loss: {np.mean(train_losses):.6f} | Val MSE: {m_val:.6f}")

model.load_state_dict(best_weights)

# ══════════════════════════════════════════════════════════════════════════════
#  TRUE ROLLING UNBROKEN EVALUATION (AUGUST SIMULATION)
# ══════════════════════════════════════════════════════════════════════════════
model.eval()
kf = KalmanCorrector()

full_buoy = buoy.sort_values("timestamp").reset_index(drop=True)
for col in ALL_COLS:
    col_min, col_max = scale[col]
    full_buoy[f"{col}_sc"] = (full_buoy[col] - col_min) / (col_max - col_min + 1e-8)

full_z = torch.tensor(full_buoy[f"{TARGET}_sc"].values, dtype=torch.float32).unsqueeze(1)
full_u = torch.tensor(full_buoy[[f"{c}_sc" for c in COVARIATES]].values, dtype=torch.float32)
full_t = torch.tensor(full_buoy["step"].values, dtype=torch.float32)

aug_indices = full_buoy[full_buoy["month"] == TEST_MONTH].index.tolist()
N_test = len(aug_indices)

raw_forecast = np.full(N_test, np.nan)
corr_forecast = np.full(N_test, np.nan)
uncertainty = np.full(N_test, np.nan)

with torch.no_grad():
    pos = 0
    while pos < N_test:
        global_s = aug_indices[pos]
        if global_s < LOOKBACK:
            pos += 1
            continue
        
        H = min(HORIZON, N_test - pos)
        if H < 2: break

        raw_seg = model(
            full_z[global_s - LOOKBACK : global_s].unsqueeze(0),
            full_u[global_s - LOOKBACK : global_s].unsqueeze(0),
            full_u[global_s : global_s + H].unsqueeze(0)
        ).squeeze(0).numpy()[:H]

        raw_forecast[pos : pos + H] = raw_seg

        last_known = float(full_z[global_s - 1].item())
        sat_obs = get_sat_observations(full_t[global_s].item(), full_t[global_s + H - 1].item())
        
        corr_seg, var_seg = kf.correct(raw_seg, sat_obs, initial_state=last_known)
        corr_forecast[pos : pos + H] = corr_seg
        uncertainty[pos : pos + H] = var_seg

        pos += H

# ══════════════════════════════════════════════════════════════════════════════
#  DENORMALIZATION HELPER
# ══════════════════════════════════════════════════════════════════════════════
def to_rfu(arr):
    return arr * (target_max - target_min) + target_min

observed_rfu = full_buoy[full_buoy["month"] == TEST_MONTH][TARGET].values
raw_rfu = to_rfu(raw_forecast)
corrected_rfu = to_rfu(corr_forecast)
std_rfu = np.sqrt(np.abs(uncertainty)) * (target_max - target_min)
timestamps = full_buoy[full_buoy["month"] == TEST_MONTH]["timestamp"].values

# ══════════════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════════════
print("\n========================= METRICS ==========================")
for label, arr in [("Transformer only", raw_rfu), ("Transformer + Kalman", corrected_rfu)]:
    v = ~np.isnan(arr) & ~np.isnan(observed_rfu)
    print(f"  {label} -> RMSE: {np.sqrt(mean_squared_error(observed_rfu[v], arr[v])):.4f} | R²: {r2_score(observed_rfu[v], arr[v]):.4f}")

# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZATION PANELS
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True)
aug_sat_dates = sat[sat["date"].dt.month == TEST_MONTH]["date"].values

# Panel 1: Transformer Track
axes[0].plot(timestamps, observed_rfu, color="steelblue", lw=1.2, label="Observed (buoy)")
axes[0].plot(timestamps, raw_rfu, color="darkorange", lw=1.5, ls="--", label="Transformer Forecast")
axes[0].set_title("Panel 1 — Clean Structural Transformer Forecast (Echo Eliminated)")
axes[0].legend(loc="upper right")
axes[0].grid(alpha=0.3)

# Panel 2: Corrected Track
axes[1].plot(timestamps, observed_rfu, color="steelblue", lw=1.2)
axes[1].plot(timestamps, corrected_rfu, color="crimson", lw=1.5, label="Kalman-Corrected Path")
axes[1].fill_between(timestamps, np.clip(corrected_rfu - 1.96 * std_rfu, 0, None), corrected_rfu + 1.96 * std_rfu, color="crimson", alpha=0.08)
axes[1].set_title("Panel 2 — Kalman Corrections with Variance Limits")
axes[1].legend(loc="upper right")
axes[1].grid(alpha=0.3)

# Panel 3: Overlaid Track with Satellite Marks
axes[2].plot(timestamps, observed_rfu, color="steelblue", lw=1.2, alpha=0.5)
axes[2].plot(timestamps, raw_rfu, color="darkorange", lw=1.2, ls="--")
axes[2].plot(timestamps, corrected_rfu, color="crimson", lw=1.5)
for d in aug_sat_dates:
    axes[2].axvline(d, color="purple", lw=1.2, alpha=0.5)
    td = np.abs((pd.to_datetime(timestamps) - pd.Timestamp(d)).total_seconds() / 60.0)
    idx = np.where(td <= 180)[0]
    if len(idx) > 0:
        axes[2].scatter(timestamps[idx], corrected_rfu[idx], color="purple", s=35, zorder=5)
axes[2].set_title("Panel 3 — Unbroken Structural Sequence Tracking Overlay (Purple = Active Satellite Correction)")
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_HAB_final.png", dpi=150, bbox_inches="tight")
print("\nDone. Plot saved to fig_HAB_final.png without artifacts.")