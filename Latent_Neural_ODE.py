import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchdiffeq import odeint
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import copy
from pathlib import Path

warnings.filterwarnings("ignore")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
rng_gen = torch.Generator()
rng_gen.manual_seed(SEED)

Z_COL  = "V"       
U_COLS = ["N"]     
ALL_COLS = [Z_COL] + U_COLS

BASE_DIR = Path(__file__).resolve().parent
file_path = BASE_DIR / "homoclinic_ground_truth.csv"
try:
    raw = pd.read_csv(file_path)
except FileNotFoundError:
    print(
        f"File not found: {file_path}. "
        "Put 'homoclinic_ground_truth.csv' in the project folder or update file_path."
    )
    exit()

for c in ALL_COLS + ["t"]:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")

df = raw.dropna().reset_index(drop=True)
df["elapsed_h"] = df["t"] 

n = len(df)
train_share = 0.70
val_share   = 0.10
test_share  = 0.20

train_end = int(n * train_share)
val_end   = int(n * (train_share + val_share)) 

df_train = df.iloc[:train_end].copy()
df_val   = df.iloc[train_end:val_end].copy()
df_test  = df.iloc[val_end:].copy()

scales = {}
for c in ALL_COLS:
    mn, mx = df_train[c].min(), df_train[c].max()
    scales[c] = (mn, mx)
    for part in (df_train, df_val, df_test):
        part[f"{c}_sc"] = (part[c] - mn) / (mx - mn + 1e-8)

p_min, p_max = scales[Z_COL]

df_all = pd.concat([df_train, df_val, df_test], ignore_index=True)

elapsed_all = torch.tensor(df_all["elapsed_h"].values,                 dtype=torch.float32)
obs_z_all   = torch.tensor(df_all[f"{Z_COL}_sc"].values,               dtype=torch.float32).unsqueeze(1)
obs_u_all   = torch.tensor(df_all[[f"{c}_sc" for c in U_COLS]].values, dtype=torch.float32)

TRAIN_END = train_end
VAL_END   = val_end


class Encoder(nn.Module):
    def __init__(self, z_dim: int, u_dim: int, latent_dim: int, hidden: int = 128):
        super().__init__()
        self.gru = nn.GRU(
            input_size=z_dim + u_dim,
            hidden_size=hidden,
            batch_first=False,
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden, latent_dim),
            nn.Tanh(),
        )

    def forward(self, z_hist: torch.Tensor, u_hist: torch.Tensor) -> torch.Tensor:
        seq = torch.cat([z_hist, u_hist], dim=-1).unsqueeze(1)  
        _, h_n = self.gru(seq)                                   
        return self.proj(h_n.squeeze(0))                        


class ODEFunc(nn.Module):
    def __init__(self, latent_dim: int, u_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + u_dim + 1, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),             nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.t0: torch.Tensor | None = None
        self.u_traj: torch.Tensor | None = None
        self.t_traj: torch.Tensor | None = None

    def set_context(self, t_start: torch.Tensor, u_traj: torch.Tensor, t_traj: torch.Tensor) -> None:
        self.t0 = t_start
        self.u_traj = u_traj
        self.t_traj = t_traj

    def interpolate(self, t: torch.Tensor) -> torch.Tensor:
        # Find index where time trajectory is greater than current t, then step back 1
        idx = torch.searchsorted(self.t_traj, t.detach(), right=True) - 1
        idx = torch.clamp(idx, 0, len(self.t_traj) - 1)
        return self.u_traj[idx].unsqueeze(0)

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        t_norm = ((t - self.t0) / MAX_HORIZON_H).clamp(0.0, 1.0).expand(h.shape[0], 1).to(h)
        u_current = self.interpolate(t).to(h)
        
        inp = torch.cat([h, u_current, t_norm], dim=-1)
        return self.net(inp)


class JointDecoder(nn.Module):
    def __init__(self, latent_dim: int, u_dim: int, hidden: int = 64):
        super().__init__()
        self.u_dim = u_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.Softplus(),
            nn.Linear(hidden, 1 + u_dim), 
        )

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(h)
        z_pred = out[..., 0:1] 
        u_pred = out[..., 1:]  
        return z_pred, u_pred


LATENT_DIM = 32
U_DIM      = len(U_COLS)  

encoder  = Encoder(z_dim=1, u_dim=U_DIM, latent_dim=LATENT_DIM)
ode_func = ODEFunc(latent_dim=LATENT_DIM, u_dim=U_DIM)
decoder  = JointDecoder(latent_dim=LATENT_DIM, u_dim=U_DIM)

all_params = (
    list(encoder.parameters()) +
    list(ode_func.parameters()) +
    list(decoder.parameters())
)

optimizer = torch.optim.AdamW(all_params, lr=5e-4, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3000, eta_min=1e-5)
LAMBDA_REG = 1e-4

LOOKBACK      = 20   
MAX_FORECAST  = 20  
MAX_HORIZON_H = MAX_FORECAST 

def create_batch(lookback: int = LOOKBACK, max_forecast: int = MAX_FORECAST):
    for attempt in range(30):
        hi  = TRAIN_END - max_forecast - lookback
        if hi <= lookback:
            break
        
        s_idx = int(torch.randint(lookback, hi, (1,), generator=rng_gen).item())
        flen  = int(torch.randint(12, max_forecast + 1, (1,), generator=rng_gen).item())
        e_idx = s_idx + flen

        z_hist = obs_z_all[s_idx - lookback : s_idx]
        u_hist = obs_u_all[s_idx - lookback : s_idx]
        z_tgt  = obs_z_all[s_idx : e_idx]
        u_fore = obs_u_all[s_idx : e_idx]
        ts_seg = elapsed_all[s_idx : e_idx]     

        if len(ts_seg) >= 2:
            return z_hist, u_hist, z_tgt, u_fore, ts_seg
    raise RuntimeError("create_batch failed.")


best_val_loss  = float("inf")
best_state     = None   

VAL_CHECK_EVERY = 100   
N_STEPS         = 3000
encoder.train(); ode_func.train(); decoder.train()

for i in range(N_STEPS):
    z_h, u_h, z_t, u_f, ts_f = create_batch()

    h0 = encoder(z_h, u_h)                              
    
    # Pass the forcing trajectory and time steps into the ODE context
    ode_func.set_context(ts_f[0], u_f, ts_f)
    
    h_stack = odeint(ode_func, h0, ts_f, method='dopri5', rtol=1e-3, atol=1e-4) 
    z_pred, u_pred = decoder(h_stack) 

    mse_z = F.mse_loss(z_pred, z_t)
    mse_u = F.mse_loss(u_pred.squeeze(1), u_f)
    
    mse_loss = mse_z + (0.5 * mse_u)

    dh_dt_list = []
    for ti, hi in zip(ts_f, h_stack):
        dh_dt_list.append(ode_func(ti, hi))
    reg_loss = (torch.stack(dh_dt_list, dim=0) ** 2).mean()

    loss = mse_loss + LAMBDA_REG * reg_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
    optimizer.step()
    scheduler.step()

    if i % VAL_CHECK_EVERY == 0:
        encoder.eval(); ode_func.eval(); decoder.eval()
        val_losses = []

        with torch.no_grad():
            for s in range(TRAIN_END + MAX_FORECAST, VAL_END - MAX_FORECAST + 1, MAX_FORECAST):
                e = s + MAX_FORECAST
                if e > VAL_END:
                    break

                zh_v = obs_z_all[s - LOOKBACK : s]
                uh_v = obs_u_all[s - LOOKBACK : s]
                zt_v = obs_z_all[s : e]
                uf_v = obs_u_all[s : e]
                ts_v = elapsed_all[s : e]

                h0_v = encoder(zh_v, uh_v)
                
                # Validation context update
                ode_func.set_context(ts_v[0], uf_v, ts_v)
                h_v  = odeint(ode_func, h0_v, ts_v, method='dopri5', rtol=1e-3, atol=1e-4)
                zp_v, _ = decoder(h_v)
                
                val_losses.append(F.mse_loss(zp_v, zt_v).item())

        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                "encoder":  copy.deepcopy(encoder.state_dict()),
                "ode_func": copy.deepcopy(ode_func.state_dict()),
                "decoder":  copy.deepcopy(decoder.state_dict()),
                "step":     i,
            }

        lr_now = scheduler.get_last_lr()[0]
        print(f"{i:>6}  {mse_z.item():>10.6f}  {mse_u.item():>10.6f}  {val_loss:>10.6f}  {lr_now:>10.2e}")

print(f"\nBest checkpoint at step {best_state['step']}  (val loss = {best_val_loss:.6f})")

encoder.load_state_dict(best_state["encoder"])
ode_func.load_state_dict(best_state["ode_func"])
decoder.load_state_dict(best_state["decoder"])


encoder.eval(); ode_func.eval(); decoder.eval()
# window size for the re-anchored baseline
SEG   = 20                 
#keeps t_norm in its trained [0,1] range
CHUNK = MAX_FORECAST       


def windowed_forecast():
    #Original re-anchored loop — re-encodes true history every SEG
    out = np.full(len(obs_z_all), np.nan)
    with torch.no_grad():
        for s in range(LOOKBACK, len(obs_z_all), SEG):
            e = min(s + SEG, len(obs_z_all))
            if e - s < 2:
                break
            h0 = encoder(obs_z_all[s - LOOKBACK:s], obs_u_all[s - LOOKBACK:s])
            ts_seg = elapsed_all[s:e]
            ode_func.set_context(ts_seg[0], obs_u_all[s:e], ts_seg)
            h_stack = odeint(ode_func, h0, ts_seg, method='dopri5')
            z_pred, _ = decoder(h_stack)
            out[s:e] = z_pred.squeeze().numpy()
    return out


def single_ic_rollout():
    #Encode ONCE, then carry the state forward with no re-anchoring
    out = np.full(len(obs_z_all), np.nan)
    with torch.no_grad():
        # one initial condition from the very first history window
        h_t = encoder(obs_z_all[0:LOOKBACK], obs_u_all[0:LOOKBACK])
        cur = LOOKBACK                                   
        z0, _ = decoder(h_t)
        out[cur] = float(z0.squeeze().item())
        while cur < len(obs_z_all) - 1:
            nxt = min(cur + CHUNK, len(obs_z_all) - 1)
            ts_seg = elapsed_all[cur:nxt + 1]            
            u_seg  = obs_u_all[cur:nxt + 1]
            
            if len(ts_seg) < 2:
                break
            ode_func.set_context(ts_seg[0], u_seg, ts_seg)
            h_stack = odeint(ode_func, h_t, ts_seg, method='dopri5', rtol=1e-3, atol=1e-4)
            z_pred, _ = decoder(h_stack)
            zp = z_pred.squeeze().detach().numpy()
            out[cur + 1:nxt + 1] = zp[1:]                
            # CARRY state forward (no re-encode)
            h_t = h_stack[-1]                          
            cur = nxt
    return out


def denorm(arr):
    return np.clip(arr, 0, 1) * (p_max - p_min) + p_min


real_rfu = obs_z_all.squeeze().numpy() * (p_max - p_min) + p_min

fc_windowed = denorm(windowed_forecast());        fc_windowed[:LOOKBACK] = np.nan
fc_single   = denorm(single_ic_rollout());        fc_single[:LOOKBACK]   = np.nan

test_mask = np.arange(len(df_all)) >= VAL_END

print("\n── Test-split metrics ──")
for label, arr in [
    ("Windowed / re-anchored", fc_windowed),
    ("Single-IC ", fc_single),
]:
    valid = ~np.isnan(arr) & test_mask
    if valid.sum() > 0:
        rmse = np.sqrt(mean_squared_error(real_rfu[valid], arr[valid]))
        mae  = mean_absolute_error(real_rfu[valid], arr[valid])
        r2   = r2_score(real_rfu[valid], arr[valid])
        print(f"  {label:<32}  RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")
    else:
        print(f"  {label}: no valid test predictions.")

# plot 
split_train_time = df_all["t"].iloc[TRAIN_END]
split_val_time   = df_all["t"].iloc[VAL_END]

fig, ax = plt.subplots(figsize=(15, 6))

ax.plot(df_all["t"], real_rfu,    color="steelblue", lw=1.6, alpha=0.7, label="True V (Ground Truth)")
ax.plot(df_all["t"], fc_windowed, color="teal",      lw=1.5, alpha=0.8, ls="--", label="(A) Windowed / re-anchored")
ax.plot(df_all["t"], fc_single,   color="darkorange",lw=1.6, alpha=0.9,          label="(B) Single-IC (with forcing)")

ax.axvline(x=split_train_time, color="black", ls="--", lw=1.2, label="Train / Val split")
ax.axvline(x=split_val_time,   color="gray",  ls=":",  lw=1.2, label="Val / Test split")

ax.set_title("Single-Initial-Condition Test: ODE Dynamics Carry-Forward", fontsize=12)
ax.set_ylabel("V")
ax.set_xlabel("Time (t)")
ax.legend(loc="upper right", fontsize="small")
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("fig_single_ic_test.png", dpi=150, bbox_inches="tight")
plt.show()
print("Figure saved to fig_single_ic_test.png")
