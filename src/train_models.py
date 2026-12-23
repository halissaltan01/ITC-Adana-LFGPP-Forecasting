import os
import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 1. LOAD CLEAN DATASET
df = pd.read_csv("itc_adana_clean.csv", index_col="datetime", parse_dates=True)
feature_cols = [c for c in df.columns if c != "target_t_plus_1"]
print(f"Total leak-free input features: {len(feature_cols)}")

X = df[feature_cols].values
y = df["target_t_plus_1"].values
dates = df.index

# 2. CHRONOLOGICAL DATA SPLIT (70% Train, 15% Validation, 15% Test)
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train, y_train = X[:train_end], y[:train_end]
X_val, y_val = X[train_end:val_end], y[train_end:val_end]
X_test, y_test = X[val_end:], y[val_end:]
test_dates = dates[val_end:]

# Fit StandardScaler ONLY on Training set to prevent data leakage
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)


# 3. EVALUATION METRICS (Deterministic & Probabilistic)
def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    mask = denom > 1e-6
    return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denom[mask]) * 100.0


def eval_deterministic(y_true, y_pred, train_time, inf_time):
    return {
        "RMSE (MWh)": round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "MAE (MWh)": round(mean_absolute_error(y_true, y_pred), 4),
        "sMAPE (%)": round(smape(y_true, y_pred), 2),
        "R2": round(r2_score(y_true, y_pred), 4),
        "Train Time (s)": round(train_time, 3),
        "Inference Time (s)": round(inf_time, 4),
    }


def eval_probabilistic(y_true, lower, upper, alpha=0.10):
    # 90% Prediction Interval (alpha = 0.10)
    in_interval = (y_true >= lower) & (y_true <= upper)
    picp = np.mean(in_interval) * 100.0
    y_range = np.max(y_true) - np.min(y_true)
    width = upper - lower
    pinaw = (np.mean(width) / y_range) * 100.0
    winkler = np.where(
        y_true < lower,
        width + (2.0 / alpha) * (lower - y_true),
        np.where(y_true > upper, width + (2.0 / alpha) * (y_true - upper), width),
    )
    return {
        "PICP (90% Nominal)": round(picp, 2),
        "PINAW (%)": round(pinaw, 2),
        "Winkler Score": round(np.mean(winkler), 4),
    }


det_results, prob_results, predictions = {}, {}, {}

# [1/3] RANDOM FOREST (Quantile Forest Approximation for Prediction Intervals)
print("\n[1/3] Training Random Forest...")
t0 = time.perf_counter()
rf = RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_train_time = time.perf_counter() - t0

t0 = time.perf_counter()
rf_pred = rf.predict(X_test)
all_tree_preds = np.stack([tree.predict(X_test) for tree in rf.estimators_], axis=0)
rf_lower = np.percentile(all_tree_preds, 5, axis=0)
rf_upper = np.percentile(all_tree_preds, 95, axis=0)
rf_inf_time = time.perf_counter() - t0

det_results["Random Forest"] = eval_deterministic(y_test, rf_pred, rf_train_time, rf_inf_time)
prob_results["Random Forest"] = eval_probabilistic(y_test, rf_lower, rf_upper)
predictions["Random Forest"] = (rf_pred, rf_lower, rf_upper)

# [2/3] SVM - RBF KERNEL (Split Conformal Prediction for Prediction Intervals)
print("[2/3] Training SVM (RBF Kernel)...")
t0 = time.perf_counter()
svr = SVR(kernel="rbf", C=1.5, gamma="scale", epsilon=0.02)
svr.fit(X_train_s, y_train)
svr_train_time = time.perf_counter() - t0

t0 = time.perf_counter()
val_residuals = np.abs(y_val - svr.predict(X_val_s))
q_hat = np.quantile(val_residuals, 0.90)
svr_pred = svr.predict(X_test_s)
svr_lower = np.maximum(0.0, svr_pred - q_hat)
svr_upper = svr_pred + q_hat
svr_inf_time = time.perf_counter() - t0

det_results["SVM (RBF Kernel)"] = eval_deterministic(y_test, svr_pred, svr_train_time, svr_inf_time)
prob_results["SVM (RBF Kernel)"] = eval_probabilistic(y_test, svr_lower, svr_upper)
predictions["SVM (RBF Kernel)"] = (svr_pred, svr_lower, svr_upper)

# [3/3] DEEP TRANSFORMER (Multi-Head Self-Attention + MC Dropout)
print("[3/3] Training Deep Transformer...")
torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN = 24


def create_sequences(X_arr, y_arr, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X_arr)):
        Xs.append(X_arr[i - seq_len : i])
        ys.append(y_arr[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


X_tr_seq, y_tr_seq = create_sequences(X_train_s, y_train, SEQ_LEN)
X_va_seq, y_va_seq = create_sequences(X_val_s, y_val, SEQ_LEN)
X_te_seq, y_te_seq = create_sequences(X_test_s, y_test, SEQ_LEN)


class TimeSeriesTransformer(nn.Module):
    def __init__(self, num_features, d_model=64, nhead=4, num_layers=2, dropout=0.15):
        super().__init__()
        self.input_proj = nn.Linear(num_features, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        x = self.input_proj(x) + self.pos_emb
        x = self.encoder(x)
        x = self.dropout(x[:, -1, :])
        return self.fc(x).squeeze(-1)


model = TimeSeriesTransformer(num_features=X_train_s.shape[1]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.HuberLoss(delta=0.1)
train_loader = DataLoader(TensorDataset(torch.tensor(X_tr_seq), torch.tensor(y_tr_seq)), batch_size=128, shuffle=True)

t0 = time.perf_counter()
best_val_loss = float("inf")
best_weights = None

for epoch in range(25):
    model.train()
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        va_out = model(torch.tensor(X_va_seq).to(device))
        va_loss = criterion(va_out, torch.tensor(y_va_seq).to(device)).item()
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}

tf_train_time = time.perf_counter() - t0
model.load_state_dict(best_weights)

t0 = time.perf_counter()
model.eval()
for m in model.modules():
    if isinstance(m, nn.Dropout):
        m.train()

X_te_tensor = torch.tensor(X_te_seq).to(device)
mc_preds = []
with torch.no_grad():
    for _ in range(50):
        mc_preds.append(model(X_te_tensor).cpu().numpy())
mc_preds = np.stack(mc_preds, axis=0)

tf_pred_seq = np.mean(mc_preds, axis=0)
tf_lower_seq = np.maximum(0.0, np.percentile(mc_preds, 5, axis=0))
tf_upper_seq = np.percentile(mc_preds, 95, axis=0)
tf_inf_time = time.perf_counter() - t0

det_results["Deep Transformer"] = eval_deterministic(y_te_seq, tf_pred_seq, tf_train_time, tf_inf_time)
prob_results["Deep Transformer"] = eval_probabilistic(y_te_seq, tf_lower_seq, tf_upper_seq)
pad = np.full(SEQ_LEN, np.nan)
predictions["Deep Transformer"] = (
    np.concatenate([pad, tf_pred_seq]),
    np.concatenate([pad, tf_lower_seq]),
    np.concatenate([pad, tf_upper_seq]),
)

# 4. SAVE AND PRINT RESULTS TABLES
df_det = pd.DataFrame(det_results).T
df_prob = pd.DataFrame(prob_results).T

print("\n================ DETERMINISTIC RESULTS (TEST SET) ================")
print(df_det)
print("\n================ PROBABILISTIC RESULTS (90% PI) ================")
print(df_prob)

df_det.to_csv("results_deterministic.csv")
df_prob.to_csv("results_probabilistic.csv")

# 5. PUBLICATION-QUALITY FIGURES (English Labels)
plt.style.use("seaborn-v0_8-whitegrid")
start_w, end_w = 500, 668
fig, axes = plt.subplots(3, 1, figsize=(12, 9.5), dpi=300, sharex=True)
colors = {"Random Forest": "#1f77b4", "SVM (RBF Kernel)": "#d62728", "Deep Transformer": "#2ca02c"}

for ax, (name, (pred, low, high)) in zip(axes, predictions.items()):
    c = colors[name]
    ax.plot(test_dates[start_w:end_w], y_test[start_w:end_w], label="Actual Generation (EPIAS)", color="black", linewidth=1.4)
    ax.plot(test_dates[start_w:end_w], pred[start_w:end_w], label=f"{name} Forecast", color=c, linestyle="--", linewidth=1.3)
    ax.fill_between(test_dates[start_w:end_w], low[start_w:end_w], high[start_w:end_w], color=c, alpha=0.20, label="90% Prediction Interval")
    ax.set_ylabel("Generation (MWh)")
    ax.set_title(f"{name} — Deterministic Point Forecast and 90% Prediction Interval", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5, frameon=True)

axes[-1].set_xlabel("Timestamp (Test Window)")
plt.tight_layout()
plt.savefig("fig3_forecast_comparison_en.png")
plt.close()

# Rename feature labels cleanly for presentation readability
pretty_names = {
    "generation_mwh": "Generation (t)",
    "gen_lag_1h": "Generation Lag (t-1h)",
    "gen_lag_2h": "Generation Lag (t-2h)",
    "gen_lag_3h": "Generation Lag (t-3h)",
    "gen_lag_6h": "Generation Lag (t-6h)",
    "gen_lag_12h": "Generation Lag (t-12h)",
    "gen_lag_24h": "Generation Lag (t-24h)",
    "gen_lag_48h": "Generation Lag (t-48h)",
    "gen_lag_168h": "Generation Lag (t-168h)",
    "gen_roll_mean_6h": "Rolling Mean (6h)",
    "gen_roll_std_6h": "Rolling Std (6h)",
    "gen_roll_mean_24h": "Rolling Mean (24h)",
    "gen_roll_std_24h": "Rolling Std (24h)",
    "surface_pressure": "Surface Pressure (hPa)",
    "pressure_diff_3h": "Pressure Change (3h)",
    "temperature_2m": "Ambient Temperature (C)",
    "relative_humidity_2m": "Relative Humidity (%)",
    "precipitation": "Precipitation (mm)",
    "wind_speed_10m": "Wind Speed (m/s)",
    "usd_try": "USD/TRY Exchange Rate",
    "hour_sin": "Hour of Day (sin)",
    "hour_cos": "Hour of Day (cos)",
    "dow_sin": "Day of Week (sin)",
    "dow_cos": "Day of Week (cos)",
    "month_sin": "Month of Year (sin)",
    "month_cos": "Month of Year (cos)",
}
renamed_index = [pretty_names.get(c, c) for c in feature_cols]
importances = pd.Series(rf.feature_importances_, index=renamed_index).sort_values(ascending=True).tail(12)

fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
importances.plot(kind="barh", color="#2b5c8f", ax=ax)
ax.set_title("Top 12 Most Influential Features (Random Forest Importance)", fontsize=11, fontweight="bold")
ax.set_xlabel("Relative Feature Importance")
plt.tight_layout()
plt.savefig("fig4_feature_importance_en.png")
plt.close()

print("\nAll models evaluated! Saved 'results_deterministic.csv', 'results_probabilistic.csv', 'fig3_forecast_comparison_en.png', and 'fig4_feature_importance_en.png'.")