import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import yfinance as yf

# Lock working directory to the script's location
os.chdir(os.path.dirname(os.path.abspath(__file__)))


def parse_turkish_number(series):
    """Safely converts Turkish (1.234,56) and English (1234.56) number formats to float."""
    s = series.astype(str).str.strip().str.replace(" ", "", regex=False)
    if s.str.contains(",", regex=False).any():
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")


def read_epias_generation(folder_path="uretim"):
    files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files found in '{folder_path}' directory!")

    df_list = []
    for idx, f in enumerate(files):
        with open(f, "r", encoding="utf-8-sig", errors="replace") as file:
            sample = file.read(4096)
            sep = ";" if sample.count(";") >= sample.count(",") else ","

        temp = pd.read_csv(f, sep=sep, encoding="utf-8-sig")

        date_col = [c for c in temp.columns if "tarih" in c.lower()][0]
        time_col = [c for c in temp.columns if "saat" in c.lower()][0]

        non_dt_cols = [
            c
            for c in temp.columns
            if c not in [date_col, time_col]
            and not any(k in c.lower() for k in ["organizasyon", "santral", "eic", "versiyon", "durum"])
        ]

        numeric_candidates = {}
        for col in non_dt_cols:
            parsed = parse_turkish_number(temp[col])
            if parsed.notna().mean() > 0.80:
                numeric_candidates[col] = parsed

        chosen_col = None
        for kw in ["toplam", "biyogaz", "üretim", "uretim", "mwh"]:
            matches = [c for c in numeric_candidates.keys() if kw in c.lower()]
            if matches:
                chosen_col = matches[0]
                break
        if chosen_col is None:
            chosen_col = list(numeric_candidates.keys())[0]

        if idx == 0:
            print(f"[GENERATION] Sample file: {os.path.basename(f)} | Selected column: '{chosen_col}'")

        temp["generation_mwh"] = numeric_candidates[chosen_col]
        d_str = temp[date_col].astype(str).str.strip().str[:10]
        t_str = temp[time_col].astype(str).str.strip().str[:5]
        temp["datetime"] = pd.to_datetime(d_str + " " + t_str, dayfirst=True, errors="coerce")

        df_list.append(temp[["datetime", "generation_mwh"]])

    out = (
        pd.concat(df_list, ignore_index=True)
        .dropna(subset=["datetime"])
        .drop_duplicates(subset=["datetime"])
        .sort_values("datetime")
        .set_index("datetime")
    )
    return out


print("1. Reading ITC Adana real-time generation data from EPIAS...")
df_gen = read_epias_generation("uretim")

full_idx = pd.date_range(start=df_gen.index.min(), end=df_gen.index.max(), freq="1h")
df = pd.DataFrame(index=full_idx)
df.index.name = "datetime"
df = df.join(df_gen)

# 2. Meteorological Variables (Adana Sofulu LFGPP: 37.05 N, 35.42 E)
print("2. Fetching meteorological data for Adana Sofulu via Open-Meteo API...")
start_date = df.index.min().strftime("%Y-%m-%d")
end_date = df.index.max().strftime("%Y-%m-%d")

meteo_url = (
    f"https://archive-api.open-meteo.com/v1/archive?"
    f"latitude=37.05&longitude=35.42&start_date={start_date}&end_date={end_date}"
    f"&hourly=temperature_2m,relative_humidity_2m,surface_pressure,precipitation,wind_speed_10m"
    f"&timezone=Europe%2FIstanbul"
)
resp = requests.get(meteo_url, timeout=30).json()
df_meteo = pd.DataFrame(resp["hourly"])
df_meteo["datetime"] = pd.to_datetime(df_meteo["time"])
df_meteo = df_meteo.drop(columns=["time"]).set_index("datetime")
df = df.join(df_meteo)

# 3. Exchange Rate (USD/TRY)
print("3. Fetching USD/TRY exchange rate via Yahoo Finance...")
fx = yf.download("TRY=X", start=start_date, end=end_date, progress=False)
if isinstance(fx.columns, pd.MultiIndex):
    fx_close = fx["Close"]["TRY=X"]
else:
    fx_close = fx["Close"]
df["usd_try"] = fx_close.reindex(df.index, method="ffill").bfill()

# Time-series interpolation for missing timestamps
df = df.interpolate(method="time").bfill().ffill()

# 4. Feature Engineering (26 Leak-Free Features)
print("4. Engineering lagged, rolling, and cyclical temporal features...")
for lag in [1, 2, 3, 6, 12, 24, 48, 168]:
    df[f"gen_lag_{lag}h"] = df["generation_mwh"].shift(lag)

df["gen_roll_mean_6h"] = df["generation_mwh"].rolling(6).mean()
df["gen_roll_std_6h"] = df["generation_mwh"].rolling(6).std()
df["gen_roll_mean_24h"] = df["generation_mwh"].rolling(24).mean()
df["gen_roll_std_24h"] = df["generation_mwh"].rolling(24).std()
df["pressure_diff_3h"] = df["surface_pressure"] - df["surface_pressure"].shift(3)

# Cyclical temporal encoding (Sin / Cos)
df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24.0)
df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24.0)
df["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7.0)
df["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7.0)
df["month_sin"] = np.sin(2 * np.pi * df.index.month / 12.0)
df["month_cos"] = np.cos(2 * np.pi * df.index.month / 12.0)

# Target Variable: Next-hour generation (t + 1)
df["target_t_plus_1"] = df["generation_mwh"].shift(-1)

df_clean = df.dropna().copy()
df_clean.to_csv("itc_adana_clean.csv")
print(f"\nClean dataset saved: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns -> 'itc_adana_clean.csv'")

# 5. Summary Statistics Table (Min, Max, Mean, Std)
summary_cols = [
    "generation_mwh",
    "surface_pressure",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "usd_try",
]
stats = df_clean[summary_cols].agg(["min", "max", "mean", "std"]).T
stats.columns = ["Min", "Max", "Mean", "Std"]
stats.index = [
    "Generation (MWh)",
    "Surface Pressure (hPa)",
    "Temperature (C)",
    "Relative Humidity (%)",
    "Precipitation (mm)",
    "Wind Speed (m/s)",
    "USD/TRY Rate",
]
print("\n--- DESCRIPTIVE STATISTICS (For Beamer Table) ---")
print(stats.round(2))
stats.round(2).to_csv("summary_stats_clean.csv")

# 6. Publication-Quality Figures (English Labels)
plt.style.use("seaborn-v0_8-whitegrid")
n = len(df_clean)
train_end, val_end = int(n * 0.70), int(n * 0.85)

fig, ax = plt.subplots(figsize=(12, 4), dpi=300)
ax.plot(df_clean.index[:train_end], df_clean["generation_mwh"].iloc[:train_end], label="Train (70%)", color="#1f77b4", linewidth=0.6)
ax.plot(df_clean.index[train_end:val_end], df_clean["generation_mwh"].iloc[train_end:val_end], label="Validation (15%)", color="#ff7f0e", linewidth=0.6)
ax.plot(df_clean.index[val_end:], df_clean["generation_mwh"].iloc[val_end:], label="Test (15%)", color="#2ca02c", linewidth=0.6)
ax.set_title("ITC Adana LFGPP Real-Time Hourly Generation (MWh) and Chronological Split", fontsize=11, fontweight="bold")
ax.set_xlabel("Date")
ax.set_ylabel("Generation (MWh)")
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig("fig1_dataset_split_en.png")
plt.close()

fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=300)
corr_cols = summary_cols + ["target_t_plus_1"]
corr_labels = [
    "Generation (t)",
    "Pressure",
    "Temperature",
    "Humidity",
    "Precipitation",
    "Wind Speed",
    "USD/TRY",
    "Target (t+1)",
]
corr = df_clean[corr_cols].corr()
corr.index = corr_labels
corr.columns = corr_labels
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("fig2_correlation_en.png")
plt.close()
print("Figures saved: 'fig1_dataset_split_en.png' and 'fig2_correlation_en.png'")