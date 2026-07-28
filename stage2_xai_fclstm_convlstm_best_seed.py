# ============================================================
# STAGE 2: XAI ONLY
# FC-LSTM + ConvLSTM
# ALL FOUR CITIES | RAIN_HIST_ATM ONLY
# COLAB VERSION
# ============================================================
# This script does NOT train models.
# It loads Stage 1 saved models from:
#   /content/drive/MyDrive/convlstm/final_all_city_commoncore_train_xai/
#
# XAI outputs:
#   1. Grouped permutation importance for FC-LSTM and ConvLSTM
#   2. Temporal occlusion for FC-LSTM and ConvLSTM
#   3. High-rain spatial-cell occlusion for FC-LSTM and ConvLSTM
#   4. Grad-CAM for ConvLSTM only
#   5. PNG and PDF figures
#   6. Final common zip with Stage 1 + Stage 2 outputs
# ============================================================

from pathlib import Path
import os
import re
import json
import random
import shutil
import warnings
import gc
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler

import tensorflow as tf
from tensorflow.keras import Model

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from google.colab import drive
drive.mount("/content/drive")

# ============================================================
# 1. SETTINGS
# ============================================================

BASE_DIR = Path("/content/drive/MyDrive/convlstm")

OUT_DIR = BASE_DIR / "final_all_city_commoncore_train_xai"

CITY_FILES = {
    "Bengaluru": BASE_DIR / "filtered_data.csv",
    "Delhi": BASE_DIR / "Delhi_missing_imputed.csv",
    "Kolkata": BASE_DIR / "Kolkata_missing_imputed.csv",
    "Mumbai": BASE_DIR / "Mumbai_missing_imputed (1).csv",
}

MODEL_REGISTRY_PATH = OUT_DIR / "model_registry.csv"
METRICS_PATH = OUT_DIR / "metrics_all_models_all_splits.csv"

XAI_ROOT = OUT_DIR / "xai_stage2_FCLSTM_ConvLSTM"
XAI_FIG_DIR = OUT_DIR / "figures_xai_stage2"

FINAL_ZIP_PATH = BASE_DIR / "final_all_city_commoncore_WITH_STAGE2_XAI.zip"

# If True, deletes only the previous Stage 2 XAI folders, not Stage 1 model outputs.
FORCE_CLEAN_STAGE2_XAI = True

INPUT_MODE_FOR_XAI = "RAIN_HIST_ATM"

XAI_MODELS = [
    "FC-LSTM",
    "TimeDistributed-CNN ConvLSTM",
]

GRADCAM_MODELS = [
    "TimeDistributed-CNN ConvLSTM",
]

# Main XAI should use best validation seed to avoid Colab crash.
# Later, if needed, set XAI_TOP_N_SEEDS = 3 for robustness.
XAI_TOP_N_SEEDS = 1

VAL_SELECTION_METRIC = "amount_RMSE_mm"   # use best validation rainfall-amount RMSE

PRECIP_UNIT = "mm_per_hour"

TIME_STEPS = 7

TRAIN_YEARS = list(range(1998, 2015))
VAL_YEARS = list(range(2015, 2018))
TEST_YEARS = list(range(2018, 2021))

ADD_COORD_CHANNELS = True

BATCH_SIZE = 16

# Keep modest for Colab stability.
PERMUTATION_REPEATS = 5

# 30 is safer. Use 0 only if you want all high-rain events for Grad-CAM.
MAX_GRADCAM_EVENTS = 30

FIG_DPI = 300

if not OUT_DIR.exists():
    raise FileNotFoundError(
        f"Stage 1 output folder not found: {OUT_DIR}\n"
        "Run Stage 1 training first."
    )

if not MODEL_REGISTRY_PATH.exists():
    raise FileNotFoundError(f"Missing model registry: {MODEL_REGISTRY_PATH}")

if not METRICS_PATH.exists():
    raise FileNotFoundError(f"Missing metrics file: {METRICS_PATH}")

if FORCE_CLEAN_STAGE2_XAI:
    if XAI_ROOT.exists():
        shutil.rmtree(XAI_ROOT)
    if XAI_FIG_DIR.exists():
        shutil.rmtree(XAI_FIG_DIR)

XAI_ROOT.mkdir(parents=True, exist_ok=True)
XAI_FIG_DIR.mkdir(parents=True, exist_ok=True)

print("BASE_DIR:", BASE_DIR)
print("OUT_DIR:", OUT_DIR)
print("XAI_ROOT:", XAI_ROOT)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

print("\nChecking city files:")
for city, path in CITY_FILES.items():
    print(city, path.exists(), path)

missing = [city for city, path in CITY_FILES.items() if not path.exists()]
if missing:
    raise FileNotFoundError(f"Missing city files: {missing}")

# ============================================================
# 2. VARIABLES AND RENAME RULES
# ============================================================

RENAME_DICT = {
    "convective_rain_rate_convective_rain_rate": "convective_rain_rate",
    "evaporation_rate_evaporation_rate": "evaporation_rate",
    "large_scale_rain_rate_large_scale_rain_rate": "large_scale_rain_rate",
    "mean_sea_level_pressure_mean_sea_level_pressure": "mean_sea_level_pressure",
    "relative_humidity_relative_humidity": "relative_humidity",
    "surface_pressure_surface_pressure": "surface_pressure",
    "surface_temp_skin_surface_temp_skin": "surface_temp_skin",
    "temp_surface_temp_surface": "temp_surface",
    "total_cloud_cover_total_cloud_cover": "total_cloud_cover",
    "wind_speed_wind_speed": "wind_speed",
    "wind_speed_10m": "wind_speed",
    "wind_gust_wind_gust": "wind_gust",
    "wind_u_wind_u": "wind_u",
    "wind_v_wind_v": "wind_v",
    "total_precipitation_total_precipitation": "total_precipitation",
}

PRECIP_COL = "total_precipitation"

PRECIP_DIAGNOSTIC_COLS = {
    "convective_rain_rate",
    "large_scale_rain_rate",
}

CORE_ATM_FEATURES = [
    "evaporation_rate",
    "relative_humidity",
    "surface_pressure",
    "total_cloud_cover",
    "wind_u",
    "wind_v",
    "wind_speed",
]

# ============================================================
# 3. BASIC HELPERS
# ============================================================

def safe_name(x):
    return str(x).replace(" ", "_").replace("-", "_").replace("/", "_")


def parse_dates_safe(series):
    s = series.astype(str).str.strip()

    if s.str.match(r"^\d{4}-\d{2}-\d{2}$").all():
        return pd.to_datetime(s, format="%Y-%m-%d", errors="raise")

    if s.str.match(r"^\d{2}-\d{2}-\d{4}$").all():
        return pd.to_datetime(s, format="%d-%m-%Y", errors="raise")

    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def precip_factor(unit):
    unit = unit.lower()

    if unit == "mm_per_hour":
        return 24.0
    if unit == "mm":
        return 1.0
    if unit == "m":
        return 1000.0

    raise ValueError("PRECIP_UNIT must be mm_per_hour, mm, or m")


def load_city_dataframe(path: Path):
    df = pd.read_csv(path)
    df = df.rename(columns={k: v for k, v in RENAME_DICT.items() if k in df.columns})

    required = {"time", "latitude", "longitude", PRECIP_COL}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{path.name} missing required columns: {missing}")

    df["time"] = parse_dates_safe(df["time"])

    if df["time"].isna().any():
        raise ValueError(f"Date parsing failed in {path.name}")

    for c in df.columns:
        if c != "time":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    factor = precip_factor(PRECIP_UNIT)

    df[PRECIP_COL] = (df[PRECIP_COL] * factor).clip(lower=0)

    for c in PRECIP_DIAGNOSTIC_COLS:
        if c in df.columns:
            df[c] = (df[c] * factor).clip(lower=0)

    df = df[df["time"].dt.month.isin([6, 7, 8, 9])].copy()
    df = df.sort_values(["time", "latitude", "longitude"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No JJAS rows after filtering in {path.name}")

    return df


def choose_atmospheric_features(df):
    missing = [c for c in CORE_ATM_FEATURES if c not in df.columns]

    if missing:
        raise ValueError(f"Missing common-core atmospheric variables: {missing}")

    missing_values = [c for c in CORE_ATM_FEATURES if df[c].isna().any()]

    if missing_values:
        raise ValueError(f"Missing values in common-core atmospheric variables: {missing_values}")

    return CORE_ATM_FEATURES.copy()

# ============================================================
# 4. DAILY CUBES AND SEQUENCES
# ============================================================

def make_daily_cubes(df, input_mode):
    atm_features = choose_atmospheric_features(df)

    if input_mode != "RAIN_HIST_ATM":
        raise ValueError("Stage 2 XAI is designed only for RAIN_HIST_ATM.")

    df2 = df.copy()
    df2["precip_history_log"] = np.log1p(np.clip(df2[PRECIP_COL].values, 0, None))

    base_features = ["precip_history_log"] + atm_features

    lats = np.sort(df2["latitude"].unique())
    lons = np.sort(df2["longitude"].unique())
    dates = pd.DatetimeIndex(np.sort(df2["time"].unique()))

    H, W = len(lats), len(lons)

    rows_per_day = df2.groupby("time").size()
    expected = H * W

    if not (rows_per_day == expected).all():
        bad = rows_per_day[rows_per_day != expected].head(20)
        raise ValueError(f"Incomplete grid. Expected {expected} rows/day. Examples:\n{bad}")

    full_index = pd.MultiIndex.from_product(
        [dates, lats, lons],
        names=["time", "latitude", "longitude"]
    )

    g = df2.set_index(["time", "latitude", "longitude"]).reindex(full_index)

    needed = base_features + [PRECIP_COL]

    if g[needed].isna().any().any():
        bad_cols = g[needed].columns[g[needed].isna().any()].tolist()
        raise ValueError(f"NaNs after reindexing: {bad_cols}")

    X_base = g[base_features].to_numpy(np.float32).reshape(
        len(dates),
        H,
        W,
        len(base_features)
    )

    P = g[PRECIP_COL].to_numpy(np.float32).reshape(len(dates), H, W)

    names = base_features.copy()
    roles = ["precip_history" if f == "precip_history_log" else "atmospheric" for f in base_features]

    if ADD_COORD_CHANNELS:
        lat_idx = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
        lon_idx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]

        lat_chan = np.repeat(lat_idx, W, axis=1)
        lon_chan = np.repeat(lon_idx, H, axis=0)

        coord = np.stack([lat_chan, lon_chan], axis=-1)
        coord = np.repeat(coord[None, :, :, :], len(dates), axis=0)

        X = np.concatenate([X_base, coord], axis=-1)

        names += ["coord_lat_index", "coord_lon_index"]
        roles += ["coordinate", "coordinate"]

    else:
        X = X_base

    return X, P, dates, names, roles, lats, lons


def make_sequence_indices(dates):
    ids = []

    for i in range(TIME_STEPS - 1, len(dates) - 1):
        seq_dates = dates[i - TIME_STEPS + 1:i + 2]
        gaps = pd.Series(seq_dates).diff().dropna().dt.days.values

        if not np.all(gaps == 1):
            continue

        if seq_dates[0].year != seq_dates[-1].year:
            continue

        ids.append(i)

    return np.asarray(ids, dtype=int)


def build_sequences(X_cube, P_cube, dates):
    ids = make_sequence_indices(dates)

    if len(ids) == 0:
        raise ValueError("No valid within-season sequences.")

    Xs = []
    Ys = []
    meta = []

    for i in ids:
        s = i - TIME_STEPS + 1
        e = i
        t = i + 1

        Xs.append(X_cube[s:e + 1])
        Ys.append(P_cube[t])

        meta.append({
            "input_start": dates[s],
            "input_end": dates[e],
            "target_time": dates[t],
            "target_year": int(dates[t].year),
            "target_doy": int(dates[t].dayofyear),
            "observed_area_mm_day": float(P_cube[t].mean()),
        })

    return {
        "X": np.asarray(Xs, dtype=np.float32),
        "Y_mm": np.asarray(Ys, dtype=np.float32)[..., None],
        "meta": pd.DataFrame(meta),
    }


def split_sequences(seq):
    meta = seq["meta"]

    masks = {
        "train": meta["target_year"].isin(TRAIN_YEARS).values,
        "val": meta["target_year"].isin(VAL_YEARS).values,
        "test": meta["target_year"].isin(TEST_YEARS).values,
    }

    for name, mask in masks.items():
        if mask.sum() == 0:
            raise ValueError(f"{name} split is empty.")

    out = {}

    for key in ["X", "Y_mm"]:
        for s, mask in masks.items():
            out[f"{key}_{s}"] = seq[key][mask]

    for s, mask in masks.items():
        out[f"meta_{s}"] = meta.loc[mask].reset_index(drop=True)

    return out


def scale_inputs_train_only(split, roles):
    scale_idx = [i for i, r in enumerate(roles) if r == "atmospheric"]

    if not scale_idx:
        for s in ["train", "val", "test"]:
            split[f"X_{s}_scaled"] = split[f"X_{s}"].astype(np.float32)

        split["scaled_feature_indices"] = []
        return split

    scaler = RobustScaler()
    scaler.fit(split["X_train"][..., scale_idx].reshape(-1, len(scale_idx)))

    def transform(X):
        X2 = X.copy()
        flat = X2[..., scale_idx].reshape(-1, len(scale_idx))
        X2[..., scale_idx] = scaler.transform(flat).reshape(X2[..., scale_idx].shape)
        return X2.astype(np.float32)

    for s in ["train", "val", "test"]:
        split[f"X_{s}_scaled"] = transform(split[f"X_{s}"])

    split["scaled_feature_indices"] = scale_idx

    return split

# ============================================================
# 5. METRICS
# ============================================================

def as_map(a):
    a = np.asarray(a)
    return a[..., 0] if a.ndim == 4 else a


def area_series(a):
    return as_map(a).mean(axis=(1, 2))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def amount_rmse(y, p):
    return rmse(area_series(y), area_series(p))


def spatial_pattern_rmse(y, p):
    y0 = as_map(y)
    p0 = as_map(p)

    y_pat = y0 - y0.mean(axis=(1, 2), keepdims=True)
    p_pat = p0 - p0.mean(axis=(1, 2), keepdims=True)

    return rmse(y_pat, p_pat)


def predict_neural_mm(model, X):
    pred_log = model.predict(X, batch_size=BATCH_SIZE, verbose=0)
    return np.clip(np.expm1(pred_log), 0, None).astype(np.float32)


def xai_metric_pair(y, p):
    return {
        "amount": amount_rmse(y, p),
        "spatial": spatial_pattern_rmse(y, p),
    }

# ============================================================
# 6. MODEL SELECTION
# ============================================================

def read_stage1_files():
    registry = pd.read_csv(MODEL_REGISTRY_PATH)
    metrics = pd.read_csv(METRICS_PATH)

    registry["seed_numeric"] = pd.to_numeric(registry["seed"], errors="coerce")
    metrics["seed_numeric"] = pd.to_numeric(metrics["seed"], errors="coerce")

    registry = registry[
        (registry["input_mode"] == INPUT_MODE_FOR_XAI) &
        (registry["model_name"].isin(XAI_MODELS))
    ].copy()

    metrics = metrics[
        (metrics["input_mode"] == INPUT_MODE_FOR_XAI) &
        (metrics["model"].isin(XAI_MODELS))
    ].copy()

    return registry, metrics


def select_best_validation_models(registry, metrics):
    selected_rows = []

    for city in CITY_FILES.keys():
        for model_name in XAI_MODELS:
            val = metrics[
                (metrics["city"] == city) &
                (metrics["model"] == model_name) &
                (metrics["split"] == "val")
            ].copy()

            if val.empty:
                print(f"WARNING: No validation metrics for {city} {model_name}. Skipping.")
                continue

            val = val.dropna(subset=["seed_numeric", VAL_SELECTION_METRIC])
            val = val.sort_values(VAL_SELECTION_METRIC, ascending=True)

            selected_seeds = val["seed_numeric"].drop_duplicates().head(XAI_TOP_N_SEEDS).astype(int).tolist()

            for seed in selected_seeds:
                reg = registry[
                    (registry["city"] == city) &
                    (registry["model_name"] == model_name) &
                    (registry["seed_numeric"] == seed)
                ].copy()

                if reg.empty:
                    print(f"WARNING: Registry missing for {city} {model_name} seed {seed}. Skipping.")
                    continue

                reg = reg.iloc[0].to_dict()

                model_path = Path(reg["model_path"])

                if not model_path.exists():
                    print(f"WARNING: Model path missing: {model_path}. Skipping.")
                    continue

                val_score = float(
                    val[val["seed_numeric"].astype(int) == seed][VAL_SELECTION_METRIC].iloc[0]
                )

                reg["selected_by"] = f"lowest validation {VAL_SELECTION_METRIC}"
                reg["validation_selection_score"] = val_score

                selected_rows.append(reg)

    selected = pd.DataFrame(selected_rows)

    if selected.empty:
        raise ValueError("No models selected for XAI.")

    selected = selected.sort_values(["city", "model_name", "validation_selection_score"]).reset_index(drop=True)

    return selected


registry, metrics = read_stage1_files()
selected_models = select_best_validation_models(registry, metrics)

selected_models.to_csv(XAI_ROOT / "xai_selected_models_best_validation_seed.csv", index=False)

print("\nSelected models for XAI:")
try:
    display(selected_models[
        [
            "city",
            "input_mode",
            "model_name",
            "seed",
            "validation_selection_score",
            "model_path",
        ]
    ])
except NameError:
    print(selected_models[["city", "input_mode", "model_name", "seed", "validation_selection_score", "model_path"]])

# ============================================================
# 7. PLOTTING HELPERS
# ============================================================

def save_simple_bar(df, label_col, value_col, title, xlabel, ylabel, path_prefix, yerr=None):
    d = df.copy()

    fig, ax = plt.subplots(figsize=(8.5, max(3.8, 0.45 * len(d) + 1.6)), dpi=FIG_DPI)

    y = np.arange(len(d))

    if yerr and yerr in d.columns:
        err = d[yerr].fillna(0).values
    else:
        err = None

    ax.barh(y, d[value_col].values, xerr=err, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(d[label_col].astype(str).values)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    plt.tight_layout()
    plt.savefig(str(path_prefix) + ".png", dpi=FIG_DPI, bbox_inches="tight")
    plt.savefig(str(path_prefix) + ".pdf", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def save_heatmap(array2d, title, path_prefix, lats, lons, label="value"):
    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=FIG_DPI)

    extent = [
        float(np.min(lons)),
        float(np.max(lons)),
        float(np.min(lats)),
        float(np.max(lats)),
    ]

    im = ax.imshow(
        array2d,
        origin="lower",
        interpolation="nearest",
        extent=extent,
        aspect="auto"
    )

    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04, label=label)

    plt.tight_layout()
    plt.savefig(str(path_prefix) + ".png", dpi=FIG_DPI, bbox_inches="tight")
    plt.savefig(str(path_prefix) + ".pdf", dpi=FIG_DPI, bbox_inches="tight")
    plt.close()


def save_cell_table(array2d, lats, lons, value_name, path):
    rows = []

    for i, lat in enumerate(lats):
        for j, lon in enumerate(lons):
            rows.append({
                "lat_index": i,
                "lon_index": j,
                "latitude": float(lat),
                "longitude": float(lon),
                value_name: float(array2d[i, j]),
            })

    pd.DataFrame(rows).to_csv(path, index=False)


def cell_table_to_grid(df, value_col, lats, lons):
    grid = np.full((len(lats), len(lons)), np.nan, dtype=float)

    for _, r in df.iterrows():
        i = int(r["lat_index"])
        j = int(r["lon_index"])
        grid[i, j] = float(r[value_col])

    return grid

# ============================================================
# 8. XAI FUNCTIONS
# ============================================================

def make_feature_groups(names):
    groups = {}

    for i, f in enumerate(names):
        fl = f.lower()

        # Static coordinates are not interpreted as meteorological predictors.
        if f.startswith("coord_"):
            continue

        if f == "precip_history_log":
            group = "past_rainfall"
        elif "wind" in fl:
            group = "wind"
        elif "pressure" in fl:
            group = "surface_pressure"
        elif "humidity" in fl:
            group = "relative_humidity"
        elif "cloud" in fl:
            group = "cloud_cover"
        elif "evap" in fl:
            group = "evaporation"
        else:
            group = f

        groups.setdefault(group, []).append(i)

    return groups


def grouped_permutation_xai(model, Xte, Yte, names, seed):
    rng = np.random.default_rng(seed)

    base_pred = predict_neural_mm(model, Xte)
    base = xai_metric_pair(Yte, base_pred)

    rows = []

    groups = make_feature_groups(names)

    for group_name, idxs in groups.items():
        for r in range(PERMUTATION_REPEATS):
            Xp = Xte.copy()

            perm = rng.permutation(Xte.shape[0])

            # Permute whole spatiotemporal field for that predictor group across test samples.
            Xp[:, :, :, :, idxs] = Xte[perm][:, :, :, :, idxs]

            pred = predict_neural_mm(model, Xp)
            m = xai_metric_pair(Yte, pred)

            rows.append({
                "group": group_name,
                "repeat": r + 1,
                "base_amount_RMSE": base["amount"],
                "permuted_amount_RMSE": m["amount"],
                "amount_RMSE_increase": m["amount"] - base["amount"],
                "base_spatial_pattern_RMSE": base["spatial"],
                "permuted_spatial_pattern_RMSE": m["spatial"],
                "spatial_pattern_RMSE_increase": m["spatial"] - base["spatial"],
            })

            del Xp, pred
            gc.collect()

    return pd.DataFrame(rows)


def temporal_occlusion_xai(model, Xtr, Xte, Yte):
    median_field = np.median(Xtr, axis=(0, 1)).astype(np.float32)

    base_pred = predict_neural_mm(model, Xte)
    base = xai_metric_pair(Yte, base_pred)

    rows = []

    for lag in range(Xte.shape[1]):
        Xo = Xte.copy()
        Xo[:, lag] = median_field

        pred = predict_neural_mm(model, Xo)
        m = xai_metric_pair(Yte, pred)

        label = f"t-{Xte.shape[1] - 1 - lag}" if lag < Xte.shape[1] - 1 else "t"

        rows.append({
            "lag_index": lag,
            "lag_label": label,
            "base_amount_RMSE": base["amount"],
            "occluded_amount_RMSE": m["amount"],
            "amount_RMSE_increase": m["amount"] - base["amount"],
            "base_spatial_pattern_RMSE": base["spatial"],
            "occluded_spatial_pattern_RMSE": m["spatial"],
            "spatial_pattern_RMSE_increase": m["spatial"] - base["spatial"],
        })

        del Xo, pred
        gc.collect()

    return pd.DataFrame(rows)


def spatial_cell_occlusion_high_rain(model, Xtr, Xte, Yte, threshold, lats, lons):
    y_area = area_series(Yte)
    high_idx = np.where(y_area >= threshold)[0]

    if len(high_idx) == 0:
        high_idx = np.argsort(y_area)[::-1][:min(20, len(y_area))]

    Xh = Xte[high_idx].copy()
    Yh = Yte[high_idx].copy()

    base_pred = predict_neural_mm(model, Xh)
    base = xai_metric_pair(Yh, base_pred)

    H, W = Xte.shape[2], Xte.shape[3]

    rows = []

    for i in range(H):
        for j in range(W):
            Xo = Xh.copy()

            median_cell = np.median(Xtr[:, :, i, j, :], axis=(0, 1)).astype(np.float32)

            Xo[:, :, i, j, :] = median_cell

            pred = predict_neural_mm(model, Xo)
            m = xai_metric_pair(Yh, pred)

            rows.append({
                "lat_index": i,
                "lon_index": j,
                "latitude": float(lats[i]),
                "longitude": float(lons[j]),
                "n_high_events_used": int(len(high_idx)),
                "base_amount_RMSE": base["amount"],
                "occluded_amount_RMSE": m["amount"],
                "amount_RMSE_increase": m["amount"] - base["amount"],
                "base_spatial_pattern_RMSE": base["spatial"],
                "occluded_spatial_pattern_RMSE": m["spatial"],
                "spatial_pattern_RMSE_increase": m["spatial"] - base["spatial"],
            })

            del Xo, pred
            gc.collect()

    del Xh, Yh, base_pred
    gc.collect()

    return pd.DataFrame(rows)


def find_convlstm_layer(model):
    for layer in reversed(model.layers):
        if "convlstm" in layer.name.lower():
            return layer.name

    raise ValueError("No ConvLSTM layer found.")


def gradcam_one(model, X_one, layer_name):
    grad_model = Model(
        model.inputs,
        [model.get_layer(layer_name).output, model.output]
    )

    x = tf.convert_to_tensor(X_one[None], dtype=tf.float32)

    with tf.GradientTape() as tape:
        conv_out, pred_log = grad_model(x)

        # Original-unit rainfall score.
        pred_mm = tf.nn.relu(tf.math.expm1(pred_log))
        score = tf.reduce_mean(pred_mm)

    grads = tape.gradient(score, conv_out)

    if grads is None:
        raise RuntimeError("Grad-CAM gradients are None.")

    # Expected ConvLSTM last layer: [batch, H, W, channels]
    # Robust fallback if a sequence layer is selected: [batch, T, H, W, channels].
    if len(conv_out.shape) == 5:
        weights = tf.reduce_mean(grads, axis=(1, 2, 3))
        cam_seq = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights[0], axis=-1)).numpy()
        cam = cam_seq[-1]   # final time step
    else:
        weights = tf.reduce_mean(grads, axis=(1, 2))
        cam = tf.nn.relu(tf.reduce_sum(conv_out[0] * weights[0], axis=-1)).numpy()

    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)

    return cam.astype(float)


def gradcam_composite(model, Xte, Yte, threshold):
    layer = find_convlstm_layer(model)

    y_area = area_series(Yte)
    idx = np.where(y_area >= threshold)[0]

    if len(idx) == 0:
        idx = np.argsort(y_area)[::-1][:min(20, len(y_area))]
    else:
        idx = idx[np.argsort(y_area[idx])[::-1]]

    if MAX_GRADCAM_EVENTS > 0:
        idx = idx[:MAX_GRADCAM_EVENTS]

    cams = []

    for k, i in enumerate(idx):
        if k % 10 == 0:
            print(f"    Grad-CAM event {k + 1}/{len(idx)}")
        cams.append(gradcam_one(model, Xte[i], layer))

    cams = np.asarray(cams, dtype=float)

    return {
        "layer_name": layer,
        "n_events": int(len(idx)),
        "event_indices": [int(i) for i in idx],
        "cam_mean": cams.mean(axis=0),
        "cam_sd": cams.std(axis=0, ddof=1) if len(cams) > 1 else np.zeros_like(cams[0]),
    }

# ============================================================
# 9. PREPARE DATA ONCE PER CITY
# ============================================================

city_data_cache = {}

for city, path in CITY_FILES.items():
    print("\n" + "=" * 120)
    print("Preparing XAI data:", city)
    print("=" * 120)

    df = load_city_dataframe(path)

    X_cube, P_cube, dates, names, roles, lats, lons = make_daily_cubes(
        df,
        INPUT_MODE_FOR_XAI
    )

    seq = build_sequences(X_cube, P_cube, dates)
    split = split_sequences(seq)
    split = scale_inputs_train_only(split, roles)

    threshold = float(np.percentile(area_series(split["Y_mm_train"]), 90))

    # Validate against Stage 1 feature list if available.
    stage1_feature_path = OUT_DIR / city / INPUT_MODE_FOR_XAI / "feature_list.csv"

    if stage1_feature_path.exists():
        stage1_features = pd.read_csv(stage1_feature_path)["feature"].tolist()

        if stage1_features != names:
            raise ValueError(
                f"Feature mismatch for {city}. "
                f"Stage 1 features: {stage1_features}; "
                f"Stage 2 rebuilt features: {names}"
            )

    city_data_cache[city] = {
        "names": names,
        "roles": roles,
        "lats": lats,
        "lons": lons,
        "split": split,
        "threshold": threshold,
    }

    data_audit = {
        "city": city,
        "input_mode": INPUT_MODE_FOR_XAI,
        "X_train_shape": str(split["X_train_scaled"].shape),
        "X_test_shape": str(split["X_test_scaled"].shape),
        "Y_test_shape": str(split["Y_mm_test"].shape),
        "train_p90_threshold_mm_day": threshold,
        "features": names,
        "roles": roles,
    }

    city_out = XAI_ROOT / city
    city_out.mkdir(parents=True, exist_ok=True)

    pd.DataFrame([data_audit]).to_csv(city_out / "stage2_xai_data_audit.csv", index=False)
    pd.DataFrame({"feature": names, "role": roles}).to_csv(city_out / "stage2_xai_feature_list.csv", index=False)
    pd.DataFrame({"latitude": lats}).to_csv(city_out / "stage2_xai_grid_latitudes.csv", index=False)
    pd.DataFrame({"longitude": lons}).to_csv(city_out / "stage2_xai_grid_longitudes.csv", index=False)

    print(data_audit)

# ============================================================
# 10. RUN XAI
# ============================================================

base_metrics_all = []
perm_all = []
occ_all = []
cell_occ_all = []
gradcam_meta_all = []
gradcam_arrays = {}

for _, row in selected_models.iterrows():
    city = row["city"]
    mode = row["input_mode"]
    model_name = row["model_name"]
    seed = int(float(row["seed_numeric"]))
    model_path = Path(row["model_path"])

    print("\n" + "=" * 140)
    print(f"XAI | {city} | {mode} | {model_name} | seed={seed}")
    print("Model:", model_path)
    print("=" * 140)

    data = city_data_cache[city]

    split = data["split"]
    names = data["names"]
    lats = data["lats"]
    lons = data["lons"]
    threshold = data["threshold"]

    model = tf.keras.models.load_model(model_path, compile=False)

    actual_shape = tuple(model.input_shape[1:])
    required_shape = tuple(split["X_test_scaled"].shape[1:])

    if actual_shape != required_shape:
        raise ValueError(
            f"Input shape mismatch for {city} {model_name} seed {seed}: "
            f"model expects {actual_shape}, rebuilt XAI data has {required_shape}."
        )

    model_folder = safe_name(model_name)

    xdir = XAI_ROOT / city / mode / model_folder / f"seed_{seed}"
    xdir.mkdir(parents=True, exist_ok=True)

    # Base metrics for XAI model
    base_pred = predict_neural_mm(model, split["X_test_scaled"])

    base_metrics = {
        "city": city,
        "input_mode": mode,
        "model_name": model_name,
        "seed": seed,
        "model_path": str(model_path),
        "test_amount_RMSE": amount_rmse(split["Y_mm_test"], base_pred),
        "test_spatial_pattern_RMSE": spatial_pattern_rmse(split["Y_mm_test"], base_pred),
        "high_threshold_train_p90_mm_day": threshold,
        "selected_by": row.get("selected_by", ""),
        "validation_selection_score": row.get("validation_selection_score", np.nan),
    }

    base_metrics_all.append(base_metrics)

    pd.DataFrame([base_metrics]).to_csv(xdir / "base_metrics_for_xai.csv", index=False)

    print("Base XAI metrics:", base_metrics)

    del base_pred
    gc.collect()

    print("Running grouped permutation XAI.")

    perm = grouped_permutation_xai(
        model,
        split["X_test_scaled"],
        split["Y_mm_test"],
        names,
        seed
    )

    perm["city"] = city
    perm["input_mode"] = mode
    perm["model_name"] = model_name
    perm["seed"] = seed
    perm["model_path"] = str(model_path)

    perm.to_csv(xdir / "grouped_permutation.csv", index=False)
    perm_all.append(perm)

    print("Running temporal occlusion XAI.")

    occ = temporal_occlusion_xai(
        model,
        split["X_train_scaled"],
        split["X_test_scaled"],
        split["Y_mm_test"]
    )

    occ["city"] = city
    occ["input_mode"] = mode
    occ["model_name"] = model_name
    occ["seed"] = seed
    occ["model_path"] = str(model_path)

    occ.to_csv(xdir / "temporal_occlusion.csv", index=False)
    occ_all.append(occ)

    print("Running high-rain spatial-cell occlusion XAI.")

    cell_occ = spatial_cell_occlusion_high_rain(
        model,
        split["X_train_scaled"],
        split["X_test_scaled"],
        split["Y_mm_test"],
        threshold,
        lats,
        lons
    )

    cell_occ["city"] = city
    cell_occ["input_mode"] = mode
    cell_occ["model_name"] = model_name
    cell_occ["seed"] = seed
    cell_occ["model_path"] = str(model_path)

    cell_occ.to_csv(xdir / "spatial_cell_occlusion_high_rain.csv", index=False)
    cell_occ_all.append(cell_occ)

    amount_grid = cell_table_to_grid(cell_occ, "amount_RMSE_increase", lats, lons)
    spatial_grid = cell_table_to_grid(cell_occ, "spatial_pattern_RMSE_increase", lats, lons)

    save_heatmap(
        amount_grid,
        f"{city} {model_name}: high-rain cell occlusion, amount",
        xdir / "spatial_cell_occlusion_amount",
        lats,
        lons,
        label=r"RMSE increase (mm day$^{-1}$)",
    )

    save_heatmap(
        spatial_grid,
        f"{city} {model_name}: high-rain cell occlusion, spatial pattern",
        xdir / "spatial_cell_occlusion_spatial",
        lats,
        lons,
        label=r"RMSE increase (mm day$^{-1}$)",
    )

    if model_name in GRADCAM_MODELS:
        print("Running ConvLSTM Grad-CAM.")

        gc_out = gradcam_composite(
            model,
            split["X_test_scaled"],
            split["Y_mm_test"],
            threshold
        )

        np.save(xdir / "gradcam_high_rain_mean.npy", gc_out["cam_mean"])
        np.save(xdir / "gradcam_high_rain_sd.npy", gc_out["cam_sd"])

        save_cell_table(
            gc_out["cam_mean"],
            lats,
            lons,
            "gradcam_high_rain_mean",
            xdir / "gradcam_high_rain_mean_cell_table.csv"
        )

        save_cell_table(
            gc_out["cam_sd"],
            lats,
            lons,
            "gradcam_high_rain_sd",
            xdir / "gradcam_high_rain_sd_cell_table.csv"
        )

        save_heatmap(
            gc_out["cam_mean"],
            f"{city} ConvLSTM: high-rain Grad-CAM",
            xdir / "gradcam_high_rain_mean",
            lats,
            lons,
            label="normalised activation",
        )

        save_heatmap(
            gc_out["cam_sd"],
            f"{city} ConvLSTM: high-rain Grad-CAM SD",
            xdir / "gradcam_high_rain_sd",
            lats,
            lons,
            label="activation SD",
        )

        gradcam_meta = {
            "city": city,
            "input_mode": mode,
            "model_name": model_name,
            "seed": seed,
            "model_path": str(model_path),
            "layer_name": gc_out["layer_name"],
            "n_gradcam_events": gc_out["n_events"],
            "event_indices": gc_out["event_indices"],
            "high_threshold_train_p90_mm_day": float(threshold),
            "score_for_gradcam": "mean ReLU(expm1(model_log_output)); original-unit rainfall score",
        }

        with open(xdir / "gradcam_metadata.json", "w") as f:
            json.dump(gradcam_meta, f, indent=2)

        gradcam_meta_all.append({k: v for k, v in gradcam_meta.items() if k != "event_indices"})

        gradcam_arrays.setdefault((city, mode, model_name), []).append(gc_out["cam_mean"])

    del model
    tf.keras.backend.clear_session()
    gc.collect()

# ============================================================
# 11. SAVE SUMMARY TABLES AND FIGURES
# ============================================================

pd.DataFrame(base_metrics_all).to_csv(XAI_ROOT / "base_metrics_for_xai_all.csv", index=False)

if perm_all:
    perm_all_df = pd.concat(perm_all, ignore_index=True)
    perm_all_df.to_csv(XAI_ROOT / "grouped_permutation_all.csv", index=False)

    perm_summary = (
        perm_all_df
        .groupby(["city", "input_mode", "model_name", "group"], as_index=False)
        .agg(
            amount_RMSE_increase_mean=("amount_RMSE_increase", "mean"),
            amount_RMSE_increase_sd=("amount_RMSE_increase", "std"),
            spatial_pattern_RMSE_increase_mean=("spatial_pattern_RMSE_increase", "mean"),
            spatial_pattern_RMSE_increase_sd=("spatial_pattern_RMSE_increase", "std"),
        )
        .sort_values(
            ["city", "model_name", "amount_RMSE_increase_mean"],
            ascending=[True, True, False]
        )
    )

    perm_summary.to_csv(XAI_ROOT / "grouped_permutation_summary_by_model.csv", index=False)

    for (city, model_name), sub in perm_summary.groupby(["city", "model_name"]):
        model_folder = safe_name(model_name)

        sub_amount = sub.sort_values("amount_RMSE_increase_mean", ascending=True)

        save_simple_bar(
            sub_amount,
            "group",
            "amount_RMSE_increase_mean",
            f"{city} {model_name}: grouped permutation, amount",
            r"RMSE increase (mm day$^{-1}$)",
            "Predictor group",
            XAI_FIG_DIR / f"FIG_XAI_grouped_permutation_amount_{city}_{model_folder}",
            yerr="amount_RMSE_increase_sd",
        )

        sub_spatial = sub.sort_values("spatial_pattern_RMSE_increase_mean", ascending=True)

        save_simple_bar(
            sub_spatial,
            "group",
            "spatial_pattern_RMSE_increase_mean",
            f"{city} {model_name}: grouped permutation, spatial pattern",
            r"RMSE increase (mm day$^{-1}$)",
            "Predictor group",
            XAI_FIG_DIR / f"FIG_XAI_grouped_permutation_spatial_{city}_{model_folder}",
            yerr="spatial_pattern_RMSE_increase_sd",
        )

if occ_all:
    occ_all_df = pd.concat(occ_all, ignore_index=True)
    occ_all_df.to_csv(XAI_ROOT / "temporal_occlusion_all.csv", index=False)

    occ_summary = (
        occ_all_df
        .groupby(["city", "input_mode", "model_name", "lag_index", "lag_label"], as_index=False)
        .agg(
            amount_RMSE_increase_mean=("amount_RMSE_increase", "mean"),
            amount_RMSE_increase_sd=("amount_RMSE_increase", "std"),
            spatial_pattern_RMSE_increase_mean=("spatial_pattern_RMSE_increase", "mean"),
            spatial_pattern_RMSE_increase_sd=("spatial_pattern_RMSE_increase", "std"),
        )
        .sort_values(["city", "model_name", "lag_index"])
    )

    occ_summary.to_csv(XAI_ROOT / "temporal_occlusion_summary_by_model.csv", index=False)

    for (city, model_name), sub in occ_summary.groupby(["city", "model_name"]):
        model_folder = safe_name(model_name)
        sub = sub.sort_values("lag_index")

        fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=FIG_DPI)

        ax.bar(
            sub["lag_label"],
            sub["amount_RMSE_increase_mean"],
            yerr=sub["amount_RMSE_increase_sd"].fillna(0),
            capsize=3,
        )

        ax.set_title(f"{city} {model_name}: temporal occlusion, amount")
        ax.set_xlabel("Occluded input day")
        ax.set_ylabel(r"RMSE increase (mm day$^{-1}$)")

        plt.tight_layout()
        plt.savefig(XAI_FIG_DIR / f"FIG_XAI_temporal_occlusion_amount_{city}_{model_folder}.png", dpi=FIG_DPI, bbox_inches="tight")
        plt.savefig(XAI_FIG_DIR / f"FIG_XAI_temporal_occlusion_amount_{city}_{model_folder}.pdf", dpi=FIG_DPI, bbox_inches="tight")
        plt.close()

        fig, ax = plt.subplots(figsize=(7.8, 4.2), dpi=FIG_DPI)

        ax.bar(
            sub["lag_label"],
            sub["spatial_pattern_RMSE_increase_mean"],
            yerr=sub["spatial_pattern_RMSE_increase_sd"].fillna(0),
            capsize=3,
        )

        ax.set_title(f"{city} {model_name}: temporal occlusion, spatial pattern")
        ax.set_xlabel("Occluded input day")
        ax.set_ylabel(r"RMSE increase (mm day$^{-1}$)")

        plt.tight_layout()
        plt.savefig(XAI_FIG_DIR / f"FIG_XAI_temporal_occlusion_spatial_{city}_{model_folder}.png", dpi=FIG_DPI, bbox_inches="tight")
        plt.savefig(XAI_FIG_DIR / f"FIG_XAI_temporal_occlusion_spatial_{city}_{model_folder}.pdf", dpi=FIG_DPI, bbox_inches="tight")
        plt.close()

if cell_occ_all:
    cell_occ_all_df = pd.concat(cell_occ_all, ignore_index=True)
    cell_occ_all_df.to_csv(XAI_ROOT / "spatial_cell_occlusion_high_rain_all.csv", index=False)

    cell_summary = (
        cell_occ_all_df
        .groupby(
            [
                "city",
                "input_mode",
                "model_name",
                "lat_index",
                "lon_index",
                "latitude",
                "longitude",
            ],
            as_index=False,
        )
        .agg(
            amount_RMSE_increase_mean=("amount_RMSE_increase", "mean"),
            amount_RMSE_increase_sd=("amount_RMSE_increase", "std"),
            spatial_pattern_RMSE_increase_mean=("spatial_pattern_RMSE_increase", "mean"),
            spatial_pattern_RMSE_increase_sd=("spatial_pattern_RMSE_increase", "std"),
            n_high_events_used=("n_high_events_used", "mean"),
        )
        .sort_values(
            ["city", "model_name", "amount_RMSE_increase_mean"],
            ascending=[True, True, False]
        )
    )

    cell_summary.to_csv(XAI_ROOT / "spatial_cell_occlusion_high_rain_summary_by_model.csv", index=False)

    for (city, model_name), sub in cell_summary.groupby(["city", "model_name"]):
        model_folder = safe_name(model_name)

        data = city_data_cache[city]
        lats = data["lats"]
        lons = data["lons"]

        amount_grid = cell_table_to_grid(sub, "amount_RMSE_increase_mean", lats, lons)
        spatial_grid = cell_table_to_grid(sub, "spatial_pattern_RMSE_increase_mean", lats, lons)

        save_heatmap(
            amount_grid,
            f"{city} {model_name}: high-rain cell occlusion, amount",
            XAI_FIG_DIR / f"FIG_XAI_spatial_cell_occlusion_amount_{city}_{model_folder}",
            lats,
            lons,
            label=r"RMSE increase (mm day$^{-1}$)",
        )

        save_heatmap(
            spatial_grid,
            f"{city} {model_name}: high-rain cell occlusion, spatial pattern",
            XAI_FIG_DIR / f"FIG_XAI_spatial_cell_occlusion_spatial_{city}_{model_folder}",
            lats,
            lons,
            label=r"RMSE increase (mm day$^{-1}$)",
        )

if gradcam_meta_all:
    pd.DataFrame(gradcam_meta_all).to_csv(XAI_ROOT / "gradcam_metadata_all.csv", index=False)

for (city, mode, model_name), arrs in gradcam_arrays.items():
    arrs = np.asarray(arrs, dtype=float)

    mean_cam = arrs.mean(axis=0)
    sd_cam = arrs.std(axis=0, ddof=1) if arrs.shape[0] > 1 else np.zeros_like(mean_cam)

    data = city_data_cache[city]
    lats = data["lats"]
    lons = data["lons"]

    model_folder = safe_name(model_name)

    agg_dir = XAI_ROOT / city / mode / model_folder / "aggregate_selected_seeds"
    agg_dir.mkdir(parents=True, exist_ok=True)

    np.save(agg_dir / "gradcam_high_rain_mean_selected_seeds.npy", mean_cam)
    np.save(agg_dir / "gradcam_high_rain_sd_selected_seeds.npy", sd_cam)

    save_cell_table(
        mean_cam,
        lats,
        lons,
        "gradcam_high_rain_mean_selected_seeds",
        agg_dir / "gradcam_high_rain_mean_selected_seeds_cell_table.csv"
    )

    save_cell_table(
        sd_cam,
        lats,
        lons,
        "gradcam_high_rain_sd_selected_seeds",
        agg_dir / "gradcam_high_rain_sd_selected_seeds_cell_table.csv"
    )

    save_heatmap(
        mean_cam,
        f"{city}: ConvLSTM high-rain Grad-CAM",
        XAI_FIG_DIR / f"FIG_XAI_gradcam_high_rain_mean_{city}",
        lats,
        lons,
        label="normalised activation",
    )

    save_heatmap(
        sd_cam,
        f"{city}: ConvLSTM high-rain Grad-CAM SD",
        XAI_FIG_DIR / f"FIG_XAI_gradcam_high_rain_sd_{city}",
        lats,
        lons,
        label="activation SD",
    )

# ============================================================
# 12. README AND FINAL ZIP
# ============================================================

readme = {
    "stage": "Stage 2 XAI only",
    "input_folder": str(OUT_DIR),
    "input_mode_for_xai": INPUT_MODE_FOR_XAI,
    "xai_models": XAI_MODELS,
    "gradcam_models": GRADCAM_MODELS,
    "seed_selection": {
        "rule": f"select lowest validation {VAL_SELECTION_METRIC}",
        "top_n_seeds_per_city_model": XAI_TOP_N_SEEDS,
    },
    "xai_methods": {
        "grouped_permutation": {
            "applied_to": XAI_MODELS,
            "permutation_repeats": PERMUTATION_REPEATS,
            "groups": [
                "past_rainfall",
                "evaporation",
                "relative_humidity",
                "surface_pressure",
                "cloud_cover",
                "wind",
            ],
            "coordinate_channels_excluded_from_interpretation": True,
        },
        "temporal_occlusion": {
            "applied_to": XAI_MODELS,
            "replacement": "training median field",
            "lags": "t-6 to t",
        },
        "high_rain_spatial_cell_occlusion": {
            "applied_to": XAI_MODELS,
            "event_definition": "test days with area rainfall >= training p90 threshold",
            "replacement": "training median value for each grid cell",
        },
        "gradcam": {
            "applied_to": GRADCAM_MODELS,
            "event_definition": "test days with area rainfall >= training p90 threshold",
            "max_gradcam_events": MAX_GRADCAM_EVENTS,
            "score": "mean ReLU(expm1(model_log_output)); original-unit rainfall score",
        },
    },
    "outputs": [
        "base_metrics_for_xai_all.csv",
        "grouped_permutation_summary_by_model.csv",
        "temporal_occlusion_summary_by_model.csv",
        "spatial_cell_occlusion_high_rain_summary_by_model.csv",
        "gradcam_metadata_all.csv",
        "figures_xai_stage2/",
        "final zip",
    ],
    "software": {
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
}

with open(XAI_ROOT / "README_STAGE2_XAI.json", "w") as f:
    json.dump(readme, f, indent=2)

if FINAL_ZIP_PATH.exists():
    FINAL_ZIP_PATH.unlink()

shutil.make_archive(str(FINAL_ZIP_PATH.with_suffix("")), "zip", OUT_DIR)

print("\n" + "=" * 140)
print("STAGE 2 XAI DONE")
print("=" * 140)
print("XAI folder:", XAI_ROOT)
print("XAI figures:", XAI_FIG_DIR)
print("Final zip:", FINAL_ZIP_PATH)
print("ZIP exists:", FINAL_ZIP_PATH.exists())
print("ZIP size MB:", round(FINAL_ZIP_PATH.stat().st_size / (1024 * 1024), 2))

print("\nKey Stage 2 output files:")
for p in [
    XAI_ROOT / "xai_selected_models_best_validation_seed.csv",
    XAI_ROOT / "base_metrics_for_xai_all.csv",
    XAI_ROOT / "grouped_permutation_summary_by_model.csv",
    XAI_ROOT / "temporal_occlusion_summary_by_model.csv",
    XAI_ROOT / "spatial_cell_occlusion_high_rain_summary_by_model.csv",
    XAI_ROOT / "gradcam_metadata_all.csv",
    XAI_FIG_DIR,
    FINAL_ZIP_PATH,
]:
    print(" -", p)
