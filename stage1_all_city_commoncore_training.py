# ============================================================
# STAGE 1: ALL-CITY COMMON-CORE TRAINING ONLY
# NO XAI IN THIS SCRIPT
# COLAB VERSION
# ============================================================
# Cities:
#   Bengaluru, Delhi, Kolkata, Mumbai
#
# Outputs:
#   - trained models
#   - model_registry.csv
#   - metrics_all_models_all_splits.csv
#   - TABLE_MAIN_test_performance.csv
#   - TABLE_HIGH_RAIN_classification_metrics.csv
#   - audits
#   - basic benchmark figures
#   - common training-stage zip
#
# Important:
#   This script does NOT run XAI.
#   XAI should be run in Stage 2 from the saved models.
# ============================================================

from pathlib import Path
import os
import json
import random
import shutil
import warnings
import gc
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor

import tensorflow as tf
from tensorflow.keras import layers, Model, callbacks, regularizers

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from google.colab import drive
drive.mount("/content/drive")

# ============================================================
# 1. SETTINGS
# ============================================================

BASE_DIR = Path("/content/drive/MyDrive/convlstm")

CITY_FILES = {
    "Bengaluru": BASE_DIR / "filtered_data.csv",
    "Delhi": BASE_DIR / "Delhi_missing_imputed.csv",
    "Kolkata": BASE_DIR / "Kolkata_missing_imputed.csv",
    "Mumbai": BASE_DIR / "Mumbai_missing_imputed (1).csv",
}

OUT_DIR = BASE_DIR / "final_all_city_commoncore_train_xai"
ZIP_PATH_STAGE1 = BASE_DIR / "final_all_city_commoncore_STAGE1_training_outputs.zip"

# Fresh run: True
# Resume after crash: False
FORCE_CLEAN_OUTPUT = True

PRECIP_UNIT = "mm_per_hour"

TIME_STEPS = 7

TRAIN_YEARS = list(range(1998, 2015))
VAL_YEARS = list(range(2015, 2018))
TEST_YEARS = list(range(2018, 2021))

INPUT_MODES = ["ATM_ONLY", "RAIN_HIST_ATM"]

ADD_COORD_CHANNELS = True

RUN_RIDGE = True
RUN_EXTRA_TREES = True
RUN_NEURAL = True

NEURAL_SEEDS = [1234, 2025, 777, 42, 9090]

EPOCHS = 80
BATCH_SIZE = 16
PATIENCE = 12

EXTRA_TREES_N = 400
EXTRA_TREES_MIN_LEAF = 2

FIG_DPI = 300

if FORCE_CLEAN_OUTPUT and OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

OUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

if FORCE_CLEAN_OUTPUT and ZIP_PATH_STAGE1.exists():
    ZIP_PATH_STAGE1.unlink()

print("BASE_DIR:", BASE_DIR)
print("OUT_DIR:", OUT_DIR)
print("TensorFlow:", tf.__version__)
print("GPU:", tf.config.list_physical_devices("GPU"))

for city, path in CITY_FILES.items():
    print(city, path.exists(), path)

missing = [city for city, path in CITY_FILES.items() if not path.exists()]
if missing:
    raise FileNotFoundError(f"Missing city files: {missing}")

# ============================================================
# 2. VARIABLE DEFINITIONS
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

NON_FEATURE_COLS = {
    "time",
    "latitude",
    "longitude",
    "city",
    "Unnamed: 0",
    "index",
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

CITY_SPECIFIC_EXCLUDED_COLS = {
    "mean_sea_level_pressure",
    "temp_surface",
    "surface_temp_skin",
    "wind_gust",
}

# ============================================================
# 3. FILE APPEND HELPERS
# ============================================================

def safe_name(x):
    return str(x).replace(" ", "_").replace("-", "_").replace("/", "_")


def append_csv(path, rows):
    path = Path(path)
    if rows is None:
        return

    df = pd.DataFrame(rows if isinstance(rows, list) else [rows])

    if df.empty:
        return

    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


def load_existing_csv(path):
    path = Path(path)
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def metric_exists(metrics_df, city, mode, split, model, seed):
    if metrics_df.empty:
        return False

    seed_str = str(seed)

    sub = metrics_df[
        (metrics_df["city"].astype(str) == str(city)) &
        (metrics_df["input_mode"].astype(str) == str(mode)) &
        (metrics_df["split"].astype(str) == str(split)) &
        (metrics_df["model"].astype(str) == str(model)) &
        (metrics_df["seed"].astype(str) == seed_str)
    ]

    return len(sub) > 0


def registry_exists(reg_df, city, mode, model_name, seed):
    if reg_df.empty:
        return False

    sub = reg_df[
        (reg_df["city"].astype(str) == str(city)) &
        (reg_df["input_mode"].astype(str) == str(mode)) &
        (reg_df["model_name"].astype(str) == str(model_name)) &
        (reg_df["seed"].astype(str) == str(seed))
    ]

    return len(sub) > 0


METRICS_RUNNING_PATH = OUT_DIR / "metrics_running.csv"
AREA_PRED_RUNNING_PATH = OUT_DIR / "area_predictions_running.csv"
MODEL_REGISTRY_PATH = OUT_DIR / "model_registry.csv"

# ============================================================
# 4. BASIC DATA HELPERS
# ============================================================

def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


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


def unit_audit(df, city):
    daily_area = df.groupby("time")[PRECIP_COL].mean()
    seasonal = daily_area.groupby(daily_area.index.year).sum()
    mean_total = float(seasonal.mean())

    return {
        "city": city,
        "precip_unit_setting": PRECIP_UNIT,
        "start_date": df["time"].min().date().isoformat(),
        "end_date": df["time"].max().date().isoformat(),
        "n_dates": int(df["time"].nunique()),
        "mean_daily_area_mm_day": float(daily_area.mean()),
        "max_daily_area_mm_day": float(daily_area.max()),
        "mean_JJAS_total_mm": mean_total,
        "min_JJAS_total_mm": float(seasonal.min()),
        "max_JJAS_total_mm": float(seasonal.max()),
        "unit_plausible_flag": bool(100 <= mean_total <= 6000),
    }


def grid_audit(df, city):
    lats = np.sort(df["latitude"].unique())
    lons = np.sort(df["longitude"].unique())
    rows_per_day = df.groupby("time").size()

    return {
        "city": city,
        "H_unique_latitudes": int(len(lats)),
        "W_unique_longitudes": int(len(lons)),
        "HxW_tensor_cells": int(len(lats) * len(lons)),
        "observed_valid_cells": int(df[["latitude", "longitude"]].drop_duplicates().shape[0]),
        "min_rows_per_day": int(rows_per_day.min()),
        "max_rows_per_day": int(rows_per_day.max()),
        "padding_to_64_used": False,
    }


def feature_audit(df):
    rows = []
    design_excluded = set(NON_FEATURE_COLS) | {PRECIP_COL} | PRECIP_DIAGNOSTIC_COLS

    for c in df.columns:
        if c in CORE_ATM_FEATURES:
            role = "included_main_common_core"
        elif c == PRECIP_COL:
            role = "target_and_lagged_history_only"
        elif c in PRECIP_DIAGNOSTIC_COLS:
            role = "excluded_precipitation_diagnostic"
        elif c in CITY_SPECIFIC_EXCLUDED_COLS:
            role = "excluded_not_common_across_cities"
        elif c in design_excluded:
            role = "excluded_design"
        elif not pd.api.types.is_numeric_dtype(df[c]):
            role = "excluded_non_numeric"
        elif df[c].isna().any():
            role = "excluded_missing_values"
        else:
            role = "excluded_not_in_main_common_core"

        rows.append({
            "column": c,
            "role": role,
            "n_missing": int(df[c].isna().sum()),
            "dtype": str(df[c].dtype),
        })

    return pd.DataFrame(rows)


def choose_atmospheric_features(df):
    missing = [c for c in CORE_ATM_FEATURES if c not in df.columns]

    if missing:
        raise ValueError(f"Missing common-core atmospheric variables: {missing}")

    missing_values = [c for c in CORE_ATM_FEATURES if df[c].isna().any()]

    if missing_values:
        raise ValueError(f"Missing values in common-core atmospheric variables: {missing_values}")

    return CORE_ATM_FEATURES.copy()

# ============================================================
# 5. DAILY CUBES AND SEQUENCES
# ============================================================

def make_daily_cubes(df, input_mode):
    atm_features = choose_atmospheric_features(df)

    if input_mode == "ATM_ONLY":
        df2 = df.copy()
        base_features = atm_features.copy()

    elif input_mode == "RAIN_HIST_ATM":
        df2 = df.copy()
        df2["precip_history_log"] = np.log1p(np.clip(df2[PRECIP_COL].values, 0, None))
        base_features = ["precip_history_log"] + atm_features

    else:
        raise ValueError(f"Unknown input_mode: {input_mode}")

    lats = np.sort(df2["latitude"].unique())
    lons = np.sort(df2["longitude"].unique())
    dates = pd.DatetimeIndex(np.sort(df2["time"].unique()))

    H, W = len(lats), len(lons)

    rows_per_day = df2.groupby("time").size()
    expected = H * W

    if not (rows_per_day == expected).all():
        bad = rows_per_day[rows_per_day != expected].head(20)
        raise ValueError(f"Incomplete grid. Expected {expected} rows per day. Examples:\n{bad}")

    full_index = pd.MultiIndex.from_product(
        [dates, lats, lons],
        names=["time", "latitude", "longitude"]
    )

    g = df2.set_index(["time", "latitude", "longitude"]).reindex(full_index)

    needed = base_features + [PRECIP_COL]

    if g[needed].isna().any().any():
        bad_cols = g[needed].columns[g[needed].isna().any()].tolist()
        raise ValueError(f"NaNs after reindexing: {bad_cols}")

    X_base = g[base_features].to_numpy(np.float32).reshape(len(dates), H, W, len(base_features))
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

    Xs, Ys = [], []
    p1, p3, p7 = [], [], []
    meta = []

    for i in ids:
        s = i - TIME_STEPS + 1
        e = i
        t = i + 1

        Xs.append(X_cube[s:e + 1])
        Ys.append(P_cube[t])

        prev = P_cube[s:e + 1]

        p1.append(prev[-1])
        p3.append(prev[-3:].mean(axis=0))
        p7.append(prev.mean(axis=0))

        meta.append({
            "input_start": dates[s],
            "input_end": dates[e],
            "target_time": dates[t],
            "target_year": int(dates[t].year),
            "target_doy": int(dates[t].dayofyear),
            "observed_area_mm_day": float(P_cube[t].mean()),
            "prev1_area_mm_day": float(prev[-1].mean()),
            "prev3_area_mm_day": float(prev[-3:].mean()),
            "prev7_area_mm_day": float(prev.mean()),
        })

    return {
        "X": np.asarray(Xs, dtype=np.float32),
        "Y_mm": np.asarray(Ys, dtype=np.float32)[..., None],
        "prev1_mm": np.asarray(p1, dtype=np.float32)[..., None],
        "prev3_mm": np.asarray(p3, dtype=np.float32)[..., None],
        "prev7_mm": np.asarray(p7, dtype=np.float32)[..., None],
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

    for key in ["X", "Y_mm", "prev1_mm", "prev3_mm", "prev7_mm"]:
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
# 6. DIAGNOSTICS AND METRICS
# ============================================================

def spatial_structure_diagnostic(P_cube, dates, city, input_mode):
    P = P_cube.astype(float)

    area = P.mean(axis=(1, 2), keepdims=True)
    anomaly = P - area

    total_var = float(np.var(P))
    amount_var = float(np.var(area))
    spatial_var = float(np.mean(anomaly ** 2))

    corrs = []

    for i in range(len(dates) - 1):
        if (dates[i + 1] - dates[i]).days != 1:
            continue

        if dates[i + 1].year != dates[i].year:
            continue

        a = anomaly[i].ravel()
        b = anomaly[i + 1].ravel()

        if np.std(a) > 1e-8 and np.std(b) > 1e-8:
            corrs.append(float(np.corrcoef(a, b)[0, 1]))

    return {
        "city": city,
        "input_mode": input_mode,
        "total_cell_day_variance": total_var,
        "area_mean_variance": amount_var,
        "within_day_spatial_variance": spatial_var,
        "share_area_mean_variance": amount_var / total_var if total_var > 0 else np.nan,
        "share_spatial_variance": spatial_var / total_var if total_var > 0 else np.nan,
        "median_lag1_spatial_pattern_correlation": float(np.median(corrs)) if corrs else np.nan,
        "mean_lag1_spatial_pattern_correlation": float(np.mean(corrs)) if corrs else np.nan,
        "n_lag1_pairs": int(len(corrs)),
    }


def as_map(a):
    a = np.asarray(a)
    return a[..., 0] if a.ndim == 4 else a


def area_series(a):
    return as_map(a).mean(axis=(1, 2))


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(a - b)))


def amount_rmse(y, p):
    return rmse(area_series(y), area_series(p))


def amount_mae(y, p):
    return mae(area_series(y), area_series(p))


def amount_bias(y, p):
    return float(np.mean(area_series(p) - area_series(y)))


def spatial_pattern_rmse(y, p):
    y0 = as_map(y)
    p0 = as_map(p)

    y_pat = y0 - y0.mean(axis=(1, 2), keepdims=True)
    p_pat = p0 - p0.mean(axis=(1, 2), keepdims=True)

    return rmse(y_pat, p_pat)


def map_rmse(y, p):
    return rmse(as_map(y), as_map(p))


def high_rain_metrics(y, p, threshold):
    y_area = area_series(y)
    p_area = area_series(p)

    high = y_area >= threshold

    if high.sum() == 0:
        return {
            "high_threshold_train_p90_mm_day": float(threshold),
            "n_high_test": 0,
            "high_RMSE_mm": np.nan,
            "high_MAE_mm": np.nan,
            "high_bias_mm": np.nan,
        }

    return {
        "high_threshold_train_p90_mm_day": float(threshold),
        "n_high_test": int(high.sum()),
        "high_RMSE_mm": rmse(y_area[high], p_area[high]),
        "high_MAE_mm": mae(y_area[high], p_area[high]),
        "high_bias_mm": float(np.mean(p_area[high] - y_area[high])),
    }


def categorical_high_rain_metrics(y, p, threshold):
    y_high = area_series(y) >= threshold
    p_high = area_series(p) >= threshold

    tp = int(np.sum(y_high & p_high))
    fp = int(np.sum(~y_high & p_high))
    fn = int(np.sum(y_high & ~p_high))
    tn = int(np.sum(~y_high & ~p_high))

    pod = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    far = fp / (tp + fp) if (tp + fp) > 0 else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall = pod
    csi = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan

    if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = np.nan

    frequency_bias = (tp + fp) / (tp + fn) if (tp + fn) > 0 else np.nan

    return {
        "high_event_threshold_mm_day": float(threshold),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "POD_recall": pod,
        "FAR": far,
        "precision": precision,
        "CSI": csi,
        "F1": f1,
        "frequency_bias": frequency_bias,
    }


def evaluate_model(city, mode, split_name, model, seed, y, p, threshold):
    p = np.clip(p, 0, None)

    out = {
        "city": city,
        "input_mode": mode,
        "split": split_name,
        "model": model,
        "seed": seed,
        "n": int(as_map(y).shape[0]),
        "map_RMSE_mm": map_rmse(y, p),
        "amount_RMSE_mm": amount_rmse(y, p),
        "amount_MAE_mm": amount_mae(y, p),
        "amount_bias_mm": amount_bias(y, p),
        "spatial_pattern_RMSE_mm": spatial_pattern_rmse(y, p),
    }

    out.update(high_rain_metrics(y, p, threshold))
    out.update(categorical_high_rain_metrics(y, p, threshold))

    return out

# ============================================================
# 7. BASELINES AND STATISTICAL MODELS
# ============================================================

def grid_doy_climatology(train_y, train_meta, target_meta):
    train_doy = train_meta["target_doy"].values
    target_doy = target_meta["target_doy"].values

    clim = {
        int(d): train_y[train_doy == d].mean(axis=0)
        for d in np.unique(train_doy)
    }

    fallback = train_y.mean(axis=0)

    return np.asarray(
        [clim.get(int(d), fallback) for d in target_doy],
        dtype=np.float32
    )


def make_log_target(Y_mm):
    return np.log1p(np.clip(Y_mm, 0, None)).astype(np.float32)


def inverse_log_prediction(pred_log, H, W):
    return np.clip(np.expm1(pred_log), 0, None).reshape(-1, H, W, 1).astype(np.float32)


def train_ridge(Xtr, Ytr_mm, Xeval):
    Xtr_f = Xtr.reshape(Xtr.shape[0], -1)
    Xev_f = Xeval.reshape(Xeval.shape[0], -1)

    Ytr_log = make_log_target(Ytr_mm).reshape(Ytr_mm.shape[0], -1)

    model = Ridge(alpha=1.0)
    model.fit(Xtr_f, Ytr_log)

    H, W = Ytr_mm.shape[1], Ytr_mm.shape[2]

    return inverse_log_prediction(model.predict(Xev_f), H, W)


def train_extratrees(Xtr, Ytr_mm, Xeval):
    Xtr_f = Xtr.reshape(Xtr.shape[0], -1)
    Xev_f = Xeval.reshape(Xeval.shape[0], -1)

    Ytr_log = make_log_target(Ytr_mm).reshape(Ytr_mm.shape[0], -1)

    model = ExtraTreesRegressor(
        n_estimators=EXTRA_TREES_N,
        random_state=1234,
        n_jobs=-1,
        min_samples_leaf=EXTRA_TREES_MIN_LEAF,
        max_features="sqrt",
    )

    model.fit(Xtr_f, Ytr_log)

    H, W = Ytr_mm.shape[1], Ytr_mm.shape[2]

    pred = inverse_log_prediction(model.predict(Xev_f), H, W)

    del model
    gc.collect()

    return pred

# ============================================================
# 8. NEURAL MODELS
# ============================================================

def log_map_head(x, H, W):
    x = layers.Dense(H * W, activation="linear")(x)
    return layers.Reshape((H, W, 1), name="log1p_rainfall_map")(x)


def build_fc_lstm(shape, seed):
    set_all_seeds(seed)
    tf.keras.backend.clear_session()

    T, H, W, F = shape

    inp = layers.Input(shape=shape, name="input_sequence")

    x = layers.TimeDistributed(
        layers.Flatten(),
        name="vectorise_grid_each_day"
    )(inp)

    x = layers.LSTM(
        96,
        dropout=0.10,
        recurrent_dropout=0.0,
        name="fc_lstm"
    )(x)

    x = layers.Dense(128, activation="relu", name="dense_hidden")(x)
    x = layers.Dropout(0.15, name="dropout")(x)

    out = log_map_head(x, H, W)

    model = Model(inp, out, name="FC_LSTM_map_output")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

    return model


def build_cnn_only(shape, seed):
    set_all_seeds(seed)
    tf.keras.backend.clear_session()

    T, H, W, F = shape

    inp = layers.Input(shape=shape, name="input_sequence")

    x = layers.Permute((2, 3, 1, 4), name="move_time_to_channels")(inp)
    x = layers.Reshape((H, W, T * F), name="time_stacked_channels")(x)

    for i, filt in enumerate([32, 32, 16], start=1):
        x = layers.Conv2D(
            filt,
            3,
            padding="same",
            activation="relu",
            name=f"cnn_conv_{i}"
        )(x)
        x = layers.BatchNormalization(name=f"cnn_bn_{i}")(x)

    out = layers.Conv2D(
        1,
        1,
        padding="same",
        activation="linear",
        name="log1p_rainfall_map"
    )(x)

    model = Model(inp, out, name="CNN_only_map_output")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

    return model


def build_td_cnn_convlstm(shape, seed):
    set_all_seeds(seed)
    tf.keras.backend.clear_session()

    T, H, W, F = shape
    reg = regularizers.l2(1e-5)

    inp = layers.Input(shape=shape, name="input_sequence")

    x = layers.TimeDistributed(
        layers.Conv2D(
            24,
            3,
            padding="same",
            activation="relu",
            kernel_regularizer=reg
        ),
        name="td_spatial_encoder"
    )(inp)

    x = layers.TimeDistributed(
        layers.BatchNormalization(),
        name="td_spatial_bn"
    )(x)

    x = layers.ConvLSTM2D(
        24,
        3,
        padding="same",
        return_sequences=True,
        dropout=0.10,
        recurrent_dropout=0.0,
        kernel_regularizer=reg,
        name="convlstm_1"
    )(x)

    x = layers.BatchNormalization(name="bn_convlstm_1")(x)

    x = layers.ConvLSTM2D(
        16,
        3,
        padding="same",
        return_sequences=False,
        dropout=0.10,
        recurrent_dropout=0.0,
        kernel_regularizer=reg,
        name="convlstm_2"
    )(x)

    x = layers.BatchNormalization(name="bn_convlstm_2")(x)

    x = layers.Conv2D(
        24,
        3,
        padding="same",
        activation="relu",
        kernel_regularizer=reg,
        name="spatial_refine_1"
    )(x)

    x = layers.Conv2D(
        12,
        3,
        padding="same",
        activation="relu",
        kernel_regularizer=reg,
        name="spatial_refine_2"
    )(x)

    out = layers.Conv2D(
        1,
        1,
        padding="same",
        activation="linear",
        name="log1p_rainfall_map"
    )(x)

    model = Model(inp, out, name="TD_CNN_ConvLSTM_map_output")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")

    return model


MODEL_BUILDERS = {
    "FC-LSTM": build_fc_lstm,
    "CNN-only": build_cnn_only,
    "TimeDistributed-CNN ConvLSTM": build_td_cnn_convlstm,
}


def predict_neural_mm(model, X):
    pred_log = model.predict(X, batch_size=BATCH_SIZE, verbose=0)
    return np.clip(np.expm1(pred_log), 0, None).astype(np.float32)


def save_model_summary_and_architecture(model, out_prefix, city, mode, model_name):
    with open(str(out_prefix) + "_summary.txt", "w") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"))

    rows = []

    for layer in model.layers:
        rows.append({
            "city": city,
            "input_mode": mode,
            "model": model_name,
            "layer_name": layer.name,
            "layer_class": layer.__class__.__name__,
            "output_shape": str(getattr(layer, "output_shape", "NA")),
            "trainable_params": int(layer.count_params()),
        })

    pd.DataFrame(rows).to_csv(str(out_prefix) + "_architecture.csv", index=False)


def train_neural(model, Xtr, Ytr_log, Xva, Yva_log, run_dir):
    run_dir.mkdir(parents=True, exist_ok=True)

    weight_path = run_dir / "best.weights.h5"

    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(4, PATIENCE // 2),
            min_lr=1e-5
        ),
        callbacks.ModelCheckpoint(
            str(weight_path),
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True
        ),
        callbacks.CSVLogger(str(run_dir / "history.csv")),
    ]

    model.fit(
        Xtr,
        Ytr_log,
        validation_data=(Xva, Yva_log),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=cb,
        verbose=1,
    )

    if weight_path.exists():
        model.load_weights(str(weight_path))

    model.save(run_dir / "model_inference.keras", include_optimizer=False)

    return model

# ============================================================
# 9. FIGURES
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


def figure_spatial_bars(main_table, city, mode, outdir):
    sub = main_table[
        (main_table["city"] == city) &
        (main_table["input_mode"] == mode)
    ].copy()

    if sub.empty:
        return

    sub = sub.sort_values("spatial_pattern_RMSE_mean", ascending=True)

    save_simple_bar(
        sub,
        "model",
        "spatial_pattern_RMSE_mean",
        f"{city}: {mode} test spatial-pattern RMSE",
        r"Spatial-pattern RMSE (mm day$^{-1}$)",
        "Model",
        outdir / f"FIG_spatial_pattern_RMSE_{city}_{mode}",
        yerr="spatial_pattern_RMSE_sd",
    )

# ============================================================
# 10. PREPARE DATA
# ============================================================

city_mode_cache = {}

unit_audits = []
grid_audits = []
feature_audits = []
spatial_diags = []

existing = {
    city: path
    for city, path in CITY_FILES.items()
    if Path(path).exists()
}

if not existing:
    raise FileNotFoundError("No city files found.")

for city, path in existing.items():
    print("\n" + "=" * 120)
    print("LOADING CITY:", city)
    print("=" * 120)

    city_dir = OUT_DIR / city
    city_dir.mkdir(parents=True, exist_ok=True)

    df = load_city_dataframe(path)

    ua = unit_audit(df, city)
    ga = grid_audit(df, city)
    fa = feature_audit(df)

    unit_audits.append(ua)
    grid_audits.append(ga)

    fa["city"] = city
    feature_audits.append(fa)

    pd.DataFrame([ua]).to_csv(city_dir / "unit_audit.csv", index=False)
    pd.DataFrame([ga]).to_csv(city_dir / "grid_audit.csv", index=False)
    fa.to_csv(city_dir / "feature_audit_all_columns.csv", index=False)

    print("Unit audit:", ua)
    print("Grid audit:", ga)

    for mode in INPUT_MODES:
        print("Preparing:", city, mode)

        mode_dir = city_dir / mode
        mode_dir.mkdir(parents=True, exist_ok=True)

        X_cube, P_cube, dates, names, roles, lats, lons = make_daily_cubes(df, mode)

        seq = build_sequences(X_cube, P_cube, dates)
        split = split_sequences(seq)
        split = scale_inputs_train_only(split, roles)

        threshold = float(np.percentile(area_series(split["Y_mm_train"]), 90))

        sd = spatial_structure_diagnostic(P_cube, dates, city, mode)
        spatial_diags.append(sd)

        dataset_audit = {
            "city": city,
            "input_mode": mode,
            "input_shape": str(split["X_train_scaled"].shape[1:]),
            "target_shape": str(split["Y_mm_train"].shape[1:]),
            "train_sequences": int(split["X_train_scaled"].shape[0]),
            "val_sequences": int(split["X_val_scaled"].shape[0]),
            "test_sequences": int(split["X_test_scaled"].shape[0]),
            "train_years": f"{TRAIN_YEARS[0]}-{TRAIN_YEARS[-1]}",
            "val_years": f"{VAL_YEARS[0]}-{VAL_YEARS[-1]}",
            "test_years": f"{TEST_YEARS[0]}-{TEST_YEARS[-1]}",
            "high_threshold_train_p90_mm_day": threshold,
            "features": names,
            "roles": roles,
            "common_core_predictors": CORE_ATM_FEATURES,
            "add_coord_channels": ADD_COORD_CHANNELS,
            "no_season_bridging": True,
            "train_only_scaling": True,
        }

        pd.DataFrame([dataset_audit]).to_csv(mode_dir / "dataset_audit.csv", index=False)
        pd.DataFrame([sd]).to_csv(mode_dir / "spatial_structure_diagnostic.csv", index=False)
        pd.DataFrame({"feature": names, "role": roles}).to_csv(mode_dir / "feature_list.csv", index=False)
        pd.DataFrame({"latitude": lats}).to_csv(mode_dir / "grid_latitudes.csv", index=False)
        pd.DataFrame({"longitude": lons}).to_csv(mode_dir / "grid_longitudes.csv", index=False)

        for s in ["train", "val", "test"]:
            split[f"meta_{s}"].to_csv(mode_dir / f"sequence_metadata_{s}.csv", index=False)

        city_mode_cache[(city, mode)] = {
            "df": df,
            "X_cube": X_cube,
            "P_cube": P_cube,
            "dates": dates,
            "names": names,
            "roles": roles,
            "lats": lats,
            "lons": lons,
            "split": split,
            "threshold": threshold,
            "mode_dir": mode_dir,
        }

pd.DataFrame(unit_audits).to_csv(OUT_DIR / "unit_audits_all_cities.csv", index=False)
pd.DataFrame(grid_audits).to_csv(OUT_DIR / "grid_audits_all_cities.csv", index=False)
pd.concat(feature_audits, ignore_index=True).to_csv(OUT_DIR / "feature_audit_all_cities.csv", index=False)
pd.DataFrame(spatial_diags).to_csv(OUT_DIR / "spatial_diagnostics_all_cities.csv", index=False)

# ============================================================
# 11. TRAINING LOOP
# ============================================================

for (city, mode), data in city_mode_cache.items():
    print("\n" + "=" * 120)
    print("TRAINING:", city, mode)
    print("=" * 120)

    split = data["split"]
    threshold = data["threshold"]
    mode_dir = data["mode_dir"]

    metrics_existing = load_existing_csv(METRICS_RUNNING_PATH)
    reg_existing = load_existing_csv(MODEL_REGISTRY_PATH)

    exact_preds = {
        "Zero rain": {
            s: np.zeros_like(split[f"Y_mm_{s}"])
            for s in ["val", "test"]
        },
        "Grid climatology": {
            s: grid_doy_climatology(
                split["Y_mm_train"],
                split["meta_train"],
                split[f"meta_{s}"]
            )
            for s in ["val", "test"]
        },
        "Persistence": {
            s: split[f"prev1_mm_{s}"]
            for s in ["val", "test"]
        },
        "Moving average 3-day": {
            s: split[f"prev3_mm_{s}"]
            for s in ["val", "test"]
        },
        "Moving average 7-day": {
            s: split[f"prev7_mm_{s}"]
            for s in ["val", "test"]
        },
    }

    for model_name, pred_by_split in exact_preds.items():
        for s in ["val", "test"]:
            if not metric_exists(metrics_existing, city, mode, s, model_name, "NA"):
                row = evaluate_model(
                    city,
                    mode,
                    s,
                    model_name,
                    "NA",
                    split[f"Y_mm_{s}"],
                    pred_by_split[s],
                    threshold
                )
                append_csv(METRICS_RUNNING_PATH, row)

    if RUN_RIDGE:
        for s in ["val", "test"]:
            metrics_existing = load_existing_csv(METRICS_RUNNING_PATH)

            if metric_exists(metrics_existing, city, mode, s, "Ridge", "NA"):
                continue

            print("Training Ridge:", city, mode, s)

            pred = train_ridge(
                split["X_train_scaled"],
                split["Y_mm_train"],
                split[f"X_{s}_scaled"]
            )

            row = evaluate_model(
                city,
                mode,
                s,
                "Ridge",
                "NA",
                split[f"Y_mm_{s}"],
                pred,
                threshold
            )

            append_csv(METRICS_RUNNING_PATH, row)

            del pred
            gc.collect()

    if RUN_EXTRA_TREES:
        for s in ["val", "test"]:
            metrics_existing = load_existing_csv(METRICS_RUNNING_PATH)

            if metric_exists(metrics_existing, city, mode, s, "ExtraTrees", "NA"):
                continue

            print("Training ExtraTrees:", city, mode, s)

            pred = train_extratrees(
                split["X_train_scaled"],
                split["Y_mm_train"],
                split[f"X_{s}_scaled"]
            )

            row = evaluate_model(
                city,
                mode,
                s,
                "ExtraTrees",
                "NA",
                split[f"Y_mm_{s}"],
                pred,
                threshold
            )

            append_csv(METRICS_RUNNING_PATH, row)

            del pred
            gc.collect()

    if RUN_NEURAL:
        Ytr_log = make_log_target(split["Y_mm_train"])
        Yva_log = make_log_target(split["Y_mm_val"])

        for seed in NEURAL_SEEDS:
            for model_name, builder in MODEL_BUILDERS.items():
                metrics_existing = load_existing_csv(METRICS_RUNNING_PATH)
                reg_existing = load_existing_csv(MODEL_REGISTRY_PATH)

                model_folder = safe_name(model_name)

                run_dir = (
                    mode_dir /
                    "models" /
                    model_folder /
                    f"seed_{seed}"
                )

                model_path = run_dir / "model_inference.keras"

                val_done = metric_exists(metrics_existing, city, mode, "val", model_name, seed)
                test_done = metric_exists(metrics_existing, city, mode, "test", model_name, seed)
                reg_done = registry_exists(reg_existing, city, mode, model_name, seed)

                if model_path.exists() and val_done and test_done and reg_done:
                    print(f"Skipping completed: {city} | {mode} | {model_name} | seed={seed}")
                    continue

                print(f"\n[{city} | {mode} | {model_name} | seed={seed}]")

                model = builder(split["X_train_scaled"].shape[1:], seed)

                if seed == NEURAL_SEEDS[0]:
                    out_prefix = mode_dir / f"model_{model_folder}"
                    save_model_summary_and_architecture(model, out_prefix, city, mode, model_name)

                if not model_path.exists():
                    model = train_neural(
                        model,
                        split["X_train_scaled"],
                        Ytr_log,
                        split["X_val_scaled"],
                        Yva_log,
                        run_dir
                    )
                else:
                    model = tf.keras.models.load_model(model_path, compile=False)

                if not reg_done:
                    reg_row = {
                        "city": city,
                        "input_mode": mode,
                        "model_name": model_name,
                        "seed": seed,
                        "model_path": str(model_path),
                        "expected_input_shape": str(tuple(split["X_train_scaled"].shape[1:])),
                        "threshold": threshold,
                    }
                    append_csv(MODEL_REGISTRY_PATH, reg_row)

                for s in ["val", "test"]:
                    metrics_existing = load_existing_csv(METRICS_RUNNING_PATH)

                    if metric_exists(metrics_existing, city, mode, s, model_name, seed):
                        continue

                    pred = predict_neural_mm(model, split[f"X_{s}_scaled"])

                    row = evaluate_model(
                        city,
                        mode,
                        s,
                        model_name,
                        seed,
                        split[f"Y_mm_{s}"],
                        pred,
                        threshold
                    )

                    append_csv(METRICS_RUNNING_PATH, row)

                    pred_meta = split[f"meta_{s}"][["target_time", "target_year", "target_doy"]].copy()
                    pred_meta["city"] = city
                    pred_meta["input_mode"] = mode
                    pred_meta["split"] = s
                    pred_meta["model"] = model_name
                    pred_meta["seed"] = seed
                    pred_meta["observed_area_mm_day"] = area_series(split[f"Y_mm_{s}"])
                    pred_meta["predicted_area_mm_day"] = area_series(pred)

                    append_csv(AREA_PRED_RUNNING_PATH, pred_meta.to_dict("records"))

                    del pred
                    gc.collect()

                del model
                tf.keras.backend.clear_session()
                gc.collect()

        del Ytr_log, Yva_log
        gc.collect()

# ============================================================
# 12. FINAL TABLES
# ============================================================

metrics = load_existing_csv(METRICS_RUNNING_PATH)

if metrics.empty:
    raise ValueError("No metrics found. Training did not produce metrics.")

metrics = metrics.drop_duplicates(
    subset=["city", "input_mode", "split", "model", "seed"],
    keep="last"
).reset_index(drop=True)

skill_cols = [
    "amount_skill_vs_persistence",
    "spatial_skill_vs_persistence",
    "map_skill_vs_persistence",
    "amount_skill_vs_climatology",
    "spatial_skill_vs_climatology",
    "map_skill_vs_climatology",
]

for c in skill_cols:
    metrics[c] = np.nan

for (city, mode, split_name), g in metrics.groupby(["city", "input_mode", "split"]):
    idx = (
        (metrics["city"] == city) &
        (metrics["input_mode"] == mode) &
        (metrics["split"] == split_name)
    )

    p = g[g["model"] == "Persistence"]
    c = g[g["model"] == "Grid climatology"]

    if len(p):
        p_amount = float(p["amount_RMSE_mm"].iloc[0])
        p_spatial = float(p["spatial_pattern_RMSE_mm"].iloc[0])
        p_map = float(p["map_RMSE_mm"].iloc[0])

        metrics.loc[idx, "amount_skill_vs_persistence"] = 1 - metrics.loc[idx, "amount_RMSE_mm"] / p_amount
        metrics.loc[idx, "spatial_skill_vs_persistence"] = 1 - metrics.loc[idx, "spatial_pattern_RMSE_mm"] / p_spatial
        metrics.loc[idx, "map_skill_vs_persistence"] = 1 - metrics.loc[idx, "map_RMSE_mm"] / p_map

    if len(c):
        c_amount = float(c["amount_RMSE_mm"].iloc[0])
        c_spatial = float(c["spatial_pattern_RMSE_mm"].iloc[0])
        c_map = float(c["map_RMSE_mm"].iloc[0])

        metrics.loc[idx, "amount_skill_vs_climatology"] = 1 - metrics.loc[idx, "amount_RMSE_mm"] / c_amount
        metrics.loc[idx, "spatial_skill_vs_climatology"] = 1 - metrics.loc[idx, "spatial_pattern_RMSE_mm"] / c_spatial
        metrics.loc[idx, "map_skill_vs_climatology"] = 1 - metrics.loc[idx, "map_RMSE_mm"] / c_map

metrics.to_csv(OUT_DIR / "metrics_all_models_all_splits.csv", index=False)

reg = load_existing_csv(MODEL_REGISTRY_PATH)

if not reg.empty:
    reg = reg.drop_duplicates(
        subset=["city", "input_mode", "model_name", "seed"],
        keep="last"
    ).reset_index(drop=True)
    reg.to_csv(MODEL_REGISTRY_PATH, index=False)

test_metrics = metrics[metrics["split"] == "test"].copy()

main_table = test_metrics.groupby(["city", "input_mode", "model"], as_index=False).agg(
    n_runs=("amount_RMSE_mm", "count"),
    map_RMSE_mean=("map_RMSE_mm", "mean"),
    map_RMSE_sd=("map_RMSE_mm", "std"),
    amount_RMSE_mean=("amount_RMSE_mm", "mean"),
    amount_RMSE_sd=("amount_RMSE_mm", "std"),
    amount_bias_mean=("amount_bias_mm", "mean"),
    spatial_pattern_RMSE_mean=("spatial_pattern_RMSE_mm", "mean"),
    spatial_pattern_RMSE_sd=("spatial_pattern_RMSE_mm", "std"),
    amount_skill_vs_persistence_mean=("amount_skill_vs_persistence", "mean"),
    spatial_skill_vs_persistence_mean=("spatial_skill_vs_persistence", "mean"),
    map_skill_vs_persistence_mean=("map_skill_vs_persistence", "mean"),
    amount_skill_vs_climatology_mean=("amount_skill_vs_climatology", "mean"),
    spatial_skill_vs_climatology_mean=("spatial_skill_vs_climatology", "mean"),
    map_skill_vs_climatology_mean=("map_skill_vs_climatology", "mean"),
    high_threshold_train_p90_mm_day=("high_threshold_train_p90_mm_day", "mean"),
    n_high_test=("n_high_test", "mean"),
    high_RMSE_mean=("high_RMSE_mm", "mean"),
    high_RMSE_sd=("high_RMSE_mm", "std"),
    high_bias_mean=("high_bias_mm", "mean"),
    high_bias_sd=("high_bias_mm", "std"),
)

main_table.to_csv(OUT_DIR / "TABLE_MAIN_test_performance.csv", index=False)

high_class_cols = [
    "city",
    "input_mode",
    "model",
    "seed",
    "high_event_threshold_mm_day",
    "TP",
    "FP",
    "FN",
    "TN",
    "POD_recall",
    "FAR",
    "precision",
    "CSI",
    "F1",
    "frequency_bias",
]

test_metrics[high_class_cols].to_csv(
    OUT_DIR / "TABLE_HIGH_RAIN_classification_metrics.csv",
    index=False
)

for city in existing:
    for mode in INPUT_MODES:
        figure_spatial_bars(main_table, city, mode, FIG_DIR)

print("\n" + "=" * 140)
print("MAIN TEST PERFORMANCE TABLE")
print("=" * 140)

print(
    main_table[
        [
            "city",
            "input_mode",
            "model",
            "n_runs",
            "amount_RMSE_mean",
            "amount_RMSE_sd",
            "spatial_pattern_RMSE_mean",
            "spatial_pattern_RMSE_sd",
            "amount_skill_vs_persistence_mean",
            "spatial_skill_vs_persistence_mean",
            "amount_skill_vs_climatology_mean",
            "spatial_skill_vs_climatology_mean",
            "high_RMSE_mean",
            "high_bias_mean",
        ]
    ].to_string(index=False)
)

# ============================================================
# 13. README AND ZIP
# ============================================================

readme = {
    "stage": "Stage 1 training and benchmark only; no XAI",
    "task": "one-day-ahead daily rainfall-map hindcasting",
    "cities": list(existing.keys()),
    "city_pooling": False,
    "target": "H x W rainfall field at t+1, mm/day",
    "time_steps": TIME_STEPS,
    "train_years": TRAIN_YEARS,
    "validation_years": VAL_YEARS,
    "test_years": TEST_YEARS,
    "input_modes": INPUT_MODES,
    "common_core_atmospheric_predictors": CORE_ATM_FEATURES,
    "rainfall_history_feature": "precip_history_log included only in RAIN_HIST_ATM",
    "coordinate_channels": ["coord_lat_index", "coord_lon_index"] if ADD_COORD_CHANNELS else [],
    "precipitation_unit_setting": PRECIP_UNIT,
    "excluded_precipitation_diagnostics": sorted(list(PRECIP_DIAGNOSTIC_COLS)),
    "excluded_city_specific_variables": sorted(list(CITY_SPECIFIC_EXCLUDED_COLS)),
    "models": [
        "Zero rain",
        "Grid climatology",
        "Persistence",
        "Moving average 3-day",
        "Moving average 7-day",
        "Ridge",
        "ExtraTrees",
        "FC-LSTM",
        "CNN-only",
        "TimeDistributed-CNN ConvLSTM",
    ],
    "main_neural_training": "log1p(mm/day) target, linear output head, MSE loss",
    "outputs_for_stage_2_xai": [
        "model_registry.csv",
        "metrics_all_models_all_splits.csv",
        "trained model_inference.keras files",
        "feature_list.csv per city/mode",
        "sequence metadata per city/mode",
    ],
    "software": {
        "tensorflow": tf.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
}

with open(OUT_DIR / "README_STAGE1_TRAINING.json", "w") as f:
    json.dump(readme, f, indent=2)

if ZIP_PATH_STAGE1.exists():
    ZIP_PATH_STAGE1.unlink()

shutil.make_archive(str(ZIP_PATH_STAGE1.with_suffix("")), "zip", OUT_DIR)

print("\n" + "=" * 140)
print("STAGE 1 DONE")
print("=" * 140)
print("Output folder:", OUT_DIR)
print("Stage 1 ZIP:", ZIP_PATH_STAGE1)
print("ZIP exists:", ZIP_PATH_STAGE1.exists())
print("ZIP size MB:", round(ZIP_PATH_STAGE1.stat().st_size / (1024 * 1024), 2))

print("\nKey output files:")
for p in [
    OUT_DIR / "TABLE_MAIN_test_performance.csv",
    OUT_DIR / "TABLE_HIGH_RAIN_classification_metrics.csv",
    OUT_DIR / "metrics_all_models_all_splits.csv",
    OUT_DIR / "model_registry.csv",
    OUT_DIR / "area_predictions_running.csv",
    OUT_DIR / "unit_audits_all_cities.csv",
    OUT_DIR / "grid_audits_all_cities.csv",
    OUT_DIR / "feature_audit_all_cities.csv",
    OUT_DIR / "spatial_diagnostics_all_cities.csv",
    OUT_DIR / "figures",
]:
    print(" -", p)
