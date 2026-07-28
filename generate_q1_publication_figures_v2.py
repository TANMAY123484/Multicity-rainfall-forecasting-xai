"""
Regenerate all main and supplementary rainfall figures at journal-readable size.

This script reads the existing Stage-1 and Stage-2 numerical outputs. It does
not retrain any model and does not rerun XAI.

Important design choices
------------------------
1. All text is sized for final double-column reproduction, not for screen-only
   viewing.
2. City comparisons use the full plotting area; redundant labels are removed
   only where the meaning remains unambiguous.
3. FC-LSTM and ConvLSTM are compared directly in every relevant XAI figure.
4. Cell-occlusion and Grad-CAM panels display native ERA5 cells without
   smoothing or interpolation.
5. Colour scales are shared between FC-LSTM and ConvLSTM within each city.
6. Main and supplementary outputs are written into separate folders.
7. At the end, every PDF and 600-dpi PNG is bundled automatically into one
   file named Q1_FIGURES_COMPLETE.zip.

Expected directory structure
----------------------------
ROOT/
├── TABLE_MAIN_test_performance.csv
└── xai_stage2_FCLSTM_ConvLSTM/
    ├── grouped_permutation_summary_by_model.csv
    ├── temporal_occlusion_summary_by_model.csv
    ├── spatial_cell_occlusion_high_rain_summary_by_model.csv
    ├── gradcam_metadata_all.csv
    └── city/input/model folders containing Grad-CAM NPY arrays
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple
import csv
import json
import shutil
import warnings
import zipfile

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

try:
    import geopandas as gpd
except Exception:
    gpd = None


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

ROOT = Path(
    "/content/drive/MyDrive/convlstm/"
    "final_all_city_commoncore_train_xai"
)

XAI_ROOT = ROOT / "xai_stage2_FCLSTM_ConvLSTM"

OUTPUT_ROOT = ROOT / "Q1_FIGURES"
MAIN_DIR = OUTPUT_ROOT / "main"
SUPP_DIR = OUTPUT_ROOT / "supplementary"
PNG_MAIN_DIR = OUTPUT_ROOT / "png_600dpi" / "main"
PNG_SUPP_DIR = OUTPUT_ROOT / "png_600dpi" / "supplementary"

for directory in [MAIN_DIR, SUPP_DIR, PNG_MAIN_DIR, PNG_SUPP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

INPUT_MODE = "RAIN_HIST_ATM"

# Use outer city boundaries only. Internal ward lines imply unsupported
# precision at 0.25-degree ERA5 resolution.
BOUNDARY_FILES: Dict[str, Optional[Path]] = {
    "Bengaluru": None,
    "Delhi": None,
    "Kolkata": None,
    "Mumbai": None,
}

CITY_ORDER = ["Bengaluru", "Delhi", "Kolkata", "Mumbai"]

MODEL_ORDER = [
    "FC-LSTM",
    "TimeDistributed-CNN ConvLSTM",
]
MODEL_LABEL = {
    "FC-LSTM": "FC-LSTM",
    "TimeDistributed-CNN ConvLSTM": "ConvLSTM",
}
MODEL_COLOURS = {
    "FC-LSTM": "#0072B2",
    "TimeDistributed-CNN ConvLSTM": "#D55E00",
}
MODEL_MARKERS = {
    "FC-LSTM": "o",
    "TimeDistributed-CNN ConvLSTM": "s",
}

GROUP_ORDER = [
    "past_rainfall",
    "wind",
    "relative_humidity",
    "cloud_cover",
    "surface_pressure",
    "evaporation",
]
GROUP_LABEL = {
    "past_rainfall": "Past rainfall",
    "wind": "Wind",
    "relative_humidity": "Relative humidity",
    "cloud_cover": "Cloud cover",
    "surface_pressure": "Surface pressure",
    "evaporation": "Evaporation",
}

# Final double-column width. This is deliberately slightly larger than the
# previous 7.2-inch setting so that text remains readable after placement.
DOUBLE_COLUMN_WIDTH = 7.55
PNG_DPI = 600

# Font sizes are in points at final figure size.
FONT_BASE = 10.5
FONT_AXIS = 10.5
FONT_TICK = 9.4
FONT_PANEL = 11.5
FONT_LEGEND = 10.0
FONT_ANNOTATION = 9.0


# =============================================================================
# 2. GLOBAL STYLE
# =============================================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": FONT_BASE,
    "axes.labelsize": FONT_AXIS,
    "axes.titlesize": FONT_PANEL,
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.6,
    "ytick.major.size": 3.6,
    "lines.linewidth": 1.7,
    "lines.markersize": 6.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.fontset": "dejavusans",
    "axes.unicode_minus": False,
})


# =============================================================================
# 3. INPUT PATHS
# =============================================================================

PERM_CSV = XAI_ROOT / "grouped_permutation_summary_by_model.csv"
TEMPORAL_CSV = XAI_ROOT / "temporal_occlusion_summary_by_model.csv"
CELL_CSV = XAI_ROOT / "spatial_cell_occlusion_high_rain_summary_by_model.csv"
GRADCAM_META_CSV = XAI_ROOT / "gradcam_metadata_all.csv"
BENCHMARK_CSV = ROOT / "TABLE_MAIN_test_performance.csv"

required = [PERM_CSV, TEMPORAL_CSV, CELL_CSV, BENCHMARK_CSV]
missing = [path for path in required if not path.exists()]
if missing:
    raise FileNotFoundError(
        "Required numerical outputs were not found:\n"
        + "\n".join(str(path) for path in missing)
        + "\n\nSet ROOT to the directory containing the Stage-1 and Stage-2 outputs."
    )


# =============================================================================
# 4. HELPERS
# =============================================================================

def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out")
    ax.grid(False)


def panel_heading(ax: plt.Axes, label: str, city: str) -> None:
    """Place a readable panel label and city name outside the plotting area."""
    ax.text(
        0.0,
        1.035,
        f"{label}  {city}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=FONT_PANEL,
        fontweight="bold",
        clip_on=False,
    )


def save_figure(fig: plt.Figure, stem: str, group: str) -> None:
    if group not in {"main", "supplementary"}:
        raise ValueError("group must be 'main' or 'supplementary'")

    pdf_dir = MAIN_DIR if group == "main" else SUPP_DIR
    png_dir = PNG_MAIN_DIR if group == "main" else PNG_SUPP_DIR

    fig.savefig(
        pdf_dir / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.06,
    )
    fig.savefig(
        png_dir / f"{stem}.png",
        dpi=PNG_DPI,
        bbox_inches="tight",
        pad_inches=0.06,
    )
    plt.close(fig)


def padded_limits(values: np.ndarray, fraction: float = 0.10) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return -1.0, 1.0

    lo = min(float(values.min()), 0.0)
    hi = max(float(values.max()), 0.0)
    span = hi - lo

    if span == 0:
        span = max(abs(lo), abs(hi), 1.0)

    return lo - fraction * span, hi + fraction * span


def infer_cell_edges(centres: Sequence[float]) -> np.ndarray:
    c = np.asarray(sorted(np.unique(centres)), dtype=float)
    if c.size == 1:
        return np.array([c[0] - 0.125, c[0] + 0.125])

    mid = (c[:-1] + c[1:]) / 2.0
    first = c[0] - (mid[0] - c[0])
    last = c[-1] + (c[-1] - mid[-1])
    return np.r_[first, mid, last]


def load_outer_boundary(city: str):
    path = BOUNDARY_FILES.get(city)
    if path is None:
        return None

    path = Path(path)
    if not path.exists():
        warnings.warn(f"Boundary file not found for {city}: {path}")
        return None

    if gpd is None:
        warnings.warn("GeoPandas is not installed. Boundaries will be omitted.")
        return None

    gdf = gpd.read_file(path)
    if gdf.empty:
        return None

    if gdf.crs is None:
        warnings.warn(f"CRS missing for {city}; EPSG:4326 is assumed.")
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)

    return gdf.dissolve()


def draw_outer_boundary(ax: plt.Axes, city: str) -> None:
    boundary = load_outer_boundary(city)
    if boundary is not None:
        boundary.boundary.plot(
            ax=ax,
            color="black",
            linewidth=1.05,
            zorder=10,
        )


def reshape_cell_grid(
    df: pd.DataFrame,
    value_col: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    sub = df.sort_values(["lat_index", "lon_index"])

    lat_table = (
        sub[["lat_index", "latitude"]]
        .drop_duplicates()
        .sort_values("lat_index")
    )
    lon_table = (
        sub[["lon_index", "longitude"]]
        .drop_duplicates()
        .sort_values("lon_index")
    )

    lats = lat_table["latitude"].to_numpy(float)
    lons = lon_table["longitude"].to_numpy(float)

    grid = np.full((len(lats), len(lons)), np.nan, dtype=float)

    lat_pos = {int(value): index for index, value in enumerate(lat_table["lat_index"])}
    lon_pos = {int(value): index for index, value in enumerate(lon_table["lon_index"])}

    for row in sub.itertuples(index=False):
        grid[
            lat_pos[int(row.lat_index)],
            lon_pos[int(row.lon_index)],
        ] = float(getattr(row, value_col))

    return lats, lons, grid


def diverging_norm(arrays: Iterable[np.ndarray]) -> mcolors.Normalize:
    values = np.concatenate(
        [np.asarray(array, dtype=float).ravel() for array in arrays]
    )
    values = values[np.isfinite(values)]

    max_abs = float(np.max(np.abs(values))) if values.size else 1.0
    if max_abs == 0:
        max_abs = 1.0

    return mcolors.TwoSlopeNorm(
        vmin=-max_abs,
        vcenter=0.0,
        vmax=max_abs,
    )


def gradcam_array(city: str, statistic: str) -> np.ndarray:
    model_folder = "TimeDistributed_CNN_ConvLSTM"
    base = XAI_ROOT / city / INPUT_MODE / model_folder

    if statistic == "mean":
        candidates = [
            base / "aggregate_selected_seeds" /
            "gradcam_high_rain_mean_selected_seeds.npy",
            *sorted(base.glob("seed_*/gradcam_high_rain_mean.npy")),
        ]
    elif statistic == "sd":
        candidates = [
            base / "aggregate_selected_seeds" /
            "gradcam_high_rain_sd_selected_seeds.npy",
            *sorted(base.glob("seed_*/gradcam_high_rain_sd.npy")),
        ]
    else:
        raise ValueError("statistic must be 'mean' or 'sd'")

    for path in candidates:
        if path.exists():
            return np.load(path)

    raise FileNotFoundError(
        f"Grad-CAM {statistic} array not found for {city}"
    )


def city_coordinates(
    cell_df: pd.DataFrame,
    city: str,
) -> Tuple[np.ndarray, np.ndarray]:

    sub = cell_df.loc[cell_df["city"].eq(city)]

    lats = (
        sub[["lat_index", "latitude"]]
        .drop_duplicates()
        .sort_values("lat_index")["latitude"]
        .to_numpy(float)
    )
    lons = (
        sub[["lon_index", "longitude"]]
        .drop_duplicates()
        .sort_values("lon_index")["longitude"]
        .to_numpy(float)
    )

    return lats, lons


# =============================================================================
# 5. LOAD DATA
# =============================================================================

perm = pd.read_csv(PERM_CSV)
temporal = pd.read_csv(TEMPORAL_CSV)
cell = pd.read_csv(CELL_CSV)

perm = perm.loc[perm["input_mode"].eq(INPUT_MODE)].copy()
temporal = temporal.loc[temporal["input_mode"].eq(INPUT_MODE)].copy()
cell = cell.loc[cell["input_mode"].eq(INPUT_MODE)].copy()


# =============================================================================
# 6. FIGURE 2: BENCHMARK SKILL
# =============================================================================

def plot_benchmark_skill_heatmap() -> None:
    df = pd.read_csv(BENCHMARK_CSV)
    df = df.loc[df["input_mode"].eq(INPUT_MODE)].copy()

    # Zero rainfall is excluded from this main figure because a spatially
    # uniform forecast can appear favourable after anomaly centring.
    model_order = [
        "Grid climatology",
        "Persistence",
        "Moving average 3-day",
        "Moving average 7-day",
        "Ridge",
        "ExtraTrees",
        "CNN-only",
        "FC-LSTM",
        "TimeDistributed-CNN ConvLSTM",
    ]
    model_labels = [
        "Climatology",
        "Persistence",
        "Three-day mean",
        "Seven-day mean",
        "Ridge",
        "ExtraTrees",
        "CNN-only",
        "FC-LSTM",
        "ConvLSTM",
    ]

    panels = [
        (
            "amount_skill_vs_persistence_mean",
            "(a)  Domain-mean rainfall skill",
        ),
        (
            "spatial_skill_vs_persistence_mean",
            "(b)  Spatial-anomaly skill",
        ),
    ]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(DOUBLE_COLUMN_WIDTH, 9.0),
        constrained_layout=False,
    )

    for panel_index, (ax, (metric_col, panel_text)) in enumerate(
        zip(axes, panels)
    ):
        matrix = (
            df.loc[df["model"].isin(model_order)]
            .pivot(
                index="model",
                columns="city",
                values=metric_col,
            )
            .reindex(
                index=model_order,
                columns=CITY_ORDER,
            )
        )

        values = matrix.to_numpy(float)
        max_abs = float(np.nanmax(np.abs(values)))

        norm = mcolors.TwoSlopeNorm(
            vmin=-max_abs,
            vcenter=0.0,
            vmax=max_abs,
        )

        image = ax.imshow(
            values,
            cmap="RdBu_r",
            norm=norm,
            aspect="auto",
            interpolation="nearest",
        )

        ax.set_xticks(np.arange(len(CITY_ORDER)))
        ax.set_xticklabels(CITY_ORDER)
        ax.set_yticks(np.arange(len(model_labels)))
        ax.set_yticklabels(model_labels)
        ax.tick_params(length=0, pad=5)

        ax.text(
            0.0,
            1.04,
            panel_text,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=FONT_PANEL,
            fontweight="bold",
            clip_on=False,
        )

        for spine in ax.spines.values():
            spine.set_visible(False)

        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if not np.isfinite(value):
                    continue

                model = model_order[row]
                city = CITY_ORDER[column]

                if (
                    metric_col == "amount_skill_vs_persistence_mean"
                    and model == "Persistence"
                ) or (
                    metric_col == "spatial_skill_vs_persistence_mean"
                    and model == "Persistence"
                ):
                    label = "ref."
                elif abs(value) < 0.005:
                    label = "—"
                else:
                    label = f"{value:.2f}"

                rgba = plt.get_cmap("RdBu_r")(norm(value))
                luminance = (
                    0.2126 * rgba[0]
                    + 0.7152 * rgba[1]
                    + 0.0722 * rgba[2]
                )
                text_colour = "black" if luminance > 0.58 else "white"

                ax.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=FONT_ANNOTATION,
                    color=text_colour,
                    fontweight="bold" if label == "ref." else "normal",
                )

        cbar = fig.colorbar(
            image,
            ax=ax,
            orientation="horizontal",
            fraction=0.045,
            pad=0.075,
            aspect=35,
        )
        cbar.set_label(
            r"Skill relative to persistence: "
            r"$1-\mathrm{RMSE}_{model}/\mathrm{RMSE}_{persistence}$",
            fontsize=FONT_AXIS,
        )
        cbar.ax.tick_params(
            labelsize=FONT_TICK,
            width=0.7,
            length=3.0,
        )

    fig.subplots_adjust(
        left=0.23,
        right=0.985,
        bottom=0.06,
        top=0.97,
        hspace=0.32,
    )

    save_figure(
        fig,
        "FIG2_benchmark_skill_heatmap",
        "main",
    )


# =============================================================================
# 7. GROUPED PERMUTATION
# =============================================================================

def plot_grouped_permutation(
    metric: str,
    output_stem: str,
    group: str,
) -> None:

    if metric == "amount":
        mean_col = "amount_RMSE_increase_mean"
        sd_col = "amount_RMSE_increase_sd"
        x_label = r"Change in domain-mean rainfall RMSE (mm day$^{-1}$)"
    elif metric == "spatial":
        mean_col = "spatial_pattern_RMSE_increase_mean"
        sd_col = "spatial_pattern_RMSE_increase_sd"
        x_label = r"Change in spatial-anomaly RMSE (mm day$^{-1}$)"
    else:
        raise ValueError("metric must be 'amount' or 'spatial'")

    # Four vertical city panels preserve full-width category labels and make
    # the FC-LSTM–ConvLSTM comparison readable at journal reproduction size.
    fig, axes = plt.subplots(
        4,
        1,
        figsize=(DOUBLE_COLUMN_WIDTH, 10.0),
        constrained_layout=False,
    )

    offsets = {
        MODEL_ORDER[0]: -0.13,
        MODEL_ORDER[1]: 0.13,
    }
    y_base = np.arange(len(GROUP_ORDER))

    for index, (ax, city) in enumerate(zip(axes, CITY_ORDER)):
        city_rows = perm.loc[perm["city"].eq(city)].copy()
        plotted_values = []

        for model in MODEL_ORDER:
            model_rows = (
                city_rows.loc[city_rows["model_name"].eq(model)]
                .set_index("group")
                .reindex(GROUP_ORDER)
            )

            values = model_rows[mean_col].to_numpy(float)
            errors = model_rows[sd_col].fillna(0).to_numpy(float)
            y_values = y_base + offsets[model]

            plotted_values.extend((values - errors).tolist())
            plotted_values.extend((values + errors).tolist())

            ax.errorbar(
                values,
                y_values,
                xerr=errors,
                fmt=MODEL_MARKERS[model],
                markersize=6.4,
                markerfacecolor=MODEL_COLOURS[model],
                markeredgecolor="white",
                markeredgewidth=0.7,
                color=MODEL_COLOURS[model],
                ecolor=MODEL_COLOURS[model],
                elinewidth=1.25,
                capsize=3.2,
                capthick=1.05,
                linestyle="none",
                label=MODEL_LABEL[model],
                zorder=5,
            )

        ax.axvline(
            0,
            color="0.35",
            linewidth=0.9,
            zorder=1,
        )

        ax.set_yticks(y_base)
        ax.set_yticklabels(
            [GROUP_LABEL[item] for item in GROUP_ORDER]
        )
        ax.invert_yaxis()
        ax.set_xlim(
            *padded_limits(
                np.asarray(plotted_values),
                fraction=0.10,
            )
        )

        panel_heading(
            ax,
            f"({chr(97 + index)})",
            city,
        )
        clean_axes(ax)

        if index < 3:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(x_label)

    legend_handles = [
        Line2D(
            [],
            [],
            color=MODEL_COLOURS[model],
            marker=MODEL_MARKERS[model],
            linestyle="none",
            markerfacecolor=MODEL_COLOURS[model],
            markeredgecolor="white",
            markersize=7.0,
            label=MODEL_LABEL[model],
        )
        for model in MODEL_ORDER
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.60, 0.995),
        handletextpad=0.55,
        columnspacing=1.8,
    )

    fig.subplots_adjust(
        left=0.24,
        right=0.985,
        bottom=0.075,
        top=0.95,
        hspace=0.26,
    )

    save_figure(
        fig,
        output_stem,
        group,
    )


# =============================================================================
# 8. TEMPORAL OCCLUSION
# =============================================================================

def plot_temporal_occlusion(
    metric: str,
    output_stem: str,
    group: str,
) -> None:

    if metric == "amount":
        mean_col = "amount_RMSE_increase_mean"
        sd_col = "amount_RMSE_increase_sd"
        y_label = r"Change in domain-mean rainfall RMSE (mm day$^{-1}$)"
    elif metric == "spatial":
        mean_col = "spatial_pattern_RMSE_increase_mean"
        sd_col = "spatial_pattern_RMSE_increase_sd"
        y_label = r"Change in spatial-anomaly RMSE (mm day$^{-1}$)"
    else:
        raise ValueError("metric must be 'amount' or 'spatial'")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH, 6.9),
        constrained_layout=False,
    )
    axes = axes.ravel()

    lag_labels = [
        "$t-6$",
        "$t-5$",
        "$t-4$",
        "$t-3$",
        "$t-2$",
        "$t-1$",
        "$t$",
    ]

    for index, (ax, city) in enumerate(zip(axes, CITY_ORDER)):
        city_values = []

        # Subtle emphasis of the most recent input day.
        ax.axvspan(
            5.72,
            6.28,
            color="0.94",
            zorder=0,
        )

        for model in MODEL_ORDER:
            model_rows = (
                temporal.loc[
                    temporal["city"].eq(city)
                    & temporal["model_name"].eq(model)
                ]
                .sort_values("lag_index")
            )

            x_values = model_rows["lag_index"].to_numpy(int)
            y_values = model_rows[mean_col].to_numpy(float)
            errors = model_rows[sd_col].fillna(0).to_numpy(float)

            city_values.extend(y_values[np.isfinite(y_values)].tolist())

            ax.plot(
                x_values,
                y_values,
                color=MODEL_COLOURS[model],
                marker=MODEL_MARKERS[model],
                markerfacecolor=MODEL_COLOURS[model],
                markeredgecolor="white",
                markeredgewidth=0.65,
                label=MODEL_LABEL[model],
                zorder=5,
            )

            positive_errors = np.isfinite(errors) & (errors > 0)
            if positive_errors.any():
                ax.errorbar(
                    x_values[positive_errors],
                    y_values[positive_errors],
                    yerr=errors[positive_errors],
                    fmt="none",
                    ecolor=MODEL_COLOURS[model],
                    elinewidth=1.0,
                    capsize=2.8,
                    alpha=0.85,
                    zorder=4,
                )

        ax.axhline(
            0,
            color="0.35",
            linewidth=0.9,
            zorder=1,
        )
        ax.set_xticks(np.arange(7))
        ax.set_xticklabels(lag_labels)
        ax.set_ylim(
            *padded_limits(
                np.asarray(city_values),
                fraction=0.13,
            )
        )

        panel_heading(
            ax,
            f"({chr(97 + index)})",
            city,
        )
        clean_axes(ax)

        if index % 2 == 0:
            ax.set_ylabel(y_label)

        if index < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Occluded input day")

    legend_handles = [
        Line2D(
            [],
            [],
            color=MODEL_COLOURS[model],
            marker=MODEL_MARKERS[model],
            markerfacecolor=MODEL_COLOURS[model],
            markeredgecolor="white",
            label=MODEL_LABEL[model],
        )
        for model in MODEL_ORDER
    ]

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.60, 0.995),
        handletextpad=0.55,
        columnspacing=1.8,
    )

    fig.subplots_adjust(
        left=0.105,
        right=0.985,
        bottom=0.10,
        top=0.94,
        wspace=0.21,
        hspace=0.25,
    )

    save_figure(
        fig,
        output_stem,
        group,
    )


# =============================================================================
# 9. NATIVE-CELL MAPS
# =============================================================================

def plot_native_cell_map(
    ax: plt.Axes,
    lats: np.ndarray,
    lons: np.ndarray,
    grid: np.ndarray,
    city: str,
    norm: mcolors.Normalize,
    cmap: str = "RdBu_r",
):
    lat_edges = infer_cell_edges(lats)
    lon_edges = infer_cell_edges(lons)

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        grid,
        cmap=cmap,
        norm=norm,
        shading="flat",
        edgecolors=(1, 1, 1, 0.38),
        linewidth=0.55,
        rasterized=False,
        zorder=1,
    )

    draw_outer_boundary(ax, city)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(lon_edges[0], lon_edges[-1])
    ax.set_ylim(lat_edges[0], lat_edges[-1])

    clean_axes(ax)
    ax.tick_params(labelsize=FONT_TICK)

    return mesh


def plot_cell_occlusion_panel(
    cities: Sequence[str],
    metric: str,
    output_stem: str,
    group: str,
) -> None:

    if metric == "amount":
        value_col = "amount_RMSE_increase_mean"
        cbar_label = r"Change in domain-mean rainfall RMSE (mm day$^{-1}$)"
    elif metric == "spatial":
        value_col = "spatial_pattern_RMSE_increase_mean"
        cbar_label = r"Change in spatial-anomaly RMSE (mm day$^{-1}$)"
    else:
        raise ValueError("metric must be 'amount' or 'spatial'")

    number_of_rows = len(cities)

    fig, axes = plt.subplots(
        number_of_rows,
        2,
        figsize=(
            DOUBLE_COLUMN_WIDTH,
            3.05 * number_of_rows + 0.45,
        ),
        squeeze=False,
        constrained_layout=False,
    )

    # Column headers are placed once, instead of repeated inside every panel.
    fig.text(
        0.315,
        0.985,
        "FC-LSTM",
        ha="center",
        va="top",
        fontsize=FONT_PANEL,
        fontweight="bold",
    )
    fig.text(
        0.705,
        0.985,
        "ConvLSTM",
        ha="center",
        va="top",
        fontsize=FONT_PANEL,
        fontweight="bold",
    )

    panel_number = 0

    for row_index, city in enumerate(cities):
        model_grids = {}
        coordinates = None

        for model in MODEL_ORDER:
            model_rows = cell.loc[
                cell["city"].eq(city)
                & cell["model_name"].eq(model)
            ].copy()

            lats, lons, grid = reshape_cell_grid(
                model_rows,
                value_col,
            )
            model_grids[model] = grid
            coordinates = (lats, lons)

        # One scale per city, shared by the two models.
        norm = diverging_norm(model_grids.values())
        row_mesh = None

        for column_index, model in enumerate(MODEL_ORDER):
            ax = axes[row_index, column_index]
            lats, lons = coordinates

            row_mesh = plot_native_cell_map(
                ax,
                lats,
                lons,
                model_grids[model],
                city,
                norm,
            )

            ax.text(
                0.0,
                1.025,
                f"({chr(97 + panel_number)})",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=FONT_PANEL,
                fontweight="bold",
                clip_on=False,
            )
            panel_number += 1

            if column_index == 0:
                ax.set_ylabel("Latitude")
            else:
                ax.tick_params(labelleft=False)

            if row_index == number_of_rows - 1:
                ax.set_xlabel("Longitude")
            else:
                ax.tick_params(labelbottom=False)

        # City name appears once per row and is not repeated in both maps.
        left_position = axes[row_index, 0].get_position()
        fig.text(
            0.018,
            (left_position.y0 + left_position.y1) / 2.0,
            city,
            ha="left",
            va="center",
            rotation=90,
            fontsize=FONT_PANEL,
            fontweight="bold",
        )

        colourbar = fig.colorbar(
            row_mesh,
            ax=axes[row_index, :].tolist(),
            orientation="vertical",
            fraction=0.030,
            pad=0.022,
            aspect=25,
        )
        colourbar.ax.tick_params(
            labelsize=FONT_TICK,
            width=0.7,
            length=3.0,
        )
        colourbar.set_label(
            cbar_label,
            fontsize=FONT_AXIS,
        )

    fig.subplots_adjust(
        left=0.115,
        right=0.88,
        bottom=0.055,
        top=0.945,
        wspace=0.08,
        hspace=0.13,
    )

    save_figure(
        fig,
        output_stem,
        group,
    )


def plot_mumbai_main_cell_occlusion() -> None:
    city = "Mumbai"
    value_col = "amount_RMSE_increase_mean"

    model_grids = {}
    coordinates = None

    for model in MODEL_ORDER:
        model_rows = cell.loc[
            cell["city"].eq(city)
            & cell["model_name"].eq(model)
        ].copy()

        lats, lons, grid = reshape_cell_grid(
            model_rows,
            value_col,
        )
        model_grids[model] = grid
        coordinates = (lats, lons)

    norm = diverging_norm(model_grids.values())

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH, 3.8),
        constrained_layout=False,
    )

    mesh = None

    for index, (ax, model) in enumerate(zip(axes, MODEL_ORDER)):
        lats, lons = coordinates

        mesh = plot_native_cell_map(
            ax,
            lats,
            lons,
            model_grids[model],
            city,
            norm,
        )

        ax.text(
            0.0,
            1.04,
            f"({chr(97 + index)})  {MODEL_LABEL[model]}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=FONT_PANEL,
            fontweight="bold",
            clip_on=False,
        )

        ax.set_xlabel("Longitude")

        if index == 0:
            ax.set_ylabel("Latitude")
        else:
            ax.tick_params(labelleft=False)

    colourbar = fig.colorbar(
        mesh,
        ax=axes.tolist(),
        fraction=0.038,
        pad=0.030,
        aspect=27,
    )
    colourbar.set_label(
        r"Change in domain-mean rainfall RMSE (mm day$^{-1}$)",
        fontsize=FONT_AXIS,
    )
    colourbar.ax.tick_params(
        labelsize=FONT_TICK,
        width=0.7,
        length=3.0,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.88,
        bottom=0.15,
        top=0.90,
        wspace=0.08,
    )

    save_figure(
        fig,
        "FIG5_cell_occlusion_amount_Mumbai",
        "main",
    )


# =============================================================================
# 10. GRAD-CAM
# =============================================================================

def plot_gradcam_panel(
    statistic: str,
    output_stem: str,
    group: str,
) -> None:

    arrays = {
        city: gradcam_array(city, statistic)
        for city in CITY_ORDER
    }

    if statistic == "mean":
        norm = mcolors.Normalize(
            vmin=0.0,
            vmax=1.0,
        )
        colourbar_label = "Mean normalised Grad-CAM activation"
    elif statistic == "sd":
        maximum = max(
            float(np.nanmax(array))
            for array in arrays.values()
        )
        norm = mcolors.Normalize(
            vmin=0.0,
            vmax=maximum,
        )
        colourbar_label = "Activation standard deviation"
    else:
        raise ValueError("statistic must be 'mean' or 'sd'")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(DOUBLE_COLUMN_WIDTH, 7.25),
        constrained_layout=False,
    )
    axes = axes.ravel()

    event_counts = {}
    if GRADCAM_META_CSV.exists():
        metadata = pd.read_csv(GRADCAM_META_CSV)
        for city in CITY_ORDER:
            count_rows = metadata.loc[
                metadata["city"].eq(city),
                "n_gradcam_events",
            ]
            if not count_rows.empty:
                event_counts[city] = int(count_rows.iloc[0])

    mesh = None

    for index, (ax, city) in enumerate(zip(axes, CITY_ORDER)):
        lats, lons = city_coordinates(cell, city)
        lat_edges = infer_cell_edges(lats)
        lon_edges = infer_cell_edges(lons)
        array = arrays[city]

        expected_shape = (len(lats), len(lons))
        if array.shape != expected_shape:
            raise ValueError(
                f"Grad-CAM shape mismatch for {city}: "
                f"{array.shape} versus {expected_shape}"
            )

        mesh = ax.pcolormesh(
            lon_edges,
            lat_edges,
            array,
            cmap="magma",
            norm=norm,
            shading="flat",
            edgecolors=(1, 1, 1, 0.32),
            linewidth=0.50,
            rasterized=False,
        )

        draw_outer_boundary(ax, city)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(lon_edges[0], lon_edges[-1])
        ax.set_ylim(lat_edges[0], lat_edges[-1])

        panel_heading(
            ax,
            f"({chr(97 + index)})",
            city,
        )
        clean_axes(ax)

        if city in event_counts:
            ax.text(
                0.97,
                0.03,
                f"$n={event_counts[city]}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=FONT_ANNOTATION,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.82,
                    "pad": 1.5,
                },
            )

        if index % 2 == 0:
            ax.set_ylabel("Latitude")
        else:
            ax.tick_params(labelleft=False)

        if index >= 2:
            ax.set_xlabel("Longitude")
        else:
            ax.tick_params(labelbottom=False)

    colourbar = fig.colorbar(
        mesh,
        ax=axes.tolist(),
        fraction=0.032,
        pad=0.025,
        aspect=30,
    )
    colourbar.set_label(
        colourbar_label,
        fontsize=FONT_AXIS,
    )
    colourbar.ax.tick_params(
        labelsize=FONT_TICK,
        width=0.7,
        length=3.0,
    )

    fig.subplots_adjust(
        left=0.09,
        right=0.89,
        bottom=0.075,
        top=0.955,
        wspace=0.10,
        hspace=0.17,
    )

    save_figure(
        fig,
        output_stem,
        group,
    )


# =============================================================================
# 11. SEQUENCE AND LEAKAGE SCHEMATIC
# =============================================================================

def plot_sequence_schematic() -> None:
    fig, ax = plt.subplots(
        figsize=(DOUBLE_COLUMN_WIDTH, 3.65)
    )

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    input_positions = np.linspace(
        0.35,
        7.45,
        7,
    )
    box_width = 0.88
    box_height = 0.84

    lag_labels = [
        "$t-6$",
        "$t-5$",
        "$t-4$",
        "$t-3$",
        "$t-2$",
        "$t-1$",
        "$t$",
    ]
    date_labels = [
        "1 Jul",
        "2 Jul",
        "3 Jul",
        "4 Jul",
        "5 Jul",
        "6 Jul",
        "7 Jul",
    ]

    for x_value, lag, date in zip(
        input_positions,
        lag_labels,
        date_labels,
    ):
        rectangle = FancyBboxPatch(
            (x_value, 3.70),
            box_width,
            box_height,
            boxstyle="round,pad=0.035,rounding_size=0.045",
            facecolor="#DCEAF4",
            edgecolor="#4C78A8",
            linewidth=1.1,
        )
        ax.add_patch(rectangle)

        ax.text(
            x_value + box_width / 2,
            4.19,
            lag,
            ha="center",
            va="center",
            fontsize=FONT_AXIS,
            fontweight="bold",
        )
        ax.text(
            x_value + box_width / 2,
            3.90,
            date,
            ha="center",
            va="center",
            fontsize=FONT_ANNOTATION,
        )

    ax.text(
        0.35,
        4.92,
        "Seven consecutive input fields",
        fontsize=FONT_PANEL,
        fontweight="bold",
    )

    target_x = 10.15
    target = FancyBboxPatch(
        (target_x, 3.70),
        1.22,
        box_height,
        boxstyle="round,pad=0.035,rounding_size=0.045",
        facecolor="#FDE0D3",
        edgecolor="#D55E00",
        linewidth=1.15,
    )
    ax.add_patch(target)

    ax.text(
        target_x + 0.61,
        4.19,
        "$t+1$",
        ha="center",
        va="center",
        fontsize=FONT_AXIS,
        fontweight="bold",
    )
    ax.text(
        target_x + 0.61,
        3.90,
        "8 Jul",
        ha="center",
        va="center",
        fontsize=FONT_ANNOTATION,
    )
    ax.text(
        target_x + 0.61,
        4.92,
        "Target field",
        ha="center",
        fontsize=FONT_PANEL,
        fontweight="bold",
    )

    arrow = FancyArrowPatch(
        (8.20, 4.11),
        (9.95, 4.11),
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.25,
        color="0.25",
    )
    ax.add_patch(arrow)

    ax.text(
        9.08,
        4.31,
        "one-day-ahead",
        ha="center",
        va="bottom",
        fontsize=FONT_ANNOTATION,
    )

    split_y = 2.35

    split_segments = [
        (
            0.55,
            5.75,
            "Training: 1998–2014",
            "#DCEAF4",
        ),
        (
            6.30,
            2.10,
            "Validation: 2015–2017",
            "#E8E8E8",
        ),
        (
            8.40,
            2.95,
            "Test: 2018–2020",
            "#FDE0D3",
        ),
    ]

    for x_value, width, label, colour in split_segments:
        rectangle = FancyBboxPatch(
            (x_value, split_y),
            width,
            0.66,
            boxstyle="round,pad=0.025,rounding_size=0.04",
            facecolor=colour,
            edgecolor="0.35",
            linewidth=0.9,
        )
        ax.add_patch(rectangle)
        ax.text(
            x_value + width / 2,
            split_y + 0.33,
            label,
            ha="center",
            va="center",
            fontsize=FONT_AXIS,
        )

    ax.text(
        0.55,
        3.22,
        "Chronological division by target year",
        fontsize=FONT_PANEL,
        fontweight="bold",
    )

    safeguard = FancyBboxPatch(
        (0.55, 0.48),
        10.80,
        1.10,
        boxstyle="round,pad=0.045,rounding_size=0.055",
        facecolor="#F7F7F7",
        edgecolor="0.35",
        linewidth=0.9,
    )
    ax.add_patch(safeguard)

    ax.text(
        0.80,
        1.28,
        "Training-only quantities",
        fontsize=FONT_AXIS,
        fontweight="bold",
    )
    ax.text(
        0.80,
        0.88,
        "Robust-scaler parameters  |  day-of-year climatology  |  p90 threshold",
        fontsize=FONT_ANNOTATION,
        va="center",
    )
    ax.text(
        11.05,
        0.88,
        "No target-day, validation or test values used",
        ha="right",
        va="center",
        fontsize=FONT_ANNOTATION,
        fontweight="bold",
        color="#8B1A1A",
    )

    fig.subplots_adjust(
        left=0.01,
        right=0.99,
        bottom=0.02,
        top=0.98,
    )

    save_figure(
        fig,
        "FIG_S6_sequence_and_leakage_control",
        "supplementary",
    )


# =============================================================================
# 12. OUTPUT MANIFEST AND ZIP
# =============================================================================

def write_manifest() -> None:
    rows = []

    for group_name, directory in [
        ("main", MAIN_DIR),
        ("supplementary", SUPP_DIR),
    ]:
        for pdf_path in sorted(directory.glob("*.pdf")):
            png_path = (
                PNG_MAIN_DIR / f"{pdf_path.stem}.png"
                if group_name == "main"
                else PNG_SUPP_DIR / f"{pdf_path.stem}.png"
            )

            rows.append({
                "group": group_name,
                "figure": pdf_path.stem,
                "pdf": str(pdf_path.relative_to(OUTPUT_ROOT)),
                "png_600dpi": str(png_path.relative_to(OUTPUT_ROOT)),
            })

    manifest = pd.DataFrame(rows)
    manifest.to_csv(
        OUTPUT_ROOT / "figure_manifest.csv",
        index=False,
    )


def write_readme() -> None:
    text = """
Q1 rainfall figure outputs

Folders
-------
main/
    Vector PDFs for the main manuscript.

supplementary/
    Vector PDFs for the supplementary material.

png_600dpi/
    600-dpi PNG copies of every figure.

figure_manifest.csv
    Lists the PDF and PNG file corresponding to every figure.

Quality settings
----------------
- Double-column width: 7.55 inches
- Base font: 10.5 pt
- Axis labels: 10.5 pt
- Tick labels: 9.4 pt
- Panel headings: 11.5 pt
- Legends: 10 pt
- PNG resolution: 600 dpi
- PDF text remains vector/editable
- Cell maps use native ERA5 cells without interpolation
- FC-LSTM and ConvLSTM share one colour scale within each city
""".strip()

    (OUTPUT_ROOT / "README.txt").write_text(
        text,
        encoding="utf-8",
    )


def zip_outputs() -> Path:
    zip_path = ROOT / "Q1_FIGURES_COMPLETE.zip"

    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
    ) as archive:
        for path in sorted(OUTPUT_ROOT.rglob("*")):
            if path.is_file():
                archive.write(
                    path,
                    arcname=str(
                        Path("Q1_FIGURES")
                        / path.relative_to(OUTPUT_ROOT)
                    ),
                )

    return zip_path


# =============================================================================
# 13. RUN
# =============================================================================

if __name__ == "__main__":
    plot_benchmark_skill_heatmap()

    plot_grouped_permutation(
        metric="amount",
        output_stem="FIG3_grouped_permutation_amount_four_city",
        group="main",
    )
    plot_temporal_occlusion(
        metric="amount",
        output_stem="FIG4_temporal_occlusion_amount_four_city",
        group="main",
    )
    plot_mumbai_main_cell_occlusion()
    plot_gradcam_panel(
        statistic="mean",
        output_stem="FIG6_gradcam_mean_four_city",
        group="main",
    )

    plot_grouped_permutation(
        metric="spatial",
        output_stem="FIG_S1_grouped_permutation_spatial_four_city",
        group="supplementary",
    )
    plot_temporal_occlusion(
        metric="spatial",
        output_stem="FIG_S2_temporal_occlusion_spatial_four_city",
        group="supplementary",
    )
    plot_cell_occlusion_panel(
        cities=[
            "Bengaluru",
            "Delhi",
            "Kolkata",
        ],
        metric="amount",
        output_stem=(
            "FIG_S3_cell_occlusion_amount_"
            "Bengaluru_Delhi_Kolkata"
        ),
        group="supplementary",
    )
    plot_cell_occlusion_panel(
        cities=CITY_ORDER,
        metric="spatial",
        output_stem=(
            "FIG_S4_cell_occlusion_spatial_four_city"
        ),
        group="supplementary",
    )
    plot_gradcam_panel(
        statistic="sd",
        output_stem="FIG_S5_gradcam_sd_four_city",
        group="supplementary",
    )
    plot_sequence_schematic()

    write_manifest()
    write_readme()
    zip_path = zip_outputs()

    print("\nAll figures were created successfully.")
    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Download this single ZIP file: {zip_path}")
