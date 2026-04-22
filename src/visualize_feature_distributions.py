import warnings
from pathlib import Path

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.stats import gaussian_kde
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    }
)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
LABELED_PATH = OUT_DIR / "timeless_labeled.parquet"
IMP_PATH = OUT_DIR / "timeless_importances.parquet"
FIG_OUT = OUT_DIR / "fig1_sonic_portrait_final.png"

BG = "#FFFFFF"
RULE = "#DDD6CC"
TEXT = "#222222"
MUTED = "#6E6A66"
FADED_GRAY = "#B9B2A9"

FEATURE_COLORS = {
    "instrumentalness": "#C05383",
    "speechiness": "#9B7858",
    "loudness": "#D97A2B",
    "energy": "#E64B3C",
    "danceability": "#B99B00",
    "valence": "#5AAA42",
    "tempo": "#22B8A5",
    "liveness": "#338DE0",
    "acousticness": "#7A63B2",
}

FEATURE_LABELS = {
    "energy": "Energy",
    "loudness": "Loudness",
    "danceability": "Danceability",
    "valence": "Valence",
    "tempo": "Tempo",
    "liveness": "Liveness",
    "acousticness": "Acousticness",
    "instrumentalness": "Instrumentalness",
    "speechiness": "Speechiness",
}

AUDIO_FEATURES = [
    "energy",
    "loudness",
    "danceability",
    "valence",
    "tempo",
    "liveness",
    "acousticness",
    "instrumentalness",
    "speechiness",
]

KDE_BW = 0.055


def cohens_d(a, b):
    pooled = np.sqrt((a.std(ddof=1) ** 2 + b.std(ddof=1) ** 2) / 2)
    return (a.mean() - b.mean()) / pooled if pooled > 0 else 0.0


def effect_label(value):
    magnitude = abs(value)
    if magnitude >= 0.8:
        return "large"
    if magnitude >= 0.5:
        return "med"
    if magnitude >= 0.2:
        return "small"
    return "neg."


def compute_pdp(model, matrix, feature_index, points=120):
    feature_col = matrix[:, feature_index]
    grid = np.linspace(feature_col.min(), feature_col.max(), points)
    pdp = []
    for value in grid:
        matrix_copy = matrix.copy().astype(float)
        matrix_copy[:, feature_index] = value
        pdp.append(model.predict_proba(matrix_copy)[:, 1].mean())
    return grid, np.array(pdp)


print("Loading data...")
dataset = pd.read_parquet(LABELED_PATH)
df = dataset[AUDIO_FEATURES + ["timeless"]].copy()
df["loudness"] = (df["loudness"] - (-40)) / 40
df["tempo"] = (df["tempo"] - 40) / 180
for feature in AUDIO_FEATURES:
    df[feature] = df[feature].clip(0, 1)

timeless_df = df[df["timeless"] == 1]
faded_df = df[df["timeless"] == 0]
n_timeless = len(timeless_df)
n_faded = len(faded_df)

importance_df = pd.read_parquet(IMP_PATH)
importance_map = dict(zip(importance_df["feature"], importance_df["importance"]))

print("Training boundary model...")
X = df[AUDIO_FEATURES].values
y = df["timeless"].values
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf.fit(X_train, y_train)

boundaries = {}
for feature in AUDIO_FEATURES:
    idx = AUDIO_FEATURES.index(feature)
    grid, pdp = compute_pdp(rf, X, idx)
    crossings = np.where(np.diff(np.sign(pdp - 0.5)))[0]
    if len(crossings):
        crossing_idx = crossings[0]
        x_left = grid[crossing_idx]
        x_right = grid[crossing_idx + 1]
        y_left = pdp[crossing_idx]
        y_right = pdp[crossing_idx + 1]
        boundary = x_left + (0.5 - y_left) / (y_right - y_left) * (x_right - x_left)
        boundaries[feature] = float(np.clip(boundary, 0, 1))
    else:
        boundaries[feature] = float(
            (timeless_df[feature].mean() + faded_df[feature].mean()) / 2
        )

cohens = {
    feature: cohens_d(timeless_df[feature].values, faded_df[feature].values)
    for feature in AUDIO_FEATURES
}
ordered_features = sorted(
    AUDIO_FEATURES,
    key=lambda feature: (importance_map.get(feature, 0), abs(cohens[feature])),
    reverse=True,
)

print("Rendering figure...")
fig = plt.figure(figsize=(14.0, 12.0), facecolor=BG)

outer = GridSpec(
    2,
    1,
    figure=fig,
    left=0.05,
    right=0.985,
    top=0.975,
    bottom=0.055,
    hspace=0.0,
    height_ratios=[0.15, 0.85],
)

hax = fig.add_subplot(outer[0])
hax.set_facecolor(BG)
hax.axis("off")
hax.text(
    0.5,
    0.88,
    "Audio Feature Distributions of Timeless vs. Faded Songs",
    ha="center",
    va="top",
    fontsize=22,
    fontweight="bold",
    color=TEXT,
    transform=hax.transAxes,
)
hax.plot([0, 1], [0.58, 0.58], color=RULE, linewidth=1.1, transform=hax.transAxes, clip_on=False)

legend_items = [
    ("fill", FEATURE_COLORS["instrumentalness"], 0.22, None, 0.0, f"Timeless  (n = {n_timeless:,})"),
    ("fill", FADED_GRAY, 0.30, None, 0.0, f"Faded  (n = {n_faded:,})"),
    ("line", TEXT, 1.00, "-", 1.6, "Class mean"),
    ("line", TEXT, 0.70, (0, (5, 3)), 1.6, "Decision boundary"),
    ("fill", TEXT, 0.06, None, 0.0, "Region favoring timeless"),
]

total_width = 0.78
start_x = (1 - total_width) / 2
step = total_width / len(legend_items)
y_mid = 0.23
icon_width = 0.020
icon_height = 0.16
gap = 0.007

for idx, (kind, color, alpha, linestyle, linewidth, label) in enumerate(legend_items):
    x = start_x + idx * step
    if kind == "fill":
        hax.add_patch(
            mpatches.FancyBboxPatch(
                (x, y_mid - icon_height / 2),
                icon_width,
                icon_height,
                boxstyle="round,pad=0.002,rounding_size=0.004",
                facecolor=(*matplotlib.colors.to_rgb(color), alpha),
                edgecolor=RULE,
                linewidth=0.5,
                transform=hax.transAxes,
            )
        )
    else:
        hax.plot(
            [x, x + icon_width],
            [y_mid, y_mid],
            color=color,
            alpha=alpha,
            linewidth=linewidth,
            linestyle=linestyle,
            transform=hax.transAxes,
        )
    hax.text(
        x + icon_width + gap,
        y_mid,
        label,
        ha="left",
        va="center",
        fontsize=9,
        color=TEXT,
        transform=hax.transAxes,
    )

hax.text(
    0.5,
    0.08,
    "d = Cohen’s d effect size   ·   imp = Random Forest feature importance",
    ha="center",
    va="bottom",
    fontsize=8.4,
    color=MUTED,
    transform=hax.transAxes,
)

panels = GridSpec(
    3,
    3,
    figure=fig,
    left=0.075,
    right=0.985,
    top=outer[1].get_position(fig).y1 - 0.020,
    bottom=outer[1].get_position(fig).y0 + 0.015,
    hspace=0.38,
    wspace=0.26,
)
axes = [[fig.add_subplot(panels[row, col]) for col in range(3)] for row in range(3)]

for idx, feature in enumerate(ordered_features):
    row, col = divmod(idx, 3)
    ax = axes[row][col]

    color = FEATURE_COLORS[feature]
    label = FEATURE_LABELS[feature]
    boundary = boundaries[feature]
    d_value = cohens[feature]
    importance = importance_map.get(feature, 0)

    timeless_vals = timeless_df[feature].dropna().values
    faded_vals = faded_df[feature].dropna().values
    timeless_mean = timeless_vals.mean()
    faded_mean = faded_vals.mean()
    diff = timeless_mean - faded_mean

    combined = np.concatenate([timeless_vals, faded_vals])
    x_lo = max(0.0, float(np.percentile(combined, 0.5)) - 0.02)
    x_hi = min(1.0, float(np.percentile(combined, 99.5)) + 0.02)

    if feature == "speechiness":
        x_hi = min(x_hi, float(np.percentile(combined, 95)) + 0.06)
    if feature == "instrumentalness":
        p99 = float(np.percentile(combined, 99))
        if p99 < 0.4:
            x_hi = min(x_hi, p99 + 0.05)

    x_grid = np.linspace(x_lo, x_hi, 500)

    ax.set_facecolor(BG)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_xlim(x_lo, x_hi)
    ax.set_yticks([])
    ax.tick_params(axis="x", bottom=True, length=3, color=RULE, pad=3)
    ticks = np.linspace(x_lo, x_hi, 4)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:.0%}" for v in ticks], color=MUTED, fontsize=8)

    try:
        kde_t = gaussian_kde(timeless_vals, bw_method=KDE_BW)(x_grid)
        kde_f = gaussian_kde(faded_vals, bw_method=KDE_BW)(x_grid)
    except Exception:
        ax.axis("off")
        continue

    peak = max(kde_t.max(), kde_f.max())
    kde_t /= peak
    kde_f /= peak
    y_ceiling = max(kde_t.max(), kde_f.max()) * 1.55
    y_ceiling = max(y_ceiling, 0.60)
    ax.set_ylim(0, y_ceiling)

    right_is_timeless = timeless_mean > faded_mean
    shade_lo = max(boundary, x_lo) if right_is_timeless else x_lo
    shade_hi = x_hi if right_is_timeless else min(boundary, x_hi)
    if shade_hi > shade_lo:
        ax.axvspan(shade_lo, shade_hi, color=TEXT, alpha=0.055, zorder=1, linewidth=0)

    ax.fill_between(x_grid, 0, kde_f, color=FADED_GRAY, alpha=0.30, linewidth=0, zorder=2)
    ax.plot(x_grid, kde_f, color=FADED_GRAY, linewidth=2.0, zorder=3)
    ax.fill_between(x_grid, 0, kde_t, color=color, alpha=0.20, linewidth=0, zorder=4)
    ax.plot(x_grid, kde_t, color=color, linewidth=2.2, zorder=5)

    if x_lo <= boundary <= x_hi:
        ax.axvline(boundary, color=TEXT, linewidth=1.3, linestyle=(0, (5, 3)), alpha=0.65, zorder=6)
    ax.axvline(timeless_mean, color=color, linewidth=1.4, alpha=0.95, zorder=7)
    ax.axvline(faded_mean, color="#A8A199", linewidth=1.2, alpha=0.95, zorder=7)

    ax.set_title(label, fontsize=12, fontweight="bold", color=color, pad=7, loc="left")

    peak_idx = np.argmax(kde_t)
    peak_fraction = (x_grid[peak_idx] - x_lo) / (x_hi - x_lo)
    annotate_right = peak_fraction < 0.55
    text_x = 0.98 if annotate_right else 0.02
    align = "right" if annotate_right else "left"

    ax.text(
        text_x,
        0.965,
        f"d = {abs(d_value):.1f} ({effect_label(d_value)})  ·  imp = {importance:.0%}",
        transform=ax.transAxes,
        ha=align,
        va="top",
        fontsize=7.8,
        color=MUTED,
    )
    ax.text(
        text_x,
        0.86,
        f"Timeless {'+' if diff >= 0 else ''}{diff:.0%}",
        transform=ax.transAxes,
        ha=align,
        va="top",
        fontsize=8.5,
        color=color,
        fontweight="bold",
    )
    ax.text(
        text_x,
        0.775,
        f"T̄ = {timeless_mean:.2f}   F̄ = {faded_mean:.2f}",
        transform=ax.transAxes,
        ha=align,
        va="top",
        fontsize=7.5,
        color=MUTED,
    )

    ax.set_xlabel(label, color=TEXT, labelpad=6, fontsize=8.5)

for row in range(3):
    axes[row][0].set_ylabel("Relative density", color=MUTED, labelpad=10, fontsize=8.5)

plt.savefig(FIG_OUT, dpi=260, bbox_inches="tight", facecolor=BG)
plt.close()
print(f"Saved {FIG_OUT.name}")
