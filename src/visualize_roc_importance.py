import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
import warnings
warnings.filterwarnings("ignore")

ROOT    = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"

WHITE  = "#FFFFFF"
RULE   = "#D4D4D4"
MUTED  = "#888888"
DMUTED = "#666666"
INK    = "#1A1A1A"
DARK   = "#3A3A3A"

FC = {
    "instrumentalness": "#C05383",
    "speechiness":      "#9B7858",
    "loudness":         "#D97A2B",
    "energy":           "#E64B3C",
    "danceability":     "#B99B00",
    "valence":          "#5AAA42",
    "tempo":            "#22B8A5",
    "liveness":         "#338DE0",
    "acousticness":     "#7A63B2",
}

FL = {
    "instrumentalness": "Instrumentalness",
    "loudness":         "Loudness",
    "speechiness":      "Speechiness",
    "acousticness":     "Acousticness",
    "energy":           "Energy",
    "danceability":     "Danceability",
    "liveness":         "Liveness",
    "valence":          "Valence",
    "tempo":            "Tempo",
}

AUDIO_FEATURES = [
    "energy","loudness","danceability","valence","tempo",
    "liveness","acousticness","instrumentalness","speechiness",
]

plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         9,
    "axes.titlesize":    10.5,
    "axes.labelsize":    9,
    "xtick.labelsize":   8,
    "ytick.labelsize":   8.5,
    "axes.linewidth":    0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
})

print("Loading data...")
dataset = pd.read_parquet(OUT_DIR / "timeless_labeled.parquet")
imp_df  = pd.read_parquet(OUT_DIR / "timeless_importances.parquet")

df = dataset[AUDIO_FEATURES + ["timeless"]].copy()
df["loudness"] = (df["loudness"] - (-40)) / 40
df["tempo"]    = (df["tempo"] - 40) / 180
for f in AUDIO_FEATURES:
    df[f] = df[f].clip(0, 1)

X = df[AUDIO_FEATURES].values
y = df["timeless"].values

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

print("Fitting RF...")
rf = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=10,
    class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)

probs              = rf.predict_proba(X_te)[:, 1]
fpr, tpr, thresh   = roc_curve(y_te, probs)
auc                = roc_auc_score(y_te, probs)
print(f"  AUC = {auc:.4f}")

youden_idx  = np.argmax(tpr - fpr)
op_fpr      = fpr[youden_idx]
op_tpr      = tpr[youden_idx]
sensitivity = op_tpr
specificity = 1 - op_fpr

imp_df     = imp_df.sort_values("importance", ascending=False).reset_index(drop=True)
feat_ord   = imp_df["feature"].tolist()
imp_vals   = imp_df["importance"].tolist()
top2_share = imp_vals[0] + imp_vals[1]

timeless_means = df[df["timeless"]==1][AUDIO_FEATURES].mean()
faded_means    = df[df["timeless"]==0][AUDIO_FEATURES].mean()

ROC_COLOR = FC["loudness"]

print("Rendering Fig 2...")
FW, FH = 13.8, 7.0
fig = plt.figure(figsize=(FW, FH), facecolor=WHITE)

from matplotlib.gridspec import GridSpec
gs_out = GridSpec(
    2, 1, figure=fig,
    left=0.04, right=0.975,
    top=0.965, bottom=0.08,
    hspace=0.0,
    height_ratios=[0.145, 0.855],
)

hax = fig.add_subplot(gs_out[0])
hax.set_facecolor(WHITE)
hax.axis("off")

hax.text(
    0.5, 0.97,
    "Can Audio Features Alone Predict a Timeless Classic?",
    ha="center", va="top",
    fontsize=19, fontweight="bold", color=INK,
    transform=hax.transAxes,
)
hax.text(
    0.5, 0.50,
    "A Random Forest classifier trained on nine Spotify audio features demonstrates above-chance "
    "discrimination of enduring songs, with predictive signal concentrated in instrumentalness and loudness.",
    ha="center", va="center",
    fontsize=9.2, color=MUTED,
    transform=hax.transAxes,
)
hax.plot([0.02, 0.98], [0.08, 0.08],
         color=RULE, linewidth=0.9,
         transform=hax.transAxes, clip_on=False)

gs_pan = GridSpec(
    1, 2, figure=fig,
    left=0.07, right=0.97,
    top=gs_out[1].get_position(fig).y1 - 0.028,
    bottom=gs_out[1].get_position(fig).y0 + 0.01,
    wspace=0.30,
)

ax_roc = fig.add_subplot(gs_pan[0, 0])
ax_imp = fig.add_subplot(gs_pan[0, 1])

ax_roc.set_facecolor(WHITE)
for sp in ax_roc.spines.values():
    sp.set_visible(False)
for sp in ["bottom", "left"]:
    ax_roc.spines[sp].set_visible(True)
    ax_roc.spines[sp].set_color(RULE)
    ax_roc.spines[sp].set_linewidth(0.8)

# Chance diagonal
ax_roc.plot([0,1],[0,1],
            color=RULE, linewidth=0.85,
            linestyle=(0,(5,4)), zorder=1)
ax_roc.text(0.97, 0.94, "No-skill\nbaseline",
            ha="right", va="top",
            fontsize=7.2, color=MUTED,
            linespacing=1.3,
            transform=ax_roc.transAxes)

ax_roc.fill_between(fpr, tpr, color=ROC_COLOR, alpha=0.07, zorder=2)
ax_roc.plot(fpr, tpr, color=ROC_COLOR, linewidth=2.0, zorder=3,
            label="Random Forest classifier")

ax_roc.scatter([op_fpr],[op_tpr],
               color=ROC_COLOR, s=38, zorder=6,
               edgecolors=WHITE, linewidths=0.8)
ax_roc.annotate(
    f"Max Youden index\nSens. = {sensitivity:.2f},  Spec. = {specificity:.2f}",
    xy=(op_fpr, op_tpr),
    xytext=(op_fpr + 0.42, op_tpr - 0.04),
    fontsize=7.4, color=DMUTED,
    ha="left", va="top", linespacing=1.35,
    arrowprops=dict(arrowstyle="-", color=RULE, lw=0.9,
                    connectionstyle="arc3,rad=-0.15"),
    zorder=7,
)

ax_roc.set_xlim(-0.01, 1.01)
ax_roc.set_ylim(-0.01, 1.01)
ax_roc.set_aspect("equal")
ax_roc.set_xlabel("False Positive Rate  (1 − Specificity)", color=DARK, labelpad=7)
ax_roc.set_ylabel("True Positive Rate  (Sensitivity)",      color=DARK, labelpad=7)
ax_roc.tick_params(colors=MUTED, length=3)
ax_roc.grid(color=RULE, linewidth=0.35, alpha=0.7)
ax_roc.set_axisbelow(True)

stat_lines = [
    ("AUROC",        f"{auc:.3f}"),
    ("vs. chance",   f"+{auc-0.5:.3f}  ({auc/0.5:.2f}×)"),
    ("Sensitivity",  f"{sensitivity:.2f}"),
    ("Specificity",  f"{specificity:.2f}"),
    ("n (test set)", f"≈ {len(y_te):,}"),
]

block_x0 = 0.045
val_x    = 0.330
row_h    = 0.075
top_y    = 0.440

ax_roc.text(block_x0, top_y + row_h*0.55,
            "Model performance statistics",
            ha="left", va="bottom",
            fontsize=7.0, color=MUTED, style="italic",
            transform=ax_roc.transAxes)
ax_roc.plot([block_x0, val_x+0.15],
            [top_y+row_h*0.42, top_y+row_h*0.42],
            color=RULE, linewidth=0.7,
            transform=ax_roc.transAxes, clip_on=False)

for i, (label, value) in enumerate(stat_lines):
    y_row = top_y - i*row_h
    ax_roc.text(block_x0, y_row, label,
                ha="left", va="top",
                fontsize=7.8, color=DMUTED,
                transform=ax_roc.transAxes)
    ax_roc.text(val_x, y_row, value,
                ha="left", va="top",
                fontsize=7.8, color=INK, fontweight="bold",
                transform=ax_roc.transAxes)

bottom_rule_y = top_y - len(stat_lines)*row_h + row_h*0.25
ax_roc.plot([block_x0, val_x+0.15],
            [bottom_rule_y, bottom_rule_y],
            color=RULE, linewidth=0.7,
            transform=ax_roc.transAxes, clip_on=False)

leg = ax_roc.legend(
    handles=[mpatches.Patch(color=ROC_COLOR, alpha=0.75,
                            label="Random Forest (n = 300 trees)")],
    loc="lower right", fontsize=7.5,
    frameon=True, framealpha=0.92,
    edgecolor=RULE, fancybox=False,
    handlelength=1.4, borderpad=0.5)

ax_roc.text(-0.13, 1.04, "A",
            transform=ax_roc.transAxes,
            fontsize=13, color=INK, fontweight="bold", va="top")
ax_roc.set_title("Receiver Operating Characteristic (ROC) Curve",
                 fontsize=10.0, fontweight="normal",
                 color=INK, pad=9, loc="left")

ax_imp.set_facecolor(WHITE)
for sp in ax_imp.spines.values():
    sp.set_visible(False)
ax_imp.spines["bottom"].set_visible(True)
ax_imp.spines["bottom"].set_color(RULE)
ax_imp.spines["bottom"].set_linewidth(0.8)

feat_ord_r = list(reversed(feat_ord))
imp_vals_r = list(reversed(imp_vals))
y_pos = np.arange(len(feat_ord_r))

bar_colors = [
    FC[f] if timeless_means[f] > faded_means[f] else "#7B63AA"
    for f in feat_ord_r
]

bars = ax_imp.barh(
    y_pos, imp_vals_r,
    color=bar_colors,
    height=0.40,
    edgecolor="none",
    zorder=2,
)

for bar, val in zip(bars, imp_vals_r):
    ax_imp.text(
        val + 0.0025,
        bar.get_y() + bar.get_height()/2,
        f"{val:.1%}",
        va="center", ha="left",
        fontsize=7.8, color=MUTED)

ax_imp.set_yticks(y_pos)
ax_imp.set_yticklabels([FL[f] for f in feat_ord_r],
                       fontsize=8.8, color=DARK)

ax_imp.set_xlim(0, max(imp_vals)*1.22)
ax_imp.set_xlabel("Mean decrease in impurity (normalized)",
                  color=DARK, labelpad=7)
ax_imp.xaxis.set_major_formatter(
    mticker.PercentFormatter(xmax=1, decimals=0))
ax_imp.xaxis.set_major_locator(mticker.MultipleLocator(0.05))
ax_imp.tick_params(axis="x", colors=MUTED, length=3)
ax_imp.tick_params(axis="y", length=0)
ax_imp.spines["left"].set_visible(False)
ax_imp.grid(True, axis="x", color=RULE, linewidth=0.35, alpha=0.7)
ax_imp.set_axisbelow(True)

ax_imp.axhline(len(feat_ord_r)-2-0.5,
               color=RULE, linewidth=0.7,
               linestyle=(0,(4,3)), zorder=1)

# Legend
from matplotlib.patches import Patch
leg2 = ax_imp.legend(
    handles=[
        Patch(facecolor=FC["loudness"],  label="Higher in timeless songs"),
        Patch(facecolor="#7B63AA",       label="Higher in faded songs"),
    ],
    loc="lower right", fontsize=8,
    frameon=True, framealpha=1,
    edgecolor=RULE, facecolor=WHITE,
    handlelength=1.0, handleheight=0.9)

ax_imp.text(-0.27, 1.04, "B",
            transform=ax_imp.transAxes,
            fontsize=13, color=INK, fontweight="bold", va="top")
ax_imp.set_title("Random Forest Feature Importances",
                 fontsize=10.0, fontweight="normal",
                 color=INK, pad=9, loc="left")

ax_imp.text(0.98, -0.115,
    f"Top 2 features (instrumentalness + loudness) "
    f"account for {top2_share:.0%} of total importance",
    ha="right", va="top",
    fontsize=7.5, color=MUTED, style="italic",
    transform=ax_imp.transAxes, clip_on=False)

plt.subplots_adjust(top=0.91, bottom=0.13, left=0.10, right=0.97)

out_path = OUT_DIR / "fig2_roc.png"
fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor=WHITE)
plt.close(fig)
print(f"Saved → {out_path}")