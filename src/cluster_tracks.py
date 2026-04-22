import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import umap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

INPUT_PATH        = OUTPUT_DIR / "preprocessed.parquet"
MERGED_PATH       = OUTPUT_DIR / "merged.parquet"
CLUSTERED_PATH    = OUTPUT_DIR / "clustered_tracks.parquet"
FULL_LABELED_PATH = OUTPUT_DIR / "full_labeled.parquet"
ELBOW_PLOT_PATH   = OUTPUT_DIR / "elbow_silhouette.png"

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]
SCALED_FEATURES = [f"{f}_scaled" for f in AUDIO_FEATURES]

print("Loading preprocessed.parquet...")
df = pd.read_parquet(INPUT_PATH)
print(f"Loaded {len(df):,} tracks.")

X = df[SCALED_FEATURES].values

print("Evaluating cluster counts (k=2 to 10)...")

inertias = []
silhouettes = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil = silhouette_score(X, labels, sample_size=min(len(X), 5000), random_state=42)
    silhouettes.append(sil)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(list(k_range), inertias, "o-", color="#534AB7")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia")
ax1.set_title("Elbow method")
ax1.set_xticks(list(k_range))

ax2.plot(list(k_range), silhouettes, "o-", color="#1D9E75")
ax2.set_xlabel("Number of clusters (k)")
ax2.set_ylabel("Silhouette score")
ax2.set_title("Silhouette score")
ax2.set_xticks(list(k_range))

plt.tight_layout()
plt.savefig(ELBOW_PLOT_PATH, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {ELBOW_PLOT_PATH.name}.")

best_k = k_range[silhouettes.index(max(silhouettes))]
print(f"Best silhouette suggests k={best_k}.")
K = 5

print(f"Running final clustering with k={K}...")

km_final = KMeans(n_clusters=K, random_state=42, n_init=20)
df["cluster"] = km_final.fit_predict(X)

print("Clustering complete.")

cluster_names = {
    0: "Live & energetic",
    1: "Hip-hop / R&B",
    2: "Melancholic acoustic",
    3: "Instrumental",
    4: "Mainstream pop",
}
default_names = {i: f"Cluster {i}" for i in range(K)}
default_names.update(cluster_names)
df["cluster_name"] = df["cluster"].map(default_names)

print("Building UMAP embedding...")

reducer = umap.UMAP(
    n_components=2,
    n_neighbors=30,
    min_dist=0.1,
    metric="euclidean",
    random_state=42
)
embedding = reducer.fit_transform(X)

df["umap_x"] = embedding[:, 0]
df["umap_y"] = embedding[:, 1]

print("UMAP embedding complete.")

print("Saving clustered tracks...")
df.to_parquet(CLUSTERED_PATH, index=False, engine="pyarrow")
print(f"Saved {CLUSTERED_PATH.name} with {len(df):,} rows.")

print("Joining labels back to region-level data...")
merged = pd.read_parquet(MERGED_PATH)

label_cols = ["id", "cluster", "cluster_name", "umap_x", "umap_y"]
full_labeled = merged.merge(df[label_cols], on="id", how="inner")

full_labeled.to_parquet(FULL_LABELED_PATH, index=False, engine="pyarrow")
print(f"Saved {FULL_LABELED_PATH.name}.")

print("Saving diagnostic UMAP plot...")

CLUSTER_COLORS = [
    "#534AB7", "#1D9E75", "#D85A30", "#D4537E",
    "#BA7517", "#185FA5", "#639922", "#E24B4A", "#888780"
]

fig, ax = plt.subplots(figsize=(10, 8))
for c in sorted(df["cluster"].unique()):
    mask = df["cluster"] == c
    ax.scatter(
        df.loc[mask, "umap_x"],
        df.loc[mask, "umap_y"],
        c=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
        label=default_names[c],
        s=8,
        alpha=0.6
    )

ax.set_xlabel("UMAP dimension 1")
ax.set_ylabel("UMAP dimension 2")
ax.set_title(f"UMAP projection of {len(df):,} tracks — {K} sonic archetypes")
ax.legend(markerscale=3, framealpha=0.9)
plt.tight_layout()

diag_path = OUTPUT_DIR / "umap_diagnostic.png"
plt.savefig(diag_path, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved {diag_path.name}.")