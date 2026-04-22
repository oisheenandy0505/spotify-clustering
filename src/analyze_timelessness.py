import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                      train_test_split)
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

TRACKS_PATH  = DATA_DIR   / "tracks_features.csv"
MERGED_PATH  = OUTPUT_DIR / "merged.parquet"
LABELED_PATH = OUTPUT_DIR / "timeless_labeled.parquet"
RESULTS_PATH = OUTPUT_DIR / "timeless_results.parquet"
ROC_PATH     = OUTPUT_DIR / "roc_data.parquet"
IMP_PATH     = OUTPUT_DIR / "timeless_importances.parquet"
ARCH_PATH    = OUTPUT_DIR / "archetype_timeless.parquet"

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

CLUSTER_ORDER = [
    "Mainstream pop", "Hip-hop / R&B",
    "Live & energetic", "Melancholic acoustic", "Instrumental",
]

print("Building timeless vs faded dataset...")

merged = pd.read_parquet(MERGED_PATH)

charted = merged.drop_duplicates(subset="id").copy()

charted["year"] = (
    charted["release_date"].str[:4]
    .pipe(pd.to_numeric, errors="coerce")
    .astype("Int64")
)

positive = charted[charted["year"] < 2010].copy()
positive["timeless"] = 1
positive["source"]   = "charted_pre2010"

print("Loading candidates for faded songs...")
all_tracks = pd.read_csv(
    TRACKS_PATH,
    usecols=["id", "release_date"] + AUDIO_FEATURES,
    dtype={"id": "string", "release_date": "string"}
)
all_tracks = all_tracks.dropna(subset=["id"] + AUDIO_FEATURES)
all_tracks["year"] = (
    all_tracks["release_date"].str[:4]
    .pipe(pd.to_numeric, errors="coerce")
    .astype("Int64")
)

all_pre2010 = all_tracks[all_tracks["year"] < 2010].copy()

charted_ids = set(charted["id"].tolist())
negative_pool = all_pre2010[~all_pre2010["id"].isin(charted_ids)].copy()

n_positive = len(positive)
n_sample   = min(n_positive * 3, len(negative_pool))

negative_pool["decade"] = (negative_pool["year"] // 10 * 10).astype("Int64")
positive["decade"]      = (positive["year"] // 10 * 10).astype("Int64")

neg_sampled_parts = []
decade_props = positive["decade"].value_counts(normalize=True)

for decade, prop in decade_props.items():
    pool_decade = negative_pool[negative_pool["decade"] == decade]
    n_needed    = int(prop * n_sample)
    if len(pool_decade) >= n_needed and n_needed > 0:
        neg_sampled_parts.append(
            pool_decade.sample(n_needed, random_state=42)
        )
    elif len(pool_decade) > 0:
        neg_sampled_parts.append(pool_decade)

negative = pd.concat(neg_sampled_parts, ignore_index=True)
negative["timeless"] = 0
negative["source"]   = "never_charted"

cols_needed = ["id"] + AUDIO_FEATURES + ["year", "decade", "timeless", "source"]

pos_df = positive[[c for c in cols_needed if c in positive.columns]].copy()
neg_df = negative[[c for c in cols_needed if c in negative.columns]].copy()

dataset = pd.concat([pos_df, neg_df], ignore_index=True)
dataset = dataset.dropna(subset=AUDIO_FEATURES)

print(
    f"Dataset ready: {len(dataset):,} songs "
    f"({dataset['timeless'].sum():,} timeless / "
    f"{(dataset['timeless'] == 0).sum():,} faded)."
)

dataset.to_parquet(LABELED_PATH, index=False)
print(f"Saved {LABELED_PATH.name}.")

print("Computing class-level audio summary...")

timeless = dataset[dataset["timeless"] == 1]
faded    = dataset[dataset["timeless"] == 0]

eda = pd.DataFrame({
    "Timeless": timeless[AUDIO_FEATURES].mean(),
    "Faded":    faded[AUDIO_FEATURES].mean(),
    "Difference": timeless[AUDIO_FEATURES].mean() - faded[AUDIO_FEATURES].mean(),
}).round(4)
print("Training models...")

X = dataset[AUDIO_FEATURES].values
y = dataset["timeless"].values

scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

lr = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42,
    C=1.0,
)
lr_auc = cross_val_score(
    lr, X_scaled, y,
    cv=cv, scoring="roc_auc"
)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf_auc = cross_val_score(
    rf, X, y,
    cv=cv, scoring="roc_auc"
)

gb = GradientBoostingClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
)
gb_auc = cross_val_score(
    gb, X, y,
    cv=cv, scoring="roc_auc"
)
print(
    "CV AUCs — "
    f"LR: {lr_auc.mean():.4f}, "
    f"RF: {rf_auc.mean():.4f}, "
    f"GB: {gb_auc.mean():.4f}"
)
print("Evaluating best model on holdout set...")

best_name = "Random Forest"
best_auc  = rf_auc.mean()
best_model = rf

print(f"Best model: {best_name}.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42,
)

best_model.fit(X_train, y_train)
y_prob = best_model.predict_proba(X_test)[:, 1]

test_auc = roc_auc_score(y_test, y_prob)
print(f"Holdout AUC: {test_auc:.4f}.")

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_df = pd.DataFrame({
    "fpr": fpr, "tpr": tpr, "threshold": thresholds
})
roc_df.to_parquet(ROC_PATH, index=False)
print(f"Saved {ROC_PATH.name}.")

importances = pd.DataFrame({
    "feature":    AUDIO_FEATURES,
    "importance": best_model.feature_importances_,
}).sort_values("importance", ascending=False)

importances["feature_label"] = (
    importances["feature"]
    .str.replace("_", " ")
    .str.title()
)
importances.to_parquet(IMP_PATH, index=False)
print(f"Saved {IMP_PATH.name}.")

print("Analyzing timeless rates by archetype...")

clustered_path = OUTPUT_DIR / "clustered_tracks.parquet"
if clustered_path.exists():
    clustered = pd.read_parquet(clustered_path)

    if "cluster_name" not in clustered.columns:
        id_map = {
            0: "Live & energetic", 1: "Hip-hop / R&B",
            2: "Melancholic acoustic", 3: "Instrumental",
            4: "Mainstream pop",
        }
        clustered["cluster_name"] = clustered["cluster"].map(id_map)

    dataset_with_clusters = dataset.merge(
        clustered[["id", "cluster_name"]],
        on="id", how="left"
    )

    timeless_by_cluster = (
        dataset_with_clusters
        .groupby("cluster_name")
        .agg(
            total=("timeless", "count"),
            timeless_count=("timeless", "sum"),
        )
        .assign(timeless_rate=lambda d:
                d["timeless_count"] / d["total"])
        .reindex(CLUSTER_ORDER)
        .dropna()
        .reset_index()
    )

    timeless_by_cluster.to_parquet(ARCH_PATH, index=False)
    print(f"Saved {ARCH_PATH.name}.")
else:
    print("Skipped archetype analysis: clustered_tracks.parquet not found.")

results = pd.DataFrame({
    "model": [
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
    ],
    "auc_cv_mean": [lr_auc.mean(), rf_auc.mean(), gb_auc.mean()],
    "auc_cv_std":  [lr_auc.std(),  rf_auc.std(),  gb_auc.std()],
    "auc_holdout": [None, test_auc, None],
    "n_train":     [len(X_train)] * 3,
    "n_test":      [len(X_test)]  * 3,
})
results.to_parquet(RESULTS_PATH, index=False)
print(f"Saved {RESULTS_PATH.name}.")

eda.to_parquet(OUTPUT_DIR / "timeless_eda.parquet")

print("Saved timeless_eda.parquet.")