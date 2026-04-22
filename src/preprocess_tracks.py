import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

INPUT_PATH  = OUTPUT_DIR / "merged.parquet"
OUTPUT_PATH = OUTPUT_DIR / "preprocessed.parquet"
SCALER_PATH = OUTPUT_DIR / "scaler_means_stds.csv"

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

print("Loading merged dataset...")
df = pd.read_parquet(INPUT_PATH)
print(f"Loaded {len(df):,} rows.")

print("Keeping one row per track...")
tracks_unique = df.drop_duplicates(subset="id").copy()
print(f"Unique tracks: {len(tracks_unique):,}.")

print("Filtering to 1960–2021...")
tracks_unique = tracks_unique[
    (tracks_unique["year"] >= 1960) &
    (tracks_unique["year"] <= 2021)
].copy()
print(f"Tracks after year filter: {len(tracks_unique):,}.")

print("Clipping outliers...")

tracks_unique["loudness"] = tracks_unique["loudness"].clip(-40, 0)
tracks_unique["tempo"] = tracks_unique["tempo"].clip(40, 220)
for col in ["danceability", "energy", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence"]:
    tracks_unique[col] = tracks_unique[col].clip(0, 1)

print("Outlier clipping complete.")

print("Scaling audio features...")

scaler = StandardScaler()
scaled_values = scaler.fit_transform(tracks_unique[AUDIO_FEATURES])

scaled_cols = [f"{f}_scaled" for f in AUDIO_FEATURES]
tracks_unique[scaled_cols] = scaled_values

scaler_stats = pd.DataFrame({
    "feature": AUDIO_FEATURES,
    "mean": scaler.mean_,
    "std": scaler.scale_
})
scaler_stats.to_csv(SCALER_PATH, index=False)
print(f"Saved scaler stats to {SCALER_PATH.name}.")

print("Saving preprocessed dataset...")
tracks_unique.to_parquet(OUTPUT_PATH, index=False, engine="pyarrow")
file_size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
print(
    f"Saved {OUTPUT_PATH.name}: {len(tracks_unique):,} rows "
    f"({file_size_mb:.1f} MB)."
)