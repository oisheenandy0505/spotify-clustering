import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TRACKS_PATH = DATA_DIR / "tracks_features.csv"
CHARTS_PATH = DATA_DIR / "charts.csv"
OUTPUT_PATH = OUTPUT_DIR / "merged.parquet"

AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo"
]

print("Loading tracks...")

tracks = pd.read_csv(
    TRACKS_PATH,
    usecols=["id", "name", "artists", "release_date"] + AUDIO_FEATURES,
    dtype={
        "id": "string",
        "name": "string",
        "artists": "string",
        "release_date": "string",
    }
)

tracks = tracks.dropna(subset=["id"] + AUDIO_FEATURES)
print(f"Tracks ready: {len(tracks):,} rows")

tracks["year"] = (
    tracks["release_date"]
    .str[:4]
    .pipe(pd.to_numeric, errors="coerce")
    .astype("Int64")
)

tracks["decade"] = (tracks["year"] // 10 * 10).astype("Int64")

print("Loading chart data...")

CHARTS_COLS = ["title", "url", "region", "chart", "rank", "date", "streams"]
CHUNK_SIZE = 500_000

chart_chunks = []

for i, chunk in enumerate(pd.read_csv(
    CHARTS_PATH,
    usecols=CHARTS_COLS,
    dtype={"url": "string", "region": "string"},
    chunksize=CHUNK_SIZE
)):
    chunk = chunk[chunk["chart"].str.strip() == "top200"].copy()
    chunk["id"] = chunk["url"].str.split("/").str[-1].astype("string")
    chunk = chunk.drop(columns=["url", "chart"])
    chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
    chunk["streams"] = pd.to_numeric(chunk["streams"], errors="coerce")
    chunk = chunk.dropna(subset=["id", "date"])

    chart_chunks.append(chunk)

charts = pd.concat(chart_chunks, ignore_index=True)
del chart_chunks

print(f"Charts ready: {len(charts):,} rows")

print("Deduplicating chart entries...")

charts_deduped = (
    charts
    .groupby(["id", "region"], as_index=False)
    .agg(
        best_rank=("rank", "min"),
        chart_appearances=("rank", "count"),
        total_streams=("streams", "sum"),
        first_charted=("date", "min"),
        last_charted=("date", "max"),
    )
)

print(f"Deduplicated chart rows: {len(charts_deduped):,}")
del charts

print("Joining tracks and charts...")

merged = tracks.merge(charts_deduped, on="id", how="inner")
del charts_deduped, tracks

print("Running final checks...")

null_counts = merged[AUDIO_FEATURES].isnull().sum()
if null_counts.sum() > 0:
    print("Found missing audio values. Dropping affected rows.")
    merged = merged.dropna(subset=AUDIO_FEATURES)

for col in ["danceability", "energy", "speechiness",
            "acousticness", "instrumentalness", "liveness", "valence"]:
    out_of_range = ((merged[col] < 0) | (merged[col] > 1)).sum()
    if out_of_range > 0:
        print(f"Warning: {col} has {out_of_range} values outside [0, 1].")

print("Saving merged dataset...")

merged.to_parquet(OUTPUT_PATH, index=False, engine="pyarrow")

file_size_mb = OUTPUT_PATH.stat().st_size / 1024 / 1024
print(
    f"Saved {OUTPUT_PATH.name}: {len(merged):,} rows, "
    f"{merged['region'].nunique():,} regions ({file_size_mb:.1f} MB)."
)