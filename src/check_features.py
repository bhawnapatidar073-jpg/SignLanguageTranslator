
import pandas as pd
from pathlib import Path

# __define-ocg__: Verify extracted gesture features.

BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "dataset" / "processed" / "landmarks.csv"

if not CSV_PATH.exists():
    print("CSV file not found!")
    raise SystemExit(1)

df = pd.read_csv(CSV_PATH)

print("=" * 45)
print("FEATURE DATASET VERIFICATION")
print("=" * 45)

print("Total rows:", len(df))
print("Total columns:", len(df.columns))
print("Feature columns:", len(df.columns) - 1)

print("\nGesture-wise image count:")
print(df["label"].value_counts().sort_index())

print("\nMissing values:", df.isnull().sum().sum())

print("\nFirst 5 rows:")
print(df.head())

print("\nVerification completed!")
