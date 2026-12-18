from src.cleaner import CATEGORICAL_COLS, FEATURE_COLS, clean_data
from src.loader import load_data

df = clean_data(load_data("data/raw/crash_data.xlsx"))

print("Rows and columns:", df.shape)

print("\nSevere rate by year")
print(df.groupby("Year of crash")["is_severe"].agg(["count", "mean"]))

print("\nMissing values (%)")
print(df[FEATURE_COLS].isna().mean().mul(100).round(2))

# Missing values can also hide as text, such as "Unknown"
for col in CATEGORICAL_COLS:
    print(f"\n--- {col} ({df[col].nunique()} categories) ---")
    print(df[col].value_counts(dropna=False).head(10))