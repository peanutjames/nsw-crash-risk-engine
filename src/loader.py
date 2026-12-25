import os
import pandas as pd

# Quick file to return pandas dataframe from a file

def load_data(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    lower = filepath.lower()
    if lower.endswith(".csv"):
        return pd.read_csv(filepath, low_memory=False)
    elif lower.endswith((".xlsx", ".xls")) :
        return pd.read_excel(filepath)

    raise ValueError(f"Unsupported file type: {filepath}")
