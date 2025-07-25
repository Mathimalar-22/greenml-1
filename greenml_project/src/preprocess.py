# src/preprocess.py

import pandas as pd
from sklearn.model_selection import train_test_split

# Paths (adjust if you named your CSV differently)
RAW_PATH   = "../data/raw/dataset.csv"
TRAIN_PATH = "../data/processed/train.pkl"
VAL_PATH   = "../data/processed/val.pkl"

def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV and perform basic cleaning."""
    df = pd.read_csv(path)
    # For now, just drop rows with missing values:
    df = df.dropna()
    return df

def make_splits(df: pd.DataFrame, target_col: str = "label"):
    """Split into train and validation sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42)

if __name__ == "__main__":
    # 1. Load and clean raw data
    print("Loading raw data from", RAW_PATH)
    df = load_and_clean(RAW_PATH)
    print(f"Dataset shape after cleaning: {df.shape}")

    # 2. Split into train & val
    X_train, X_val, y_train, y_val = make_splits(df, target_col="label")
    print("Train split:", X_train.shape, y_train.shape)
    print("Val   split:", X_val.shape,   y_val.shape)

    # 3. Save splits to disk
    pd.to_pickle((X_train, y_train), TRAIN_PATH)
    pd.to_pickle((X_val,   y_val),   VAL_PATH)
    print("✅ Preprocessing complete. Splits saved at:")
    print("   ", TRAIN_PATH)
    print("   ", VAL_PATH)
