# src/preprocess.py

import pandas as pd
from sklearn.model_selection import train_test_split

# Paths (run from ~/greenml_project)
RAW_PATH      = "data/raw/dataset.csv"
TRAIN_PATH    = "data/processed/train.pkl"
VAL_PATH      = "data/processed/val.pkl"
TARGET_COLUMN = "Survived"   # <-- correct target for Titanic

def load_and_clean(path: str) -> pd.DataFrame:
    """Load CSV and perform basic cleaning."""
    df = pd.read_csv(path)
    print("Initial shape:", df.shape)
    # Drop rows missing the target
    df = df.dropna(subset=[TARGET_COLUMN])
    # Optional: fill or drop other missing features
    df = df.dropna()  
    print("After dropping NAs:", df.shape)
    return df

def make_splits(df: pd.DataFrame, target_col: str = TARGET_COLUMN):
    """Split into train and validation sets."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in data!")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=0.2, random_state=42)

if __name__ == "__main__":
    # 1. Load and clean raw data
    print("Loading raw data from", RAW_PATH)
    df = load_and_clean(RAW_PATH)

    # 2. Split into train & val
    X_train, X_val, y_train, y_val = make_splits(df)
    print("Train split:", X_train.shape, y_train.shape)
    print("Val   split:", X_val.shape,   y_val.shape)

    # 3. Save splits to disk
    pd.to_pickle((X_train, y_train), TRAIN_PATH)
    pd.to_pickle((X_val,   y_val),   VAL_PATH)
    print("✅ Preprocessing complete.")
    print("   Train file:", TRAIN_PATH)
    print("   Val   file:", VAL_PATH)

