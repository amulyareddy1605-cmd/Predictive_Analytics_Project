import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def split_time_series(df: pd.DataFrame, date_col: str, target_col: str, train_size: float = 0.7, val_size: float = 0.15):
    df = df.sort_values(date_col).copy()
    n = len(df)
    train_end = int(n * train_size)
    val_end = int(n * (train_size + val_size))
    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]
    return train, val, test


def summarize_dataset(df: pd.DataFrame) -> dict:
    return {
        "Total Records": len(df),
        "Start Date": df["Date"].min(),
        "End Date": df["Date"].max(),
        "Total Products": df["Product_ID"].nunique(),
        "Total Regions": df["Region"].nunique(),
    }
