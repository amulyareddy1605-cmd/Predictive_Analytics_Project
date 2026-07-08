import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_sales_data(n_records: int = 12000, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)
    product_ids = [f"P{str(i).zfill(4)}" for i in range(1, 101)]
    categories = ["Electronics", "Furniture", "Office Supplies", "Clothing", "Food"]
    products = [
        "Laptop", "Desktop", "Chair", "Desk", "Printer", "Shirt", "Shoes", "Coffee", "Headphones",
        "Smartphone", "Monitor", "Table", "Notebook", "Backpack", "Blender", "Camera", "Watch",
        "Keyboard", "Mouse", "Pen", "Speaker"
    ]
    regions = ["North", "South", "East", "West"]
    cities = ["New York", "Chicago", "Los Angeles", "Houston", "Phoenix", "Philadelphia", "San Antonio", "San Diego"]
    weather_conditions = ["Sunny", "Cloudy", "Rainy", "Snowy", "Windy"]

    start_date = pd.to_datetime("2018-01-01")
    end_date = pd.to_datetime("2024-03-31")
    dates = pd.date_range(start=start_date, end=end_date, periods=n_records)

    df = pd.DataFrame({
        "Transaction_ID": [f"T{str(i).zfill(6)}" for i in range(1, n_records + 1)],
        "Date": dates,
        "Product_ID": np.random.choice(product_ids, size=n_records),
        "Product_Category": np.random.choice(categories, size=n_records),
        "Product_Name": np.random.choice(products, size=n_records),
        "Customer_ID": [f"C{str(i).zfill(6)}" for i in np.random.randint(1, 5000, size=n_records)],
        "Region": np.random.choice(regions, size=n_records),
        "City": np.random.choice(cities, size=n_records),
        "Quantity": np.random.randint(1, 10, size=n_records),
        "Unit_Price": np.round(np.random.uniform(5.0, 1200.0, size=n_records), 2),
        "Discount": np.round(np.random.choice([0.0, 0.05, 0.1, 0.15, 0.2], size=n_records, p=[0.5, 0.2, 0.15, 0.1, 0.05]), 2),
        "Marketing_Spend": np.round(np.random.uniform(0, 250, size=n_records), 2),
        "Weather_Condition": np.random.choice(weather_conditions, size=n_records),
    })

    df["Sales"] = np.round(df["Quantity"] * df["Unit_Price"] * (1 - df["Discount"]), 2)
    df["Profit"] = np.round(df["Sales"] * np.random.uniform(0.05, 0.35, size=n_records), 2)
    df["Holiday"] = np.where(df["Date"].dt.month.isin([1, 2, 12]), 1, 0)
    df["Day_of_Week"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Year"] = df["Date"].dt.year

    return df


def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])

    numeric_cols = ["Quantity", "Unit_Price", "Discount", "Marketing_Spend", "Sales", "Profit"]
    for col in numeric_cols:
        if col in df.columns:
            median_value = df[col].median()
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(median_value)

    df = df[df["Quantity"] > 0]

    for col in ["Sales", "Profit", "Unit_Price", "Marketing_Spend"]:
        if col in df.columns:
            low, high = df[col].quantile([0.01, 0.99])
            df = df[(df[col] >= low) & (df[col] <= high)]

    df["Day_of_Week"] = df["Date"].dt.day_name()
    df["Month"] = df["Date"].dt.month
    df["Quarter"] = df["Date"].dt.quarter
    df["Year"] = df["Date"].dt.year

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.sort_values(by="Date", inplace=True)
    df["Sales_Lag_1"] = df["Sales"].shift(1)
    df["Sales_Lag_7"] = df["Sales"].shift(7)
    df["Sales_Rolling_7"] = df["Sales"].rolling(window=7, min_periods=1).mean()
    df["Sales_Rolling_30"] = df["Sales"].rolling(window=30, min_periods=1).mean()
    df["Sales_Change"] = df["Sales"].pct_change().fillna(0)
    df["Is_Weekend"] = df["Day_of_Week"].isin(["Saturday", "Sunday"]).astype(int)
    df["Is_Holiday_Season"] = df["Month"].isin([11, 12, 1, 2]).astype(int)
    df["Quarter_Start"] = df["Month"].isin([1, 4, 7, 10]).astype(int)

    for col in ["Sales_Lag_1", "Sales_Lag_7"]:
        df[col].fillna(df["Sales"].mean(), inplace=True)

    categorical_cols = ["Product_Category", "Region", "City", "Day_of_Week", "Weather_Condition"]
    df = pd.get_dummies(df, columns=[col for col in categorical_cols if col in df.columns], drop_first=True)

    return df


def prepare_model_data(df: pd.DataFrame, target: str = "Sales") -> tuple:
    features = df.drop(columns=["Transaction_ID", "Date", "Product_ID", "Product_Name", "Customer_ID", "Sales"])
    features = features.select_dtypes(include=["number"])
    target_series = df[target]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    feature_names = features.columns.tolist()
    return scaled_features, target_series.values, scaler, feature_names
