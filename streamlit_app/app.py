import sys
import streamlit as st
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.data_processing import generate_sales_data, clean_sales_data, engineer_features, prepare_model_data
from src.modeling import train_regression_models, evaluate_model, save_model, time_series_forecast
from src.reporting import save_cleaned_dataset, export_forecast, generate_pdf_report, generate_presentation
from src.utils import split_time_series, summarize_dataset

DATA_PATH = BASE_DIR / "dataset" / "generated_sales_data.csv"
CLEANED_PATH = BASE_DIR / "dataset" / "cleaned_sales_data.csv"
MODEL_PATH = BASE_DIR / "models" / "best_sales_model.pkl"
FORECAST_OUTPUT = BASE_DIR / "outputs" / "sales_forecast.csv"
REPORT_PATH = BASE_DIR / "reports" / "project_report.pdf"
PRESENTATION_PATH = BASE_DIR / "presentation" / "project_presentation.pptx"


def load_data():
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = generate_sales_data()
    df.to_csv(DATA_PATH, index=False)
    return df


def main():
    st.set_page_config(page_title="Sales Forecast Dashboard", layout="wide")
    st.title("Sales Forecasting Dashboard")

    df = load_data()
    if "forecast" not in st.session_state:
        st.session_state["forecast"] = None
    if "report" not in st.session_state:
        st.session_state["report"] = False

    st.sidebar.header("Dashboard Controls")
    uploaded_file = st.sidebar.file_uploader("Upload Historical Dataset", type=["csv"])
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, parse_dates=["Date"])

    st.sidebar.markdown("---")
    forecast_months = st.sidebar.selectbox("Forecast Horizon (months)", [3, 6, 12], index=0)
    if st.sidebar.button("Generate Forecast", key="btn_forecast"):
        st.session_state["forecast"] = forecast_months
    if st.sidebar.button("Generate Report", key="btn_report"):
        st.session_state["report"] = True

    if st.sidebar.checkbox("Show internal session state"):
        st.sidebar.write(st.session_state)

    st.header("Dataset Overview")
    st.write(df.head())
    st.write(df.describe(include="all"))
    st.metric("Total Records", len(df))
    st.metric("Unique Products", df["Product_ID"].nunique())
    st.metric("Unique Regions", df["Region"].nunique())

    if st.checkbox("Show raw dataset"):
        st.dataframe(df)

    st.header("Data Preprocessing")
    cleaned = clean_sales_data(df)
    save_cleaned_dataset(cleaned, CLEANED_PATH)
    engineered = engineer_features(cleaned)
    st.write("Missing values after cleaning:")
    st.write(engineered.isna().sum())

    st.subheader("Sales Trend and Seasonality")
    monthly_sales = cleaned.set_index("Date")["Sales"].resample("M").sum()
    weekly_sales = cleaned.set_index("Date")["Sales"].resample("W").sum()
    region_sales = cleaned.groupby("Region")["Sales"].sum().sort_values(ascending=False)
    product_sales = cleaned.groupby("Product_Category")["Sales"].sum().sort_values(ascending=False)

    st.line_chart(monthly_sales)
    st.line_chart(weekly_sales)
    st.bar_chart(region_sales)
    st.bar_chart(product_sales)

    st.subheader("Profit and Marketing")
    st.write(cleaned[["Sales", "Profit", "Discount", "Marketing_Spend"]].describe())

    st.header("Train / Validation / Test Split")
    train, val, test = split_time_series(cleaned, "Date", "Sales")
    st.write(f"Train: {len(train)} records")
    st.write(f"Validation: {len(val)} records")
    st.write(f"Test: {len(test)} records")

    X, y, scaler, feature_names = prepare_model_data(engineered)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    models = train_regression_models(X_train, y_train)
    best_model = models["RandomForest"]
    save_model(best_model, MODEL_PATH)

    st.header("Model Comparison")
    results = {name: evaluate_model(model, X_test, y_test) for name, model in models.items()}
    st.write(results)

    if st.session_state.get("forecast") is not None:
        horizon = st.session_state["forecast"] * 30
        ts = cleaned.set_index("Date")["Sales"].resample("D").sum().fillna(method="ffill")
        hw_fit, forecast = time_series_forecast(ts, periods=horizon)
        forecast_df = forecast.reset_index()
        forecast_df.columns = ["Date", "Forecast_Sales"]
        export_forecast(forecast_df, FORECAST_OUTPUT)
        st.header(f"Sales Forecast for Next {st.session_state['forecast']} Months")
        st.line_chart(forecast_df.set_index("Date")["Forecast_Sales"])
        st.write(forecast_df.tail())
        st.download_button("Download Forecast CSV", forecast_df.to_csv(index=False).encode('utf-8'), file_name="sales_forecast.csv")

    if st.session_state.get("report", False):
        dataset_info = summarize_dataset(cleaned)
        summary = (
            "This project generates a synthetic historical sales dataset, performs preprocessing, feature engineering, "
            "and builds regression and time-series models for sales forecasting. The dashboard delivers insights, "
            "forecast output, and export-ready documentation."
        )
        generate_pdf_report(REPORT_PATH, summary, dataset_info, results)
        slides = [
            ("Introduction", "Sales forecasting project overview and business objectives."),
            ("Dataset", "Generated dataset with 10k+ records and sales transaction features."),
            ("Preprocessing", "Cleaning, outlier removal, and feature engineering."),
            ("Modeling", "Regression and time-series forecasting models."),
            ("Results", "Model performance metrics, forecast output, and business insights."),
        ]
        generate_presentation(PRESENTATION_PATH, "Sales Forecasting Project", slides)
        st.success("Report and presentation generated.")
        with open(REPORT_PATH, "rb") as f:
            st.download_button("Download Project Report", f, file_name="project_report.pdf")
        with open(PRESENTATION_PATH, "rb") as f:
            st.download_button("Download Presentation", f, file_name="project_presentation.pptx")

    st.header("Model Download")
    with open(MODEL_PATH, "rb") as f:
        st.download_button("Download Trained Model", f, file_name="best_sales_model.pkl")


if __name__ == "__main__":
    main()
