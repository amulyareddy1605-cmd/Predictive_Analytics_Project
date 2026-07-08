import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str = None):
    plt.figure(figsize=(12, 10))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap")
    if output_path:
        plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_time_series(df: pd.DataFrame, date_col: str, target_col: str, output_path: str = None):
    plt.figure(figsize=(14, 6))
    plt.plot(df[date_col], df[target_col], marker="o", linestyle="-", alpha=0.7)
    plt.title(f"{target_col} Over Time")
    plt.xlabel("Date")
    plt.ylabel(target_col)
    if output_path:
        plt.savefig(output_path, bbox_inches="tight")
    plt.close()


def plot_actual_vs_predicted(y_true, y_pred, output_path: str = None):
    plt.figure(figsize=(12, 6))
    plt.plot(y_true, label="Actual", marker="o")
    plt.plot(y_pred, label="Predicted", marker="x")
    plt.title("Actual vs Predicted")
    plt.legend()
    if output_path:
        plt.savefig(output_path, bbox_inches="tight")
    plt.close()
