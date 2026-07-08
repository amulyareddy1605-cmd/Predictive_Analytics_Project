import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import joblib


def train_regression_models(X_train, y_train):
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=50, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=50, random_state=42)
    }
    for name, model in models.items():
        model.fit(X_train, y_train)
        models[name] = model
    return models


def evaluate_model(model, X, y):
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)
    mse = mean_squared_error(y, predictions)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y - predictions) / np.where(y == 0, 1, y))) * 100
    r2 = r2_score(y, predictions)
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2
    }


def time_series_forecast(ts, periods=90):
    model = ExponentialSmoothing(ts, seasonal="add", trend="add", seasonal_periods=30)
    fit = model.fit()
    forecast = fit.forecast(periods)
    return fit, forecast


def sarima_forecast(ts, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), periods=90):
    model = SARIMAX(ts, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    fit = model.fit(disp=False)
    forecast = fit.get_forecast(steps=periods)
    return fit, forecast


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
