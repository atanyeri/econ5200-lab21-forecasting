"""Score time series forecasters by expanding-window backtest and MASE (ECON 5200 Lab 21).

A forecaster is a function forecast_fn(train, horizon) that returns horizon forecasts. Each is
scored at many forecast origins, trained only on the past. MASE scales its errors by the seasonal
naive forecast's in-sample errors: below 1, they are smaller.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


def compute_mase(actual, forecast, insample, m: int = 1) -> float:
    """MAE of the forecast, divided by the in-sample MAE of the seasonal naive forecast with period m."""
    actual, forecast, insample = np.asarray(actual), np.asarray(forecast), np.asarray(insample)
    scale = np.mean(np.abs(insample[m:] - insample[:-m]))
    return np.mean(np.abs(actual - forecast)) / scale


def seasonal_naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Each of the last 12 months of train, repeated until there are horizon forecasts."""
    return np.resize(train.to_numpy()[-12:], horizon)


def sarima_forecaster(order=(2, 1, 1), seasonal_order=(1, 1, 1, 12)):
    """A forecaster that fits a SARIMA with these orders to train and forecasts horizon points."""
    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
        return model.fit(disp=False).forecast(horizon).to_numpy()
    return forecast


# Paste your backtest_expanding_window function from Write it yourself below this line, unchanged.
def backtest_expanding_window(series, forecast_fn, min_train, horizon=12, step=12, m=12):
    """Score forecast_fn at every origin of an expanding window. One row per origin."""
    rows = []
    for origin in range(min_train, len(series) - horizon + 1, step):
        train = series.iloc[:origin]  # everything before the origin, with dates
        actual = series.iloc[origin:origin + horizon] # the horizon points it is scored on
        forecast = forecast_fn(train, horizon)
        rows.append({
            'train_end': train.index[-1],
            'n_train': len(train),
            'mae': np.mean(np.abs(actual.to_numpy() - np.asarray(forecast))),
            'mase': compute_mase(actual, forecast, train, m),
        })
    return pd.DataFrame(rows)
