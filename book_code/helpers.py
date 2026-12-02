import numpy as np
import pandas as pd


def mae(actual, fc):
    return np.mean(np.abs(actual - fc))


def rmse(actual, fc):
    return np.sqrt(np.mean((actual - fc) ** 2))


def mape(actual, fc):
    return np.mean(np.abs(actual - fc) / np.abs(actual)) * 100


def wape(actual, fc):
    total_miss = np.sum(np.abs(actual - fc))
    return total_miss / np.sum(np.abs(actual)) * 100


def bias_pct(actual, fc):
    # positive = forecast too high, negative = too low
    return (np.sum(fc) - np.sum(actual)) / np.sum(actual) * 100


def mase(actual, fc, train, m=12):
    # scale: in-sample MAE of the seasonal naive forecast
    scale = np.mean(np.abs(train.values[m:] - train.values[:-m]))
    return mae(actual, fc) / scale


def score(actual, fc):
    return {"MAE": mae(actual, fc), "WAPE %": wape(actual, fc),
            "Bias %": bias_pct(actual, fc)}


def backtest(series, method, first_origin, h=3):
    """Rolling-origin test: refit at every month from
    first_origin on and keep the next h forecasts."""
    rows = []
    origins = series.loc[first_origin:].index[:-1]
    for origin in origins:
        train = series.loc[:origin]
        fc = method(train, h)
        actual = series.reindex(fc.index)
        for step, (when, f) in enumerate(fc.items(), start=1):
            if pd.notna(actual[when]):
                rows.append({"origin": origin, "month": when,
                             "step": step, "actual": actual[when],
                             "forecast": f})
    return pd.DataFrame(rows)
