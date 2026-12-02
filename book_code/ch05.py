"""Forecasting for Non-Forecasters, Chapter 05.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
train, test = sales[:"2024-12"], sales["2025-01":]

# --- helpers ---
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

# --- helpers2 ---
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

# --- two_fc ---
snaive = pd.Series(train.iloc[-12:].values, index=test.index)
growth = train["2024"].sum() / train["2023"].sum() - 1
snaive_g = snaive * (1 + growth)
slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
drift = pd.Series(train.iloc[-1] + slope * np.arange(1, 13),
                  index=test.index)

rows = {}
for name, fc in {"snaive+g": snaive_g, "drift": drift}.items():
    rows[name] = {"MAE": mae(test, fc), "RMSE": rmse(test, fc),
                  "MAPE %": mape(test, fc),
                  "WAPE %": wape(test, fc),
                  "Bias %": bias_pct(test, fc),
                  "MASE": mase(test, fc, train)}
print(pd.DataFrame(rows).T.round(2))

# --- mape_trap ---
units = pd.read_csv("data/monthly_units_by_sku.csv",
                    parse_dates=["month"], index_col="month")
hamp = units["HAMP-XM"]
print(hamp["2025"].to_string())

# --- mape_trap2 ---
a = hamp["2025"].astype(float)
fc_a = pd.Series(1.0, index=a.index)        # "always 1"
fc_b = hamp["2024"].values.astype(float)    # same month last year
with np.errstate(divide="ignore"):
    print("MAPE A:", mape(a, fc_a), " MAPE B:", mape(a, fc_b))
print("WAPE A:", round(wape(a, fc_a), 1),
      " WAPE B:", round(wape(a, fc_b), 1))

# --- backtest ---
def snaive_growth(train, h):
    idx = pd.date_range(train.index[-1], periods=h + 1,
                        freq="MS")[1:]
    g = train.iloc[-12:].sum() / train.iloc[-24:-12].sum()
    base = train.iloc[-12:].values[:h]
    return pd.Series(base * g, index=idx)

def drift_fc(train, h):
    idx = pd.date_range(train.index[-1], periods=h + 1,
                        freq="MS")[1:]
    slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    return pd.Series(train.iloc[-1] + slope * np.arange(1, h + 1),
                     index=idx)

bt = backtest(sales, snaive_growth, "2023-12", h=3)
n_origins = bt["origin"].nunique()
print(len(bt), "forecasts from", n_origins, "origins")
print(bt.head(4).round(0))

# --- backtest_score ---
results = {}
for name, f in {"snaive+g": snaive_growth,
                "drift": drift_fc}.items():
    bt = backtest(sales, f, "2023-12", h=3)
    steps = bt.groupby("step")[["actual", "forecast"]]
    results[name] = steps.apply(
        lambda d: wape(d["actual"], d["forecast"]))
print(pd.DataFrame(results).round(1))
