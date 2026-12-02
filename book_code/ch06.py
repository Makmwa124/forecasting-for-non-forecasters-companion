"""Forecasting for Non-Forecasters, Chapter 06.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import (
    SimpleExpSmoothing, ExponentialSmoothing)
from helpers import wape, bias_pct, backtest

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
train, test = sales[:"2024-12"], sales["2025-01":]

# --- by_hand ---
history = [200, 220, 190, 240, 230, 250]
alpha = 0.3
level = history[0]
for month, actual in enumerate(history, start=1):
    level = alpha * actual + (1 - alpha) * level
    print(f"after month {month}: actual {actual}, "
          f"level {level:.1f}")

# --- ses ---
ses = SimpleExpSmoothing(
    train, initialization_method="estimated").fit()
print("alpha:", round(ses.params["smoothing_level"], 3))
print(ses.forecast(3).round(0))

# --- holt ---
holt = ExponentialSmoothing(train, trend="add").fit()
print("alpha:", round(holt.params["smoothing_level"], 3),
      " beta:", round(holt.params["smoothing_trend"], 3))
print(holt.forecast(3).round(0))

# --- hw ---
hw_add = ExponentialSmoothing(train, trend="add",
                              seasonal="add",
                              seasonal_periods=12).fit()
hw_mul = ExponentialSmoothing(train, trend="add",
                              seasonal="mul",
                              seasonal_periods=12).fit()
hw_damp = ExponentialSmoothing(train, trend="add",
                               damped_trend=True,
                               seasonal="mul",
                               seasonal_periods=12).fit()
for name, m in [("additive", hw_add), ("multiplicative", hw_mul),
                ("damped mult.", hw_damp)]:
    p = m.params
    print(f"{name:15} alpha {p['smoothing_level']:.2f}  "
          f"beta {p['smoothing_trend']:.2f}  "
          f"gamma {p['smoothing_seasonal']:.2f}")

# --- compare ---
snaive = pd.Series(train.iloc[-12:].values, index=test.index)
growth = train["2024"].sum() / train["2023"].sum() - 1
fcs = {"snaive+g": snaive * (1 + growth),
       "SES": ses.forecast(12), "Holt": holt.forecast(12),
       "HW additive": hw_add.forecast(12),
       "HW mult.": hw_mul.forecast(12),
       "HW damped": hw_damp.forecast(12)}
board = pd.DataFrame({k: {"WAPE %": wape(test, f),
                          "Bias %": bias_pct(test, f)}
                      for k, f in fcs.items()}).T
print(board.round(1).sort_values("WAPE %"))

# --- backtest ---
def hw_method(train, h):
    m = ExponentialSmoothing(train, trend="add", seasonal="mul",
                             seasonal_periods=12).fit()
    return m.forecast(h)

def snaive_growth(train, h):
    idx = pd.date_range(train.index[-1], periods=h + 1,
                        freq="MS")[1:]
    g = train.iloc[-12:].sum() / train.iloc[-24:-12].sum()
    return pd.Series(train.iloc[-12:].values[:h] * g, index=idx)

out = {}
for name, f in {"snaive+g": snaive_growth,
                "HW mult.": hw_method}.items():
    bt = backtest(sales, f, "2023-12", h=3)
    steps = bt.groupby("step")[["actual", "forecast"]]
    out[name] = steps.apply(
        lambda d: wape(d["actual"], d["forecast"]))
print(pd.DataFrame(out).round(1))
