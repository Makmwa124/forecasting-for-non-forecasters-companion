"""Forecasting for Non-Forecasters, Chapter 04.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")

train = sales[:"2024-12"]
test = sales["2025-01":]
h = len(test)
print(len(train), "months to learn from,", h, "to test on")

# --- baselines ---
idx = test.index
naive = pd.Series(train.iloc[-1], index=idx)
mean = pd.Series(train.mean(), index=idx)
snaive = pd.Series(train.iloc[-12:].values, index=idx)

slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
drift = pd.Series(train.iloc[-1] + slope * np.arange(1, h + 1),
                  index=idx)

# --- growth ---
last_year = train["2024"].sum()
year_before = train["2023"].sum()
growth = last_year / year_before - 1
print(f"2024 growth: {growth:.1%}")
snaive_growth = snaive * (1 + growth)

# --- table ---
fcs = pd.DataFrame({"actual": test, "naive": naive,
                    "mean": mean, "drift": drift,
                    "snaive": snaive, "snaive+g": snaive_growth})
fcs.index = fcs.index.strftime("%b")
print((fcs / 1000).round(0).astype(int))

# --- score ---
def miss(fc):
    err = fc - test
    total = test.sum()
    return pd.Series({"avg miss $": err.abs().mean(),
                      "miss %": err.abs().sum() / total * 100,
                      "total %": err.sum() / total * 100})

methods = {"naive": naive, "mean": mean, "drift": drift,
           "snaive": snaive, "snaive+g": snaive_growth}
board = pd.DataFrame({k: miss(v) for k, v in methods.items()}).T
print(board.round(1).sort_values("miss %"))
