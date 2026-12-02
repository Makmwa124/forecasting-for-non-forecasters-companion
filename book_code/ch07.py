"""Forecasting for Non-Forecasters, Chapter 07.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
from helpers import wape, bias_pct

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
train, test = sales[:"2024-12"], sales["2025-01":]

# --- check ---
t_train = np.arange(1, 49)
t_test = np.arange(49, 61)
slope, intercept = np.polyfit(t_train, train.values, 1)
trend_train = intercept + slope * t_train
trend_test = intercept + slope * t_test

ratio = train / trend_train
avg = ratio.groupby(ratio.index.month).mean()
index = avg / avg.mean()

fc = trend_test * index.values
print(f"slope per month: {slope:,.0f}")
print(f"Jan index: {index[1]:.3f}  Mar: {index[3]:.3f}")
print(f"Jan 2025 forecast: {fc[0]:,.0f}")
print(f"WAPE {wape(test, fc):.1f}%")
print(f"Bias {bias_pct(test, fc):.1f}%")
