"""Forecasting for Non-Forecasters, Chapter 03.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np

pd.set_option("display.width", 64)
pd.set_option("display.max_columns", 8)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
print(sales.tail(3))

# --- yearly ---
yearly = sales.groupby(sales.index.year).sum()
summary = pd.DataFrame({"revenue": yearly,
                        "growth_pct": yearly.pct_change() * 100})
print(summary.round(1))

# --- grid ---
grid = sales.to_frame()
grid["year"] = grid.index.year
grid["mon"] = grid.index.month
table = grid.pivot_table(index="mon", columns="year",
                         values="revenue") / 1000
print(table.round(0).astype(int))

# --- index ---
share = table / table.mean()
seasonal_index = share.mean(axis=1).round(3)
print(seasonal_index.to_string())

# --- stl ---
from statsmodels.tsa.seasonal import STL

stl = STL(sales, period=12, robust=True).fit()
parts = pd.DataFrame({"trend": stl.trend,
                      "seasonal": stl.seasonal,
                      "remainder": stl.resid}).round(0)
print(parts.loc["2025"].astype(int).head(6))

# --- strength ---
r_var = np.var(stl.resid)
trend_str = 1 - r_var / np.var(stl.trend + stl.resid)
seas_str = 1 - r_var / np.var(stl.seasonal + stl.resid)
print(f"Trend strength:    {max(0, trend_str):.2f}")
print(f"Seasonal strength: {max(0, seas_str):.2f}")

# --- biggest_resid ---
r = stl.resid.round(0).astype(int)
biggest = r.abs().sort_values(ascending=False).head(4).index
print(r[biggest].to_string())
