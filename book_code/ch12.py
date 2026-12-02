"""Forecasting for Non-Forecasters, Chapter 12.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np

pd.set_option("display.width", 64)

daily = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
daily = daily.drop_duplicates()
units = pd.read_csv("data/monthly_units_by_sku.csv",
                    parse_dates=["month"], index_col="month")

cb = daily[daily["sku"] == "CBC-2L"].set_index("date")["units"]
cb = cb.reindex(pd.date_range("2025-09-01", "2025-12-28"),
                fill_value=0)
weekly = cb.resample("W-MON", label="left", closed="left").sum()
print(weekly.to_string())

# --- analogue ---
syr = units["SYR-750"].loc["2023":"2025"]
idx = syr.groupby(syr.index.month).mean()
idx = idx / idx.mean()
print(idx.round(2).to_string())

# --- run_rate ---
recent = weekly.iloc[-5:-1]   # four full weeks before Christmas
per_week = recent.mean()
nov_dec_idx = (idx[11] + idx[12]) / 2
base_week = per_week / nov_dec_idx
print(f"Recent weeks average:    {per_week:.0f} units")
print(f"Seasonally adjusted rate: {base_week:.0f} units a week")

# --- fc_2026 ---
days_2026 = pd.date_range("2026-01-01", "2026-12-31")
days_per_month = pd.Series(days_2026.month).value_counts()
weeks_in_month = (days_per_month / 7).sort_index()
fc = (base_week * idx * weeks_in_month).round(0).astype(int)
fc.index = pd.date_range("2026-01-01", periods=12,
                         freq="MS").strftime("%b")
print(fc.to_string())
print("Total 2026:", fc.sum())

# --- scenarios ---
low, high = 0.7, 1.3
print(f"Low  {fc.sum() * low:,.0f}   "
      f"Mid {fc.sum():,.0f}   High {fc.sum() * high:,.0f}")
