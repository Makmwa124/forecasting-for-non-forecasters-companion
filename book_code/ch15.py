"""Forecasting for Non-Forecasters, Chapter 15.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
from helpers import wape, bias_pct

pd.set_option("display.width", 64)

log = pd.read_csv("data/forecast_log_2025.csv",
                  parse_dates=["month"], index_col="month")
print((log / 1000).round(0).astype(int).head(4))

# --- fva ---
layers = ["naive", "statistical", "final"]
fva = pd.DataFrame({k: {"WAPE %": wape(log["actual"], log[k]),
                        "Bias %": bias_pct(log["actual"], log[k])}
                    for k in layers}).T
print(fva.round(1))

# --- tracking ---
err = log["final"] - log["actual"]
mad = err.abs().expanding().mean()
signal = err.cumsum() / mad
print(signal.round(1).to_string())

# --- tracking_stat ---
err_s = log["statistical"] - log["actual"]
sig_s = err_s.cumsum() / err_s.abs().expanding().mean()
print(sig_s.round(1).iloc[[2, 5, 8, 11]].to_string())
