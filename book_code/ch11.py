"""Forecasting for Non-Forecasters, Chapter 11.
Run from the top level of the companion folder."""
# --- setup ---
import warnings
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from helpers import wape

warnings.filterwarnings("ignore")
pd.set_option("display.width", 64)
pd.set_option("display.max_columns", 8)

units = pd.read_csv("data/monthly_units_by_sku.csv",
                    parse_dates=["month"], index_col="month")
units = units.asfreq("MS")
daily = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
daily = daily.drop_duplicates()
print(units.shape)

# --- abc ---
rev25 = (daily[daily["date"].dt.year == 2025]
         .groupby("sku")["revenue"].sum()
         .sort_values(ascending=False))
abc = rev25.to_frame("rev_2025")
abc["cum_share"] = abc["rev_2025"].cumsum() / rev25.sum()
abc["class"] = np.select([abc["cum_share"] <= 0.80,
                          abc["cum_share"] <= 0.95],
                         ["A", "B"], default="C")
abc["rev_2025"] = (abc["rev_2025"] / 1000).round(0)  # $k
print(abc.round(2))

# --- cov ---
recent = units.loc["2023":"2025"].drop(columns="CBC-2L")
cov = (recent.std() / recent.mean()).round(2)
print(cov.sort_values().to_string())

# --- loop ---
train = units.loc[:"2024-12"]
test = units.loc["2025"]
rows = []
for sku in units.columns.drop("CBC-2L"):
    y_tr, y_te = train[sku].astype(float), test[sku]
    sn = y_tr.iloc[-12:].values
    g = y_tr.iloc[-12:].sum() / y_tr.iloc[-24:-12].sum()
    hw = ExponentialSmoothing(y_tr, trend="add",
                              damped_trend=True,
                              seasonal="add",
                              seasonal_periods=12).fit()
    rows.append({"sku": sku,
                 "snaive": wape(y_te, sn),
                 "snaive+g": wape(y_te, sn * g),
                 "HW damped": wape(y_te, hw.forecast(12))})
board = pd.DataFrame(rows).set_index("sku").round(1)
board["best"] = board.idxmin(axis=1)
print(board)

# --- hamper ---
hamp = units["HAMP-XM"]
season = hamp[hamp.index.month.isin([11, 12])]
print(season.groupby(season.index.year).sum().to_string())

# --- hamper_fc ---
by_year = season.groupby(season.index.year).sum()
growth = (by_year.iloc[-1] / by_year.iloc[0]) ** (1 / 4) - 1
print(f"Average growth per season: {growth:.1%}")
fc_2026 = by_year.iloc[-1] * (1 + growth)
print(f"2026 season forecast: {fc_2026:.0f}")

# --- topdown ---
total_26 = 3.61e6        # P50 total from Chapter 10
share = rev25 / rev25.sum()
top_down = (share * total_26 / 1000).round(0)
print(top_down.head(4).to_string())
