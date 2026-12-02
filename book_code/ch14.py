"""Forecasting for Non-Forecasters, Chapter 14.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
idx = pd.date_range("2021-01-01", "2026-12-01", freq="MS")
X = sales.reindex(idx)
X["t"] = np.arange(len(X))
X["mon"] = X.index.month
nxt = X.index + pd.offsets.MonthBegin(1)
X["weekdays"] = [np.busday_count(a.date(), b.date())
                 for a, b in zip(X.index, nxt)]
model = smf.ols("np.log(revenue) ~ t + C(mon) + weekdays",
                data=X.loc[:"2025-12"]).fit()
print(X.loc["2025", "weekdays"].sum(), "weekdays in 2025,",
      X.loc["2026", "weekdays"].sum(), "in 2026")

# --- bridge ---
b_t = model.params["t"]
b_w = model.params["weekdays"]
actual_25 = X.loc["2025", "revenue"].sum()
fitted_25 = np.exp(model.predict(X.loc["2025"]))
grown = fitted_25 * np.exp(12 * b_t)
wd = X["weekdays"]
dw = wd.loc["2026"].values - wd.loc["2025"].values
with_days = grown * np.exp(b_w * dw)
p50 = with_days.sum() * 1.019    # backtest median, Ch. 10

steps = pd.Series({
    "2025 actual": actual_25,
    "Remove 2025 luck": fitted_25.sum() - actual_25,
    "Underlying growth": grown.sum() - fitted_25.sum(),
    "Weekday changes": with_days.sum() - grown.sum(),
    "Bias correction": p50 - with_days.sum(),
    "2026 forecast": p50})
print((steps / 1000).round(0).astype(int).to_string())
