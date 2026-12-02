"""Forecasting for Non-Forecasters, Chapter 10.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from helpers import wape

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
train, test = sales[:"2024-12"], sales["2025-01":]

# --- ets ---
ets = ETSModel(train, error="add", trend="add",
               seasonal="add",
               seasonal_periods=12).fit(disp=False)
pred = ets.get_prediction(start="2025-01-01", end="2025-12-01")
band = pred.summary_frame(alpha=0.2)       # 80% interval
band = band[["mean", "pi_lower", "pi_upper"]]
band["actual"] = test
print((band / 1000).round(0).astype(int).head(4))

# --- coverage ---
inside = band["actual"].between(band["pi_lower"],
                                band["pi_upper"])
print("Inside the 80% band:", inside.sum(), "of", len(band))
width = (band["pi_upper"] - band["pi_lower"]) / band["mean"]
print(f"Average band width: {width.mean():.0%} of the forecast")

# --- reg_band ---
def add_features(frame):
    out = frame.copy()
    out["t"] = np.arange(len(out))
    out["mon"] = out.index.month
    nxt = out.index + pd.offsets.MonthBegin(1)
    out["weekdays"] = [np.busday_count(a.date(), b.date())
                       for a, b in zip(out.index, nxt)]
    return out

full_idx = pd.date_range("2021-01-01", "2026-12-01", freq="MS")
X = add_features(sales.reindex(full_idx).to_frame("revenue"))
fit_train = smf.ols("np.log(revenue) ~ t + C(mon) + weekdays",
                    data=X.loc[:"2024-12"]).fit()
p = fit_train.get_prediction(X.loc["2025"])
p = p.summary_frame(alpha=0.2)
lo = np.exp(p["obs_ci_lower"].values)
hi = np.exp(p["obs_ci_upper"].values)
inside = (test.values >= lo) & (test.values <= hi)
print("Inside the 80% band:", inside.sum(), "of 12")
width = (hi - lo) / np.exp(p["mean"].values)
print(f"Average band width: {width.mean():.0%} of the forecast")

# --- empirical ---
def reg_method(train_s, h):
    frame = add_features(train_s.reindex(
        pd.date_range(train_s.index[0], periods=len(train_s) + h,
                      freq="MS")).to_frame("revenue"))
    m = smf.ols("np.log(revenue) ~ t + C(mon) + weekdays",
                data=frame.iloc[:len(train_s)]).fit()
    return np.exp(m.predict(frame.iloc[len(train_s):]))

from helpers import backtest
bt = backtest(sales, reg_method, "2023-12", h=12)
bt["ratio"] = bt["actual"] / bt["forecast"]
q = bt["ratio"].quantile([0.1, 0.5, 0.9]).round(3)
print(len(bt), "forecasts, 1 to 12 months ahead")
print(q.to_string())

# --- final ---
model = smf.ols("np.log(revenue) ~ t + C(mon) + weekdays",
                data=X.loc[:"2025-12"]).fit()
fc26 = np.exp(model.predict(X.loc["2026"]))
plan = pd.DataFrame({"P10": fc26 * q[0.1],
                     "P50": fc26 * q[0.5],
                     "P90": fc26 * q[0.9]})
plan.index = plan.index.strftime("%b")
print((plan / 1000).round(0).astype(int).head(6))
print(f"Year total P50: ${plan['P50'].sum() / 1e6:.2f}m")

# --- annual ---
full = ETSModel(sales, error="mul", trend="add", seasonal="mul",
                seasonal_periods=12).fit(disp=False)
rng = np.random.default_rng(1)
errors = rng.standard_normal((12, 2000)) * np.sqrt(full.scale)
sims = full.simulate(12, anchor="end", repetitions=2000,
                     random_errors=errors)
totals = sims.sum()
q_tot = totals.quantile([0.1, 0.5, 0.9]) / 1e6
print("2026 total, ETS simulation ($m):")
print(q_tot.round(2).to_string())
p10_sum = sims.quantile(0.1, axis=1).sum() / 1e6
p90_sum = sims.quantile(0.9, axis=1).sum() / 1e6
print(f"Adding monthly P10s: {p10_sum:.2f}  P90s: {p90_sum:.2f}")

# --- recentre ---
spread = totals.quantile([0.1, 0.9]) / totals.median()
p50_total = plan["P50"].sum() / 1e6
print(spread.round(3).to_string())
print(f"2026 range: ${p50_total * spread[0.1]:.2f}m to "
      f"${p50_total * spread[0.9]:.2f}m around ${p50_total:.2f}m")
above = (totals / totals.median() * p50_total > 3.8).mean()
print(f"Chance of exceeding $3.8m: {above:.1%}")
