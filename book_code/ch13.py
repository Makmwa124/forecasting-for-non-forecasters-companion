"""Forecasting for Non-Forecasters, Chapter 13.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf

pd.set_option("display.width", 64)

wk = pd.read_csv("data/weekly_house_blend.csv",
                 parse_dates=["week_start"],
                 index_col="week_start")
wk["t"] = np.arange(len(wk))
wk["mon"] = wk.index.month
wk["after_promo"] = wk["promo"].shift(1, fill_value=0)
late_dec = (wk.index.month == 12) & (wk.index.day >= 22)
early_jan = (wk.index.month == 1) & (wk.index.day <= 4)
wk["xmas"] = (late_dec | early_jan).astype(int)
formula = ("np.log(units) ~ t + C(mon) + promo + after_promo"
           " + xmas")

# --- backtest ---
rows = []
origins = wk.loc["2023-12-25":"2025-12-08"].index
for origin in origins:
    hist = wk.loc[:origin].iloc[:-1]   # sales known on the day
    hist = hist[hist["stockout_days"] == 0]
    model = smf.ols(formula, data=hist).fit()
    target = wk.index[wk.index.get_loc(origin) + 2]
    if wk.loc[target, "stockout_days"] > 0:
        continue
    fc = np.exp(model.predict(wk.loc[[target]])).iloc[0]
    rows.append({"origin": origin, "target": target,
                 "forecast": fc,
                 "actual": wk.loc[target, "units"]})
bt = pd.DataFrame(rows)
bt["ratio"] = bt["actual"] / bt["forecast"]
print(len(bt), "two-week-ahead forecasts")

# --- quantiles ---
learn = bt[bt["target"] < "2025-01-01"]
check = bt[bt["target"] >= "2025-01-01"]
q = learn["ratio"].quantile([0.5, 0.9, 0.95])
print(q.round(3).to_string())

# --- coverage ---
for level in [0.9, 0.95]:
    covered = (check["actual"] <= check["forecast"]
               * q[level]).mean()
    print(f"P{int(level * 100)} covered demand in "
          f"{covered:.0%} of 2025 weeks")

# --- plan_weeks ---
clean = wk[wk["stockout_days"] == 0]
model = smf.ols(formula, data=clean).fit()
weeks = pd.date_range("2026-02-23", periods=3, freq="7D")
t_ahead = wk["t"].iloc[-1] + np.array([9, 10, 11])
future = pd.DataFrame({"t": t_ahead,
                       "mon": weeks.month, "promo": 0,
                       "after_promo": 0, "xmas": 0}, index=weeks)
fc = np.exp(model.predict(future))
p50 = (fc * q[0.5]).round(0)
print(pd.DataFrame({"model": fc.round(0), "P50": p50}))

# --- order ---
on_hand = 1100     # bags in the warehouse today
in_transit = 800   # ordered last Monday, arrives next Monday
before = p50.iloc[0] + p50.iloc[1]   # this week and next

expected_left = on_hand + in_transit - before
target = fc.iloc[2] * q[0.95]        # P95 for the arrival week
order = max(0, round(target - expected_left))
print(f"Expected stock when the order lands: {expected_left:.0f}")
print(f"Target for the arrival week (P95):   {target:.0f}")
print(f"Order: {order} bags")
