"""Forecasting for Non-Forecasters, Chapter 08.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from helpers import wape, bias_pct

pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
df = sales.asfreq("MS")
df["t"] = np.arange(len(df))
df["mon"] = df.index.month
nxt = df.index + pd.offsets.MonthBegin(1)
df["weekdays"] = [np.busday_count(s.date(), e.date())
                  for s, e in zip(df.index, nxt)]
train, test = df[:"2024-12"], df["2025-01":]

# --- model1 ---
m1 = smf.ols("np.log(revenue) ~ t + C(mon)", data=train).fit()
m2 = smf.ols("np.log(revenue) ~ t + C(mon) + weekdays",
             data=train).fit()
for name, m in [("trend + month", m1), ("+ weekdays", m2)]:
    fc = np.exp(m.predict(test))
    print(f"{name:14} R2 {m.rsquared:.3f}  "
          f"WAPE {wape(test['revenue'], fc):.1f}%  "
          f"bias {bias_pct(test['revenue'], fc):+.1f}%")

# --- coefs ---
growth = np.exp(m2.params["t"] * 12) - 1
day = np.exp(m2.params["weekdays"]) - 1
print(f"Underlying growth per year: {growth:.1%}")
print(f"Each extra weekday adds:    {day:.1%}")
print(f"p-value for weekdays:       {m2.pvalues['weekdays']:.2g}")

# --- weekly ---
wk = pd.read_csv("data/weekly_house_blend.csv",
                 parse_dates=["week_start"],
                 index_col="week_start")
wk["t"] = np.arange(len(wk))
wk["mon"] = wk.index.month
wk["after_promo"] = wk["promo"].shift(1, fill_value=0)
late_dec = (wk.index.month == 12) & (wk.index.day >= 22)
early_jan = (wk.index.month == 1) & (wk.index.day <= 4)
wk["xmas"] = (late_dec | early_jan).astype(int)
wk = wk[wk["stockout_days"] == 0]
print(wk[["units", "avg_price", "promo"]].tail(3))

# --- promo_model ---
w_train = wk[:"2024-12"]
w_test = wk["2025-01":]
pm = smf.ols("np.log(units) ~ t + C(mon) + promo + after_promo"
             " + xmas", data=w_train).fit()
print(pm.params[["promo", "after_promo", "xmas"]].round(3))

# --- promo_effect ---
for k in ["promo", "after_promo", "xmas"]:
    print(f"{k:12} {np.exp(pm.params[k]) - 1:+.0%}")
fc = np.exp(pm.predict(w_test))
print(f"2025 weekly WAPE: {wape(w_test['units'], fc):.1f}%")

# --- plan_promo ---
pm_all = smf.ols("np.log(units) ~ t + C(mon) + promo"
                 " + after_promo + xmas", data=wk).fit()
t_next = wk["t"].iloc[-1] + 11      # week of 9 March 2026
future = pd.DataFrame({"t": [t_next], "mon": [3],
                       "promo": [0], "after_promo": [0],
                       "xmas": [0]})
base = np.exp(pm_all.predict(future))[0]
lift = np.exp(pm_all.params["promo"])
dip = np.exp(pm_all.params["after_promo"])
print(f"Normal March week:  {base:,.0f} units")
print(f"Promo week:         {base * lift:,.0f} units")
print(f"Week after promo:   {base * dip:,.0f} units")
