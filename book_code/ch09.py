"""Forecasting for Non-Forecasters, Chapter 09.
Run from the top level of the companion folder."""
# --- setup ---
import itertools
import warnings
import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from helpers import wape, bias_pct

warnings.filterwarnings("ignore")
pd.set_option("display.width", 64)

sales = pd.read_csv("data/monthly_sales.csv",
                    parse_dates=["month"], index_col="month")
sales = sales["revenue"].asfreq("MS")
train, test = sales[:"2024-12"], sales["2025-01":]

# --- diff ---
y = np.log(train)
d1 = y.diff()
d12 = y.diff(12)
both = y.diff(12).diff()
for name, s in [("log revenue", y), ("monthly change", d1),
                ("change on last year", d12),
                ("both", both)]:
    print(f"{name:20} std {s.std():.3f}")

# --- fit ---
model = SARIMAX(np.log(train), order=(1, 1, 1),
                seasonal_order=(0, 1, 1, 12))
res = model.fit(disp=False)
print(res.params.round(3))
fc = np.exp(res.forecast(12))
print(f"WAPE {wape(test, fc):.1f}%  "
      f"bias {bias_pct(test, fc):+.1f}%")

# --- grid ---
results = []
for p, q, P, Q in itertools.product([0, 1, 2], [0, 1],
                                    [0, 1], [0, 1]):
    try:
        r = SARIMAX(np.log(train), order=(p, 1, q),
                    seasonal_order=(P, 1, Q, 12)).fit(disp=False)
    except Exception:
        continue
    f = np.exp(r.forecast(12))
    results.append({"order": f"({p},1,{q})({P},1,{Q})",
                    "AIC": r.aic, "WAPE %": wape(test, f)})
grid = pd.DataFrame(results).sort_values("AIC")
print(grid.head(5).round(1).to_string(index=False))

# --- auto ---
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

frame = pd.DataFrame({"unique_id": "riverbend",
                      "ds": train.index,
                      "y": np.log(train.values)})
sf = StatsForecast(models=[AutoARIMA(season_length=12)],
                   freq="MS")
sf.fit(df=frame)
auto = sf.predict(h=12)
fc_auto = np.exp(auto["AutoARIMA"].values)
p, q, P, Q, m, d, D = sf.fitted_[0, 0].model_["arma"]
print(f"Chosen: ({p},{d},{q})({P},{D},{Q},{m})")
print(f"WAPE {wape(test.values, fc_auto):.1f}%")

# --- exog ---
nxt = sales.index + pd.offsets.MonthBegin(1)
wd = pd.Series([np.busday_count(s.date(), e.date())
                for s, e in zip(sales.index, nxt)],
               index=sales.index, name="weekdays")
rx = SARIMAX(np.log(train), exog=wd[:"2024-12"],
             order=(0, 1, 1),
             seasonal_order=(0, 1, 1, 12)).fit(disp=False)
fc_x = np.exp(rx.forecast(12, exog=wd["2025"]))
print(f"WAPE {wape(test, fc_x):.1f}%  "
      f"bias {bias_pct(test, fc_x):+.1f}%")
