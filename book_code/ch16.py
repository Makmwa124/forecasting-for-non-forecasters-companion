"""Forecasting for Non-Forecasters, Chapter 16.
Run from the top level of the companion folder."""
# --- load ---
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")   # quieten fitting warnings

s = pd.read_csv("data/monthly_sales.csv",
                parse_dates=["month"], index_col="month")
s = s["revenue"].asfreq("MS")          # regular monthly series
train, test = s[:"2024-12"], s["2025-01":]

daily = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
daily = daily.drop_duplicates()        # exact duplicate rows
x = daily[daily["sku"] == "HB-1KG"].set_index("date")["units"]
all_days = pd.date_range("2021-01-01", "2025-12-31")
x = x.reindex(all_days, fill_value=0)  # missing days become 0
m = daily.set_index("date").resample("MS")["revenue"].sum()
w = x.resample("W-MON", label="left", closed="left").sum()
n = np.busday_count("2026-02-01", "2026-03-01")   # 20 weekdays

# --- look ---
from statsmodels.tsa.seasonal import STL

yearly = s.groupby(s.index.year).sum()  # yearly totals
yoy = s.pct_change(12)                  # change on last year
stl = STL(s, period=12, robust=True).fit()
parts = [stl.trend, stl.seasonal, stl.resid]

# --- models ---
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.sarimax import SARIMAX
import statsmodels.formula.api as smf

hw = ExponentialSmoothing(train, trend="add",
                          damped_trend=True, seasonal="mul",
                          seasonal_periods=12).fit()
fc_hw = hw.forecast(12)

ets = ETSModel(train, error="add", trend="add", seasonal="add",
               seasonal_periods=12).fit(disp=False)
band = ets.get_prediction(start="2025-01-01", end="2025-12-01")
band = band.summary_frame(alpha=0.2)    # 80% interval

ar = SARIMAX(np.log(train), order=(1, 1, 1),
             seasonal_order=(0, 1, 1, 12)).fit(disp=False)
fc_ar = np.exp(ar.forecast(12))

frame = s.to_frame()
frame["t"] = np.arange(len(frame))
frame["mon"] = frame.index.month
reg = smf.ols("np.log(revenue) ~ t + C(mon)",
              data=frame[:"2024-12"]).fit()
future = frame["2025-01":]
fc_reg = np.exp(reg.predict(future))
pi = reg.get_prediction(future).summary_frame(alpha=0.2)
lo, hi = np.exp(pi["obs_ci_lower"]), np.exp(pi["obs_ci_upper"])

# --- auto ---
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

df = pd.DataFrame({"unique_id": "series1",
                   "ds": train.index, "y": train.values})
sf = StatsForecast(models=[AutoARIMA(season_length=12)],
                   freq="MS")
sf.fit(df=df)
fc_auto = sf.predict(h=12)

# --- accuracy ---
from helpers import mae, rmse, wape, bias_pct, mase, backtest

score = wape(test, fc_hw)                # per cent

def snaive(train, h):
    idx = pd.date_range(train.index[-1], periods=h + 1,
                        freq="MS")[1:]
    return pd.Series(train.iloc[-12:].values[:h], index=idx)

bt = backtest(s, snaive, "2023-12", h=3)
by_step = bt.groupby("step")[["actual", "forecast"]].apply(
    lambda d: wape(d["actual"], d["forecast"]))
