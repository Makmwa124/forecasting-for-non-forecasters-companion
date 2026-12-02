"""Forecasting for Non-Forecasters, Chapter 02.
Run from the top level of the companion folder."""
# --- setup ---
import pandas as pd
import numpy as np

pd.set_option("display.width", 64)
pd.set_option("display.max_columns", 8)

daily = pd.read_csv("data/daily_sales.csv", parse_dates=["date"])
print(daily.shape)
print(daily.head(4))

# --- dupes ---
dupes = daily.duplicated()
print("Duplicate rows:", dupes.sum())
print(daily.loc[dupes, "date"].dt.date.unique())
daily = daily.drop_duplicates()

# --- gaps ---
hb = daily[daily["sku"] == "HB-1KG"].set_index("date")["units"]
all_days = pd.date_range("2021-01-01", "2025-12-31", freq="D")
print("Days in range:  ", len(all_days))
print("Days with a row:", hb.index.nunique())
hb = hb.reindex(all_days, fill_value=0)
print("After reindex:  ", len(hb))

# --- weekday ---
by_dow = hb.groupby(hb.index.day_name()).mean().round(1)
order = ["Monday", "Tuesday", "Wednesday", "Thursday",
         "Friday", "Saturday", "Sunday"]
print(by_dow.reindex(order))

# --- monthly ---
monthly = daily.set_index("date").resample("MS")["revenue"].sum()
print(monthly.head(3).round(0).astype(int))
print("Months:", len(monthly))

# --- stockout ---
hb_weekly = hb.resample("W-MON", label="left",
                        closed="left").sum()
print(hb_weekly["2024-07-22":"2024-09-16"])

# --- stockout_fix ---
normal = hb_weekly["2024-07-15":"2024-08-05"].mean()
print("Typical week before the stockout:", round(normal))
demand = hb_weekly.copy().astype(float)
demand["2024-08-12":"2024-08-19"] = normal
lost = 2 * normal - (hb_weekly["2024-08-26"] - normal)
print("Estimated sales lost for good:", round(lost))

# --- tradingdays ---
months = pd.date_range("2021-01-01", "2025-12-01", freq="MS")
nxt = months + pd.offsets.MonthBegin(1)
tdays = [np.busday_count(s.date(), n.date())
         for s, n in zip(months, nxt)]
td = pd.Series(tdays, index=months, name="weekdays")
print(td["2025"].to_string())

# --- perday ---
per_day = (monthly / td).round(0).astype(int)
compare = pd.DataFrame({"revenue": monthly.round(0).astype(int),
                        "weekdays": td,
                        "per_weekday": per_day})
print(compare["2025-01":"2025-06"])

# --- outliers ---
m = monthly.to_frame("revenue")
m["yoy_pct"] = (m["revenue"].pct_change(12) * 100).round(1)
print(m["yoy_pct"].describe().round(1))
m["revenue"] = m["revenue"].round(0).astype(int)
print(m.sort_values("yoy_pct").head(3))
