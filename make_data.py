"""Generate the Riverbend Provisions practice data for
Forecasting for Non-Forecasters (Mathew Kariuki, 2026).

Riverbend Provisions is a fictional Adelaide wholesaler that supplies
cafes with coffee, milk, cups and pantry lines. Everything here is
synthetic. Run:  python make_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

rng = np.random.default_rng(2026)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

START, END = "2021-01-01", "2025-12-31"
days = pd.date_range(START, END, freq="D")


def nth_weekday(year, month, weekday, n):
    d = pd.Timestamp(year=year, month=month, day=1)
    shift = (weekday - d.weekday()) % 7
    return d + pd.Timedelta(days=shift + 7 * (n - 1))


holidays = set()
for y in range(2021, 2026):
    e = pd.Timestamp(easter(y))
    holidays |= {
        pd.Timestamp(y, 1, 1), pd.Timestamp(y, 1, 26), pd.Timestamp(y, 4, 25),
        pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26),
        e - pd.Timedelta(days=2), e + pd.Timedelta(days=1),
        nth_weekday(y, 3, 0, 2),   # Adelaide Cup
        nth_weekday(y, 6, 0, 2),   # King's/Queen's Birthday
        nth_weekday(y, 10, 0, 1),  # Labour Day
    }

# name, unit, base daily units (2021), annual growth, price path,
# seasonal profile (12 monthly multipliers), noise sd
SEAS_CAFE = [0.86, 0.97, 1.04, 1.03, 1.02, 0.97, 0.95, 0.98, 1.02, 1.05, 1.06, 1.05]
SEAS_COLD = [1.45, 1.35, 1.10, 0.85, 0.65, 0.55, 0.55, 0.65, 0.85, 1.05, 1.30, 1.65]
SEAS_WARM = [0.55, 0.60, 0.80, 1.05, 1.30, 1.55, 1.60, 1.45, 1.10, 0.85, 0.65, 0.50]
SEAS_CUPS = [0.95, 1.00, 1.03, 1.00, 0.97, 0.93, 0.92, 0.95, 1.00, 1.05, 1.08, 1.12]

skus = [
    dict(sku="HB-1KG", name="House Blend beans 1 kg", base=95, growth=0.07,
         prices={2021: 31.0, 2022: 32.0, 2023: 34.0, 2024: 35.0, 2025: 36.0},
         seas=SEAS_CAFE, sd=0.16),
    dict(sku="DC-1KG", name="Decaf beans 1 kg", base=14, growth=0.04,
         prices={2021: 33.0, 2022: 34.0, 2023: 36.0, 2024: 37.0, 2025: 38.0},
         seas=SEAS_CAFE, sd=0.25),
    dict(sku="OAT-1L", name="Barista oat milk 1 L (case of 12)", base=22, growth=0.16,
         prices={2021: 39.0, 2022: 40.0, 2023: 42.0, 2024: 43.0, 2025: 44.0},
         seas=SEAS_CAFE, sd=0.18),
    dict(sku="FCM-2L", name="Full cream milk 2 L (crate of 9)", base=60, growth=-0.01,
         prices={2021: 27.0, 2022: 28.0, 2023: 30.0, 2024: 31.0, 2025: 31.5},
         seas=SEAS_CAFE, sd=0.14),
    dict(sku="CUP-12", name="Takeaway cups 12 oz (sleeve of 50)", base=120, growth=0.05,
         prices={2021: 6.5, 2022: 6.8, 2023: 7.2, 2024: 7.4, 2025: 7.6},
         seas=SEAS_CUPS, sd=0.15),
    dict(sku="CHAI-1KG", name="Chai powder 1 kg", base=9, growth=0.06,
         prices={2021: 24.0, 2022: 24.0, 2023: 26.0, 2024: 27.0, 2025: 27.0},
         seas=SEAS_WARM, sd=0.30),
    dict(sku="SYR-750", name="Iced coffee syrup 750 ml", base=7, growth=0.09,
         prices={2021: 14.0, 2022: 14.5, 2023: 15.0, 2024: 15.5, 2025: 16.0},
         seas=SEAS_COLD, sd=0.32),
]

rows = []
t0 = days[0]
promo_weeks = {  # Monday of promo weeks for House Blend (15% off)
    "2022-05-09", "2022-10-17", "2023-03-13", "2023-08-21", "2024-02-26",
    "2024-06-10", "2024-10-14", "2025-03-17", "2025-07-21", "2025-10-20",
}
promo_days = set()
for wk in promo_weeks:
    for i in range(7):
        promo_days.add(pd.Timestamp(wk) + pd.Timedelta(days=i))

stockout = pd.date_range("2024-08-12", "2024-08-25")  # House Blend out of stock

for s in skus:
    for d in days:
        years = (d - t0).days / 365.25
        level = s["base"] * (1 + s["growth"]) ** years
        mult = s["seas"][d.month - 1]
        dow = [1.25, 1.15, 1.10, 1.10, 1.05, 0.30, 0.05][d.weekday()]
        if d in holidays:
            dow = 0.0
        if d.month == 12 and d.day >= 27 or d.month == 1 and d.day <= 5:
            dow *= 0.45  # holiday shutdowns at many cafes
        mu = level * mult * dow
        price = s["prices"][d.year]
        promo = 0
        if s["sku"] == "HB-1KG" and d in promo_days:
            promo = 1
            price = round(price * 0.85, 2)
            mu *= 1.45
        if mu <= 0:
            units = 0
        else:
            units = int(rng.poisson(mu * np.exp(rng.normal(0, s["sd"]) - s["sd"] ** 2 / 2)))
        in_stock = 1
        if s["sku"] == "HB-1KG":
            if d in stockout:
                units, in_stock = 0, 0
            elif pd.Timestamp("2024-08-26") <= d <= pd.Timestamp("2024-08-30"):
                units = int(units * 1.35)  # catch-up orders
            # pull-forward dip the week after a promo
            if (d - pd.Timedelta(days=7)) in promo_days:
                units = int(units * 0.85)
        rows.append((d.date(), s["sku"], units, price, promo, in_stock))

# Christmas hampers: intermittent, only sold 1 Nov - 20 Dec
for d in days:
    units = 0
    if (d.month == 11 or (d.month == 12 and d.day <= 20)) and d.weekday() < 5 and d not in holidays:
        lam = 1.6 if d.month == 12 else 0.7
        units = int(rng.poisson(lam * (1.08 ** (d.year - 2021))))
    elif d.weekday() < 5 and d not in holidays and rng.random() < 0.012:
        units = 1  # the odd out-of-season corporate order
    rows.append((d.date(), "HAMP-XM", units, 89.0 if d.year < 2024 else 95.0, 0, 1))

# Cold brew concentrate: launched 1 September 2025
for d in pd.date_range("2025-09-01", END):
    weeks_since = (d - pd.Timestamp("2025-09-01")).days / 7
    ramp = 1 - np.exp(-weeks_since / 5)
    dow = [1.25, 1.15, 1.10, 1.10, 1.05, 0.30, 0.05][d.weekday()]
    if d in holidays:
        dow = 0
    if d.month == 12 and d.day >= 27:
        dow *= 0.45
    mu = 11 * ramp * dow * SEAS_COLD[d.month - 1] / 1.05
    rows.append((d.date(), "CBC-2L", int(rng.poisson(max(mu, 0))), 29.0, 0, 1))

daily = pd.DataFrame(rows, columns=["date", "sku", "units", "unit_price", "promo", "in_stock"])
daily["revenue"] = (daily["units"] * daily["unit_price"]).round(2)
daily = daily.sort_values(["date", "sku"]).reset_index(drop=True)

# The export only contains rows with sales (like most order systems),
# and one day (7 Nov 2023) was accidentally loaded twice.
export = daily[daily["units"] > 0].drop(columns="in_stock")
dupes = export[export["date"] == pd.Timestamp("2023-11-07").date()]
export = pd.concat([export, dupes]).sort_values(["date", "sku"])
export.to_csv(OUT / "daily_sales.csv", index=False)
pd.DataFrame({"sku": ["HB-1KG"], "first_day": ["2024-08-12"],
              "last_day": ["2024-08-25"],
              "note": ["Supplier shipment delayed"]}).to_csv(
    OUT / "stockouts.csv", index=False)

products = pd.DataFrame(
    [(s["sku"], s["name"]) for s in skus]
    + [("HAMP-XM", "Christmas gift hamper"), ("CBC-2L", "Cold brew concentrate 2 L")],
    columns=["sku", "product_name"],
)
products.to_csv(OUT / "products.csv", index=False)

# Monthly company revenue (the main series in the book)
d = daily.copy()
d["date"] = pd.to_datetime(d["date"])
monthly = (d.set_index("date").resample("MS")["revenue"].sum().round(0)
           .rename("revenue").reset_index().rename(columns={"date": "month"}))
monthly["revenue"] = monthly["revenue"].astype(int)
monthly.to_csv(OUT / "monthly_sales.csv", index=False)

# Weekly House Blend units with price and promotion (Chapter 8)
hb = d[d["sku"] == "HB-1KG"].set_index("date")
weekly_hb = pd.DataFrame({
    "units": hb["units"].resample("W-MON", label="left", closed="left").sum(),
    "avg_price": hb["unit_price"].resample("W-MON", label="left", closed="left").mean().round(2),
    "promo": hb["promo"].resample("W-MON", label="left", closed="left").max(),
    "stockout_days": (1 - hb["in_stock"]).resample("W-MON", label="left", closed="left").sum(),
})
weekly_hb.index.name = "week_start"
weekly_hb = weekly_hb.loc["2021-01-04":"2025-12-22"]
weekly_hb.reset_index().to_csv(OUT / "weekly_house_blend.csv", index=False)

# Monthly units by SKU (Chapter 11)
by_sku = (d.pivot_table(index=pd.Grouper(key="date", freq="MS"), columns="sku",
                        values="units", aggfunc="sum").fillna(0).astype(int))
by_sku.index.name = "month"
by_sku.to_csv(OUT / "monthly_units_by_sku.csv")

print(f"daily rows: {len(daily):,}")
print(monthly.tail(3).to_string(index=False))
