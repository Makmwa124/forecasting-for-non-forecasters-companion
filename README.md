# Forecasting for Non-Forecasters: companion files

Free practice files for the book **Forecasting for Non-Forecasters: Practical Sales and Demand Forecasting in Excel and Python, from First Baseline to a Forecast People Trust** by Mathew Kariuki.

Every example in the book uses Riverbend Provisions, a fictional Adelaide wholesaler that supplies cafés with coffee, milk, cups and pantry lines. This repository holds its five years of sales data (2021 to 2025), the Excel forecasting workbook, every Python example from the book, and the templates the book refers to, so you can follow along and reuse them at work.

## Download

Click the green **Code** button above, then **Download ZIP**. Unzip it somewhere sensible, such as your Documents folder.

## What's here

| Path | What it is |
| --- | --- |
| `data/daily_sales.csv` | The raw daily export, duplicates and all (Chapter 2) |
| `data/monthly_sales.csv` | Clean monthly revenue, the main series in the book |
| `data/weekly_house_blend.csv` | Weekly House Blend units, price, promotions and stockout days (Chapters 8 and 13) |
| `data/monthly_units_by_sku.csv` | Monthly units for all nine products (Chapters 5, 11 and 12) |
| `data/products.csv`, `data/stockouts.csv` | Product names and the stockout log |
| `data/forecast_log_2025.csv` | Riverbend's 2025 forecast log: naive, statistical, final and actual (Chapter 15) |
| `excel/riverbend_forecast.xlsx` | The Chapter 7 workbook: trend, seasonal index, FORECAST.ETS and accuracy formulas |
| `book_code/` | Every Python example, chapter by chapter (`ch02.py` to `ch16.py`) |
| `book_code/helpers.py` | Accuracy measures and the rolling backtest from Chapter 5 |
| `templates/forecast_log.xlsx` | Five questions, adjustment log and monthly forecast log with tracking signal |
| `templates/forecast_summary_template.docx` | One-page forecast summary template (Chapter 14) |
| `templates/riverbend_forecast_summary_example.docx` | A completed example of the summary |
| `templates/monthly_review_checklist.docx` | The monthly forecast review checklist (Chapter 15) |
| `make_data.py` | Regenerates the data files (except the 2025 forecast log) |

## Quick start

1. Install Python, then run:

   ```
   pip install -r requirements.txt
   ```

2. Open this folder in VS Code (**File > Open Folder**) or a terminal, and run any chapter file from the top level of the folder:

   ```
   python book_code/ch04.py
   ```

   Or start your own notebook here:

   ```python
   import pandas as pd
   sales = pd.read_csv("data/monthly_sales.csv",
                       parse_dates=["month"], index_col="month")
   sales.tail()
   ```

Paths such as `data/monthly_sales.csv` assume this folder is your working directory. The `book_code` files import `helpers.py`, so run them from the top level as shown, or add `book_code` to your Python path.

Tested with Python 3.13, pandas 2.3 and 3.0, statsmodels 0.14 and 0.15, and statsforecast 2.0. The Excel workbook needs Excel 2016 or later, or Microsoft 365.

## Get the book

- **Paperback:** [Amazon.com](https://www.amazon.com/dp/B0HT7VZH7C) · [Amazon.com.au](https://www.amazon.com.au/dp/B0HT7VZH7C)
- **Kindle:** [Amazon.com](https://www.amazon.com/dp/B0HNHKGBPP) · [Amazon.com.au](https://www.amazon.com.au/dp/B0HNHKGBPP)

## About

Riverbend Provisions and every person, business and number in its data are fictional. The data, code and templates are free to use for learning. The book itself is © 2026 Mathew Kariuki.

Spotted a problem with an example or the data? Please open an issue.
