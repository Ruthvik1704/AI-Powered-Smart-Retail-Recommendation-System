"""
clean_data.py
--------------
Cleans the raw transactional data and produces an analysis-ready dataset.

Input:  data/raw/online_retail_II.csv
Output: data/processed/clean_transactions.csv

Cleaning steps:
    1. Drop rows with missing CustomerID (can't attribute to a customer)
    2. Drop rows with missing Description
    3. Remove cancelled orders (InvoiceNo starting with 'C') and
       non-positive quantities
    4. Remove non-positive unit prices
    5. Remove exact duplicate rows
    6. Add derived columns: TotalPrice, InvoiceDate as datetime,
       Year, Month, YearMonth (for time-series), DayOfWeek
"""

import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n_start = len(df)
    report = {"start_rows": n_start}

    # 1. Missing CustomerID
    df = df.dropna(subset=["CustomerID"])
    report["after_drop_missing_customer"] = len(df)

    # 2. Missing Description
    df = df.dropna(subset=["Description"])
    report["after_drop_missing_desc"] = len(df)

    # 3. Cancelled orders / non-positive quantity
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df[df["Quantity"] > 0]
    report["after_remove_cancellations"] = len(df)

    # 4. Non-positive unit price
    df = df[df["UnitPrice"] > 0]
    report["after_remove_bad_price"] = len(df)

    # 5. Duplicates
    df = df.drop_duplicates()
    report["after_dedupe"] = len(df)

    # 6. Derived columns
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["CustomerID"] = df["CustomerID"].astype(int)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    df["DayOfWeek"] = df["InvoiceDate"].dt.day_name()

    report["end_rows"] = len(df)
    report["pct_retained"] = round(100 * len(df) / n_start, 1)

    print("Cleaning report:")
    for k, v in report.items():
        print(f"  {k}: {v}")

    return df.reset_index(drop=True)


def main():
    df = load_raw()
    clean_df = clean(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(OUT_PATH, index=False)
    print(f"\nSaved cleaned dataset -> {OUT_PATH} ({len(clean_df):,} rows)")


if __name__ == "__main__":
    main()
