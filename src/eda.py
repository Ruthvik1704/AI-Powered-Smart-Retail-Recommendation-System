"""
eda.py
-------
Generates exploratory data analysis charts for the README / portfolio.

Input:  data/processed/clean_transactions.csv
Output: outputs/eda_revenue_trend.png
        outputs/eda_top_products.png
        outputs/eda_revenue_by_country.png
"""

import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"
OUT_DIR = PROJECT_ROOT / "outputs"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # 1. Revenue trend
    monthly = df.set_index("InvoiceDate").resample("MS")["TotalPrice"].sum()
    plt.figure(figsize=(10, 5))
    plt.plot(monthly.index, monthly.values, marker="o", color="tab:blue")
    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_revenue_trend.png", dpi=150)
    plt.close()

    # 2. Top products
    top_products = (
        df.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False).head(10)
    )
    plt.figure(figsize=(9, 6))
    sns.barplot(x=top_products.values, y=top_products.index, hue=top_products.index,
                palette="viridis", legend=False)
    plt.title("Top 10 Products by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_top_products.png", dpi=150)
    plt.close()

    # 3. Revenue by country
    by_country = df.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False)
    plt.figure(figsize=(9, 6))
    sns.barplot(x=by_country.values, y=by_country.index, hue=by_country.index,
                palette="mako", legend=False)
    plt.title("Revenue by Country")
    plt.xlabel("Revenue")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_revenue_by_country.png", dpi=150)
    plt.close()

    print("Saved EDA charts:")
    print(f"  {OUT_DIR / 'eda_revenue_trend.png'}")
    print(f"  {OUT_DIR / 'eda_top_products.png'}")
    print(f"  {OUT_DIR / 'eda_revenue_by_country.png'}")


if __name__ == "__main__":
    main()
