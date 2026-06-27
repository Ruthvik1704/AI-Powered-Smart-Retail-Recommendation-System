"""
sql_analysis.py
------------------
Loads the cleaned transactional data into a local SQLite database and runs
a set of analytical SQL queries that mirror common retail-analytics asks:
top products, revenue by country, monthly trends, customer lifetime value,
and repeat-purchase rate.

This demonstrates the "Queried and managed structured retail data using SQL"
part of the project using a real, runnable database rather than just pandas.

Input:  data/processed/clean_transactions.csv
Output: data/processed/retail.db        (SQLite database)
        outputs/sql_query_results.txt   (results of all queries, for the README)
        data/processed/tableau_export.csv (denormalized export for Tableau)
"""

import sqlite3
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"
DB_PATH = PROJECT_ROOT / "data" / "processed" / "retail.db"
OUT_DIR = PROJECT_ROOT / "outputs"
TABLEAU_EXPORT = PROJECT_ROOT / "data" / "processed" / "tableau_export.csv"

QUERIES = {
    "Top 10 products by revenue": """
        SELECT Description, StockCode,
               ROUND(SUM(TotalPrice), 2) AS total_revenue,
               SUM(Quantity) AS total_units
        FROM transactions
        GROUP BY StockCode, Description
        ORDER BY total_revenue DESC
        LIMIT 10;
    """,
    "Revenue by country": """
        SELECT Country,
               ROUND(SUM(TotalPrice), 2) AS total_revenue,
               COUNT(DISTINCT InvoiceNo) AS num_orders,
               COUNT(DISTINCT CustomerID) AS num_customers
        FROM transactions
        GROUP BY Country
        ORDER BY total_revenue DESC;
    """,
    "Monthly revenue trend": """
        SELECT YearMonth,
               ROUND(SUM(TotalPrice), 2) AS total_revenue,
               COUNT(DISTINCT InvoiceNo) AS num_orders
        FROM transactions
        GROUP BY YearMonth
        ORDER BY YearMonth;
    """,
    "Top 10 customers by lifetime value": """
        SELECT CustomerID,
               ROUND(SUM(TotalPrice), 2) AS lifetime_value,
               COUNT(DISTINCT InvoiceNo) AS num_orders,
               ROUND(SUM(TotalPrice) * 1.0 / COUNT(DISTINCT InvoiceNo), 2) AS avg_order_value
        FROM transactions
        GROUP BY CustomerID
        ORDER BY lifetime_value DESC
        LIMIT 10;
    """,
    "Repeat purchase rate": """
        SELECT
            COUNT(DISTINCT CustomerID) AS total_customers,
            SUM(CASE WHEN order_count > 1 THEN 1 ELSE 0 END) AS repeat_customers,
            ROUND(100.0 * SUM(CASE WHEN order_count > 1 THEN 1 ELSE 0 END)
                  / COUNT(DISTINCT CustomerID), 2) AS repeat_rate_pct
        FROM (
            SELECT CustomerID, COUNT(DISTINCT InvoiceNo) AS order_count
            FROM transactions
            GROUP BY CustomerID
        );
    """,
    "Sales by day of week": """
        SELECT DayOfWeek,
               ROUND(SUM(TotalPrice), 2) AS total_revenue,
               COUNT(DISTINCT InvoiceNo) AS num_orders
        FROM transactions
        GROUP BY DayOfWeek
        ORDER BY total_revenue DESC;
    """,
}


def load_to_sqlite(df: pd.DataFrame):
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_customer ON transactions(CustomerID);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_stockcode ON transactions(StockCode);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_yearmonth ON transactions(YearMonth);")
    conn.commit()
    return conn


def run_queries(conn):
    results = {}
    for name, query in QUERIES.items():
        results[name] = pd.read_sql_query(query, conn)
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    conn = load_to_sqlite(df)
    print(f"Loaded {len(df):,} rows into SQLite -> {DB_PATH}")

    results = run_queries(conn)

    with open(OUT_DIR / "sql_query_results.txt", "w") as f:
        for name, result_df in results.items():
            print(f"\n=== {name} ===")
            print(result_df.to_string(index=False))
            f.write(f"=== {name} ===\n")
            f.write(result_df.to_string(index=False))
            f.write("\n\n")

    # Build a denormalized export for Tableau: merge in segments if available
    seg_path = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"
    if seg_path.exists():
        seg_df = pd.read_csv(seg_path)[["CustomerID", "Segment", "Recency", "Frequency", "Monetary"]]
        export_df = df.merge(seg_df, on="CustomerID", how="left")
    else:
        export_df = df.copy()

    export_df.to_csv(TABLEAU_EXPORT, index=False)

    print(f"\nSaved -> {DB_PATH}")
    print(f"Saved -> {OUT_DIR / 'sql_query_results.txt'}")
    print(f"Saved -> {TABLEAU_EXPORT} ({len(export_df):,} rows, for Tableau)")

    conn.close()


if __name__ == "__main__":
    main()
