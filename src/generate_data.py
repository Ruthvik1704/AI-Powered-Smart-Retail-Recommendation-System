"""
generate_data.py
-----------------
Generates a realistic synthetic e-commerce transaction dataset that mirrors
the structure and statistical patterns of the UCI "Online Retail II" dataset.

WHY SYNTHETIC DATA EXISTS IN THIS REPO:
This script is provided so the full pipeline (cleaning -> EDA -> segmentation
-> forecasting -> recommendations -> dashboard) can be run end-to-end without
any external downloads, for demo/CI purposes.

TO USE THE REAL DATASET INSTEAD (recommended before publishing results):
    1. Download from UCI ML Repository:
       https://archive.ics.uci.edu/dataset/502/online+retail+ii
       (or the mirrored version on Kaggle: search "Online Retail II")
    2. Save the file as data/raw/online_retail_II.csv
    3. Re-run src/clean_data.py -- it expects the same column names this
       script produces, so no other code changes are needed.

Schema (matches Online Retail II):
    InvoiceNo, StockCode, Description, Quantity, InvoiceDate,
    UnitPrice, CustomerID, Country
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

np.random.seed(42)

N_CUSTOMERS = 1500
N_PRODUCTS = 400
N_TRANSACTIONS = 60000
START_DATE = datetime(2022, 1, 1)
END_DATE = datetime(2023, 12, 31)

COUNTRIES = ["United Kingdom", "Germany", "France", "Spain", "Netherlands",
             "Ireland", "Belgium", "Portugal", "Italy", "Australia"]
COUNTRY_WEIGHTS = [0.45, 0.12, 0.10, 0.07, 0.06, 0.05, 0.04, 0.04, 0.04, 0.03]

CATEGORIES = {
    "Home Decor": (5, 45),
    "Kitchenware": (3, 60),
    "Stationery": (1, 15),
    "Toys": (4, 35),
    "Lighting": (8, 90),
    "Garden": (5, 70),
    "Gifts": (2, 50),
    "Textiles": (6, 80),
}

ADJECTIVES = ["Vintage", "Rustic", "Modern", "Floral", "Ceramic", "Wooden",
              "Glass", "Striped", "Mini", "Classic", "Retro", "Pastel"]
NOUNS = {
    "Home Decor": ["Wall Clock", "Photo Frame", "Candle Holder", "Vase", "Mirror"],
    "Kitchenware": ["Mug", "Tea Pot", "Cutting Board", "Storage Jar", "Tray"],
    "Stationery": ["Notebook", "Pencil Set", "Greeting Card", "Sticker Pack"],
    "Toys": ["Spinning Top", "Puzzle", "Building Blocks", "Plush Toy"],
    "Lighting": ["Table Lamp", "String Lights", "Lantern", "Night Light"],
    "Garden": ["Plant Pot", "Watering Can", "Wind Chime", "Garden Sign"],
    "Gifts": ["Gift Box Set", "Keyring", "Bookmark", "Mug Set"],
    "Textiles": ["Cushion Cover", "Throw Blanket", "Tote Bag", "Apron"],
}

# ---- Build product catalog -------------------------------------------
products = []
for i in range(N_PRODUCTS):
    cat = np.random.choice(list(CATEGORIES.keys()))
    low, high = CATEGORIES[cat]
    name = f"{np.random.choice(ADJECTIVES)} {np.random.choice(NOUNS[cat])}"
    price = round(np.random.uniform(low, high), 2)
    products.append({
        "StockCode": f"{10000 + i}",
        "Description": name.upper(),
        "Category": cat,
        "UnitPrice": price
    })
products_df = pd.DataFrame(products).drop_duplicates(subset="StockCode")

# Give some products seasonal popularity (e.g. "Lighting" spikes in Nov/Dec)
def seasonal_weight(category, month):
    if category == "Lighting" and month in (11, 12):
        return 3.0
    if category == "Garden" and month in (4, 5, 6):
        return 2.5
    if category == "Gifts" and month in (11, 12, 2):
        return 2.2
    if category == "Toys" and month in (11, 12):
        return 2.0
    return 1.0

# ---- Build customers ---------------------------------------------------
customer_ids = np.arange(100000, 100000 + N_CUSTOMERS)
customer_country = np.random.choice(COUNTRIES, size=N_CUSTOMERS, p=COUNTRY_WEIGHTS)
# customer "value segments" drive purchase frequency & basket size (ground truth
# for later sanity-checking the clustering -- not used directly as a feature)
customer_segment_truth = np.random.choice(
    ["high_value", "regular", "bargain", "one_time"],
    size=N_CUSTOMERS, p=[0.10, 0.45, 0.30, 0.15]
)

seg_txn_lambda = {"high_value": 14, "regular": 7, "bargain": 4, "one_time": 1}
seg_basket_size = {"high_value": (3, 9), "regular": (2, 6), "bargain": (1, 4), "one_time": (1, 2)}
seg_qty_range = {"high_value": (2, 10), "regular": (1, 6), "bargain": (1, 4), "one_time": (1, 3)}

total_days = (END_DATE - START_DATE).days

rows = []
invoice_counter = 536000

for idx, cust in enumerate(customer_ids):
    seg = customer_segment_truth[idx]
    n_txn = max(1, np.random.poisson(seg_txn_lambda[seg]))
    country = customer_country[idx]

    for _ in range(n_txn):
        day_offset = np.random.randint(0, total_days)
        txn_date = START_DATE + timedelta(days=day_offset,
                                           hours=np.random.randint(8, 20),
                                           minutes=np.random.randint(0, 60))
        month = txn_date.month
        invoice_counter += 1
        invoice_no = str(invoice_counter)

        basket_lo, basket_hi = seg_basket_size[seg]
        basket_size = np.random.randint(basket_lo, basket_hi + 1)

        weights = products_df["Category"].apply(lambda c: seasonal_weight(c, month)).values
        weights = weights / weights.sum()
        chosen = products_df.sample(n=basket_size, weights=weights, replace=False)

        for _, prod in chosen.iterrows():
            qty_lo, qty_hi = seg_qty_range[seg]
            qty = np.random.randint(qty_lo, qty_hi + 1)
            price = prod["UnitPrice"] * np.random.uniform(0.9, 1.1)  # small price noise
            rows.append({
                "InvoiceNo": invoice_no,
                "StockCode": prod["StockCode"],
                "Description": prod["Description"],
                "Quantity": qty,
                "InvoiceDate": txn_date.strftime("%Y-%m-%d %H:%M"),
                "UnitPrice": round(price, 2),
                "CustomerID": cust,
                "Country": country,
            })

    if len(rows) >= N_TRANSACTIONS:
        break

df = pd.DataFrame(rows)

# ---- Inject realistic messiness (so cleaning script has real work to do) ----
n_rows = len(df)

# 1. Some cancelled orders (invoice prefixed with 'C'), negative quantity
cancel_idx = df.sample(frac=0.02, random_state=1).index
df.loc[cancel_idx, "InvoiceNo"] = "C" + df.loc[cancel_idx, "InvoiceNo"]
df.loc[cancel_idx, "Quantity"] = -df.loc[cancel_idx, "Quantity"]

# 2. Some missing CustomerID (guest checkouts)
missing_cust_idx = df.sample(frac=0.03, random_state=2).index
df.loc[missing_cust_idx, "CustomerID"] = np.nan

# 3. Some missing Description
missing_desc_idx = df.sample(frac=0.01, random_state=3).index
df.loc[missing_desc_idx, "Description"] = np.nan

# 4. A few zero / negative unit prices (data entry errors)
bad_price_idx = df.sample(frac=0.005, random_state=4).index
df.loc[bad_price_idx, "UnitPrice"] = 0.0

# 5. Some duplicate rows
dup_rows = df.sample(frac=0.01, random_state=5)
df = pd.concat([df, dup_rows], ignore_index=True)

df = df.sample(frac=1, random_state=7).reset_index(drop=True)  # shuffle

out_path = PROJECT_ROOT / "data" / "raw" / "online_retail_II.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Generated {len(df):,} rows -> {out_path}")
print(df.head())
