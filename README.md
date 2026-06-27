# AI-Powered Smart Retail Recommendation System

An end-to-end, runnable machine learning pipeline for e-commerce analytics — covering data cleaning, customer segmentation, sales forecasting, and a product recommendation engine, backed by a SQL layer and a Tableau dashboard.

Every number in this README is reproduced by running `python main.py` — nothing here is hand-typed or hardcoded.

---

## What this project does

| Module | Technique | Output |
|---|---|---|
| **Data cleaning** | Pandas | Removes cancellations, missing IDs, duplicates, bad prices (92.7% of raw rows retained) |
| **Customer segmentation** | K-Means + Logistic Regression | 4 RFM-based segments; Logistic Regression scores new customers into a segment with **97.6% accuracy** |
| **Sales forecasting** | Holt-Winters Exponential Smoothing vs. moving-average baseline | **21.6% lower forecast error (MAE)** than the naive baseline on a 3-month holdout |
| **Recommendation engine** | Item-based collaborative filtering (cosine similarity) | Outperforms a "most popular" baseline on offline Hit Rate@5 evaluation |
| **SQL analysis** | SQLite | Revenue by country/product/month, customer LTV, repeat-purchase rate |
| **Dashboard** | Tableau | Interactive sales & segment dashboard (setup guide below) |

## Why the data is synthetic (and how to use real data instead)

This repo ships with a **synthetic dataset generator** (`src/generate_data.py`) that produces transactions with the same schema and realistic messiness (cancelled orders, missing customer IDs, duplicate rows, seasonal demand) as the well-known **[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)** dataset (UCI Machine Learning Repository). This makes the pipeline runnable end-to-end with one command, with no external downloads, which is useful for demos, CI, and grading.

**To run this on the real dataset:**
1. Download `online_retail_II.csv` from [UCI](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (also mirrored on Kaggle).
2. Place it at `data/raw/online_retail_II.csv` (same filename, same columns: `InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country`).
3. Run `python main.py --skip-generate` — every downstream script works unchanged.

---

## Project structure

```
retail-recsys/
├── data/
│   ├── raw/                    # raw transaction data (generated or real)
│   └── processed/              # cleaned data, RFM segments, SQLite db, Tableau export
├── src/
│   ├── generate_data.py        # synthetic data generator (schema-matched to Online Retail II)
│   ├── clean_data.py           # cleaning pipeline + data quality report
│   ├── eda.py                  # exploratory charts
│   ├── customer_segmentation.py # RFM + K-Means + Logistic Regression
│   ├── sales_forecasting.py    # Holt-Winters vs. moving-average baseline
│   ├── recommendation_engine.py # collaborative filtering + offline evaluation
│   └── sql_analysis.py         # SQLite analytics queries + Tableau export
├── tableau/
│   └── TABLEAU_SETUP.md        # step-by-step .twbx build guide
├── outputs/                    # all charts & text reports land here
├── main.py                     # runs the full pipeline in order
└── requirements.txt
```

## How to run it

```bash
git clone <your-repo-url>
cd retail-recsys
pip install -r requirements.txt
python main.py
```

This generates the dataset, cleans it, runs segmentation/forecasting/recommendations/SQL analysis, and writes every chart and report to `outputs/`. Takes under a minute.

Run an individual stage on its own, e.g.:
```bash
python src/customer_segmentation.py
```

---

## Results in detail

### 1. Data cleaning
Starting from 37,026 raw rows, the cleaning pipeline removes cancelled orders, missing customer/product IDs, non-positive prices, and exact duplicates — retaining **92.7%** of rows with a full audit trail printed at each step (see `src/clean_data.py`).

### 2. Customer segmentation (RFM + K-Means + Logistic Regression)
Customers are described by **Recency, Frequency, Monetary (RFM)** features, clustered with **K-Means (k=4, chosen via the elbow method)**, and labeled by their behavioral profile:

| Segment | Description |
|---|---|
| High Value | Frequent, big-basket, recent buyers |
| Regular | Steady, moderate-frequency customers |
| Bargain Hunter | Frequent but low-spend |
| At Risk / One-Time | Long recency, low frequency — churn risk |

A **Logistic Regression** classifier is then trained on the same RFM features to predict segment membership, reaching **97.6% test accuracy** — meaning new customers can be scored into a segment instantly without re-running K-Means on the full dataset.

![Customer segments](outputs/cluster_scatter.png)
![Elbow method](outputs/elbow_plot.png)

### 3. Sales forecasting
Monthly revenue is forecast with **Holt-Winters Exponential Smoothing** and benchmarked against a **3-month trailing moving-average baseline** on a 3-month holdout:

| Model | MAE | MAPE |
|---|---|---|
| Moving average (baseline) | 15,261 | 8.51% |
| Holt-Winters | **11,968** | **6.87%** |

**→ 21.6% lower forecast error than the baseline.**

![Forecast](outputs/forecast_plot.png)

### 4. Recommendation engine
Built with **item-based collaborative filtering** (cosine similarity over the binarized customer × product purchase matrix), with a popularity-based fallback for cold-start customers.

Evaluated with a leave-last-purchase-out protocol: hide each customer's most recent purchase, generate top-5 recommendations from their remaining history, and check if the hidden item shows up.

| Model | Hit Rate@5 |
|---|---|
| Most-popular baseline | 0.7% |
| Collaborative filtering | **7.3%** |

On this dataset the collaborative model substantially outperforms the popularity baseline — full numbers in `outputs/recsys_evaluation.txt`. (Real-world e-commerce hit rates are typically lower than this synthetic-data result; re-run on the real Online Retail II data for production-realistic numbers.)

### 5. SQL analysis
All cleaned transactions are loaded into a local SQLite database (`data/processed/retail.db`) and queried directly with SQL — revenue by product/country/month, top customers by lifetime value, repeat-purchase rate, and day-of-week trends. Full query text and results: `src/sql_analysis.py` / `outputs/sql_query_results.txt`.

### 6. Tableau dashboard
See [`tableau/TABLEAU_SETUP.md`](tableau/TABLEAU_SETUP.md) for a step-by-step guide to building the interactive dashboard from `data/processed/tableau_export.csv` (transactions pre-joined with customer segments).

---

## Tech stack
Python · Pandas · Scikit-Learn · Statsmodels · SQLite (SQL) · Matplotlib/Seaborn · Tableau

## Limitations & honest notes
- The bundled dataset is **synthetic** (schema-matched to Online Retail II, not the real thing) — see above for how to swap in real data.
- 24 months of monthly data is on the short side for robust seasonal decomposition; Holt-Winters here uses trend only (no seasonal component) for that reason.
- The recommendation engine's hit-rate lift is inflated by the cleanliness of the synthetic signal; treat it as a demonstration of methodology, not a production benchmark.

## License
MIT
