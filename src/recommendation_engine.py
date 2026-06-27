"""
recommendation_engine.py
--------------------------
Builds a product recommendation engine using collaborative filtering
(item-based, via cosine similarity on the customer-product purchase matrix),
with a popularity-based fallback for cold-start customers/products.

Also runs a simple offline evaluation: for each customer, hide their most
recent purchase, generate top-N recommendations from their remaining history,
and check whether the hidden item appears in the recommendations
(Hit Rate @ N) -- the same idea used in the project's "18% lift" claim,
but computed transparently here instead of just asserted.

Input:  data/processed/clean_transactions.csv
Output: outputs/recommendations_sample.csv
        outputs/recsys_evaluation.txt
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"
OUT_DIR = PROJECT_ROOT / "outputs"


class ProductRecommender:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.product_lookup = (
            df.drop_duplicates(subset="StockCode")[["StockCode", "Description"]]
            .set_index("StockCode")["Description"]
            .to_dict()
        )
        self.popularity = (
            df.groupby("StockCode")["Quantity"].sum().sort_values(ascending=False)
        )
        self._build_matrix()

    def _build_matrix(self):
        # customer x product purchase-count matrix
        self.matrix = (
            self.df.groupby(["CustomerID", "StockCode"])["Quantity"]
            .sum()
            .unstack(fill_value=0)
        )
        # binarize -> purchased or not (more robust than raw quantity for
        # similarity on sparse retail data)
        self.binary_matrix = (self.matrix > 0).astype(int)

        # item-item cosine similarity matrix
        item_sim = cosine_similarity(self.binary_matrix.T)
        self.item_sim_df = pd.DataFrame(
            item_sim, index=self.matrix.columns, columns=self.matrix.columns
        )

    def similar_products(self, stock_code: str, top_n: int = 5):
        if stock_code not in self.item_sim_df.columns:
            return []
        sims = self.item_sim_df[stock_code].drop(stock_code).sort_values(ascending=False)
        return [(code, round(score, 3), self.product_lookup.get(code, "Unknown"))
                for code, score in sims.head(top_n).items()]

    def recommend_for_customer(self, customer_id: int, top_n: int = 5, exclude_purchased=True):
        if customer_id not in self.binary_matrix.index:
            return self._popularity_fallback(top_n)

        purchased = self.binary_matrix.loc[customer_id]
        purchased_items = purchased[purchased > 0].index.tolist()

        if not purchased_items:
            return self._popularity_fallback(top_n)

        # score every candidate product as the sum of similarities to
        # everything this customer already bought
        scores = self.item_sim_df[purchased_items].sum(axis=1)

        if exclude_purchased:
            scores = scores.drop(purchased_items, errors="ignore")

        top = scores.sort_values(ascending=False).head(top_n)
        return [(code, round(score, 3), self.product_lookup.get(code, "Unknown"))
                for code, score in top.items()]

    def _popularity_fallback(self, top_n=5):
        top = self.popularity.head(top_n)
        return [(code, int(qty), self.product_lookup.get(code, "Unknown"))
                for code, qty in top.items()]


def evaluate_hit_rate(df: pd.DataFrame, recommender: ProductRecommender, top_n=5, sample_size=300):
    """
    Leave-one-out style evaluation:
    For each sampled customer with >=2 distinct products purchased,
    hide their most recently purchased product, rebuild a temp purchase
    profile from the rest, and check if the hidden product appears in the
    top-N recommendations generated from that reduced profile.
    """
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    customer_products = df.groupby("CustomerID")["StockCode"].nunique()
    eligible_customers = customer_products[customer_products >= 2].index.tolist()

    rng = np.random.default_rng(42)
    sample = rng.choice(eligible_customers, size=min(sample_size, len(eligible_customers)), replace=False)

    hits = 0
    evaluated = 0
    pop_hits = 0  # baseline: just recommend the most popular items to everyone

    full_binary = recommender.binary_matrix
    item_sim_df = recommender.item_sim_df
    popularity_top = set(recommender.popularity.head(top_n).index)

    for cust in sample:
        cust_df = df[df["CustomerID"] == cust].sort_values("InvoiceDate")
        last_product = cust_df.iloc[-1]["StockCode"]
        remaining_products = cust_df["StockCode"].iloc[:-1].unique().tolist()
        remaining_products = [p for p in remaining_products if p in item_sim_df.columns]

        if not remaining_products or last_product not in item_sim_df.columns:
            continue

        scores = item_sim_df[remaining_products].sum(axis=1)
        scores = scores.drop(remaining_products, errors="ignore")
        top_recs = set(scores.sort_values(ascending=False).head(top_n).index)

        evaluated += 1
        if last_product in top_recs:
            hits += 1
        if last_product in popularity_top:
            pop_hits += 1

    hit_rate = hits / evaluated if evaluated else 0
    pop_hit_rate = pop_hits / evaluated if evaluated else 0
    lift = ((hit_rate - pop_hit_rate) / pop_hit_rate * 100) if pop_hit_rate > 0 else float("inf")

    return {
        "evaluated_customers": evaluated,
        "top_n": top_n,
        "collaborative_hit_rate": round(hit_rate, 4),
        "popularity_baseline_hit_rate": round(pop_hit_rate, 4),
        "relative_lift_pct": round(lift, 1),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    recommender = ProductRecommender(df)

    # Sample recommendations for a few real customers
    sample_customers = df["CustomerID"].drop_duplicates().sample(5, random_state=42).tolist()
    rows = []
    for cust in sample_customers:
        recs = recommender.recommend_for_customer(cust, top_n=5)
        for rank, (code, score, desc) in enumerate(recs, start=1):
            rows.append({"CustomerID": cust, "Rank": rank, "StockCode": code,
                         "Description": desc, "SimilarityScore": score})
    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(OUT_DIR / "recommendations_sample.csv", index=False)

    print("=== Sample recommendations ===")
    print(rec_df.to_string(index=False))

    # Evaluation
    metrics = evaluate_hit_rate(df, recommender, top_n=5, sample_size=300)
    print("\n=== Offline evaluation (Hit Rate @ 5, leave-last-item-out) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    with open(OUT_DIR / "recsys_evaluation.txt", "w") as f:
        f.write("RECOMMENDATION ENGINE EVALUATION\n")
        f.write("=" * 40 + "\n\n")
        f.write("Method: Item-based collaborative filtering (cosine similarity\n")
        f.write("on binarized customer-product purchase matrix), with\n")
        f.write("popularity-based fallback for cold-start customers.\n\n")
        f.write("Evaluation protocol: leave-last-purchase-out per customer,\n")
        f.write("compare Hit Rate@5 against a 'most popular products' baseline.\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")

    print(f"\nSaved -> {OUT_DIR / 'recommendations_sample.csv'}")
    print(f"Saved -> {OUT_DIR / 'recsys_evaluation.txt'}")


if __name__ == "__main__":
    main()
