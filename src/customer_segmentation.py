"""
customer_segmentation.py
-------------------------
Builds customer segments using RFM (Recency, Frequency, Monetary) features.

1. K-Means clustering -> unsupervised segments (e.g. "High Value", "At Risk",
   "Regular", "One-Time Buyers")
2. Logistic Regression -> supervised classifier trained to predict the
   cluster label from RFM features (demonstrates a typical pattern: use
   unsupervised clustering to create labels, then train a fast supervised
   model so new/incoming customers can be scored in real time without
   re-running K-Means on the whole dataset)

Input:  data/processed/clean_transactions.csv
Output: data/processed/customer_segments.csv
        outputs/segmentation_report.txt
        outputs/elbow_plot.png
        outputs/cluster_scatter.png
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import timedelta

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"
OUT_DIR = PROJECT_ROOT / "outputs"
SEG_OUT_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    snapshot_date = df["InvoiceDate"].max() + timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    return rfm


def label_clusters(rfm: pd.DataFrame, cluster_col="Cluster") -> dict:
    """Assign human-readable labels to numeric cluster IDs based on
    their average RFM profile (higher monetary+frequency, lower recency
    = better customer)."""
    profile = rfm.groupby(cluster_col)[["Recency", "Frequency", "Monetary"]].mean()
    # Composite score: high frequency & monetary is good, high recency is bad
    profile["score"] = (
        profile["Frequency"].rank() + profile["Monetary"].rank() - profile["Recency"].rank()
    )
    ranked = profile.sort_values("score", ascending=False).index.tolist()

    label_names = ["High Value", "Regular", "Bargain Hunter", "At Risk / One-Time"]
    # if fewer/more clusters than labels, pad safely
    labels = {cid: label_names[i] if i < len(label_names) else f"Segment {i}"
              for i, cid in enumerate(ranked)}
    return labels


def run_kmeans(rfm: pd.DataFrame, k: int = 4):
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # Elbow plot for choosing k
    inertias = []
    k_range = range(2, 9)
    for k_test in k_range:
        km = KMeans(n_clusters=k_test, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    plt.figure(figsize=(7, 5))
    plt.plot(list(k_range), inertias, marker="o")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method for Optimal k")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "elbow_plot.png", dpi=150)
    plt.close()

    # Final model
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm["Cluster"] = kmeans.fit_predict(X_scaled)

    labels_map = label_clusters(rfm)
    rfm["Segment"] = rfm["Cluster"].map(labels_map)

    # PCA for 2D visualization
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    rfm["PCA1"], rfm["PCA2"] = coords[:, 0], coords[:, 1]

    plt.figure(figsize=(8, 6))
    for seg in rfm["Segment"].unique():
        subset = rfm[rfm["Segment"] == seg]
        plt.scatter(subset["PCA1"], subset["PCA2"], label=seg, alpha=0.6, s=25)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.title("Customer Segments (K-Means, PCA-reduced)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "cluster_scatter.png", dpi=150)
    plt.close()

    return rfm, scaler, kmeans, labels_map


def run_logistic_classifier(rfm: pd.DataFrame):
    """Train a Logistic Regression model to predict Segment from RFM
    features -- lets new customers be scored without re-clustering."""
    X = rfm[["Recency", "Frequency", "Monetary"]]
    y = rfm["Segment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_s, y_train)

    y_pred = clf.predict(X_test_s)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    return clf, acc, report


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    rfm = build_rfm(df)
    rfm, scaler, kmeans, labels_map = run_kmeans(rfm, k=4)
    clf, acc, report = run_logistic_classifier(rfm)

    print("=== K-Means Segment Sizes ===")
    print(rfm["Segment"].value_counts())
    print("\n=== Logistic Regression (predicting segment from RFM) ===")
    print(f"Accuracy: {acc:.3f}")
    print(report)

    rfm.to_csv(SEG_OUT_PATH, index=False)

    with open(OUT_DIR / "segmentation_report.txt", "w") as f:
        f.write("CUSTOMER SEGMENTATION REPORT\n")
        f.write("=" * 40 + "\n\n")
        f.write("Segment sizes:\n")
        f.write(rfm["Segment"].value_counts().to_string())
        f.write("\n\nSegment profiles (mean RFM):\n")
        f.write(rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(2).to_string())
        f.write(f"\n\nLogistic Regression accuracy (segment prediction): {acc:.3f}\n\n")
        f.write(report)

    print(f"\nSaved -> {SEG_OUT_PATH}")
    print(f"Saved -> {OUT_DIR / 'segmentation_report.txt'}")
    print(f"Saved -> {OUT_DIR / 'elbow_plot.png'}")
    print(f"Saved -> {OUT_DIR / 'cluster_scatter.png'}")


if __name__ == "__main__":
    main()
