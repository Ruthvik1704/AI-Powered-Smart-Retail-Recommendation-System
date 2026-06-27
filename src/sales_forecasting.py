"""
sales_forecasting.py
----------------------
Forecasts monthly demand (revenue and units sold) using time-series
techniques, and benchmarks against a naive baseline (moving average).

Models:
    1. Baseline: 3-month trailing moving average
    2. Holt-Winters Exponential Smoothing (captures trend + seasonality)

Input:  data/processed/clean_transactions.csv
Output: outputs/forecast_plot.png
        outputs/forecast_report.txt
        data/processed/monthly_sales.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IN_PATH = PROJECT_ROOT / "data" / "processed" / "clean_transactions.csv"
OUT_DIR = PROJECT_ROOT / "outputs"
MONTHLY_OUT = PROJECT_ROOT / "data" / "processed" / "monthly_sales.csv"


def build_monthly_series(df: pd.DataFrame) -> pd.Series:
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    monthly = (
        df.set_index("InvoiceDate")
        .resample("MS")["TotalPrice"]
        .sum()
    )
    return monthly


def moving_average_baseline(series: pd.Series, window=3, horizon=3):
    """Naive baseline: predict next value as the trailing moving average."""
    preds = []
    history = list(series.values)
    for _ in range(horizon):
        pred = np.mean(history[-window:])
        preds.append(pred)
        history.append(pred)
    return preds


def evaluate_backtest(series: pd.Series, test_size=3):
    """Backtest both methods on the last `test_size` months."""
    train = series.iloc[:-test_size]
    test = series.iloc[-test_size:]

    # Baseline
    baseline_preds = moving_average_baseline(train, window=3, horizon=test_size)

    # Holt-Winters
    hw_model = ExponentialSmoothing(
        train, trend="add", seasonal=None, initialization_method="estimated"
    ).fit()
    hw_preds = hw_model.forecast(test_size)

    baseline_mae = mean_absolute_error(test.values, baseline_preds)
    hw_mae = mean_absolute_error(test.values, hw_preds.values)

    baseline_mape = mean_absolute_percentage_error(test.values, baseline_preds) * 100
    hw_mape = mean_absolute_percentage_error(test.values, hw_preds.values) * 100

    improvement = (baseline_mae - hw_mae) / baseline_mae * 100 if baseline_mae else 0

    return {
        "test_months": list(test.index.strftime("%Y-%m")),
        "actual": test.values.tolist(),
        "baseline_preds": [round(p, 2) for p in baseline_preds],
        "holt_winters_preds": [round(p, 2) for p in hw_preds.values.tolist()],
        "baseline_mae": round(baseline_mae, 2),
        "holt_winters_mae": round(hw_mae, 2),
        "baseline_mape_pct": round(baseline_mape, 2),
        "holt_winters_mape_pct": round(hw_mape, 2),
        "error_reduction_pct": round(improvement, 1),
    }


def forecast_future(series: pd.Series, horizon=3):
    model = ExponentialSmoothing(
        series, trend="add", seasonal=None, initialization_method="estimated"
    ).fit()
    future = model.forecast(horizon)
    return future


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_PATH)

    monthly = build_monthly_series(df)
    monthly.to_csv(MONTHLY_OUT, header=["TotalRevenue"])

    print(f"Monthly series length: {len(monthly)} months")
    print(monthly.tail())

    metrics = evaluate_backtest(monthly, test_size=3)
    print("\n=== Backtest results (last 3 months) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    future = forecast_future(monthly, horizon=3)
    print("\n=== Forecast: next 3 months ===")
    print(future)

    # Plot
    plt.figure(figsize=(11, 6))
    plt.plot(monthly.index, monthly.values, label="Actual", marker="o")
    plt.plot(future.index, future.values, label="Forecast (Holt-Winters)",
              marker="o", linestyle="--", color="tab:red")
    plt.axvline(monthly.index[-1], color="gray", linestyle=":", alpha=0.6)
    plt.title("Monthly Revenue: Actual vs Forecast")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "forecast_plot.png", dpi=150)
    plt.close()

    with open(OUT_DIR / "forecast_report.txt", "w") as f:
        f.write("SALES FORECASTING REPORT\n")
        f.write("=" * 40 + "\n\n")
        f.write("Models compared:\n")
        f.write("  1. Baseline: 3-month trailing moving average\n")
        f.write("  2. Holt-Winters Exponential Smoothing (additive trend)\n\n")
        f.write("Backtest (held-out last 3 months):\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v}\n")
        f.write(f"\nForecast for next 3 months (Holt-Winters):\n")
        for date, val in future.items():
            f.write(f"  {date.strftime('%Y-%m')}: {val:,.2f}\n")

    print(f"\nSaved -> {MONTHLY_OUT}")
    print(f"Saved -> {OUT_DIR / 'forecast_plot.png'}")
    print(f"Saved -> {OUT_DIR / 'forecast_report.txt'}")


if __name__ == "__main__":
    main()
