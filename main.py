"""
main.py
---------
Runs the full pipeline end-to-end, in order:

    1. generate_data.py        (skip this step if you've supplied real data)
    2. clean_data.py
    3. eda.py
    4. customer_segmentation.py
    5. sales_forecasting.py
    6. recommendation_engine.py
    7. sql_analysis.py

Usage:
    python main.py                  # full pipeline, generates synthetic data
    python main.py --skip-generate  # use existing data/raw/online_retail_II.csv
                                     # (e.g. the real Online Retail II dataset)
"""

import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).parent / "src"

STEPS = [
    ("generate_data.py", "Generating synthetic retail dataset"),
    ("clean_data.py", "Cleaning raw data"),
    ("eda.py", "Running exploratory data analysis"),
    ("customer_segmentation.py", "Building customer segments (K-Means + Logistic Regression)"),
    ("sales_forecasting.py", "Forecasting monthly sales (Holt-Winters vs baseline)"),
    ("recommendation_engine.py", "Building & evaluating the recommendation engine"),
    ("sql_analysis.py", "Running SQL analysis + Tableau export"),
]


def run_step(script_name: str, description: str):
    print("\n" + "=" * 70)
    print(f"STEP: {description}")
    print("=" * 70)
    result = subprocess.run([sys.executable, str(SRC_DIR / script_name)])
    if result.returncode != 0:
        print(f"\n[FAILED] {script_name} exited with code {result.returncode}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description="Run the retail recommendation system pipeline.")
    parser.add_argument("--skip-generate", action="store_true",
                         help="Skip synthetic data generation (use your own data/raw/online_retail_II.csv)")
    args = parser.parse_args()

    steps = STEPS[1:] if args.skip_generate else STEPS

    for script_name, description in steps:
        run_step(script_name, description)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE. See the outputs/ folder for charts and reports,")
    print("and data/processed/tableau_export.csv for the Tableau dashboard.")
    print("=" * 70)


if __name__ == "__main__":
    main()
