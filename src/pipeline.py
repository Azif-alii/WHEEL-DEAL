"""Author: Azif Ali | Role: Team Lead, ETL Pipeline | Project: WheelDeal

This file runs the complete WheelDeal ETL pipeline in 3 clear steps:
    1. EXTRACT   - Read data/raw/car_prices.csv (never modifies raw data)
    2. TRANSFORM - Clean data + add engineered features
    3. LOAD      - Save output to CSV and SQLite database (table: car_sales)

How to run (from wheeldeal/):
    python src/pipeline.py
"""

import sqlite3
import sys
import time
from pathlib import Path
import pandas as pd

# Allow importing preprocessing.py and feature_engineering.py from src/.
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from preprocessing import clean_data
from feature_engineering import add_features

# The 16 columns that must exist in the raw car_prices.csv file.
EXPECTED_COLUMNS = [
    "year", "make", "model", "trim", "body", "transmission", "vin", "state",
    "condition", "odometer", "color", "interior", "seller", "mmr",
    "sellingprice", "saledate",
]


# ==============================================================================
# Step 1: Extract Raw Data & Validate
# ==============================================================================

def extract_raw(path):
    """Read the raw CSV file and make sure all 16 expected columns are present."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path, on_bad_lines="skip")

    # Check if any required column is missing.
    missing_cols = []
    for col in EXPECTED_COLUMNS:
        if col not in df.columns:
            missing_cols.append(col)
    if missing_cols:
        raise ValueError(f"Raw CSV is missing expected columns: {missing_cols}")

    print(f"Extracted raw data: {df.shape[0]:,} rows x {df.shape[1]} columns from {csv_path}")
    return df


def validate(df, stage):
    """Run simple health checks on the DataFrame after each pipeline step.

    Checks:
    - Table is not empty
    - All 16 expected columns are present
    - sellingprice and mmr have no zero or negative values
    """
    is_empty = bool(df.empty)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]

    bad_price = 0
    if "sellingprice" in df.columns:
        prices = pd.to_numeric(df["sellingprice"], errors="coerce")
        bad_price = int((prices <= 0).sum())

    bad_mmr = 0
    if "mmr" in df.columns:
        mmr_values = pd.to_numeric(df["mmr"], errors="coerce")
        bad_mmr = int((mmr_values <= 0).sum())

    passed = (not is_empty) and (len(missing_columns) == 0) and (bad_price == 0) and (bad_mmr == 0)

    return {
        "stage": stage,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "is_empty": is_empty,
        "missing_columns": missing_columns,
        "non_positive_sellingprice_count": bad_price,
        "non_positive_mmr_count": bad_mmr,
        "passed": bool(passed),
    }


def make_status_text(result):
    """Turn a validation dictionary into a short readable PASS/FAIL string."""
    status = "PASS" if result["passed"] else "FAIL"
    return (
        f"{status} (empty={result['is_empty']}, "
        f"missing_cols={len(result['missing_columns'])}, "
        f"bad_price={result['non_positive_sellingprice_count']}, "
        f"bad_mmr={result['non_positive_mmr_count']})"
    )


# ==============================================================================
# Step 2: Load Processed Data to CSV and SQLite
# ==============================================================================

def _check_not_in_raw(output_path):
    """Safety guard: stop immediately if code tries to overwrite data/raw/."""
    resolved = Path(output_path).resolve()
    parts = [part.lower() for part in resolved.parts]
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] == "raw":
            raise ValueError(f"Refusing to write inside read-only data/raw folder: {resolved}")
    return resolved


def load_processed(df, csv_path, db_path, table_name="car_sales"):
    """Save the final processed table to both a CSV file and a SQLite database."""
    safe_csv = _check_not_in_raw(csv_path)
    safe_db = _check_not_in_raw(db_path)

    # Create parent folders if they do not exist yet.
    safe_csv.parent.mkdir(parents=True, exist_ok=True)
    safe_db.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV output.
    df.to_csv(safe_csv, index=False)

    # Save SQLite table (replaces old table cleanly on every run).
    conn = sqlite3.connect(safe_db)
    try:
        df.to_sql(table_name, conn, if_exists="replace", index=False)
    finally:
        conn.close()

    print(
        f"Loaded {len(df):,} rows into CSV ({safe_csv}) "
        f"and SQLite table '{table_name}' ({safe_db})."
    )
    return {
        "csv_path": str(safe_csv),
        "db_path": str(safe_db),
        "table_name": table_name,
        "rows_loaded": int(len(df)),
    }


# ==============================================================================
# Step 3: Save ETL Summary Log & Run All Stages in Order
# ==============================================================================

def save_etl_log(log_df, output_path, total_seconds):
    """Write a simple Markdown table showing rows, time, and checks per stage."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "Author: Azif Ali | Role: Team Lead, ETL Pipeline | Project: WheelDeal",
        "",
        "# WheelDeal — ETL Pipeline Run Log",
        "",
        f"Total pipeline time: **{total_seconds:.2f} seconds**.",
        "",
        "| Stage | Rows In | Rows Out | Columns | Time Taken (s) | Validation Result |",
        "|-------|--------:|---------:|--------:|---------------:|-------------------|",
    ]
    for _, row in log_df.iterrows():
        lines.append(
            f"| {row['stage']} | {row['rows_in']:,} | {row['rows_out']:,} | "
            f"{row['columns']} | {row['time_seconds']:.2f} | {row['validation_result']} |"
        )
    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def run_etl(raw_path, features_csv_path, db_path, etl_log_path, table_name="car_sales"):
    """Run Extract -> Clean -> Add Features -> Load directly step by step."""
    log_rows = []
    pipeline_start = time.time()

    # Stage 1: EXTRACT raw CSV
    start = time.time()
    df_raw = extract_raw(raw_path)
    val_extract = validate(df_raw, stage="extract")
    log_rows.append({
        "stage": "1. Extract (extract_raw)",
        "rows_in": len(df_raw),
        "rows_out": len(df_raw),
        "columns": df_raw.shape[1],
        "time_seconds": round(time.time() - start, 2),
        "validation_result": make_status_text(val_extract),
    })

    # Stage 2a: TRANSFORM - Clean data
    start = time.time()
    df_clean = clean_data(df_raw)
    val_clean = validate(df_clean, stage="transform_clean")
    log_rows.append({
        "stage": "2a. Transform - Clean (clean_data)",
        "rows_in": len(df_raw),
        "rows_out": len(df_clean),
        "columns": df_clean.shape[1],
        "time_seconds": round(time.time() - start, 2),
        "validation_result": make_status_text(val_clean),
    })

    # Stage 2b: TRANSFORM - Create engineered features
    start = time.time()
    df_features = add_features(df_clean)
    val_features = validate(df_features, stage="transform_features")
    log_rows.append({
        "stage": "2b. Transform - Features (add_features)",
        "rows_in": len(df_clean),
        "rows_out": len(df_features),
        "columns": df_features.shape[1],
        "time_seconds": round(time.time() - start, 2),
        "validation_result": make_status_text(val_features),
    })

    # Stage 3: LOAD outputs to CSV and SQLite (only if validation passes)
    start = time.time()
    val_load = validate(df_features, stage="load")
    if not val_load["passed"]:
        raise ValueError(f"Load aborted because validation failed: {val_load}")

    load_processed(df_features, features_csv_path, db_path, table_name=table_name)
    log_rows.append({
        "stage": "3. Load (CSV + SQLite car_sales)",
        "rows_in": len(df_features),
        "rows_out": len(df_features),
        "columns": df_features.shape[1],
        "time_seconds": round(time.time() - start, 2),
        "validation_result": make_status_text(val_load),
    })

    # Save summary log report.
    total_seconds = time.time() - pipeline_start
    etl_log_df = pd.DataFrame(log_rows)
    saved_log = save_etl_log(etl_log_df, etl_log_path, total_seconds)
    print(f"Saved ETL log to: {saved_log} (total time: {total_seconds:.2f}s)")
    return etl_log_df


def main():
    """Run the WheelDeal ETL pipeline using the default project paths."""
    project_root = Path(__file__).resolve().parent.parent
    log_df = run_etl(
        raw_path=project_root / "data" / "raw" / "car_prices.csv",
        features_csv_path=project_root / "data" / "processed" / "car_prices_features.csv",
        db_path=project_root / "data" / "processed" / "wheeldeal.db",
        etl_log_path=project_root / "reports" / "etl_log.md",
        table_name="car_sales",
    )
    print("\nETL Pipeline Summary:")
    print(log_df.to_string(index=False))
    return log_df


if __name__ == "__main__":
    main()
