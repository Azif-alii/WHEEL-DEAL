"""Author: Azif Ali | Role: Team Lead, ETL Pipeline | Project: WheelDeal

End-to-end ETL pipeline for the WheelDeal project.
Runs Extract (raw CSV + validation), Transform (preprocessing + feature engineering),
and Load (CSV + SQLite), and writes reports/etl_log.md.
Run from wheeldeal/ with: python src/pipeline.py
"""

import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from feature_engineering import add_features
from preprocessing import clean_data

EXPECTED_COLUMNS = [
    "year", "make", "model", "trim", "body", "transmission", "vin", "state",
    "condition", "odometer", "color", "interior", "seller", "mmr",
    "sellingprice", "saledate",
]


# ------------------------------------------------------------------
# Extract & Validation
# ------------------------------------------------------------------
def extract_raw(path):
    """Read raw CSV and verify all 16 expected columns exist without modifying data/raw/."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Raw CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path, on_bad_lines="skip")
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Raw CSV is missing expected columns: {missing_cols}")

    print(f"Extracted raw data: {df.shape[0]:,} rows x {df.shape[1]} columns from {csv_path}")
    return df


def validate(df, stage):
    """Check non-empty rows, required columns, and positive sellingprice/mmr."""
    is_empty = bool(df.empty)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in df.columns]

    non_positive_sellingprice = (
        int((pd.to_numeric(df["sellingprice"], errors="coerce") <= 0).sum())
        if "sellingprice" in df.columns
        else None
    )
    non_positive_mmr = (
        int((pd.to_numeric(df["mmr"], errors="coerce") <= 0).sum())
        if "mmr" in df.columns
        else None
    )

    passed = (
        (not is_empty)
        and (len(missing_columns) == 0)
        and (non_positive_sellingprice == 0)
        and (non_positive_mmr == 0)
    )
    return {
        "stage": stage,
        "row_count": int(len(df)),
        "column_count": int(df.shape[1]),
        "is_empty": is_empty,
        "missing_columns": missing_columns,
        "non_positive_sellingprice_count": non_positive_sellingprice,
        "non_positive_mmr_count": non_positive_mmr,
        "passed": bool(passed),
    }


# ------------------------------------------------------------------
# Load
# ------------------------------------------------------------------
def _check_not_in_raw(output_path):
    """Prevent accidental writes inside the read-only data/raw/ directory."""
    resolved = Path(output_path).resolve()
    parts_lower = [part.lower() for part in resolved.parts]
    for idx in range(len(parts_lower) - 1):
        if parts_lower[idx] == "data" and parts_lower[idx + 1] == "raw":
            raise ValueError(f"Refusing to write inside read-only data/raw folder: {resolved}")
    return resolved


def load_processed(df, csv_path, db_path, table_name="car_sales"):
    """Save processed DataFrame to CSV and a SQLite table."""
    safe_csv = _check_not_in_raw(csv_path)
    safe_db = _check_not_in_raw(db_path)
    safe_csv.parent.mkdir(parents=True, exist_ok=True)
    safe_db.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(safe_csv, index=False)
    with sqlite3.connect(safe_db) as conn:
        df.to_sql(table_name, conn, if_exists="replace", index=False)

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


# ------------------------------------------------------------------
# Pipeline Orchestration & Logging
# ------------------------------------------------------------------
def _format_validation_status(result):
    status = "PASS" if result["passed"] else "FAIL"
    return (
        f"{status} (empty={result['is_empty']}, "
        f"missing_cols={len(result['missing_columns'])}, "
        f"bad_price={result['non_positive_sellingprice_count']}, "
        f"bad_mmr={result['non_positive_mmr_count']})"
    )


def save_etl_log(log_df, output_path, total_seconds):
    """Write stage summary table to reports/etl_log.md."""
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


def _run_stage(log_rows, stage_label, rows_in, fn, *args, val_stage):
    start = time.perf_counter()
    df_out = fn(*args)
    val_result = validate(df_out, stage=val_stage)
    log_rows.append(
        {
            "stage": stage_label,
            "rows_in": len(df_out) if rows_in is None else rows_in,
            "rows_out": len(df_out),
            "columns": df_out.shape[1],
            "time_seconds": round(time.perf_counter() - start, 2),
            "validation_result": _format_validation_status(val_result),
        }
    )
    return df_out, val_result


def run_etl(raw_path, features_csv_path, db_path, etl_log_path, table_name="car_sales"):
    """Execute Extract -> Transform (Clean + Features) -> Load and log each stage."""
    log_rows = []
    pipeline_start = time.perf_counter()

    df_raw, _ = _run_stage(log_rows, "1. Extract (extract_raw)", None, extract_raw, raw_path, val_stage="extract")
    df_clean, _ = _run_stage(log_rows, "2a. Transform - Clean (clean_data)", len(df_raw), clean_data, df_raw, val_stage="transform_clean")
    df_features, _ = _run_stage(log_rows, "2b. Transform - Features (add_features)", len(df_clean), add_features, df_clean, val_stage="transform_features")

    stage_start = time.perf_counter()
    val_load = validate(df_features, stage="load")
    if not val_load["passed"]:
        raise ValueError(f"Load aborted because validation failed: {val_load}")
    load_processed(df_features, features_csv_path, db_path, table_name=table_name)
    log_rows.append(
        {
            "stage": "3. Load (CSV + SQLite car_sales)",
            "rows_in": len(df_features),
            "rows_out": len(df_features),
            "columns": df_features.shape[1],
            "time_seconds": round(time.perf_counter() - stage_start, 2),
            "validation_result": _format_validation_status(val_load),
        }
    )

    total_seconds = time.perf_counter() - pipeline_start
    etl_log_df = pd.DataFrame(log_rows)
    saved_log = save_etl_log(etl_log_df, etl_log_path, total_seconds)
    print(f"Saved ETL log to: {saved_log} (total time: {total_seconds:.2f}s)")
    return etl_log_df


def main():
    """Run the WheelDeal ETL pipeline using default project paths."""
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
