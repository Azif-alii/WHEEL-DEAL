"""Author: Georgekutty Tom | Role: Data Understanding, Preprocessing, and EDA | Project: WheelDeal

Preprocessing module for cleaning the raw WheelDeal car auction dataset.
Never modifies data/raw/; writes cleaned outputs only when called with a
destination inside data/processed/ or reports/.
"""

# Path lets us build safe file paths across Windows, Mac, and Linux
from pathlib import Path
# pandas handles data tables and missing-value operations
import pandas as pd


# Placeholder strings that represent missing data rather than real text values
PLACEHOLDER_VALUES = {"", "-", "--", "—", "–", "n/a", "na", "null", "none"}

# Canonical lowercased names for abbreviated, misspelled, or split car brands
MAKE_STANDARD_MAP = {
    "chev truck": "chevrolet",
    "dodge tk": "dodge",
    "dot": "dodge",  # Verified as a 1998 Dodge Durango in raw data
    "ford tk": "ford",
    "ford truck": "ford",
    "gmc truck": "gmc",
    "hyundai tk": "hyundai",
    "landrover": "land rover",
    "mazda tk": "mazda",
    "mercedes": "mercedes-benz",
    "mercedes-b": "mercedes-benz",
    "vw": "volkswagen",
}

# Canonical lowercased names for punctuation and spacing variants in car models
MODEL_STANDARD_MAP = {
    "cv tradesman": "c/v tradesman",
    "e150": "e-150",
    "e250": "e-250",
    "e350": "e-350",
    "f150": "f-150",
    "f250": "f-250",
    "mazdaspeed 3": "mazdaspeed3",
    "rangerover": "range rover",
    "rx8": "rx-8",
    "s10": "s-10",
    "xl7": "xl-7",
}

# Canonical lowercased names for punctuation variants in body styles
BODY_STANDARD_MAP = {
    "regular-cab": "regular cab",
}

# Defensive spelling map for exterior colors (current raw colors already match once lowercased)
COLOR_STANDARD_MAP = {
    "grey": "gray",
    "off white": "off-white",
}


def parse_saledate(series):
    """Parse raw auction saledate strings into UTC datetime values.

    Purpose: Convert strings like 'Tue Dec 16 2014 12:30:00 GMT-0800 (PST)' into
        real datetime timestamps without inventing fake years for broken text.
    Inputs:
        series (pd.Series): Raw text column holding sale date strings.
    Output:
        pd.Series: Timezone-aware UTC datetime Series (invalid values become NaT).
    """
    # Remove the trailing timezone name in parentheses (such as ' (PST)' or ' (PDT)')
    cleaned = series.astype(str).str.strip().str.replace(r"\s*\([^)]*\)$", "", regex=True)

    # Parse strictly against the known format; errors='coerce' turns bad entries into NaT
    parsed = pd.to_datetime(
        cleaned,
        format="%a %b %d %Y %H:%M:%S GMT%z",
        errors="coerce",
        utc=True,
    )
    return parsed


def _record_log_entry(log_rows, step, rows_before, rows_after, reason):
    """Append one step's row-change summary to the cleaning log list.

    Purpose: Keep a consistent record of how many rows changed at every cleaning step.
    Inputs:
        log_rows (list): Running list of log dictionaries.
        step (str): Short name describing the cleaning step.
        rows_before (int): Row count right before the step ran.
        rows_after (int): Row count right after the step finished.
        reason (str): Plain-English explanation of why the step was applied.
    Output:
        None: Updates log_rows in place.
    """
    # Calculate how many rows were removed (negative or zero)
    rows_changed = rows_after - rows_before
    log_rows.append(
        {
            "step": step,
            "rows_before": int(rows_before),
            "rows_after": int(rows_after),
            "rows_changed": int(rows_changed),
            "reason": reason,
        }
    )


def standardize_text_columns(data):
    """Clean whitespace, lowercase text columns, replace placeholders, and unify spellings.

    Purpose: Make sure identical categories (like 'Kia' and 'kia', or 'VW' and
        'volkswagen') share one spelling and hidden blanks like '—' become NaN.
    Inputs:
        data (pd.DataFrame): DataFrame whose text columns need standardizing.
    Output:
        pd.DataFrame: Copy of the DataFrame with standardized text columns.
    """
    # Work on a copy so we do not accidentally alter the caller's table
    cleaned = data.copy()

    # Select both classic 'object' columns and pandas 3 'string' columns
    text_cols = cleaned.select_dtypes(include=["object", "string"]).columns.tolist()

    # Trim outer spaces, lowercase text, and turn placeholder tokens into real missing values
    for col in text_cols:
        # str.strip() removes leading/trailing spaces; str.lower() unifies capitalization
        normalized = cleaned[col].str.strip().str.lower()
        # mask() replaces placeholder strings (like '', '-', or '—') with pd.NA
        cleaned[col] = normalized.mask(normalized.isin(PLACEHOLDER_VALUES), pd.NA)

    # Map known abbreviations and punctuation duplicates to one standard spelling
    if "make" in cleaned.columns:
        cleaned["make"] = cleaned["make"].replace(MAKE_STANDARD_MAP)
    if "model" in cleaned.columns:
        cleaned["model"] = cleaned["model"].replace(MODEL_STANDARD_MAP)
    if "body" in cleaned.columns:
        cleaned["body"] = cleaned["body"].replace(BODY_STANDARD_MAP)
    if "color" in cleaned.columns:
        cleaned["color"] = cleaned["color"].replace(COLOR_STANDARD_MAP)

    return cleaned


def fill_missing_values(data):
    """Fill missing values using simple, domain-aware rules and drop blank make/model rows.

    Purpose: Remove rows missing make or model, flag missing condition scores,
        and fill transmission, trim, body, odometer, and condition cleanly.
    Inputs:
        data (pd.DataFrame): DataFrame after outlier masking (odometer > 500000 set to NaN).
    Output:
        pd.DataFrame: DataFrame with target columns filled and condition_missing added.
    """
    # Work on a copy so earlier steps remain untouched
    cleaned = data.copy()

    # Record missing condition as 1 (missing) or 0 (present) before filling it
    cleaned["condition_missing"] = cleaned["condition"].isna().astype(int)

    # Drop rows where make or model is missing because vehicle identity is unknown
    cleaned = cleaned.dropna(subset=["make", "model"]).copy()

    # Fill missing transmission and trim with the clear label 'unknown'
    cleaned["transmission"] = cleaned["transmission"].fillna("unknown")
    cleaned["trim"] = cleaned["trim"].fillna("unknown")

    # Find the most common (mode) body style for each (make, model) pair
    valid_bodies = cleaned.dropna(subset=["body"])
    body_mode_map = (
        valid_bodies.groupby(["make", "model"])["body"]
        .agg(lambda values: values.mode().iloc[0])
    )
    # Map each row's (make, model) to its most common body and fall back to 'unknown'
    fallback_body = cleaned.set_index(["make", "model"]).index.map(body_mode_map)
    fallback_body = pd.Series(fallback_body, index=cleaned.index)
    cleaned["body"] = cleaned["body"].fillna(fallback_body).fillna("unknown")

    # Fill missing odometer with the median odometer of the same vehicle year
    year_odo_median = cleaned.groupby("year")["odometer"].transform("median")
    cleaned["odometer"] = cleaned["odometer"].fillna(year_odo_median)
    # Safety fallback in case an entire vehicle year has no odometer values
    if cleaned["odometer"].isna().any():
        cleaned["odometer"] = cleaned["odometer"].fillna(cleaned["odometer"].median())

    # Fill missing condition with the median condition of the same vehicle year
    year_cond_median = cleaned.groupby("year")["condition"].transform("median")
    cleaned["condition"] = cleaned["condition"].fillna(year_cond_median)
    # Safety fallback in case an entire vehicle year has no condition values
    if cleaned["condition"].isna().any():
        cleaned["condition"] = cleaned["condition"].fillna(cleaned["condition"].median())

    return cleaned


def clean_data(df, return_log=False):
    """Apply all 8 WheelDeal preprocessing rules in order to clean raw auction data.

    Purpose: Produce a clean, analysis-ready car auction DataFrame from raw data
        while tracking how many rows every step keeps or removes.
    Inputs:
        df (pd.DataFrame): Raw car_prices DataFrame loaded from data/raw/car_prices.csv.
        return_log (bool): If True, return (cleaned_df, cleaning_log_df); otherwise
            return only cleaned_df.
    Output:
        pd.DataFrame or tuple: The cleaned DataFrame (and optionally the cleaning log
            DataFrame with step, rows_before, rows_after, rows_changed, and reason).
    """
    # Copy the input so the raw DataFrame passed by the caller is never modified
    cleaned = df.copy()
    log_rows = []

    # ------------------------------------------------------------------
    # Step 1: Drop shifted or broken rows
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Valid state must be exactly 2 letters (for example 'ca', 'fl', 'on')
    state_str = cleaned["state"].astype(str).str.strip()
    valid_state = cleaned["state"].notna() & state_str.str.match(r"^[A-Za-z]{2}$")
    # Valid transmission must be missing, 'automatic', or 'manual' (ignoring case)
    trans_str = cleaned["transmission"].astype(str).str.strip().str.lower()
    valid_trans = cleaned["transmission"].isna() | trans_str.isin(["automatic", "manual"])
    # Keep only rows that pass both validity rules
    cleaned = cleaned[valid_state & valid_trans].copy()
    _record_log_entry(
        log_rows,
        "1. Drop shifted or broken rows",
        before,
        len(cleaned),
        "Removed rows where state is not 2 letters or transmission is not automatic, manual, or missing.",
    )

    # ------------------------------------------------------------------
    # Step 2: Strip whitespace, lowercase text, standardise spellings & placeholders
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Standardize all text columns and convert placeholders like '', '-', '—' to missing
    cleaned = standardize_text_columns(cleaned)
    _record_log_entry(
        log_rows,
        "2. Standardise text and placeholders",
        before,
        len(cleaned),
        "Trimmed spaces, lowercased text columns, unified make/model/body/color spellings, and set placeholders ('', '-', '—', etc.) to missing.",
    )

    # ------------------------------------------------------------------
    # Step 3: Drop rows with missing/unparseable sellingprice, mmr, or saledate
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Convert saledate strings into UTC datetime objects; unparseable entries become NaT
    cleaned["saledate"] = parse_saledate(cleaned["saledate"])
    # Drop rows missing the target price, market estimate, or a valid sale date
    cleaned = cleaned.dropna(subset=["sellingprice", "mmr", "saledate"]).copy()
    _record_log_entry(
        log_rows,
        "3. Drop missing sellingprice, mmr, or saledate",
        before,
        len(cleaned),
        "Parsed saledate to UTC datetime and removed rows where sellingprice, mmr, or saledate is missing or invalid.",
    )

    # ------------------------------------------------------------------
    # Step 4: Drop rows with sellingprice below 100
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Keep only realistic auction sales of $100 or more
    cleaned = cleaned[cleaned["sellingprice"] >= 100].copy()
    _record_log_entry(
        log_rows,
        "4. Drop sellingprice below 100",
        before,
        len(cleaned),
        "Removed unrealistically low sale prices below $100 (such as $1 entries).",
    )

    # ------------------------------------------------------------------
    # Step 5: Treat odometer 999999 and values above 500000 as missing
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Replace extreme placeholder mileage readings with missing (NaN) so Step 6 fills them
    bad_odo_mask = (cleaned["odometer"] == 999999) | (cleaned["odometer"] > 500000)
    bad_odo_count = int(bad_odo_mask.sum())
    cleaned["odometer"] = cleaned["odometer"].mask(bad_odo_mask, pd.NA)
    _record_log_entry(
        log_rows,
        "5. Mask extreme odometer values",
        before,
        len(cleaned),
        f"Set {bad_odo_count:,} odometer values equal to 999,999 or above 500,000 to missing so they can be imputed.",
    )

    # ------------------------------------------------------------------
    # Step 6: Fill missing values and drop rows with missing make or model
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Add condition_missing flag, drop missing make/model, and fill remaining required gaps
    cleaned = fill_missing_values(cleaned)
    _record_log_entry(
        log_rows,
        "6. Fill missing values & drop missing make/model",
        before,
        len(cleaned),
        "Dropped rows missing make or model; filled transmission/trim with 'unknown', body by make+model mode (else 'unknown'), odometer and condition by vehicle year median, and added condition_missing (0/1).",
    )

    # ------------------------------------------------------------------
    # Step 7: Keep repeated VINs and add vin_sale_count
    # ------------------------------------------------------------------
    before = len(cleaned)
    # Count how many times each VIN appears in the cleaned dataset (keeps re-auctioned cars)
    cleaned["vin_sale_count"] = cleaned.groupby("vin")["vin"].transform("count").fillna(0).astype(int)
    repeated_vin_cars = int((cleaned["vin_sale_count"] > 1).sum())
    _record_log_entry(
        log_rows,
        "7. Add vin_sale_count",
        before,
        len(cleaned),
        f"Kept repeated VINs (cars sold more than once) and added vin_sale_count ({repeated_vin_cars:,} rows belong to repeated VINs).",
    )

    # ------------------------------------------------------------------
    # Step 8: Remove exact duplicate rows if any
    # ------------------------------------------------------------------
    before = len(cleaned)
    # drop_duplicates() removes rows that are identical across every column
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    _record_log_entry(
        log_rows,
        "8. Remove exact duplicate rows",
        before,
        len(cleaned),
        "Checked for and removed any rows that matched exactly across all columns.",
    )

    # Convert log entries into a clean pandas table for printing and saving
    cleaning_log = pd.DataFrame(log_rows)

    if return_log:
        return cleaned, cleaning_log
    return cleaned


def save_cleaning_log(cleaning_log, output_path, raw_rows=None, clean_rows=None):
    """Write the preprocessing cleaning log as a clean Markdown report.

    Purpose: Save a readable table showing every step, rows before/after, and reason
        inside reports/cleaning_log.md.
    Inputs:
        cleaning_log (pd.DataFrame): Table returned by clean_data(df, return_log=True).
        output_path (Path or str): Destination path for the Markdown report.
        raw_rows (int, optional): Starting raw row count for the summary line.
        clean_rows (int, optional): Final cleaned row count for the summary line.
    Output:
        Path: Path to the saved Markdown file.
    """
    out = Path(output_path)
    # Ensure the parent reports/ folder exists before writing
    out.parent.mkdir(parents=True, exist_ok=True)

    # Start the Markdown document with the required author header and title
    lines = [
        "Author: Georgekutty Tom | Role: Data Understanding, Preprocessing, and EDA | Project: WheelDeal",
        "",
        "# WheelDeal — Data Cleaning Log",
        "",
    ]

    if raw_rows is not None and clean_rows is not None:
        removed_total = raw_rows - clean_rows
        pct_kept = (clean_rows / raw_rows) * 100 if raw_rows else 0.0
        lines.append(
            f"Summary: Started with **{raw_rows:,}** rows and finished with **{clean_rows:,}** rows "
            f"(**{removed_total:,}** rows removed, **{pct_kept:.2f}%** kept)."
        )
        lines.append("")

    # Build the Markdown table header
    lines.append("| Step | Rows Before | Rows After | Rows Changed | Reason |")
    lines.append("|------|------------:|-----------:|-------------:|--------|")

    # Add one Markdown row for every logged cleaning step
    for _, row in cleaning_log.iterrows():
        lines.append(
            f"| {row['step']} | {row['rows_before']:,} | {row['rows_after']:,} | "
            f"{row['rows_changed']:,} | {row['reason']} |"
        )

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
