"""Author: Muhammed Aslaf | Role: Feature Engineering | Project: WheelDeal

Feature engineering module for the WheelDeal used car auction dataset.
Reads cleaned auction records and adds time, age, usage, band, brand,
seller, and analysis-only pricing-gap columns. Never modifies data/raw/.
"""

# Path helps build safe file paths across operating systems
from pathlib import Path
# pandas handles DataFrames, date conversion, binning, and grouping
import pandas as pd


# Luxury and premium car brands present in data/processed/car_prices_clean.csv
PREMIUM_BRANDS = frozenset(
    {
        "acura",
        "aston martin",
        "audi",
        "bentley",
        "bmw",
        "cadillac",
        "ferrari",
        "fisker",
        "infiniti",
        "jaguar",
        "lamborghini",
        "land rover",
        "lexus",
        "lincoln",
        "lotus",
        "maserati",
        "mercedes-benz",
        "porsche",
        "rolls-royce",
        "tesla",
        "volvo",
    }
)

# Columns that use the target (sellingprice) and must NEVER be fed into a prediction model
ANALYSIS_ONLY_COLUMNS = ["price_gap", "price_gap_pct"]


def create_condition_band(condition_series):
    """Group vehicle condition scores into poor, fair, good, and excellent bands.

    Purpose: Fix the mixed 1-5 and 11-49 Manheim scale solely when creating
        condition_band (without altering the original condition column).
    Inputs:
        condition_series (pd.Series): Numeric condition scores (values 1-5 or 11-49).
    Output:
        pd.Series: String labels 'poor', 'fair', 'good', or 'excellent' for each row.
    """
    # Convert 1-5 scores onto the 10-50 scale so 5.0 maps to 50 ('excellent'), not 'poor'
    cond_normalized = condition_series.where(condition_series > 5, condition_series * 10)

    # Cut normalized 10-50 scores into four equal-width Manheim grade bands
    bands = pd.cut(
        cond_normalized,
        bins=[0, 20, 30, 40, 51],
        labels=["poor", "fair", "good", "excellent"],
        right=False,
    )
    # Return plain text labels instead of a rigid pandas Categorical
    return bands.astype(str)


def add_features(df):
    """Add engineered date, age, usage, band, brand, seller, and price-gap columns.

    Purpose: Enrich the cleaned WheelDeal dataset with beginner-friendly features
        that help exploratory data analysis and sellingprice prediction.
    Inputs:
        df (pd.DataFrame): Cleaned car_prices_clean DataFrame (18 columns).
    Output:
        pd.DataFrame: Copy of df containing 11 new columns (29 columns total).
            Note: 'price_gap' and 'price_gap_pct' are ANALYSIS-ONLY because they
            are calculated from the target column 'sellingprice'.
    """
    # Work on a copy so the caller's cleaned DataFrame stays unchanged
    featured = df.copy()

    # Ensure saledate is a UTC datetime before extracting calendar parts
    if not pd.api.types.is_datetime64_any_dtype(featured["saledate"]):
        featured["saledate"] = pd.to_datetime(featured["saledate"], utc=True)

    # 1. Extract sale year, month (1-12), and day of week (0=Monday, 6=Sunday)
    featured["sale_year"] = featured["saledate"].dt.year.astype(int)
    featured["sale_month"] = featured["saledate"].dt.month.astype(int)
    featured["sale_dayofweek"] = featured["saledate"].dt.dayofweek.astype(int)

    # 2. Compute vehicle age at the time of sale (can be -1 for early next-year models)
    featured["vehicle_age"] = (featured["sale_year"] - featured["year"]).astype(int)

    # 3. Calculate average miles driven per year; clip age at 1 to avoid dividing by 0 or -1
    safe_age = featured["vehicle_age"].clip(lower=1)
    featured["mileage_per_year"] = (featured["odometer"] / safe_age).round(2)

    # 4. Split odometer into four equal-sized groups using quartiles (25% of cars each)
    featured["odometer_band"] = pd.qcut(
        featured["odometer"],
        q=4,
        labels=["low", "medium", "high", "very high"],
    ).astype(str)

    # 5. Map condition scores into four ordered quality bands (poor to excellent)
    featured["condition_band"] = create_condition_band(featured["condition"])

    # 6. ANALYSIS-ONLY columns: compare actual sellingprice against MMR estimate
    #    WARNING: Do NOT pass these two columns into a model predicting sellingprice!
    featured["price_gap"] = featured["sellingprice"] - featured["mmr"]
    featured["price_gap_pct"] = ((featured["price_gap"] / featured["mmr"]) * 100).round(2)

    # 7. Flag luxury/premium brands as 1 (yes) or 0 (no) after lowercasing safely
    make_lower = featured["make"].astype(str).str.strip().str.lower()
    featured["is_premium_brand"] = make_lower.isin(PREMIUM_BRANDS).astype(int)

    # 8. Count how many auction listings each seller has in the dataset
    featured["seller_sales_count"] = (
        featured.groupby("seller")["seller"].transform("count").astype(int)
    )

    return featured


def build_data_dictionary(df, output_path):
    """Write a Markdown data dictionary describing every column in the featured dataset.

    Purpose: Document every column's name, data type, role, missing count, and
        plain-English meaning so teammates know which columns are safe for modeling.
    Inputs:
        df (pd.DataFrame): Featured DataFrame returned by add_features(df).
        output_path (Path or str): Destination path (reports/data_dictionary.md).
    Output:
        Path: Path to the saved Markdown file.
    """
    # Plain-English role and meaning for every column in car_prices_features.csv
    column_info = {
        "year": ("Feature", "Model year of the vehicle (e.g., 2012, 2015)."),
        "make": ("Feature", "Standardised manufacturer/brand name (lowercased, e.g., ford, mercedes-benz)."),
        "model": ("Feature", "Standardised vehicle model name (lowercased, e.g., f-150, altima)."),
        "trim": ("Feature", "Trim level/edition of the vehicle ('unknown' if originally missing)."),
        "body": ("Feature", "Standardised body style (e.g., sedan, suv; filled by make+model mode or 'unknown')."),
        "transmission": ("Feature", "Transmission type: 'automatic', 'manual', or 'unknown'."),
        "vin": ("Identifier", "17-character Vehicle Identification Number (kept for tracking repeat sales, not a model feature)."),
        "state": ("Feature", "Lowercase 2-letter US state, US territory (pr), or Canadian province code where sold."),
        "condition": ("Feature", "Numeric auction condition score (raw mixed scale: 1-5 and 11-49; missing filled by year median)."),
        "odometer": ("Feature", "Mileage reading in miles (values 999,999 or >500,000 were treated as missing and filled by year median)."),
        "color": ("Feature", "Standardised exterior paint color (lowercased; '—' placeholders converted to missing/NaN)."),
        "interior": ("Feature", "Interior color (lowercased; '—' placeholders converted to missing/NaN)."),
        "seller": ("Feature / High-cardinality text", "Name of the auction seller (fleet, lender, dealer, etc.)."),
        "mmr": ("Feature (baseline estimate)", "Manheim Market Report wholesale estimated value in USD before the sale."),
        "sellingprice": ("Target", "Actual final auction selling price in USD (the value WheelDeal aims to predict)."),
        "saledate": ("Date / Time", "Timezone-aware UTC timestamp when the vehicle was sold at auction."),
        "condition_missing": ("Feature", "Binary flag: 1 if condition was originally missing and imputed, 0 otherwise."),
        "vin_sale_count": ("Feature / Check", "Total number of times this VIN appears in the cleaned dataset (repeat auction sales)."),
        "sale_year": ("Feature", "Calendar year extracted from saledate (2014 or 2015)."),
        "sale_month": ("Feature", "Calendar month number extracted from saledate (1=Jan to 12=Dec)."),
        "sale_dayofweek": ("Feature", "Day of the week extracted from saledate (0=Monday to 6=Sunday)."),
        "vehicle_age": ("Feature", "Age of the car at sale (sale_year minus year; -1 occurs when a next-year model sells late in the prior year)."),
        "mileage_per_year": ("Feature", "Average miles driven per year: odometer divided by max(vehicle_age, 1)."),
        "odometer_band": ("Feature", "Quartile mileage bucket: 'low', 'medium', 'high', or 'very high' (25% of cars each)."),
        "condition_band": ("Feature", "Condition tier ('poor', 'fair', 'good', 'excellent') created after aligning 1-5 scores onto the 10-50 Manheim scale."),
        "price_gap": ("Analysis-only (uses target)", "WARNING: DO NOT use as a model input. Difference in USD: sellingprice minus mmr."),
        "price_gap_pct": ("Analysis-only (uses target)", "WARNING: DO NOT use as a model input. Percentage gap: (price_gap / mmr) * 100."),
        "is_premium_brand": ("Feature", "Binary flag: 1 if make is a luxury/premium brand (21 brands incl. bmw, mercedes-benz, audi, lexus, porsche, jaguar, land rover, cadillac), 0 otherwise."),
        "seller_sales_count": ("Feature", "Total number of vehicle sales recorded for that seller in the cleaned dataset."),
    }

    out = Path(output_path)
    # Create reports/ folder if it does not exist yet
    out.parent.mkdir(parents=True, exist_ok=True)

    # Start the Markdown file with the required author header and overview
    lines = [
        "Author: Muhammed Aslaf | Role: Feature Engineering | Project: WheelDeal",
        "",
        "# WheelDeal — Data Dictionary (`car_prices_features.csv`)",
        "",
        f"Dataset size: **{len(df):,} rows × {df.shape[1]} columns** (target: `sellingprice`).",
        "",
        "> **Leakage Warning:** `price_gap` and `price_gap_pct` are **analysis-only columns** because they use the target `sellingprice`. Remove them (and `vin`) before training any predictive model.",
        "",
        "| Column | Type | Role | Missing Count | Meaning |",
        "|--------|------|------|--------------:|---------|",
    ]

    # Add one row per column in exact DataFrame order
    for col in df.columns:
        dtype_str = str(df[col].dtype)
        role, meaning = column_info.get(col, ("Unclassified", "No description provided."))
        missing_count = int(df[col].isna().sum())
        lines.append(f"| `{col}` | `{dtype_str}` | {role} | {missing_count:,} | {meaning} |")

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
