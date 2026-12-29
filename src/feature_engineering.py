"""Author: Muhammed Aslaf | Role: Feature Engineering | Project: WheelDeal

This file takes the cleaned auction dataset and creates 11 helpful new columns
(features) for analysis and price prediction.
It is written in simple, beginner-friendly Python and NEVER modifies data/raw/.
"""

from pathlib import Path
import pandas as pd


# ==============================================================================
# Simple Reference Lists
# ==============================================================================

# List of 21 luxury/premium brands in our dataset.
PREMIUM_BRANDS = [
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
]

# WARNING: These columns use sellingprice (the target we want to predict).
# They are for EDA/charts ONLY. Never feed them into a prediction model!
ANALYSIS_ONLY_COLUMNS = ["price_gap", "price_gap_pct"]


# ==============================================================================
# Helper Function for Condition Band
# ==============================================================================

def create_condition_band(condition_series):
    """Group numeric condition scores into poor, fair, good, or excellent.

    Why: The raw dataset mixes two condition scales: 1-5 and 11-49.
    Before grouping, we multiply scores <= 5 by 10 so that a '5' becomes '50'
    ('excellent') instead of wrongly falling into 'poor'.
    """
    # Align 1-5 scores onto the 10-50 scale without changing the original column.
    scaled_condition = condition_series.where(condition_series > 5, condition_series * 10)

    # Cut the 0-50 range into 4 easy-to-read labels.
    bands = pd.cut(
        scaled_condition,
        bins=[0, 20, 30, 40, 51],
        labels=["poor", "fair", "good", "excellent"],
        right=False,
    )
    return bands.astype(str)


# ==============================================================================
# Main Feature Engineering Function (Creates 11 New Columns)
# ==============================================================================

def add_features(df):
    """Add 11 new columns to the cleaned dataset (18 columns -> 29 columns)."""
    featured = df.copy()

    # Make sure saledate is a real datetime so we can pull out year/month/day.
    if not pd.api.types.is_datetime64_any_dtype(featured["saledate"]):
        featured["saledate"] = pd.to_datetime(featured["saledate"], utc=True)

    # 1. Date parts: helps spot seasonal trends (e.g. prices by month or weekday).
    featured["sale_year"] = featured["saledate"].dt.year.astype(int)
    featured["sale_month"] = featured["saledate"].dt.month.astype(int)
    featured["sale_dayofweek"] = featured["saledate"].dt.dayofweek.astype(int)

    # 2. Vehicle age at sale (can be -1 when next year's model sells early).
    featured["vehicle_age"] = (featured["sale_year"] - featured["year"]).astype(int)

    # 3. Average miles driven per year.
    #    We use clip(lower=1) so we never divide by 0 or -1 for brand-new cars.
    safe_age = featured["vehicle_age"].clip(lower=1)
    featured["mileage_per_year"] = (featured["odometer"] / safe_age).round(2)

    # 4. Odometer band: split cars into 4 equal-sized mileage groups (25% each).
    featured["odometer_band"] = pd.qcut(
        featured["odometer"],
        q=4,
        labels=["low", "medium", "high", "very high"],
    ).astype(str)

    # 5. Condition band: easy text label (poor / fair / good / excellent).
    featured["condition_band"] = create_condition_band(featured["condition"])

    # 6. ANALYSIS-ONLY price gap columns (compare actual price vs MMR estimate).
    #    DO NOT use these two columns when training a model to predict sellingprice!
    featured["price_gap"] = featured["sellingprice"] - featured["mmr"]
    featured["price_gap_pct"] = ((featured["price_gap"] / featured["mmr"]) * 100).round(2)

    # 7. Premium brand flag: 1 if make is in PREMIUM_BRANDS, otherwise 0.
    make_clean = featured["make"].astype(str).str.strip().str.lower()
    featured["is_premium_brand"] = make_clean.isin(PREMIUM_BRANDS).astype(int)

    # 8. Seller sales count: how many total cars each seller listed.
    featured["seller_sales_count"] = (
        featured.groupby("seller")["seller"].transform("count").astype(int)
    )

    return featured


# ==============================================================================
# Data Dictionary Generator
# ==============================================================================

def build_data_dictionary(df, output_path):
    """Save a simple Markdown table explaining every column in the dataset."""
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
    out.parent.mkdir(parents=True, exist_ok=True)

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

    for col in df.columns:
        dtype_str = str(df[col].dtype)
        role, meaning = column_info.get(col, ("Unclassified", "No description provided."))
        missing_count = int(df[col].isna().sum())
        lines.append(f"| `{col}` | `{dtype_str}` | {role} | {missing_count:,} | {meaning} |")

    lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
