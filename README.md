# WheelDeal — Used Car Auction Data & ETL Pipeline

WheelDeal is a data engineering and exploratory data analysis (EDA) project built on a used car auction dataset (`car_prices.csv`). It inspects raw auction records, cleans data quality issues, engineers domain-specific features, generates visual EDA reports, and packages the entire workflow into a reproducible Extract–Transform–Load (ETL) pipeline backed by CSV and SQLite outputs.

## Team & Contributions

| Team Member | Role | Primary Modules & Notebooks |
|---|---|---|
| **Azif Ali** | Team Lead, ETL Pipeline | `src/pipeline.py`, `notebooks/05_etl_pipeline.ipynb` |
| **Georgekutty Tom** | Data Understanding, Preprocessing & EDA | `src/preprocessing.py`, `notebooks/01_data_understanding.ipynb`, `notebooks/02_preprocessing.ipynb`, `notebooks/04_eda.ipynb` |
| **Muhammed Aslaf** | Feature Engineering | `src/feature_engineering.py`, `notebooks/03_feature_engineering.ipynb` |

---

## Project Structure

```text
wheeldeal/
├── data/
│   ├── raw/
│   │   └── car_prices.csv              # Read-only raw auction dataset (558,837 rows × 16 columns)
│   └── processed/
│       ├── car_prices_clean.csv        # Cleaned dataset (548,396 rows × 18 columns)
│       ├── car_prices_features.csv     # Featured dataset (548,396 rows × 29 columns)
│       └── wheeldeal.db                # SQLite database (table: car_sales)
├── models/                             # Saved model artifacts (placeholder for modeling)
├── notebooks/
│   ├── 01_data_understanding.ipynb     # Initial exploration & data quality audit
│   ├── 02_preprocessing.ipynb          # Cleaning rules & missing-value handling
│   ├── 03_feature_engineering.ipynb    # Feature creation & data dictionary generation
│   ├── 04_eda.ipynb                    # Visual exploratory data analysis & business insights
│   └── 05_etl_pipeline.ipynb           # End-to-end ETL execution & SQLite verification
├── reports/
│   ├── figures/                        # Generated PNG charts (01_* through 04_*)
│   ├── cleaning_log.md                 # Step-by-step preprocessing row audit
│   ├── data_dictionary.md              # Schema, types, roles, and leakage warnings
│   └── etl_log.md                      # Stage timings and validation results
├── src/
│   ├── preprocessing.py            # Transform (Clean): 8-step clean_data() pipeline
│   ├── feature_engineering.py      # Transform (Features): 11 engineered features & data dictionary
│   └── pipeline.py                 # Full ETL orchestrator (Extract, Transform, Load & logging)
├── requirements.txt                    # Python package dependencies
└── README.md
```

---

## Setup & Installation

1. Navigate to the project folder:
   ```bash
   cd wheeldeal
   ```
2. Create and activate a virtual environment (or use the existing `.venv`):
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
3. Install dependencies from `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

Dependencies: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `jupyter`, `ipykernel`.

---

## How to Run

### 1. Run the Full ETL Pipeline (Recommended)
Run the end-to-end Extract → Transform → Load script from inside `wheeldeal/`:
```bash
python src/pipeline.py
```
This will:
- **Extract** `data/raw/car_prices.csv` (never modifies `data/raw/`)
- **Clean** the data using `clean_data()` (`558,837` → `548,396` rows, `18` columns)
- **Engineer features** using `add_features()` (`29` columns)
- **Validate** row counts, required columns, and positive `sellingprice`/`mmr` after each stage
- **Load** outputs to `data/processed/car_prices_features.csv` and SQLite table `car_sales` in `data/processed/wheeldeal.db`
- **Log** stage timings and checks to `reports/etl_log.md`

### 2. Run the Notebooks in Order
If you want to step through the analysis interactively, launch Jupyter and run:
1. `notebooks/01_data_understanding.ipynb` — Inspects raw schema, missingness, duplicates/repeated VINs, shifted rows, outliers, date parsing, and MMR correlation.
2. `notebooks/02_preprocessing.ipynb` — Runs `clean_data()` and saves `data/processed/car_prices_clean.csv` and `reports/cleaning_log.md`.
3. `notebooks/03_feature_engineering.ipynb` — Runs `add_features()` and saves `data/processed/car_prices_features.csv` and `reports/data_dictionary.md`.
4. `notebooks/04_eda.ipynb` — Produces 13 EDA charts in `reports/figures/` and summarizes 8 key business findings.
5. `notebooks/05_etl_pipeline.ipynb` — Runs the full ETL pipeline and verifies `wheeldeal.db` via SQL queries.

---

## Data Pipeline Summary

- **Raw Input:** `558,837` rows × `16` columns (`data/raw/car_prices.csv`)
- **Cleaned Output:** `548,396` rows × `18` columns (`98.13%` kept; removes 26 shifted Volkswagen Jetta rows, 12 rows missing `sellingprice`/`mmr`/`saledate`, 4 rows with `sellingprice < $100`, and 10,399 rows missing `make`/`model`; standardizes text/placeholders; imputes `odometer` and `condition` by year median; adds `condition_missing` and `vin_sale_count`)
- **Featured Output:** `548,396` rows × `29` columns (`sale_year`, `sale_month`, `sale_dayofweek`, `vehicle_age`, `mileage_per_year`, `odometer_band`, `condition_band`, `price_gap`, `price_gap_pct`, `is_premium_brand`, `seller_sales_count`)

> **Modeling Leakage Warning:** `price_gap` and `price_gap_pct` are computed from the target `sellingprice` and are **for analysis only**. Drop `price_gap`, `price_gap_pct`, and the identifier `vin` before training any predictive model.

---

## Reports & Outputs

- [`reports/cleaning_log.md`](reports/cleaning_log.md) — Row counts and explanations for all 8 cleaning steps
- [`reports/data_dictionary.md`](reports/data_dictionary.md) — Full 29-column schema, data types, roles, and missing counts
- [`reports/etl_log.md`](reports/etl_log.md) — Stage-by-stage ETL runtime and validation summary
- [`reports/figures/`](reports/figures/) — Saved charts from data understanding, feature engineering, and EDA
