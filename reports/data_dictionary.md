Author: Muhammed Aslaf | Role: Feature Engineering | Project: WheelDeal

# WheelDeal — Data Dictionary (`car_prices_features.csv`)

Dataset size: **548,396 rows × 29 columns** (target: `sellingprice`).

> **Leakage Warning:** `price_gap` and `price_gap_pct` are **analysis-only columns** because they use the target `sellingprice`. Remove them (and `vin`) before training any predictive model.

| Column | Type | Role | Missing Count | Meaning |
|--------|------|------|--------------:|---------|
| `year` | `int64` | Feature | 0 | Model year of the vehicle (e.g., 2012, 2015). |
| `make` | `str` | Feature | 0 | Standardised manufacturer/brand name (lowercased, e.g., ford, mercedes-benz). |
| `model` | `str` | Feature | 0 | Standardised vehicle model name (lowercased, e.g., f-150, altima). |
| `trim` | `str` | Feature | 0 | Trim level/edition of the vehicle ('unknown' if originally missing). |
| `body` | `str` | Feature | 0 | Standardised body style (e.g., sedan, suv; filled by make+model mode or 'unknown'). |
| `transmission` | `str` | Feature | 0 | Transmission type: 'automatic', 'manual', or 'unknown'. |
| `vin` | `str` | Identifier | 0 | 17-character Vehicle Identification Number (kept for tracking repeat sales, not a model feature). |
| `state` | `str` | Feature | 0 | Lowercase 2-letter US state, US territory (pr), or Canadian province code where sold. |
| `condition` | `float64` | Feature | 0 | Numeric auction condition score (raw mixed scale: 1-5 and 11-49; missing filled by year median). |
| `odometer` | `float64` | Feature | 0 | Mileage reading in miles (values 999,999 or >500,000 were treated as missing and filled by year median). |
| `color` | `str` | Feature | 25,205 | Standardised exterior paint color (lowercased; '—' placeholders converted to missing/NaN). |
| `interior` | `str` | Feature | 17,416 | Interior color (lowercased; '—' placeholders converted to missing/NaN). |
| `seller` | `str` | Feature / High-cardinality text | 0 | Name of the auction seller (fleet, lender, dealer, etc.). |
| `mmr` | `float64` | Feature (baseline estimate) | 0 | Manheim Market Report wholesale estimated value in USD before the sale. |
| `sellingprice` | `float64` | Target | 0 | Actual final auction selling price in USD (the value WheelDeal aims to predict). |
| `saledate` | `datetime64[us, UTC]` | Date / Time | 0 | Timezone-aware UTC timestamp when the vehicle was sold at auction. |
| `condition_missing` | `int64` | Feature | 0 | Binary flag: 1 if condition was originally missing and imputed, 0 otherwise. |
| `vin_sale_count` | `int64` | Feature / Check | 0 | Total number of times this VIN appears in the cleaned dataset (repeat auction sales). |
| `sale_year` | `int64` | Feature | 0 | Calendar year extracted from saledate (2014 or 2015). |
| `sale_month` | `int64` | Feature | 0 | Calendar month number extracted from saledate (1=Jan to 12=Dec). |
| `sale_dayofweek` | `int64` | Feature | 0 | Day of the week extracted from saledate (0=Monday to 6=Sunday). |
| `vehicle_age` | `int64` | Feature | 0 | Age of the car at sale (sale_year minus year; -1 occurs when a next-year model sells late in the prior year). |
| `mileage_per_year` | `float64` | Feature | 0 | Average miles driven per year: odometer divided by max(vehicle_age, 1). |
| `odometer_band` | `str` | Feature | 0 | Quartile mileage bucket: 'low', 'medium', 'high', or 'very high' (25% of cars each). |
| `condition_band` | `str` | Feature | 0 | Condition tier ('poor', 'fair', 'good', 'excellent') created after aligning 1-5 scores onto the 10-50 Manheim scale. |
| `price_gap` | `float64` | Analysis-only (uses target) | 0 | WARNING: DO NOT use as a model input. Difference in USD: sellingprice minus mmr. |
| `price_gap_pct` | `float64` | Analysis-only (uses target) | 0 | WARNING: DO NOT use as a model input. Percentage gap: (price_gap / mmr) * 100. |
| `is_premium_brand` | `int64` | Feature | 0 | Binary flag: 1 if make is a luxury/premium brand (21 brands incl. bmw, mercedes-benz, audi, lexus, porsche, jaguar, land rover, cadillac), 0 otherwise. |
| `seller_sales_count` | `int64` | Feature | 0 | Total number of vehicle sales recorded for that seller in the cleaned dataset. |
