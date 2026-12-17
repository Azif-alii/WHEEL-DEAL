Author: Azif Ali | Role: Team Lead, ETL Pipeline | Project: WheelDeal

# WheelDeal — ETL Pipeline Run Log

Total pipeline time: **21.78 seconds**.

| Stage | Rows In | Rows Out | Columns | Time Taken (s) | Validation Result |
|-------|--------:|---------:|--------:|---------------:|-------------------|
| 1. Extract (extract_raw) | 558,837 | 558,837 | 16 | 0.75 | PASS (empty=False, missing_cols=0, bad_price=0, bad_mmr=0) |
| 2a. Transform - Clean (clean_data) | 558,837 | 548,396 | 18 | 8.67 | PASS (empty=False, missing_cols=0, bad_price=0, bad_mmr=0) |
| 2b. Transform - Features (add_features) | 548,396 | 548,396 | 29 | 0.65 | PASS (empty=False, missing_cols=0, bad_price=0, bad_mmr=0) |
| 3. Load (CSV + SQLite car_sales) | 548,396 | 548,396 | 29 | 11.71 | PASS (empty=False, missing_cols=0, bad_price=0, bad_mmr=0) |
