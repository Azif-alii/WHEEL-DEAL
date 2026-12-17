Author: Georgekutty Tom | Role: Data Understanding, Preprocessing, and EDA | Project: WheelDeal

# WheelDeal — Data Cleaning Log

Summary: Started with **558,837** rows and finished with **548,396** rows (**10,441** rows removed, **98.13%** kept).

| Step | Rows Before | Rows After | Rows Changed | Reason |
|------|------------:|-----------:|-------------:|--------|
| 1. Drop shifted or broken rows | 558,837 | 558,811 | -26 | Removed rows where state is not 2 letters or transmission is not automatic, manual, or missing. |
| 2. Standardise text and placeholders | 558,811 | 558,811 | 0 | Trimmed spaces, lowercased text columns, unified make/model/body/color spellings, and set placeholders ('', '-', '—', etc.) to missing. |
| 3. Drop missing sellingprice, mmr, or saledate | 558,811 | 558,799 | -12 | Parsed saledate to UTC datetime and removed rows where sellingprice, mmr, or saledate is missing or invalid. |
| 4. Drop sellingprice below 100 | 558,799 | 558,795 | -4 | Removed unrealistically low sale prices below $100 (such as $1 entries). |
| 5. Mask extreme odometer values | 558,795 | 558,795 | 0 | Set 81 odometer values equal to 999,999 or above 500,000 to missing so they can be imputed. |
| 6. Fill missing values & drop missing make/model | 558,795 | 548,396 | -10,399 | Dropped rows missing make or model; filled transmission/trim with 'unknown', body by make+model mode (else 'unknown'), odometer and condition by vehicle year median, and added condition_missing (0/1). |
| 7. Add vin_sale_count | 548,396 | 548,396 | 0 | Kept repeated VINs (cars sold more than once) and added vin_sale_count (16,445 rows belong to repeated VINs). |
| 8. Remove exact duplicate rows | 548,396 | 548,396 | 0 | Checked for and removed any rows that matched exactly across all columns. |
