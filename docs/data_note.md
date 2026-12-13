# Data note: FreshRetailNet-50K (Phase 1, step 6)

All numbers below were measured on the downloaded files with
`python -m src.data_load explore` (full log: `results/phase1_verify_output.txt`,
machine-readable: `results/phase1_stats.json`). Nothing here is copied from the
dataset card without being checked.

## Source

* Hugging Face: Dingdong-Inc/FreshRetailNet-50K, licence CC BY 4.0
* Paper: arXiv 2505.16319 (Dingdong, Chinese grocery quick-commerce)
* Downloaded 2026-11-20: `data/raw/train.parquet` (106 MB), `data/raw/eval.parquet` (8.4 MB)

## What each column means (all 19 verified against the playbook's recalled list)

| column | meaning |
|---|---|
| city_id | encoded city (18 cities) |
| store_id | encoded store (898 stores) |
| management_group_id / first / second / third_category_id | product hierarchy, 4 levels |
| product_id | encoded product (865 unique in the data) |
| dt | date string YYYY-MM-DD |
| sale_amount | daily sales quantity, globally normalised (not raw units) |
| hours_sale | 24 hourly sales values; sums to sale_amount **exactly** (max abs diff 0.0 over 4.5M rows) |
| stock_hour6_22_cnt | number of out-of-stock hours between 06:00 and 21:00; equals the count of flags in hours 6-21 on **all 4.5M rows, zero mismatches** |
| hours_stock_status | 24 hourly flags; **1 = out of stock, 0 = in stock** (only values seen) |
| discount | price **ratio**, not markdown: 1.0 = full price, 0.9 = 10% off. ~1.8% of subset rows have ratio 0 (invalid price) - Phase 3 drops them |
| holiday_flag | Chinese statutory holiday indicator |
| activity_flag | platform promotion/activity indicator |
| precpt / avg_temperature / avg_humidity / avg_wind_level | daily weather at the store |

How we confirmed 1 means out of stock: sales in flagged hours are exactly zero
97.13% of the time (900K-hour sample; the remaining ~2.9% is the hour the last
units sold out), and the 6:00-21:00 count column agrees with the flags on every
row.

## Size and the paper's numbers (train split)

| quantity | measured | paper/card |
|---|---|---|
| rows | 4,500,000 | 4.5M |
| series (store x product) | 50,000 | 50,000 |
| stores | 898 | 898 |
| cities | 18 | 18 |
| days | 90 (2024-03-28 to 2024-06-25) | ~3 months, Mar-Jun 2024 |
| products | **865** | README says 865, paper says 863 - they disagree; the data has 865 |
| hours flagged stockout | **24.89%** (26.9M of 108M) | "~20% affected" - roughly consistent, we measured a bit more |
| days with >=1 stockout hour | 60.0% | - |

The eval split is the **next 7 days** (2024-06-26 to 2024-07-02) for the same
50,000 series: a time-based holdout, not a random sample. Its stockout share is
22.77% of hours, close to train.

## Missing values

Zero in all 19 columns, in both splits.

## Discount column

48.5% of train rows are at full price (ratio 1.0). The most common promo ratios
are 0.909, 0.833, 0.882, 0.869, 0.75, 0.799 - i.e. roughly 9-25% off, matching
the paper's stated 15-30% promotion ranges. For Phase 3: markdown depth d =
1 - ratio.

## Odd things worth knowing

1. **863 vs 865 SKUs**: the paper and the dataset card disagree; the files
   contain 865 distinct product ids.
2. **Sales are normalised**, not raw units (a global multiplier was applied by
   Dingdong). Fine for learning and ratios, but absolute "units sold" cannot be
   read off; profits must be computed in normalised units.
3. **~20% claim**: measured 24.89% of hours are stockout hours, somewhat above
   the card's "~20% of the data affected".
4. Stockouts are an **evening** phenomenon in the subset: ~5% of hours at 6am
   rising to ~44% by 21:00 (see `results/exploration/overview_hourly_pattern.png`).
   This is exactly the pattern Phase 2 Method A (hourly profile scaling) exploits.
5. **Overnight flags are not lost demand.** ~43% of hours 0-5 are flagged while
   selling essentially nothing - the store is closed overnight. The dataset's
   own stock_hour6_22_cnt column counts stockouts only in 6:00-21:00, so Phase
   2 treats 6:00-21:00 as the operating window: stockout recovery reasons
   inside it, overnight sales are carried as observed.

## The working subset (`data/processed/subset.parquet`)

* **city 6**: 43 stores, 210 products. Chosen because city 0 (290 stores) would
  make the subset heavier than a laptop handles, and tiny cities (<10 stores)
  would not support store-level fixed effects later.
* **categories**: first_category_id in {4, 29, 21} - the three highest-sales
  first-level categories inside city 6.
* **products**: top 30 by total sales within those categories (18 from cat 4,
  7 from cat 21, 5 from cat 29).
* Result: **810 series x 90 days x 24 hours = 1,749,600 rows**, tidy long
  format, one row per series-day-hour. 28.0% of hours flagged stockout,
  52.1% of hours at full price.
* Config: `configs/phase1_subset.yaml` (city, categories, n_products, seed 42).

## What the data does NOT have (assumptions live in Phase 4)

No purchase cost, no order quantities, no stock by age, no shelf life. These
are stated assumptions (cost 60-75% of price, shelf life 2-3 days, age factor
g(a)), and every experiment will run them at low/mid/high.
