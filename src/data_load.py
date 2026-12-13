"""Phase 1: load FreshRetailNet-50K, verify its schema, explore it, build the subset.

Dataset: Dingdong-Inc/FreshRetailNet-50K on Hugging Face
(paper: arXiv 2505.16319, licence CC BY 4.0).

Layout of the raw data (verified against the real files, see docs/data_note.md):
one row per store-product-DAY. Two columns hold 24-value lists with the hourly
breakdown of that day:

    hours_sale           hourly sales quantity (globally normalised floats)
    hours_stock_status   hourly stock flag; 1 = OUT OF STOCK that hour, 0 = in stock

Everything later (demand recovery, elasticity, simulator) runs on the small
working subset produced here, not on the full 4.5M-row file.

Command line
------------
    python -m src.data_load download    # fetch raw parquet files into data/raw/
    python -m src.data_load explore     # print stats + write results/phase1_stats.json
    python -m src.data_load subset      # build data/processed/subset.parquet
    python -m src.data_load plots       # 5 exploration plots into results/exploration/
    python -m src.data_load all         # everything above, in order
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
EXPLORATION_DIR = RESULTS_DIR / "exploration"
CONFIG_PATH = ROOT / "configs" / "phase1_subset.yaml"

DATASET_ID = "Dingdong-Inc/FreshRetailNet-50K"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_ID}"
PAPER_URL = "https://arxiv.org/abs/2505.16319"

#: In `hours_stock_status`, this value means the product was OUT OF STOCK that hour.
#: Verified empirically in the data note: hours flagged 1 have (almost) zero sales,
#: and stock_hour6_22_cnt equals the count of 1s between hours 6 and 21 inclusive.
STOCKOUT_FLAG_VALUE = 1

#: Reference numbers from the dataset card / paper, used as a sanity check.
PAPER_NUMBERS = {
    "series": 50_000,
    "stores": 898,
    "cities": 18,
    "skus_readme": 865,   # Hugging Face README
    "skus_paper": 863,    # arXiv paper (they disagree; see data note)
    "stockout_share": 0.20,  # "~20% of the data is affected by stockouts"
}

#: The 19 columns of the raw files, with the meaning we verified for each.
EXPECTED_COLUMNS = {
    "city_id": "encoded city id (18 cities)",
    "store_id": "encoded store id (898 stores)",
    "management_group_id": "top of the product hierarchy",
    "first_category_id": "product category, level 1",
    "second_category_id": "product category, level 2",
    "third_category_id": "product category, level 3",
    "product_id": "encoded product id (863/865 SKUs)",
    "dt": "calendar date, string YYYY-MM-DD",
    "sale_amount": "daily sales quantity, globally normalised (NOT raw units)",
    "hours_sale": "list of 24 hourly sales quantities (normalised); sums to ~sale_amount",
    "stock_hour6_22_cnt": "number of out-of-stock hours between 06:00 and 21:00",
    "hours_stock_status": "list of 24 hourly stock flags; 1 = out of stock",
    "discount": "price ratio, NOT the markdown: 1.0 = full price, 0.9 = 10% off",
    "holiday_flag": "1 on Chinese statutory holidays",
    "activity_flag": "1 on platform promotion/activity days",
    "precpt": "total daily precipitation at the store location",
    "avg_temperature": "average daily temperature",
    "avg_humidity": "average daily humidity",
    "avg_wind_level": "average daily wind force",
}

#: The playbook's recalled column list -> the actual column(s) that carry it.
#: verify_columns() checks every recalled concept against the real schema.
SEMANTIC_MAP = {
    "store": ["store_id"],
    "city": ["city_id"],
    "product": ["product_id"],
    "category ids": [
        "management_group_id",
        "first_category_id",
        "second_category_id",
        "third_category_id",
    ],
    "date": ["dt"],
    "daily sales": ["sale_amount"],
    "24 hourly sales values": ["hours_sale"],
    "24-value stockout flag": ["hours_stock_status"],
    "stockout hour count (6:00-21:00)": ["stock_hour6_22_cnt"],
    "discount": ["discount"],
    "holiday flag": ["holiday_flag"],
    "activity flag": ["activity_flag"],
    "rainfall": ["precpt"],
    "temperature": ["avg_temperature"],
    "humidity": ["avg_humidity"],
    "wind": ["avg_wind_level"],
}

LONG_DTYPES = {
    "store_id": "int32",
    "product_id": "int32",
    "management_group_id": "int32",
    "first_category_id": "int32",
    "second_category_id": "int32",
    "third_category_id": "int32",
    "hour": "int8",
    "sales": "float32",
    "stockout_flag": "int8",
    "discount": "float32",
    "holiday_flag": "int8",
    "activity_flag": "int8",
    "precpt": "float32",
    "avg_temperature": "float32",
    "avg_humidity": "float32",
    "avg_wind_level": "float32",
}


# ---------------------------------------------------------------------------
# Download (Phase 1, step 1)
# ---------------------------------------------------------------------------

def download_dataset(raw_dir: Path = RAW_DIR) -> list[Path]:
    """Download train and eval splits and save them as parquet under data/raw/.

    Primary path is ``datasets.load_dataset`` as the playbook prescribes. If the
    datasets library is not installed (or the machine is short on RAM), we fall
    back to downloading the two parquet files straight from the Hub; the bytes
    on disk are identical either way.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = [raw_dir / "train.parquet", raw_dir / "eval.parquet"]
    if all(p.exists() for p in out):
        print(f"raw files already present in {raw_dir}, skipping download")
        return out
    try:
        from datasets import load_dataset

        ds = load_dataset(DATASET_ID)
        for split, path in (("train", out[0]), ("eval", out[1])):
            if not path.exists():
                ds[split].to_parquet(str(path))
                print(f"saved {split}: {ds[split].num_rows} rows -> {path}")
    except ImportError:
        from huggingface_hub import hf_hub_download

        for split, path in (("train", out[0]), ("eval", out[1])):
            if not path.exists():
                cached = hf_hub_download(
                    repo_id=DATASET_ID, repo_type="dataset",
                    filename=f"data/{split}.parquet",
                )
                path.write_bytes(Path(cached).read_bytes())
                print(f"saved {split} -> {path} (direct parquet download)")
    return out


def load_raw(split: str = "train", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load a raw split into a pandas DataFrame.

    Needs roughly 3 GB of RAM for the train split. On small machines use the
    streaming helpers (iter_raw_batches) instead.
    """
    path = raw_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.data_load download`")
    return pd.read_parquet(path)


def iter_raw_batches(split: str = "train", batch_size: int = 50_000,
                     columns: list[str] | None = None, raw_dir: Path = RAW_DIR):
    """Yield the raw parquet in row batches, so exploration never holds the
    full dataset in memory (the box this was built on has 1 GB RAM)."""
    import pyarrow.parquet as pq

    path = raw_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.data_load download`")
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        yield batch


# ---------------------------------------------------------------------------
# Schema verification (Phase 1, step 2)
# ---------------------------------------------------------------------------

def verify_columns(columns: list[str]) -> dict:
    """Check the real column list against the playbook's recalled list.

    Returns a dict with the semantic mapping, any recalled concept with no
    matching column, and any real column we did not map. Prints a readable
    report. Never assumes names silently: unmapped columns are reported, which
    is what the playbook asks for ("print any column you could not map").
    """
    columns = list(columns)
    mapped = {}
    missing_concepts = []
    used = set()
    for concept, candidates in SEMANTIC_MAP.items():
        found = [c for c in candidates if c in columns]
        if found:
            mapped[concept] = found
            used.update(found)
        else:
            missing_concepts.append(concept)
    unmapped = [c for c in columns if c not in used]

    print("column check against the playbook's recalled list:")
    for concept, found in mapped.items():
        print(f"  {concept:28s} -> {', '.join(found)}")
    if missing_concepts:
        print(f"  MISSING concepts (recalled but not in data): {missing_concepts}")
    if unmapped:
        print(f"  unmapped columns in the data: {unmapped}")
    else:
        print("  every column in the data is mapped; nothing unexpected")
    return {"mapped": mapped, "missing_concepts": missing_concepts,
            "unmapped_columns": unmapped}


# ---------------------------------------------------------------------------
# Exploration stats (Phase 1, steps 2-3)
# ---------------------------------------------------------------------------

def _hour_matrix(list_array) -> np.ndarray:
    """Flatten a pyarrow ListArray of 24-value rows into an (n, 24) matrix."""
    values = list_array.flatten().to_numpy(zero_copy_only=False)
    return values.reshape(-1, 24)


def dataset_stats(split: str = "train", raw_dir: Path = RAW_DIR) -> dict:
    """Compute the Phase-1 verification numbers by streaming the raw parquet.

    Returns (and prints) row/series/store/product/city/day counts, the share of
    hours flagged as stockout, per-column missing counts, and three internal
    consistency checks:

      * hours_stock_status only ever holds 0/1
      * stock_hour6_22_cnt == number of flagged hours in [6, 21]
      * sum(hours_sale) ~= sale_amount  (hourly and daily sales agree)
      * sales in flagged hours are ~0 (a stockout hour really sells nothing)
    """
    cities, stores, products, series, days = set(), set(), set(), set(), set()
    n_rows = 0
    stock_hours = 0
    total_hours = 0
    status_values = set()
    cnt_mismatches = 0
    sales_sum_max_abs_diff = 0.0
    sales_in_stockout = []          # observed sales during flagged hours (sample)
    stockout_days = 0               # days with at least one flagged hour
    missing = {}
    discount_values = {}

    for batch in iter_raw_batches(split=split, raw_dir=raw_dir):
        n = batch.num_rows
        n_rows += n
        cols = batch.schema.names
        col = {name: batch.column(i) for i, name in enumerate(cols)}

        cities.update(col["city_id"].to_pylist())
        stores.update(col["store_id"].to_pylist())
        products.update(col["product_id"].to_pylist())
        series.update(zip(col["store_id"].to_pylist(), col["product_id"].to_pylist()))
        days.update(col["dt"].to_pylist())

        status = _hour_matrix(col["hours_stock_status"])
        sales = _hour_matrix(col["hours_sale"])
        stock_hours += int(status.sum())
        total_hours += status.size
        status_values.update(np.unique(status).tolist())
        stockout_days += int((status.sum(axis=1) > 0).sum())

        cnt = col["stock_hour6_22_cnt"].to_numpy()
        cnt_mismatches += int((cnt != status[:, 6:22].sum(axis=1)).sum())

        daily = col["sale_amount"].to_numpy()
        sales_sum_max_abs_diff = max(
            sales_sum_max_abs_diff,
            float(np.abs(sales.sum(axis=1) - daily).max()),
        )

        flagged_sales = sales[status == STOCKOUT_FLAG_VALUE]
        if flagged_sales.size:
            sales_in_stockout.append(
                np.random.default_rng(0).choice(
                    flagged_sales, size=min(10_000, flagged_sales.size), replace=False
                )
            )

        for name in cols:
            missing[name] = missing.get(name, 0) + col[name].null_count

        for v, c in zip(*np.unique(col["discount"].to_numpy(), return_counts=True)):
            discount_values[round(float(v), 4)] = (
                discount_values.get(round(float(v), 4), 0) + int(c)
            )

    sales_in_stockout = (
        np.concatenate(sales_in_stockout) if sales_in_stockout else np.array([])
    )
    top_discounts = sorted(discount_values.items(), key=lambda kv: -kv[1])[:8]

    stats = {
        "split": split,
        "rows": n_rows,
        "series": len(series),
        "stores": len(stores),
        "products": len(products),
        "cities": len(cities),
        "days": len(days),
        "day_share_with_stockout": stockout_days / n_rows,
        "hour_share_stockout": stock_hours / total_hours,
        "status_values_seen": sorted(status_values),
        "stock_cnt_column_mismatches": cnt_mismatches,
        "hourly_vs_daily_sales_max_abs_diff": sales_sum_max_abs_diff,
        "missing_values_per_column": missing,
        "sales_in_stockout_hours": {
            "sample_size": int(sales_in_stockout.size),
            "share_exactly_zero": float((sales_in_stockout == 0).mean())
            if sales_in_stockout.size else None,
            "max": float(sales_in_stockout.max()) if sales_in_stockout.size else None,
        },
        "most_common_discount_values": top_discounts,
        "paper_reference": PAPER_NUMBERS,
    }

    print(f"split: {split}")
    print(f"rows: {n_rows:,}  series: {len(series):,}  stores: {len(stores)}  "
          f"products: {len(products)}  cities: {len(cities)}  days: {len(days)}")
    print(f"days with >=1 stockout hour: {stockout_days:,} "
          f"({stats['day_share_with_stockout']:.1%} of days)")
    print(f"hours flagged out-of-stock: {stock_hours:,} of {total_hours:,} "
          f"({stats['hour_share_stockout']:.2%})  [paper: ~{PAPER_NUMBERS['stockout_share']:.0%}]")
    print(f"status values seen: {sorted(status_values)} "
          f"(so {STOCKOUT_FLAG_VALUE} = out of stock, 0 = in stock)")
    print(f"stock_hour6_22_cnt disagrees with hours 6-21 flags on "
          f"{cnt_mismatches} of {n_rows:,} rows")
    print(f"max |sum(hours_sale) - sale_amount|: {sales_sum_max_abs_diff:.6f}")
    if sales_in_stockout.size:
        print(f"sales during flagged hours: {stats['sales_in_stockout_hours']['share_exactly_zero']:.2%} "
              f"exactly zero (sample of {sales_in_stockout.size:,})")
    print(f"missing values: {missing}")
    print(f"most common discount values (ratio, 1.0 = full price): {top_discounts}")
    return stats


def per_city_product_sales(split: str = "train", raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Stream the raw file once and return total sales per (city, first category,
    product), plus store count per city. Used to choose the working subset in a
    documented, deterministic way instead of picking ids blindly."""
    sales: dict = {}
    city_stores: dict = {}
    for batch in iter_raw_batches(
        split=split, raw_dir=raw_dir,
        columns=["city_id", "store_id", "first_category_id", "product_id", "sale_amount"],
    ):
        df = batch.to_pandas()
        for (c, k, p), s in df.groupby(
            ["city_id", "first_category_id", "product_id"]
        )["sale_amount"].sum().items():
            sales[(c, k, p)] = sales.get((c, k, p), 0.0) + float(s)
        for c, stores in df.groupby("city_id")["store_id"].unique().items():
            city_stores.setdefault(c, set()).update(stores.tolist())
    rows = [
        {"city_id": c, "first_category_id": k, "product_id": p, "total_sales": s}
        for (c, k, p), s in sales.items()
    ]
    out = pd.DataFrame(rows)
    out["city_store_count"] = out["city_id"].map(
        {c: len(s) for c, s in city_stores.items()}
    )
    return out


# ---------------------------------------------------------------------------
# Subset (Phase 1, step 5)
# ---------------------------------------------------------------------------

def make_subset(df: pd.DataFrame, city_id: int, n_products: int = 30,
                categories: list[int] | None = None, seed: int = 42) -> pd.DataFrame:
    """Build the tidy long working subset: one row per series-day-hour.

    Parameters
    ----------
    df : day-level raw rows (one row per store-product-day), already loaded.
    city_id : keep only this city.
    n_products : keep the top-n products by total sales inside the kept
        categories (deterministic; seed only breaks exact ties).
    categories : keep only these first_category_id values (None = all).

    Returns a DataFrame with one row per store-product-day-hour and the columns
    the later phases need: store, product, category levels, date, hour, sales,
    stockout_flag, discount, holiday, activity, weather.
    """
    work = df[df["city_id"] == city_id]
    if categories is not None:
        work = work[work["first_category_id"].isin(list(categories))]

    totals = (
        work.groupby("product_id")["sale_amount"].sum().sort_values(
            ascending=False, kind="mergesort")  # stable: deterministic ties
    )
    keep_products = set(totals.head(n_products).index.tolist())
    work = work[work["product_id"].isin(keep_products)]
    if work.empty:
        raise ValueError("subset is empty; check city_id / categories")

    n = len(work)
    hours = np.arange(24, dtype=np.int8)
    sales = np.vstack(work["hours_sale"].to_numpy()).astype(np.float32)
    status = np.vstack(work["hours_stock_status"].to_numpy()).astype(np.int8)

    out = pd.DataFrame({
        "store_id": np.repeat(work["store_id"].to_numpy(), 24),
        "product_id": np.repeat(work["product_id"].to_numpy(), 24),
        "management_group_id": np.repeat(work["management_group_id"].to_numpy(), 24),
        "first_category_id": np.repeat(work["first_category_id"].to_numpy(), 24),
        "second_category_id": np.repeat(work["second_category_id"].to_numpy(), 24),
        "third_category_id": np.repeat(work["third_category_id"].to_numpy(), 24),
        "dt": np.repeat(work["dt"].to_numpy(), 24),
        "hour": np.tile(hours, n),
        "sales": sales.reshape(-1),
        "stockout_flag": status.reshape(-1),
        "discount": np.repeat(work["discount"].to_numpy(), 24),
        "holiday_flag": np.repeat(work["holiday_flag"].to_numpy(), 24),
        "activity_flag": np.repeat(work["activity_flag"].to_numpy(), 24),
        "precpt": np.repeat(work["precpt"].to_numpy(), 24),
        "avg_temperature": np.repeat(work["avg_temperature"].to_numpy(), 24),
        "avg_humidity": np.repeat(work["avg_humidity"].to_numpy(), 24),
        "avg_wind_level": np.repeat(work["avg_wind_level"].to_numpy(), 24),
    })
    return out.astype({k: v for k, v in LONG_DTYPES.items() if k in out.columns})


def build_subset(config_path: Path = CONFIG_PATH,
                 raw_dir: Path = RAW_DIR,
                 processed_dir: Path = PROCESSED_DIR) -> Path:
    """Stream the raw train split, keep only the configured city/categories,
    build the long subset with make_subset, and save it as parquet."""
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text())
    city_id = int(cfg["city_id"])
    n_products = int(cfg["n_products"])
    categories = [int(c) for c in cfg["categories"]]
    seed = int(cfg.get("seed", 42))

    kept = []
    for batch in iter_raw_batches(split="train", raw_dir=raw_dir):
        df = batch.to_pandas()
        mask = (df["city_id"] == city_id) & df["first_category_id"].isin(categories)
        if mask.any():
            kept.append(df[mask])
    day_level = pd.concat(kept, ignore_index=True)
    print(f"day-level rows in city {city_id}, categories {categories}: {len(day_level):,}")

    subset = make_subset(day_level, city_id=city_id, n_products=n_products,
                         categories=categories, seed=seed)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out = processed_dir / "subset.parquet"
    subset.to_parquet(out, index=False)
    n_series = subset.groupby(["store_id", "product_id"]).ngroups
    print(f"subset: {len(subset):,} rows = {n_series:,} series x "
          f"{subset['dt'].nunique()} days x 24 hours -> {out}")
    print(f"products kept: {subset['product_id'].nunique()}, "
          f"stores: {subset['store_id'].nunique()}")
    return out


# ---------------------------------------------------------------------------
# Exploration plots (Phase 1, step 4)
# ---------------------------------------------------------------------------

def plot_random_series(subset_path: Path = PROCESSED_DIR / "subset.parquet",
                       n: int = 5, seed: int = 42,
                       outdir: Path = EXPLORATION_DIR) -> list[Path]:
    """Plot daily sales and the daily stockout share for n random series.

    One figure per series: line = daily sales, bars = share of hours that day
    flagged out of stock. These are the 5 exploration plots the playbook asks
    for; the same figure for any other series is one function call away.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = pd.read_parquet(subset_path)
    daily = (
        subset.groupby(["store_id", "product_id", "dt"], as_index=False)
        .agg(daily_sales=("sales", "sum"), stockout_share=("stockout_flag", "mean"))
    )
    series_ids = daily[["store_id", "product_id"]].drop_duplicates()
    chosen = series_ids.sample(n=min(n, len(series_ids)), random_state=seed)

    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for _, row in chosen.iterrows():
        d = daily[(daily["store_id"] == row["store_id"])
                  & (daily["product_id"] == row["product_id"])].sort_values("dt")
        fig, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(pd.to_datetime(d["dt"]), d["daily_sales"], color="tab:blue",
                 lw=1.2, label="daily sales")
        ax1.set_ylabel("daily sales (normalised)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")
        ax2 = ax1.twinx()
        ax2.bar(pd.to_datetime(d["dt"]), d["stockout_share"], color="tab:red",
                alpha=0.35, label="stockout share of hours")
        ax2.set_ylabel("share of hours out of stock", color="tab:red")
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis="y", labelcolor="tab:red")
        ax1.set_title(f"store {row['store_id']} / product {row['product_id']}: "
                      f"daily sales vs stockout share")
        ax1.set_xlabel("date")
        fig.autofmt_xdate()
        fig.tight_layout()
        path = outdir / f"series_store{row['store_id']}_product{row['product_id']}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(path)
        print(f"wrote {path}")
    return paths


def plot_overview(subset_path: Path = PROCESSED_DIR / "subset.parquet",
                  outdir: Path = EXPLORATION_DIR) -> Path:
    """One overview figure: average hourly sales profile and stockout share by
    hour of day, across the whole subset. Shows the intraday pattern the paper
    describes (and that Method A in Phase 2 will exploit)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = pd.read_parquet(subset_path)
    prof = subset.groupby("hour", as_index=False).agg(
        mean_sales=("sales", "mean"), stockout_share=("stockout_flag", "mean"))
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(prof["hour"], prof["mean_sales"], color="tab:blue", marker="o",
             ms=3, label="mean hourly sales")
    ax1.set_ylabel("mean hourly sales (normalised)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2 = ax1.twinx()
    ax2.bar(prof["hour"], prof["stockout_share"], color="tab:red", alpha=0.3,
            label="stockout share")
    ax2.set_ylabel("stockout share", color="tab:red")
    ax2.tick_params(axis="y", labelcolor="tab:red")
    ax1.set_xlabel("hour of day")
    ax1.set_title("subset: average intraday sales and stockout pattern")
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "overview_hourly_pattern.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")
    return path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "all"
    if cmd in ("download", "all"):
        download_dataset()
    if cmd in ("verify", "explore", "all"):
        import pyarrow.parquet as pq

        cols = pq.ParquetFile(RAW_DIR / "train.parquet").schema_arrow.names
        print(f"raw columns ({len(cols)}): {cols}")
        verify_columns(cols)
    if cmd in ("explore", "all"):
        stats = dataset_stats("train")
        eval_stats = dataset_stats("eval")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / "phase1_stats.json"
        out.write_text(json.dumps({"train": stats, "eval": eval_stats},
                                  indent=2, default=str))
        print(f"wrote {out}")
    if cmd in ("subset", "all"):
        build_subset()
    if cmd in ("plots", "all"):
        plot_random_series()
        plot_overview()
    if cmd not in ("download", "verify", "explore", "subset", "plots", "all"):
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
