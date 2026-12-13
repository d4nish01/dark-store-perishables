"""Tests for Phase 1: schema verification, stats and the subset builder.

Unit tests run on a small synthetic day-level frame, so they pass on any
machine without the dataset. The integration test at the bottom only runs when
data/processed/subset.parquet exists (i.e. after `python -m src.data_load subset`).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import data_load
from src.data_load import STOCKOUT_FLAG_VALUE, make_subset, verify_columns

ROOT = Path(__file__).resolve().parent.parent


def synthetic_days(n_days: int = 4) -> pd.DataFrame:
    """Two stores x two products x n_days of fake but well-formed raw rows."""
    rng = np.random.default_rng(0)
    rows = []
    for store in [11, 12]:
        for product in [101, 102]:
            for d in range(n_days):
                sales = np.round(rng.random(24), 3)
                status = np.zeros(24, dtype=np.int64)
                if d == 2:  # one stockout afternoon on day index 2
                    status[14:] = STOCKOUT_FLAG_VALUE
                    sales[14:] = 0.0
                rows.append({
                    "city_id": 3,
                    "store_id": store,
                    "management_group_id": 1,
                    "first_category_id": 5,
                    "second_category_id": 6,
                    "third_category_id": 65,
                    "product_id": product,
                    "dt": f"2024-04-{d + 1:02d}",
                    "sale_amount": float(sales.sum()),
                    "hours_sale": list(sales),
                    "stock_hour6_22_cnt": int(status[6:22].sum()),
                    "hours_stock_status": list(status),
                    "discount": 1.0,
                    "holiday_flag": 0,
                    "activity_flag": 0,
                    "precpt": 0.0,
                    "avg_temperature": 20.0,
                    "avg_humidity": 60.0,
                    "avg_wind_level": 2.0,
                })
    return pd.DataFrame(rows)


def test_verify_columns_all_mapped():
    report = verify_columns(list(data_load.EXPECTED_COLUMNS.keys()))
    assert report["missing_concepts"] == []
    assert report["unmapped_columns"] == []
    assert report["mapped"]["24-value stockout flag"] == ["hours_stock_status"]


def test_verify_columns_reports_unmapped():
    report = verify_columns(list(data_load.EXPECTED_COLUMNS.keys()) + ["mystery_col"])
    assert report["unmapped_columns"] == ["mystery_col"]


def test_make_subset_shape_and_values():
    df = synthetic_days(n_days=4)
    out = make_subset(df, city_id=3, n_products=2, categories=[5])
    # 2 stores x 2 products x 4 days x 24 hours
    assert len(out) == 2 * 2 * 4 * 24
    assert out["hour"].min() == 0 and out["hour"].max() == 23
    assert set(out["stockout_flag"].unique()) <= {0, STOCKOUT_FLAG_VALUE}
    # hourly values match the source arrays
    first = df.iloc[0]
    got = out[(out["store_id"] == first["store_id"])
              & (out["product_id"] == first["product_id"])
              & (out["dt"] == first["dt"])].sort_values("hour")
    np.testing.assert_allclose(got["sales"].to_numpy(), first["hours_sale"], rtol=1e-5)
    assert list(got["stockout_flag"]) == list(first["hours_stock_status"])


def test_make_subset_no_negative_sales():
    out = make_subset(synthetic_days(), city_id=3, n_products=2, categories=[5])
    assert (out["sales"] >= 0).all()


def test_make_subset_product_cap():
    df = synthetic_days()
    out = make_subset(df, city_id=3, n_products=1, categories=[5])
    assert out["product_id"].nunique() == 1


def test_make_subset_empty_raises():
    with pytest.raises(ValueError):
        make_subset(synthetic_days(), city_id=999, n_products=2, categories=[5])


SUBSET = ROOT / "data" / "processed" / "subset.parquet"


@pytest.mark.skipif(not SUBSET.exists(), reason="subset.parquet not built yet")
def test_real_subset_integrity():
    df = pd.read_parquet(SUBSET)
    assert (df["sales"] >= 0).all(), "subset has negative sales"
    assert set(df["stockout_flag"].unique()) <= {0, STOCKOUT_FLAG_VALUE}
    assert df["hour"].min() == 0 and df["hour"].max() == 23
    per_day = df.groupby(["store_id", "product_id", "dt"]).size()
    assert (per_day == 24).all(), "every series-day must have exactly 24 hourly rows"
    # no duplicate series-day-hour rows
    assert not df.duplicated(subset=["store_id", "product_id", "dt", "hour"]).any()
