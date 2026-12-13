"""Tests for Phase 2: profile scaling, LightGBM recovery, re-censoring, leakage.

Unit tests use a small synthetic long frame with a known hourly profile, so
expected numbers are exact. Integration tests run only when the real Phase-2
outputs exist.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.demand_recovery import (DAY_KEYS, day_level, hourly_profile, recover,
                                 recover_profile_scaling, series_mean_hourly)
from src.evaluate_recovery import (bias_wape, recensor_days, split_by_date)

ROOT = Path(__file__).resolve().parent.parent


def long_frame(days, sales_fn, flag_fn, store=1, product=1, cat=5):
    """Build a tidy long frame. sales_fn(day_idx, hour) -> sales,
    flag_fn(day_idx, hour) -> 0/1."""
    rows = []
    for d, dt in enumerate(days):
        for h in range(24):
            rows.append({
                "store_id": store, "product_id": product,
                "management_group_id": 1, "first_category_id": cat,
                "second_category_id": 6, "third_category_id": 65,
                "dt": dt, "hour": h,
                "sales": float(sales_fn(d, h)),
                "stockout_flag": int(flag_fn(d, h)),
                "discount": 1.0, "holiday_flag": 0, "activity_flag": 0,
                "precpt": 0.0, "avg_temperature": 20.0,
                "avg_humidity": 60.0, "avg_wind_level": 2.0,
            })
    return pd.DataFrame(rows)


DAYS = [f"2024-04-{d:02d}" for d in range(1, 11)]


def uniform_frame():
    """2 clean days with flat sales=1.0/hour, then:
    day 3: stockout from hour 8 (sales 2.0 before, 0 after)
    day 4: stockout from hour 0 (nothing sold, all hours flagged)
    day 5: overnight flags only (hours 2-4), flat sales
    day 6+: clean flat days."""
    def sales(d, h):
        if d == 2:
            return 2.0 if h < 8 else 0.0
        if d == 3:
            return 0.0
        return 1.0

    def flag(d, h):
        if d == 2:
            return 1 if h >= 8 else 0
        if d == 3:
            return 1
        if d == 4:
            return 1 if 2 <= h <= 4 else 0
        return 0

    return long_frame(DAYS, sales, flag)


def test_day_level_marks_first_stockout_hour():
    day = day_level(uniform_frame())
    d3 = day[day["dt"] == "2024-04-03"].iloc[0]
    d4 = day[day["dt"] == "2024-04-04"].iloc[0]
    d1 = day[day["dt"] == "2024-04-01"].iloc[0]
    assert d3["first_stockout_hour"] == 8 and d3["had_stockout"] == 1
    assert d4["first_stockout_hour"] == 6  # window start; all hours flagged
    assert pd.isna(d1["first_stockout_hour"]) and d1["had_stockout"] == 0


def test_overnight_flags_do_not_count_as_stockout():
    # hours 2-4 flagged (store closed semantics): the window is fully in stock,
    # so the day is NOT censored for Method A and keeps its observed sales.
    out = recover_profile_scaling(uniform_frame())
    d5 = out[out["dt"] == "2024-04-05"].iloc[0]
    assert d5["recovered_demand"] == pytest.approx(d5["observed_sales"])
    assert not d5["fallback"]


def test_profile_is_uniform_for_flat_sales():
    prof = hourly_profile(uniform_frame())
    # clean days have flat 1.0/hour -> each operating hour's share is 1/16
    assert set(prof["hour"]) == set(range(6, 22))
    assert np.allclose(prof["share"], 1 / 16)
    assert (prof.groupby(["store_id", "product_id"])["share"].sum() == 1).all()


def test_scale_cap_is_enforced():
    out = recover_profile_scaling(uniform_frame(), scale_cap=3.0)
    d3 = out[out["dt"] == "2024-04-03"].iloc[0]
    # window pre-sales = hours 6-7 at 2.0 = 4.0; pre_share = 2/16 -> uncapped
    # scale 8 -> capped to 3 -> window demand 12; overnight observed 6h*2.0=12
    assert d3["recovered_demand"] == pytest.approx(12.0 + 12.0)
    assert not d3["fallback"]


def test_full_day_stockout_falls_back_to_clean_mean():
    out = recover_profile_scaling(uniform_frame(), scale_cap=3.0)
    d4 = out[out["dt"] == "2024-04-04"].iloc[0]
    # nothing sold before hour 0 -> cannot scale -> clean-day average = 24.0
    assert d4["fallback"]
    assert d4["recovered_demand"] == pytest.approx(24.0)


def test_clean_day_keeps_observed_sales():
    out = recover_profile_scaling(uniform_frame())
    d1 = out[out["dt"] == "2024-04-01"].iloc[0]
    assert d1["recovered_demand"] == pytest.approx(d1["observed_sales"])


def test_series_mean_uses_instock_hours_only():
    sm = series_mean_hourly(uniform_frame())
    # in-stock hours: 7 fully clean days * 24h at 1.0 + day3's 8 pre-stockout
    # hours at 2.0 + day5's 21 in-stock hours at 1.0
    expected = (7 * 24 * 1.0 + 8 * 2.0 + 21 * 1.0) / (7 * 24 + 8 + 21)
    assert sm["series_mean_hour"].iloc[0] == pytest.approx(expected)


def test_split_by_date_has_no_leakage():
    df = uniform_frame()
    train, future = split_by_date(df, "2024-04-06")
    assert train["dt"].max() < "2024-04-06" <= future["dt"].min()


def test_recensor_is_deterministic_and_censors():
    df = uniform_frame()
    cens1, truth1 = recensor_days(df, "2024-04-06", seed=7)
    cens2, truth2 = recensor_days(df, "2024-04-06", seed=7)
    assert truth1["censor_hour"].equals(truth2["censor_hour"])
    m = cens1.merge(truth1[DAY_KEYS + ["censor_hour"]], on=DAY_KEYS)
    assert (m[m["hour"] >= m["censor_hour"]]["sales"] == 0).all()
    assert (m[m["hour"] >= m["censor_hour"]]["stockout_flag"] == 1).all()
    # censoring only touches clean eval-period days
    assert (truth1["dt"] >= "2024-04-06").all()


def test_bias_wape_math():
    bias, wape = bias_wape(pd.Series([10.0, 20.0]), pd.Series([12.0, 18.0]))
    assert bias == pytest.approx(0.0)  # errors -2 and +2 cancel in the aggregate
    assert wape == pytest.approx(4 / 30)


def test_recover_dispatch():
    df = uniform_frame()
    a = recover(df, "profile_scaling")
    assert set(a["method"]) == {"profile_scaling"}
    with pytest.raises(ValueError):
        recover(df, "not_a_method")


EVAL_CSV = ROOT / "results" / "recovery_eval.csv"
RECOVERED = ROOT / "data" / "processed" / "demand_recovered.parquet"


@pytest.mark.skipif(not EVAL_CSV.exists(), reason="re-censoring evaluation not run yet")
def test_methods_beat_raw_sales():
    table = pd.read_csv(EVAL_CSV).set_index("method")
    raw_wape = table.loc["raw_sales", "wape"]
    for method in ["A_profile_scaling", "B_lightgbm"]:
        assert table.loc[method, "wape"] < raw_wape, (
            f"{method} must beat raw sales on WAPE to be useful")
    # and raw sales must UNDERSTATE demand (negative bias) - the whole point
    assert table.loc["raw_sales", "bias_pct"] < 0


@pytest.mark.skipif(not RECOVERED.exists(), reason="demand_recovered.parquet not built yet")
def test_recovered_parquet_integrity():
    df = pd.read_parquet(RECOVERED)
    assert set(df["method"]) == {"profile_scaling", "lightgbm"}
    assert (df["recovered_demand"] >= 0).all()
    assert not df.duplicated(subset=DAY_KEYS + ["method"]).any()
