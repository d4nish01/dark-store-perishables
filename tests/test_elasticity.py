"""Tests for Phase 3: elasticity estimation.

Unit tests use a synthetic panel with a KNOWN elasticity, so the estimator's
answer can be checked exactly. Integration tests run only when
data/processed/elasticity.csv exists.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.elasticity import (ELASTICITY_CSV, build_daily_frame, demean,
                            estimate_elasticity, fit_category,
                            ratio_to_markdown)

ROOT = Path(__file__).resolve().parent.parent
TRUE_EPS = 2.0


def synthetic_panel(n_series: int = 12, n_days: int = 40, eps: float = TRUE_EPS,
                    seed: int = 0) -> pd.DataFrame:
    """Panel where ln D = a_i - eps * ln(ratio) + 0.3*holiday + weekday effect
    + small noise. The estimator must recover eps."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_series):
        a_i = rng.normal(1.0, 0.3)          # series fixed effect
        for t in range(n_days):
            ratio = rng.choice([1.0, 1.0, 0.9, 0.85, 0.8])  # some full price
            holiday = int(rng.random() < 0.1)
            weekday = t % 7
            wd_eff = 0.1 if weekday >= 5 else 0.0
            ln_d = (a_i - eps * np.log(ratio) + 0.3 * holiday + wd_eff
                    + rng.normal(0, 0.05))
            rows.append({
                "store_id": i % 4, "product_id": i,
                "dt": f"2024-05-{t % 28 + 1:02d}",
                "recovered_demand": float(np.exp(ln_d) - 1.0),
                "observed_sales": 0.0, "fallback": False,
                "discount": ratio, "holiday_flag": holiday, "activity_flag": 0,
                "avg_temperature": 20.0, "precpt": 0.0,
                "first_category_id": 5,
            })
    df = pd.DataFrame(rows)
    df["d"] = ratio_to_markdown(df["discount"])
    df["ln_ratio"] = np.log(df["discount"])
    df["ln_demand"] = np.log(df["recovered_demand"] + 1.0)
    df["weekday"] = pd.to_datetime(df["dt"]).dt.dayofweek.astype(np.int8)
    return df


def test_ratio_to_markdown():
    out = ratio_to_markdown(pd.Series([1.0, 0.9, 0.75]))
    assert list(out) == pytest.approx([0.0, 0.1, 0.25])


def test_demean_removes_group_means():
    df = pd.DataFrame({"g": [1, 1, 2, 2], "x": [1.0, 3.0, 10.0, 14.0]})
    dm = demean(df, ["x"], ["g"])
    assert dm.groupby(df["g"])["x"].mean().abs().max() < 1e-12


def test_estimator_recovers_known_elasticity():
    df = synthetic_panel()
    stats = fit_category(df)
    assert stats["eps"] == pytest.approx(TRUE_EPS, abs=0.15)
    assert stats["se"] > 0
    assert stats["ci_lo"] < stats["eps"] < stats["ci_hi"]
    assert stats["n_rows"] == len(df)


def test_flags_fire_outside_band():
    df = synthetic_panel(eps=0.05)   # tiny elasticity -> 'low' flag
    table = estimate_elasticity(df, flag_below=0.2, flag_above=5.0)
    assert table.loc[0, "flag"] == "low"
    df2 = synthetic_panel(eps=7.0)   # huge -> 'high' flag
    table2 = estimate_elasticity(df2, flag_below=0.2, flag_above=5.0)
    assert table2.loc[0, "flag"] == "high"


def test_build_daily_frame_drops_invalid_ratio(tmp_path, monkeypatch):
    """Rows with ratio 0 are invalid prices and must be dropped (and counted)."""
    import src.elasticity as el

    sub = pd.DataFrame({
        "store_id": [1, 1], "product_id": [1, 1], "dt": ["2024-05-01"] * 2,
        "hour": [0, 1], "sales": [1.0, 1.0], "stockout_flag": [0, 0],
        "discount": [0.9, 0.9], "holiday_flag": [0, 0], "activity_flag": [0, 0],
        "precpt": [0.0, 0.0], "avg_temperature": [20.0, 20.0],
        "avg_humidity": [60.0, 60.0], "avg_wind_level": [2.0, 2.0],
        "management_group_id": [1, 1], "first_category_id": [5, 5],
        "second_category_id": [6, 6], "third_category_id": [65, 65],
    })
    rec = pd.DataFrame({
        "store_id": [1, 1], "product_id": [1, 1],
        "dt": ["2024-05-01", "2024-05-02"],
        "observed_sales": [2.0, 2.0], "recovered_demand": [2.0, 2.0],
        "method": ["lightgbm", "lightgbm"], "fallback": [False, False],
    })
    # second day has the invalid ratio 0
    sub2 = sub.copy()
    sub2["dt"] = "2024-05-02"
    sub2["discount"] = 0.0
    sub_path = tmp_path / "subset.parquet"
    rec_path = tmp_path / "rec.parquet"
    pd.concat([sub, sub2]).to_parquet(sub_path, index=False)
    rec.to_parquet(rec_path, index=False)

    df = build_daily_frame(subset_path=sub_path, recovered_path=rec_path,
                           method="lightgbm")
    assert len(df) == 1                      # the ratio-0 day is gone
    assert (df["discount"] > 0).all()
    assert df["d"].iloc[0] == pytest.approx(0.1)


@pytest.mark.skipif(not ELASTICITY_CSV.exists(), reason="elasticity.csv not built yet")
def test_real_elasticity_table():
    table = pd.read_csv(ELASTICITY_CSV)
    assert set(table["first_category_id"]) == {4, 21, 29}
    assert (table["ci_lo"] < table["ci_hi"]).all()
    assert (table["n_rows"] > 0).all()
    # every category has enough discount variation to estimate from
    assert (table["share_discounted"] > 0.2).all()
