"""Tests for Phase 7: evaluation and ablations."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.evaluate import ABLATIONS_CSV, SMALL_CASE_CSV, ablation_cfg
from src.env import load_series_panel

ROOT = Path(__file__).resolve().parent.parent
ELASTICITY = ROOT / "data" / "processed" / "elasticity.csv"
REAL = ELASTICITY.exists() and (ROOT / "data" / "processed"
                                / "demand_recovered.parquet").exists()


def test_ablation_cfg_overrides_only_named_keys():
    base = {"unit_cost": 0.7, "seed": 42}
    out = ablation_cfg(base, {"unit_cost": 0.6, "eps_column": "ci_lo"})
    assert out["unit_cost"] == 0.6 and out["seed"] == 42
    assert "eps_column" not in out          # routing key, not an env param


@pytest.mark.skipif(not REAL, reason="processed data not present")
def test_eps_column_swaps_values():
    main = load_series_panel(eps_column="eps")
    low = load_series_panel(eps_column="ci_lo")
    # lower eps -> weaker lift removal AND weaker lift in the env
    assert not main["eps"].equals(low["eps"])
    assert (low["eps"] < main["eps"]).all()


@pytest.mark.skipif(not ABLATIONS_CSV.exists(), reason="ablations not run yet")
def test_ablation_results():
    df = pd.read_csv(ABLATIONS_CSV)
    cfg = yaml.safe_load(
        (ROOT / "configs" / "phase7_evaluation.yaml").read_text())
    assert set(cfg["ablations"]) <= set(df["ablation"])
    assert set(df["policy"]) == {"newsvendor", "fixed_rule", "order_up_to",
                                 "sanity", "ppo"}
    assert df["reward_mean"].notna().all()


@pytest.mark.skipif(not SMALL_CASE_CSV.exists(), reason="small-case eval missing")
def test_small_case_table():
    df = pd.read_csv(SMALL_CASE_CSV)
    assert len(df) == 10
    assert (df["dp_optimal"] >= df[["ppo_mean", "best_baseline",
                                    "sanity"]].max(axis=1) - 1e-6).all()
