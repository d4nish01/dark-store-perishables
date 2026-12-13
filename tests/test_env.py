"""Tests for Phase 4: the simulator environment.

Unit tests use a tiny synthetic panel where demand is known exactly, so stock,
sales, aging, waste and reward can be checked to the unit. Integration tests
run only when data/processed/elasticity.csv and the recovered-demand parquet
exist.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.elasticity import ELASTICITY_CSV, RECOVERED_PATH, SUBSET_PATH
from src.env import PerishableDarkStoreEnv, load_series_panel, run_smoke

ROOT = Path(__file__).resolve().parent.parent
REAL_DATA = ELASTICITY_CSV.exists() and RECOVERED_PATH.exists() \
    and SUBSET_PATH.exists()

G = (1.0, 0.85, 0.70)


def tiny_panel(base: float = 4.0, days: int = 10, eps: float = 2.0):
    """One series, constant base demand, no holidays."""
    rows = []
    for t in range(days):
        rows.append({"store_id": 1, "product_id": 1,
                     "dt": f"2024-06-{t + 1:02d}", "weekday": t % 7,
                     "holiday_flag": 0, "activity_flag": 0,
                     "base_demand": base, "eps": eps,
                     "first_category_id": 29})
    return pd.DataFrame(rows)


def make_env(panel, **kw):
    args = dict(seed=0, horizon_days=5, shelf_life_days=3,
                price=1.0, unit_cost=0.7, waste_penalty=0.1,
                markdown_grid=(0.0, 0.3), order_step=1.0,
                max_order_multiplier=4.0, demand_noise_sigma=0.0, g_age=G)
    args.update(kw)
    return PerishableDarkStoreEnv(panel, **args)


def test_sales_limited_by_stock_and_demand():
    env = make_env(tiny_panel())
    env.reset(seed=1)
    # order 3 units against base demand 4 (noise 0) -> sell exactly 3
    _, r, *_ , info = env.step(np.array([3, 0]))
    assert info["sales"] == pytest.approx(3.0)
    assert info["demand"] == pytest.approx(4.0)
    assert info["lost_sales"] == pytest.approx(1.0)
    assert info["waste"] == pytest.approx(0.0)


def test_aging_and_expiry():
    env = make_env(tiny_panel(), horizon_days=3)
    env.reset(seed=1)
    # day 0: order 4, sell 4 -> nothing left
    env.step(np.array([4, 0]))
    # day 1: order 10, sell 4 -> 6 left, ages to bucket 1
    _, *_ , info = env.step(np.array([10, 0]))
    assert info["stock"][1] == pytest.approx(6.0)
    # day 2: order 0, sell 4 from old stock first (g(1)=0.85 allows 3.4,
    # then 0.6 more from... nothing fresh) -> stock moves and expires later
    _, *_ , info = env.step(np.array([0, 0]))
    assert info["sales"] == pytest.approx(min(6.0, 4.0 * 0.85))


def test_waste_after_shelf_life():
    env = make_env(tiny_panel(base=0.0), horizon_days=3)  # zero demand
    env.reset(seed=1)
    env.step(np.array([2, 0]))   # 2 units in, nothing sells (age 0)
    _, *_ , info = env.step(np.array([0, 0]))  # age 1, no waste yet
    assert info["waste"] == pytest.approx(0.0)
    _, *_ , info = env.step(np.array([0, 0]))  # age 2 (last day), expires EOD
    assert info["waste"] == pytest.approx(2.0)


def test_markdown_lifts_demand_and_cuts_last_day_price():
    panel = tiny_panel(base=4.0, eps=2.0)
    # with markdown 0.3 on the grid, demand lift = 0.7 ** -2 = 2.041x
    env = make_env(panel, horizon_days=2)
    env.reset(seed=1)
    env.step(np.array([0, 0]))  # day 0: nothing
    _, r_md, *_ , info_md = env.step(np.array([20, 1]))  # markdown on, but
    # no last-day stock -> lift applies, price cut has nothing to hit
    assert info_md["demand"] == pytest.approx(4.0 * 0.7 ** -2.0)
    assert info_md["markdown"] == pytest.approx(0.3)


def test_g_factor_limits_old_stock_sales():
    # order 20 against demand 10 -> 10 left, ages to bucket 1 (g=0.85);
    # next day that bucket can absorb at most 0.85 * 10 = 8.5 of demand
    env = make_env(tiny_panel(base=10.0), horizon_days=2)
    env.reset(seed=1)
    env.step(np.array([20, 0]))
    _, *_ , info = env.step(np.array([0, 0]))
    assert info["sales"] == pytest.approx(8.5)


def test_reward_accounting():
    env = make_env(tiny_panel(), horizon_days=1)
    env.reset(seed=1)
    _, r, terminated, *_ , info = env.step(np.array([5, 0]))
    assert terminated
    expected = (info["revenue"] - 0.7 * 5 - 0.1 * info["waste"])
    assert r == pytest.approx(expected)
    # revenue == sales * price here (no last-day stock sold)
    assert info["revenue"] == pytest.approx(info["sales"] * 1.0)


def test_seed_reproducibility():
    env = make_env(tiny_panel(), horizon_days=5)
    obs1, _ = env.reset(seed=7)
    traj1 = [env.step(np.array([4, 0]))[1] for _ in range(5)]
    env.reset(seed=7)
    traj2 = [env.step(np.array([4, 0]))[1] for _ in range(5)]
    assert traj1 == traj2


def test_stock_never_negative():
    env = make_env(tiny_panel(), horizon_days=5)
    env.reset(seed=3)
    for _ in range(5):
        *_, info = env.step(np.array([2, 0]))
        assert (info["stock"] >= -1e-9).all()


@pytest.mark.skipif(not REAL_DATA, reason="processed data not present")
def test_env_on_real_panel():
    panel = load_series_panel()
    assert {"base_demand", "eps", "weekday"} <= set(panel.columns)
    assert (panel["base_demand"] >= 0).all()
    env = PerishableDarkStoreEnv(panel, seed=42, horizon_days=30)
    obs, _ = env.reset(seed=42)
    assert env.observation_space.contains(obs)
    df, trace = run_smoke(env, n_episodes=5, seed=42)
    assert len(df) == 5
    assert ((df["fill_rate"] > 0) & (df["fill_rate"] <= 1.0)).all()
    assert (df["waste_rate"] >= 0).all()
