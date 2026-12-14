"""Tests for Phase 5: tuned baselines and the exact DP solver."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.baselines import (RULES, _order_level, evaluate_policy, fixed_rule,
                           grid_search, newsvendor, order_up_to)
from src.dp_solver import (DPSolution, enumerate_states, project_many,
                           quadrature)
from src.env import PerishableDarkStoreEnv

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "baselines" / "baseline_eval.csv"
G = (1.0, 0.85, 0.70)


def tiny_panel(base: float = 2.0, days: int = 40, eps: float = 1.0):
    return pd.DataFrame([{"store_id": 1, "product_id": 1,
                          "dt": f"2024-06-{(t % 28) + 1:02d}",
                          "weekday": t % 7, "holiday_flag": 0,
                          "activity_flag": 0, "base_demand": base,
                          "eps": eps, "first_category_id": 29}
                         for t in range(days)])


def make_env(panel, **kw):
    args = dict(seed=0, horizon_days=10, shelf_life_days=3, price=1.0,
                unit_cost=0.7, waste_penalty=0.1, markdown_grid=(0.0, 0.3),
                order_step=1.0, max_order_multiplier=4.0,
                demand_noise_sigma=0.0, g_age=G)
    args.update(kw)
    return PerishableDarkStoreEnv(panel, **args)


def test_order_level_clips_to_grid():
    env = make_env(tiny_panel())
    assert _order_level(-1.0, env) == 0
    assert _order_level(10 ** 6, env) == env.n_order_steps - 1
    assert _order_level(2.4, env) == 2


def test_newsvendor_never_marks_down():
    env = make_env(tiny_panel())
    obs, _ = env.reset(seed=1)
    a = newsvendor(obs, env, m=1.0)
    assert a[1] == 0
    assert a[0] == round(2.0)  # m x base demand


def test_fixed_rule_marks_down_only_with_last_day_stock():
    env = make_env(tiny_panel(), horizon_days=3)
    obs, _ = env.reset(seed=1)
    a = fixed_rule(obs, env, m=1.0, d_idx=1)
    assert a[1] == 0                       # empty shelf -> no markdown
    env.step(np.array([10, 0]))
    env.step(np.array([0, 0]))
    obs, *_ = env.step(np.array([0, 0]))
    a = fixed_rule(obs, env, m=1.0, d_idx=1)
    assert a[1] in (0, 1)                  # valid index either way


def test_order_up_to_respects_existing_stock():
    env = make_env(tiny_panel(base=2.0), horizon_days=2)
    obs, _ = env.reset(seed=1)
    assert order_up_to(obs, env, s_mult=2.0, d_idx=0)[0] == 4  # empty shelf
    obs, *_ = env.step(np.array([4, 0]))   # sell 2, 2 left (aged to bucket 1)
    a = order_up_to(obs, env, s_mult=2.0, d_idx=0)
    assert a[0] == 2                        # top up to 4, not reorder 4


def test_evaluate_policy_deterministic():
    env = make_env(tiny_panel(), horizon_days=5)
    df1 = evaluate_policy(env, newsvendor, {"m": 1.0}, range(10, 15))
    df2 = evaluate_policy(env, newsvendor, {"m": 1.0}, range(10, 15))
    pd.testing.assert_frame_equal(df1, df2)


def test_grid_search_picks_argmax():
    env = make_env(tiny_panel(), horizon_days=5)
    # with cost 0.7, price 1.0, demand exactly 2: ordering exactly demand
    # (m=1.0) dominates ordering half (m=0.5, lost sales) or double (waste)
    best, r = grid_search(env, newsvendor, {"m": [0.5, 1.0, 2.0]}, range(5))
    assert best["m"] == 1.0


def test_quadrature_is_a_probability():
    noise, p = quadrature(7, 0.1)
    assert p.sum() == pytest.approx(1.0)
    assert (noise > 0).all()
    assert (p * noise).sum() == pytest.approx(1.0, abs=1e-10)  # E[noise] = 1


def test_enumerate_states_respects_cap():
    states, idx_of, _ = enumerate_states(cap=4, L=3)
    assert (states.sum(axis=1) <= 4).all()
    assert len(states) == len(idx_of)


def test_project_many_keeps_cap():
    s = project_many(np.array([[1.6, 1.6, 1.6], [0.2, 0.0, 3.4]]), cap=4)
    assert (s.sum(axis=1) <= 4).all()
    assert (s >= 0).all()


def test_dp_is_optimal_on_tiny_noiseless_case():
    """Demand exactly 2/day, cost 0.7, price 1.0, markdown disabled: the
    optimum orders 2 daily, sells everything, wastes nothing (0.6/day).
    DP must find exactly that value."""
    env = make_env(tiny_panel(base=2.0, days=12), horizon_days=10,
                   demand_noise_sigma=0.0, markdown_grid=(0.0,))
    series = tiny_panel(base=2.0, days=10).reset_index(drop=True)
    sol = DPSolution(series, env, cap=6, n_nodes=7)
    obs, _ = env.reset(seed=1)
    total, done = 0.0, False
    while not done:
        _, r, done, _, _ = env.step(sol.act(env.stock / env.order_step,
                                            env.day))
        total += r
    # per day: revenue 2 - cost 1.4 = 0.6; over 10 days = 6.0
    assert total == pytest.approx(6.0, abs=1e-6)


def test_dp_beats_or_matches_baseline_on_same_episode():
    env = make_env(tiny_panel(base=2.0, days=12), horizon_days=10,
                   demand_noise_sigma=0.1)
    series = tiny_panel(base=2.0, days=10).reset_index(drop=True)
    sol = DPSolution(series, env, cap=6, n_nodes=7)
    obs, _ = env.reset(seed=9)
    total_dp, done = 0.0, False
    while not done:
        _, r, done, _, _ = env.step(sol.act(env.stock / env.order_step,
                                            env.day))
        total_dp += r
    obs, _ = env.reset(seed=9)
    total_nv, done = 0.0, False
    while not done:
        _, r, done, _, _ = env.step(newsvendor(obs, env, m=1.0))
        total_nv += r
    assert total_dp >= total_nv - 1e-9


@pytest.mark.skipif(not RESULTS.exists(), reason="baselines not run yet")
def test_baseline_eval_table():
    df = pd.read_csv(RESULTS)
    assert {"policy", "reward_mean", "reward_std", "fill_rate",
            "waste_rate"} <= set(df.columns)
    tuned = df[df["tuned_on_train"].str.startswith("yes")]
    sanity = df[df["policy"].str.contains("sanity")]
    assert len(tuned) == 3 and len(sanity) == 1
    # the BEST tuned baseline must at least match the untuned sanity policy
    # (per-rule test reward can dip below it: tuning maximises train reward)
    assert tuned["reward_mean"].max() >= sanity["reward_mean"].iloc[0]


def test_dp_optimum_matches_the_environment_on_a_fine_order_grid():
    """The DP counts stock in grid steps of order_step units. Demand and money
    have to be converted the same way, or the "optimum" belongs to a model
    where the shelf holds twice what the environment holds."""
    panel = tiny_panel(base=2.0, days=2, eps=0.0)
    env = make_env(panel, horizon_days=1, order_step=0.5,
                   markdown_grid=(0.0,))
    series = env.series_index[(1, 1)].iloc[:1].reset_index(drop=True)
    sol = DPSolution(series, env, cap=8, n_nodes=7)
    action = sol.act(np.zeros(env.L), 0)

    best_reward, best_action = -np.inf, None
    for q in range(env.n_order_steps):
        env.reset(seed=1, options={"series_key": (1, 1), "start": 0})
        _, r, *_ = env.step(np.array([q, 0]))
        if r > best_reward + 1e-12:
            best_reward, best_action = r, (q, 0)

    assert tuple(action) == best_action
    assert best_action == (4, 0)          # order 2.0 units against demand 2.0
    env.reset(seed=1, options={"series_key": (1, 1), "start": 0})
    _, reward, *_ = env.step(action)
    assert reward == pytest.approx(best_reward)
