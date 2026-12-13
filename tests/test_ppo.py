"""Tests for Phase 6: PPO training."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.env import PerishableDarkStoreEnv

ROOT = Path(__file__).resolve().parent.parent
EVAL_CSV = ROOT / "results" / "ppo" / "ppo_eval.csv"
G = (1.0, 0.85, 0.70)

sb3 = pytest.importorskip("stable_baselines3")


def tiny_panel(base: float = 2.0, days: int = 40):
    rows = []
    for s in range(3):
        for t in range(days):
            rows.append({"store_id": s, "product_id": s,
                         "dt": f"2024-06-{(t % 28) + 1:02d}",
                         "weekday": t % 7, "holiday_flag": 0,
                         "activity_flag": 0, "base_demand": base * (1 + s),
                         "eps": 1.0, "first_category_id": 29})
    return pd.DataFrame(rows)


def test_ppo_learns_a_valid_policy(tmp_path):
    from stable_baselines3 import PPO
    env = PerishableDarkStoreEnv(
        tiny_panel(), seed=0, horizon_days=5, shelf_life_days=3, price=1.0,
        unit_cost=0.7, waste_penalty=0.1, markdown_grid=(0.0, 0.3),
        order_step=1.0, max_order_multiplier=4.0, demand_noise_sigma=0.1,
        g_age=G)
    model = PPO("MlpPolicy", env, seed=0, verbose=0,
                policy_kwargs=dict(net_arch=[32, 32]), n_steps=128,
                batch_size=64)
    model.learn(total_timesteps=512)
    obs, _ = env.reset(seed=1)
    action, _ = model.predict(obs, deterministic=True)
    assert env.action_space.contains(np.asarray(action, dtype=np.int64))
    # a short rollout must produce finite rewards
    total, done = 0.0, False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, r, done, _, _ = env.step(action)
        total += r
    assert np.isfinite(total)


@pytest.mark.skipif(not EVAL_CSV.exists(), reason="PPO not trained yet")
def test_ppo_eval_table():
    df = pd.read_csv(EVAL_CSV)
    assert len(df) == 5                       # five seeds, never one lucky run
    assert df["reward_mean"].notna().all()
    assert ((df["fill_rate"] > 0) & (df["fill_rate"] <= 1.0)).all()
    assert (df["waste_rate"] >= 0).all()
    # PPO mean across seeds must beat the untuned sanity policy (10.02)
    assert df["reward_mean"].mean() > 10.02
