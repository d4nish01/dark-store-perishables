"""Phase 5a: simple-rule baselines, tuned HONESTLY with grid search.

The professional bar (set at project start): PPO may only be compared against
tuned baselines, never strawmen. So every rule here is tuned on TRAIN episodes
(seeds from config) and evaluated once on held-out TEST episodes (different
seeds). The Phase 4 sanity policy is reported too, labelled untuned.

Rules (all decide the two env actions: order level, markdown index):
  * newsvendor(m)        order = m x today's base demand, never markdown.
                         m stands in for the classic critical-quantile factor.
  * fixed_rule(m, d)     order = m x base demand; markdown depth d whenever
                         last-day stock sits on the shelf.
  * order_up_to(S, d)    order = max(0, S x base demand - current stock);
                         markdown depth d on last-day stock.

Usage:
    python -m src.baselines
writes results/baselines/baseline_eval.csv with per-policy test metrics.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.env import PerishableDarkStoreEnv, load_series_panel, sanity_policy
from src.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "phase5_baselines.yaml"
RESULTS_DIR = ROOT / "results" / "baselines"
EVAL_CSV = RESULTS_DIR / "baseline_eval.csv"


# ---------------------------------------------------------------------------
# Rules
# ---------------------------------------------------------------------------

def _order_level(qty: float, env: PerishableDarkStoreEnv) -> int:
    lvl = int(round(qty / env.order_step))
    return int(np.clip(lvl, 0, env.n_order_steps - 1))


def newsvendor(obs, env, m: float):
    return np.array([_order_level(m * float(obs[env.L]), env), 0])


def fixed_rule(obs, env, m: float, d_idx: int):
    d = d_idx if obs[env.L - 1] > 0 else 0
    return np.array([_order_level(m * float(obs[env.L]), env), d])


def order_up_to(obs, env, s_mult: float, d_idx: int):
    target = s_mult * float(obs[env.L])
    qty = max(0.0, target - float(obs[:env.L].sum()))
    d = d_idx if obs[env.L - 1] > 0 else 0
    return np.array([_order_level(qty, env), d])


RULES = {
    "newsvendor": (newsvendor, {"m": [0.8, 1.0, 1.2, 1.5]}),
    "fixed_rule": (fixed_rule, {"m": [0.8, 1.0, 1.2],
                                "d_idx": [1, 2, 3]}),  # 10%, 20%, 30%
    "order_up_to": (order_up_to, {"s_mult": [1.0, 1.5, 2.0],
                                  "d_idx": [1, 2, 3]}),
}


def _grid(grid: dict):
    keys = list(grid)
    for vals in __import__("itertools").product(*(grid[k] for k in keys)):
        yield dict(zip(keys, vals))


# ---------------------------------------------------------------------------
# Evaluation harness
# ---------------------------------------------------------------------------

def evaluate_policy(env: PerishableDarkStoreEnv, policy, params: dict,
                    seeds) -> pd.DataFrame:
    """Roll the policy on one episode per seed; per-episode metrics."""
    rows = []
    for i, seed in enumerate(seeds):
        obs, _ = env.reset(seed=int(seed))
        done, total = False, 0.0
        demand = sales = ordered = waste = 0.0
        while not done:
            obs, r, done, _, info = env.step(policy(obs, env, **params))
            total += r
            demand += info["demand"]
            sales += info["sales"]
            ordered += info["order"]
            waste += info["waste"]
        rows.append({"episode": i, "reward": total,
                     "fill_rate": sales / demand if demand else 1.0,
                     "waste_rate": waste / ordered if ordered else 0.0})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> dict:
    return {"reward_mean": df["reward"].mean(),
            "reward_std": df["reward"].std(),
            "fill_rate": df["fill_rate"].mean(),
            "waste_rate": df["waste_rate"].mean()}


def grid_search(env, rule_fn, grid: dict, train_seeds) -> tuple[dict, float]:
    best_params, best_reward = None, -np.inf
    for params in _grid(grid):
        df = evaluate_policy(env, rule_fn, params, train_seeds)
        r = df["reward"].mean()
        if r > best_reward:
            best_params, best_reward = params, r
    return best_params, best_reward


def build_env(cfg, eps_column: str = "eps") -> PerishableDarkStoreEnv:
    panel = load_series_panel(eps_column=eps_column)
    return PerishableDarkStoreEnv(
        panel, seed=int(cfg["seed"]),
        horizon_days=int(cfg["horizon_days"]),
        shelf_life_days=int(cfg["shelf_life_days"]),
        price=float(cfg["price"]), unit_cost=float(cfg["unit_cost"]),
        waste_penalty=float(cfg["waste_penalty"]),
        markdown_grid=cfg["markdown_grid"],
        order_step=float(cfg["order_step"]),
        max_order_multiplier=float(cfg["max_order_multiplier"]),
        demand_noise_sigma=float(cfg["demand_noise_sigma"]),
        g_age=cfg["g_age"])


def main(config_path: Path = CONFIG_PATH):
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg["seed"]))
    env = build_env(cfg)
    train_seeds = range(cfg["train_seed_start"],
                        cfg["train_seed_start"] + int(cfg["n_train_episodes"]))
    test_seeds = range(cfg["test_seed_start"],
                       cfg["test_seed_start"] + int(cfg["n_eval_episodes"]))

    rows = []
    best_params: dict = {}
    # Phase 4 sanity policy, untuned, for reference only
    df = evaluate_policy(env, sanity_policy, {}, test_seeds)
    rows.append({"policy": "sanity (untuned, Phase 4)", "params": "-",
                 "tuned_on_train": "no", **summarise(df)})

    for name, (fn, grid) in RULES.items():
        params, train_r = grid_search(env, fn, grid,
                                      range(cfg["train_seed_start"],
                                            cfg["train_seed_start"]
                                            + int(cfg["n_train_episodes"])))
        best_params[name] = params
        df = evaluate_policy(env, fn, params,
                             range(cfg["test_seed_start"],
                                   cfg["test_seed_start"]
                                   + int(cfg["n_eval_episodes"])))
        rows.append({"policy": name,
                     "params": ", ".join(f"{k}={v}" for k, v in params.items()),
                     "tuned_on_train": f"yes (train reward {train_r:.2f})",
                     **summarise(df)})
        print(f"{name}: best {params} -> test reward "
              f"{rows[-1]['reward_mean']:.3f} +/- {rows[-1]['reward_std']:.3f}")

    out = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(EVAL_CSV, index=False)
    (RESULTS_DIR / "best_params.yaml").write_text(yaml.safe_dump(best_params))
    print(f"\nsanity (untuned): test reward "
          f"{out.loc[0, 'reward_mean']:.3f}")
    print(f"wrote {EVAL_CSV} and best_params.yaml")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG_PATH)
