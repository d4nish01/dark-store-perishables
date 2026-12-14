"""Phase 5b: exact dynamic programming on small cases.

Purpose (research question 3): how close do simple rules - and later PPO -
get to the OPTIMUM? On small cases we can compute the optimal policy exactly
with backward induction, giving a ground-truth benchmark.

What "exact" means here, stated honestly:
  * The stock state is discretised to the order grid (units of order_step,
    total stock capped at `stock_cap_multiplier` x the series' mean base
    demand). Order actions keep total stock within the cap.
  * Stochastic demand is replaced by a 7-point Gauss-Hermite quadrature of
    the seeded lognormal noise, and the resulting fractional next-stock is
    projected back to the nearest grid point. DP is exact FOR THIS
    DISCRETISED MODEL, which is the standard way to get a computable
    optimum; the residual error is the discretisation, not the algorithm.
  * "Small case" = series with mean base demand <= dp_max_mean_base, so the
    grid stays tiny (a few hundred states per day) and the optimum is cheap.

Usage:
    python -m src.dp_solver
reads the tuned baseline parameters from results/baselines/best_params.yaml
(run `python -m src.baselines` first), evaluates DP vs every baseline on the
SAME small-case episodes, and writes results/baselines/dp_eval.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import RESULTS_DIR, RULES, build_env
from src.env import PerishableDarkStoreEnv, sanity_policy
from src.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "phase5_baselines.yaml"
DP_CSV = RESULTS_DIR / "dp_eval.csv"


# ---------------------------------------------------------------------------
# Backward induction
# ---------------------------------------------------------------------------

def quadrature(n_nodes: int, sigma: float):
    """(noise values, probabilities) for the lognormal noise exp(-s^2/2 + sZ)."""
    x, w = np.polynomial.hermite.hermgauss(n_nodes)
    z = np.sqrt(2.0) * x
    p = w / np.sqrt(np.pi)
    return np.exp(-0.5 * sigma ** 2 + sigma * z), p


def enumerate_states(cap: int, L: int):
    """All stock vectors (int units) with sum <= cap, plus their flat index."""
    grid = np.indices((cap + 1,) * L).reshape(L, -1).T
    keep = grid.sum(axis=1) <= cap
    states = grid[keep]
    pow_ = (cap + 1) ** np.arange(L)
    flat_all = (grid * pow_).sum(axis=1)
    idx_of = {int(f): i for i, f in enumerate(flat_all[keep])}
    return states, idx_of, pow_


def project_many(stocks: np.ndarray, cap: int) -> np.ndarray:
    """Round fractional stock rows to the grid, keeping each sum <= cap."""
    s = np.clip(np.rint(stocks), 0, cap).astype(int)
    excess = s.sum(axis=1) - cap
    bad = np.where(excess > 0)[0]
    for i in bad:
        while s[i].sum() > cap:
            s[i, int(np.argmax(s[i]))] -= 1
    return s


class DPSolution:
    """Optimal policy tables for one episode (one series, one start)."""

    def __init__(self, series: pd.DataFrame, env: PerishableDarkStoreEnv,
                 cap: int, n_nodes: int = 7):
        self.cap = cap
        self.L = env.L
        self.states, self.idx_of, self.pow_ = enumerate_states(cap, env.L)
        self.policy: list[np.ndarray] = []   # per day: action index per state
        self._solve(series, env, n_nodes)

    def _flat(self, s_vec: np.ndarray) -> np.ndarray:
        return (s_vec * self.pow_).sum(axis=-1).astype(int)

    def _solve(self, series, env, n_nodes):
        S = self.states                          # (N, L) int units
        N = len(S)
        noise, prob = quadrature(n_nodes, env.noise_sigma)
        step = env.order_step
        order_levels = np.arange(env.n_order_steps)
        actions = [(q, di) for q in order_levels
                   for di in range(len(env.markdown_grid))]
        V = np.zeros(N)                          # terminal value 0
        for t in range(len(series) - 1, -1, -1):
            row = series.iloc[t]
            eps = float(row["eps"])
            d0 = float(row["base_demand"])
            V_new = np.full(N, -np.inf)
            pi_new = np.zeros(N, dtype=int)
            for ai, (q, di) in enumerate(actions):
                feasible = S.sum(axis=1) + q <= self.cap
                if not feasible.any():
                    continue
                x = S.astype(float) + np.eye(self.L)[0] * q   # post-order
                d = env.markdown_grid[di]
                lift = (1.0 - d) ** (-eps)
                q_val = np.zeros(N)
                for nw, pw in zip(noise, prob):
                    # Stock, orders and waste are counted in grid steps of
                    # `order_step` units, so demand and money convert too.
                    demand = d0 * lift * nw / step
                    # FIFO sales with age acceptance g
                    sold = np.zeros_like(x)
                    remaining = np.full(N, demand)
                    for a in range(self.L - 1, -1, -1):
                        take = np.minimum(x[:, a], remaining * env.g[a])
                        sold[:, a] = take
                        remaining -= take
                        remaining = np.maximum(remaining, 0.0)
                    left = x - sold
                    sales = sold.sum(axis=1)
                    revenue = env.price * step * (
                        sales - sold[:, self.L - 1]
                        + sold[:, self.L - 1] * (1.0 - d))
                    waste = left[:, self.L - 1]
                    r = (revenue - env.unit_cost * step * q
                         - env.waste_penalty * step * waste)
                    nxt = np.zeros_like(left)
                    nxt[:, 1:] = left[:, :-1]   # age one day
                    proj = project_many(nxt, self.cap)
                    nxt_idx = np.array([self.idx_of[int(f)]
                                        for f in self._flat(proj)])
                    q_val += pw * (r + V[nxt_idx])
                q_val = np.where(feasible, q_val, -np.inf)
                better = q_val > V_new
                V_new = np.where(better, q_val, V_new)
                pi_new = np.where(better, ai, pi_new)
            V = V_new
            self.policy.insert(0, pi_new)
        self.actions = actions

    def act(self, stock_units: np.ndarray, day: int):
        s = project_many(stock_units.reshape(1, -1), self.cap)[0]
        idx = self.idx_of[int((s * self.pow_).sum())]
        q, di = self.actions[int(self.policy[day][idx])]
        return np.array([q, di])


# ---------------------------------------------------------------------------
# Evaluation on small cases
# ---------------------------------------------------------------------------

def pick_small_episodes(env: PerishableDarkStoreEnv, max_mean_base: float,
                        n: int, seed: int):
    """Deterministic list of (series_key, start) for small-case episodes."""
    means = env.panel.groupby(["store_id", "product_id"])[
        "base_demand"].mean()
    small = means[means <= max_mean_base]
    rng = np.random.default_rng(seed)
    keys = list(small.index)
    rng.shuffle(keys)
    out = []
    for key in keys[:n]:
        length = len(env.series_index[key])
        start = int(rng.integers(0, length - env.horizon + 1))
        out.append((key, start))
    return out


def rollout_dp(env: PerishableDarkStoreEnv, sol: DPSolution, key, start,
               seed: int) -> float:
    obs, _ = env.reset(seed=seed, options={"series_key": key, "start": start})
    done, total = False, 0.0
    while not done:
        action = sol.act(env.stock / env.order_step, env.day)
        _, r, done, _, _ = env.step(action)
        total += r
    return total


def main(config_path: Path = CONFIG_PATH):
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg["seed"]))
    env = build_env(cfg)
    best_params = yaml.safe_load((RESULTS_DIR / "best_params.yaml").read_text())

    episodes = pick_small_episodes(env, float(cfg["dp_max_mean_base"]),
                                   int(cfg["n_dp_episodes"]), int(cfg["seed"]))
    rows = []
    for j, (key, start) in enumerate(episodes):
        series = env.series_index[key].iloc[start:start + env.horizon]
        mean_base = float(series["base_demand"].mean())
        cap = max(2, int(np.ceil(float(cfg["stock_cap_multiplier"])
                                 * mean_base / env.order_step)))
        sol = DPSolution(series.reset_index(drop=True), env, cap,
                         n_nodes=int(cfg["dp_demand_nodes"]))
        seed_j = int(cfg["test_seed_start"]) + j
        row = {"episode": j, "mean_base_demand": mean_base, "stock_cap": cap}
        row["dp"] = rollout_dp(env, sol, key, start, seed_j)
        row["sanity"] = _rollout_on_episode(env, sanity_policy, {}, key, start,
                                            seed_j)
        for name, (fn, _grid) in RULES.items():
            row[name] = _rollout_on_episode(env, fn, best_params[name],
                                            key, start, seed_j)
        rows.append(row)
        print(f"episode {j}: mean_base {mean_base:.2f} cap {cap} | "
              + " ".join(f"{k} {row[k]:.2f}" for k in
                         ["dp", "newsvendor", "fixed_rule", "order_up_to",
                          "sanity"]))

    df = pd.DataFrame(rows)
    df.to_csv(DP_CSV, index=False)
    print("\nsmall-case means (same episodes, same noise):")
    for k in ["dp", "newsvendor", "fixed_rule", "order_up_to", "sanity"]:
        print(f"  {k:12s} {df[k].mean():.3f} +/- {df[k].std():.3f}")
    gap = (df["newsvendor"] - df["dp"]).mean()
    print(f"best-baseline vs optimal gap: see table; newsvendor - dp = {gap:.3f}")
    print(f"wrote {DP_CSV}")


def _rollout_on_episode(env, policy, params, key, start, seed) -> float:
    obs, _ = env.reset(seed=seed, options={"series_key": key, "start": start})
    done, total = False, 0.0
    while not done:
        _, r, done, _, _ = env.step(policy(obs, env, **params))
        total += r
    return total


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG_PATH)
