"""Phase 4: the simulator - a gymnasium environment for joint ordering and
expiry-based markdown of perishables in a dark store.

The playbook details Phases 0-3 only; it names this phase "simulator" and
fixes the demand model from Phase 3:

    D(d, a) = D0 * (1 - d) ** (-eps) * g(a)

Everything else here is our design, with every assumption stated in
configs/phase4_simulator.yaml and in the walkthrough:

  * One episode = ONE store-product series over `horizon_days` days, sampled
    (seeded) from the Phase 2/3 daily panel. D0(t) is that series' recovered
    demand (LightGBM method) converted to FULL-PRICE base demand by removing
    the observed discount lift: D0 = D_recovered * ratio ** eps.
  * Stock is tracked in `shelf_life_days` age buckets (0 = freshest). Stock
    older than the shelf life is wasted. Default 3 days (playbook: 2-3).
  * Sales are oldest-first (FIFO). Customers accept age-a stock at rate g(a):
    bucket a can absorb at most g(a) * remaining demand. g defaults to
    [1.0, 0.85, 0.70] (Phase 3 stated assumption).
  * Action each morning: (order quantity, markdown depth). Lead time 0 -
    the order arrives before that day's demand. The markdown applies to the
    last-day bucket only: those units sell at price * (1 - d), and the
    markdown lifts the day's demand by (1 - d) ** (-eps).
  * Reward = revenue - unit_cost * order - waste_penalty * waste.
    Prices are normalised (price = 1.0); unit_cost = 0.7 (playbook range
    60-75% of price, tested low/mid/high in Phase 7); waste_penalty = 0.1.
  * Demand noise: multiplicative lognormal, sigma from config (default 0.1).

The env subclasses gymnasium.Env so stable-baselines3 PPO (Phase 6) trains on
it directly. Actions are MultiDiscrete([n_order_steps, n_markdowns]).

Command line:
    python -m src.env

runs a seeded smoke test: a fixed, deliberately simple sanity policy (order
the day's base demand, markdown 30% only when last-day stock exists) over
`n_smoke_episodes` episodes. This policy is NOT a Phase 5 baseline - it is not
tuned; it only proves the simulator runs end to end and produces sane
accounting (fill rate, waste rate, reward). Outputs:
  results/simulator/smoke_run.csv       per-episode metrics
  results/simulator/episode_trace.png   one episode, day by day
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from gymnasium import Env, spaces

from src.elasticity import ELASTICITY_CSV, build_daily_frame
from src.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "phase4_simulator.yaml"
RESULTS_DIR = ROOT / "results" / "simulator"
SMOKE_CSV = RESULTS_DIR / "smoke_run.csv"
TRACE_PNG = RESULTS_DIR / "episode_trace.png"

SERIES_KEYS = ["store_id", "product_id"]


# ---------------------------------------------------------------------------
# Series panel
# ---------------------------------------------------------------------------

def load_series_panel(elasticity_csv: Path = ELASTICITY_CSV,
                      eps_column: str = "eps") -> pd.DataFrame:
    """Daily panel with full-price base demand D0 per series-day.

    Reuses Phase 3's build_daily_frame (recovered demand + observed ratio),
    then strips the observed discount lift: D0 = D_recovered * ratio ** eps,
    using the category's own eps from data/processed/elasticity.csv.
    eps_column="ci_lo"/"ci_hi" swaps in the interval ends (Phase 7
    sensitivity), so both D0 and the env's markdown lift use the same eps.
    """
    df = build_daily_frame()
    eps_map = pd.read_csv(elasticity_csv).set_index("first_category_id")[
        eps_column]
    df["eps"] = df["first_category_id"].map(eps_map)
    if df["eps"].isna().any():
        raise ValueError("a category in the daily frame has no eps in "
                         f"{elasticity_csv}")
    df["base_demand"] = df["recovered_demand"] * df["discount"] ** df["eps"]
    df = df.sort_values(SERIES_KEYS + ["dt"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

class PerishableDarkStoreEnv(Env):
    """Joint ordering + expiry-markdown environment (see module docstring).

    Observation (Box, float32):
        [stock_age_0 .. stock_age_{L-1},   units on the shelf, by age
         base_demand_today,                 D0(t)
         weekday / 6, holiday, activity,   calendar features
         eps, mean_base_demand]             series constants
    Action (MultiDiscrete([n_order_steps, n_markdowns])):
        order = action[0] * order_step  (arrives the same morning)
        markdown = markdown_grid[action[1]]  (on last-day stock)
    """

    metadata = {"render_modes": []}

    def __init__(self, panel: pd.DataFrame, seed: int = 42,
                 horizon_days: int = 30, shelf_life_days: int = 3,
                 price: float = 1.0, unit_cost: float = 0.7,
                 waste_penalty: float = 0.1,
                 markdown_grid=(0.0, 0.1, 0.2, 0.3),
                 order_step: float = 0.5, max_order_multiplier: float = 2.0,
                 demand_noise_sigma: float = 0.1,
                 g_age=(1.0, 0.85, 0.70)):
        super().__init__()
        if len(g_age) != shelf_life_days:
            raise ValueError("g_age must have one value per shelf-life day")
        self.horizon = int(horizon_days)
        self.L = int(shelf_life_days)
        self.price = float(price)
        self.unit_cost = float(unit_cost)
        self.waste_penalty = float(waste_penalty)
        self.markdown_grid = [float(m) for m in markdown_grid]
        self.order_step = float(order_step)
        self.noise_sigma = float(demand_noise_sigma)
        self.g = np.asarray(g_age, dtype=np.float64)

        # keep only series long enough for one horizon
        counts = panel.groupby(SERIES_KEYS)["dt"].transform("size")
        self.panel = panel[counts >= self.horizon].reset_index(drop=True)
        self.series_index = {key: g.reset_index(drop=True)
                             for key, g in self.panel.groupby(SERIES_KEYS)}
        self.series_keys = list(self.series_index)
        if not self.series_keys:
            raise ValueError("no series with enough days for the horizon")

        mean_d = float(self.panel["base_demand"].mean())
        self.max_order = max_order_multiplier * mean_d
        self.n_order_steps = int(np.ceil(self.max_order / self.order_step)) + 1
        self.action_space = spaces.MultiDiscrete(
            [self.n_order_steps, len(self.markdown_grid)])
        high = np.array([np.inf] * self.L + [np.inf, 1.0, 1.0, 1.0,
                                             np.inf, np.inf])
        self.observation_space = spaces.Box(
            low=0.0, high=high, shape=(self.L + 6,), dtype=np.float32)

        self.rng = np.random.default_rng(seed)
        self.stock = np.zeros(self.L)
        self.day = 0
        self.series = None
        self.last_info: dict = {}

    # -- helpers ----------------------------------------------------------

    def _obs(self) -> np.ndarray:
        row = self.series.iloc[self.day]
        return np.array(
            list(self.stock) + [
                row["base_demand"], row["weekday"] / 6.0,
                float(row["holiday_flag"]), float(row["activity_flag"]),
                row["eps"], float(self.series["base_demand"].mean())],
            dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        key = options.get("series_key")
        if key is None:
            key = self.series_keys[self.rng.integers(len(self.series_keys))]
        self.series = self.series_index[key]
        start = options.get("start")
        if start is None:
            start = int(self.rng.integers(0, len(self.series) - self.horizon + 1))
        self.series = self.series.iloc[start:start + self.horizon].reset_index(
            drop=True)
        self.stock = np.zeros(self.L)
        self.day = 0
        return self._obs(), {}

    def step(self, action):
        order = float(action[0]) * self.order_step
        markdown = self.markdown_grid[int(action[1])]
        row = self.series.iloc[self.day]

        # 1. morning delivery (lead time 0), freshest bucket
        self.stock[0] += order

        # 2. demand: base * markdown lift * multiplicative noise
        eps = float(row["eps"])
        lift = (1.0 - markdown) ** (-eps)
        noise = float(self.rng.lognormal(-0.5 * self.noise_sigma ** 2,
                                         self.noise_sigma))
        demand = float(row["base_demand"]) * lift * noise

        # 3. sell oldest-first; age-a stock absorbs at most g(a) * remaining
        sold = np.zeros(self.L)
        remaining = demand
        for a in range(self.L - 1, -1, -1):
            take = min(self.stock[a], remaining * self.g[a])
            sold[a] = take
            self.stock[a] -= take
            remaining -= take
            if remaining <= 0:
                break
        sales = float(sold.sum())

        # 4. revenue: last-day bucket sells at the markdown price
        revenue = self.price * (sales - sold[self.L - 1]
                                + sold[self.L - 1] * (1.0 - markdown))

        # 5. end of day: age the leftover, expire what passes shelf life
        waste = float(self.stock[self.L - 1])
        self.stock[1:] = self.stock[:-1]
        self.stock[0] = 0.0

        reward = revenue - self.unit_cost * order - self.waste_penalty * waste
        self.day += 1
        terminated = self.day >= self.horizon

        self.last_info = {
            "demand": demand, "sales": sales, "order": order,
            "markdown": markdown, "revenue": revenue, "waste": waste,
            "stock": self.stock.copy(), "lost_sales": max(0.0, remaining),
        }
        obs = self._obs() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32)
        return obs, float(reward), terminated, False, self.last_info


# ---------------------------------------------------------------------------
# Smoke run (validation only - NOT a Phase 5 baseline)
# ---------------------------------------------------------------------------

def sanity_policy(obs, env: PerishableDarkStoreEnv):
    """Deliberately simple, untuned: order today's base demand (rounded to the
    order grid); markdown 30% only while last-day stock sits on the shelf."""
    base_today = float(obs[env.L])
    q_step = int(round(base_today / env.order_step))
    q_step = min(q_step, env.n_order_steps - 1)
    d_idx = len(env.markdown_grid) - 1 if obs[env.L - 1] > 0 else 0
    return np.array([q_step, d_idx])


def run_smoke(env: PerishableDarkStoreEnv, n_episodes: int, seed: int):
    rows, trace = [], None
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        m = {"demand": 0.0, "sales": 0.0, "order": 0.0, "waste": 0.0,
             "revenue": 0.0, "lost_sales": 0.0}
        days = []
        while not done:
            obs, r, done, _, info = env.step(sanity_policy(obs, env))
            total += r
            for k in m:
                m[k] += float(info[k] if k != "stock" else 0)
            if ep == 0:
                days.append({"day": env.day, "demand": info["demand"],
                             "sales": info["sales"], "order": info["order"],
                             "waste": info["waste"],
                             "stock_end": float(info["stock"].sum()),
                             "markdown": info["markdown"]})
        if ep == 0:
            trace = pd.DataFrame(days)
        rows.append({"episode": ep, "reward": total,
                     "fill_rate": m["sales"] / m["demand"] if m["demand"] else 1.0,
                     "waste_rate": m["waste"] / m["order"] if m["order"] else 0.0,
                     "lost_sales": m["lost_sales"], **m})
    return pd.DataFrame(rows), trace


def plot_trace(trace: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(trace["day"], trace["demand"], label="demand", marker="o", ms=3)
    ax.plot(trace["day"], trace["sales"], label="sales", marker="o", ms=3)
    ax.plot(trace["day"], trace["order"], label="order", marker="o", ms=3)
    ax.plot(trace["day"], trace["stock_end"], label="stock (end of day)",
            marker="o", ms=3)
    ax.bar(trace["day"], trace["waste"], label="waste", alpha=0.4)
    ax.set_xlabel("day of episode")
    ax.set_ylabel("units")
    ax.set_title("simulator episode trace (sanity policy, episode 0)")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(config_path: Path = CONFIG_PATH):
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg["seed"]))
    panel = load_series_panel()
    print(f"panel: {len(panel):,} series-days, "
          f"{panel.groupby(SERIES_KEYS).ngroups} series; mean base demand "
          f"{panel['base_demand'].mean():.3f}")
    env = PerishableDarkStoreEnv(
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
    print(f"action space: {env.n_order_steps} order steps x "
          f"{len(env.markdown_grid)} markdowns; horizon {env.horizon} days")

    df, trace = run_smoke(env, int(cfg["n_smoke_episodes"]), int(cfg["seed"]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SMOKE_CSV, index=False)
    plot_trace(trace, TRACE_PNG)
    print(f"smoke run ({len(df)} episodes, sanity policy - untuned):")
    print(f"  reward: mean {df['reward'].mean():.3f} "
          f"+/- {df['reward'].std():.3f} (std across episodes)")
    print(f"  fill rate: mean {df['fill_rate'].mean():.3f}")
    print(f"  waste rate (waste/ordered): mean {df['waste_rate'].mean():.3f}")
    print(f"wrote {SMOKE_CSV}")
    print(f"wrote {TRACE_PNG}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CONFIG_PATH)
