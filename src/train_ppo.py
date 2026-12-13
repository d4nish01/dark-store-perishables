"""Phase 6: PPO training with stable-baselines3.

Trains PPO on the Phase 4 gymnasium env and evaluates on the SAME 200 test
episodes (same seeds) as the Phase 5 baselines, so the comparison is paired
and honest. Per the project's own bar: PPO runs on >= 5 seeds and reports
mean +/- std, never a single lucky run.

Usage:
    python -m src.train_ppo 0        # train + evaluate one seed
    python -m src.train_ppo --plot   # learning curves + summary table
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import build_env
from src.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "phase6_ppo.yaml"
RESULTS_DIR = ROOT / "results" / "ppo"
EVAL_CSV = RESULTS_DIR / "ppo_eval.csv"
CURVE_PNG = RESULTS_DIR / "training_curve.png"


def train_one(seed: int, config_path: Path = CONFIG_PATH) -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg["seed"]))
    env = build_env(cfg)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mon_path = RESULTS_DIR / f"monitor_seed{seed}.csv"
    menv = Monitor(env, str(mon_path))
    model = PPO(
        "MlpPolicy", menv, seed=seed, verbose=0,
        policy_kwargs=dict(net_arch=list(cfg["net_arch"])),
        n_steps=int(cfg["n_steps"]), batch_size=int(cfg["batch_size"]),
        learning_rate=float(cfg["learning_rate"]),
        ent_coef=float(cfg["ent_coef"]), gamma=float(cfg["gamma"]))
    model.learn(total_timesteps=int(cfg["total_timesteps"]))
    model_path = RESULTS_DIR / f"ppo_seed{seed}.zip"
    model.save(str(model_path))

    # evaluate on the SAME test episode seeds as the baselines
    rows = []
    test_seeds = range(cfg["test_seed_start"],
                       cfg["test_seed_start"] + int(cfg["n_eval_episodes"]))
    for i, es in enumerate(test_seeds):
        obs, _ = env.reset(seed=int(es))
        done, total = False, 0.0
        demand = sales = ordered = waste = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, done, _, info = env.step(action)
            total += r
            demand += info["demand"]
            sales += info["sales"]
            ordered += info["order"]
            waste += info["waste"]
        rows.append({"episode": i, "reward": total,
                     "fill_rate": sales / demand if demand else 1.0,
                     "waste_rate": waste / ordered if ordered else 0.0})
    df = pd.DataFrame(rows)
    out = {"seed": seed, "reward_mean": df["reward"].mean(),
           "reward_std": df["reward"].std(),
           "fill_rate": df["fill_rate"].mean(),
           "waste_rate": df["waste_rate"].mean(),
           "model": str(model_path)}
    if EVAL_CSV.exists():
        old = pd.read_csv(EVAL_CSV)
        old = old[old["seed"] != seed]
        pd.concat([old, pd.DataFrame([out])]).sort_values("seed").to_csv(
            EVAL_CSV, index=False)
    else:
        pd.DataFrame([out]).to_csv(EVAL_CSV, index=False)
    print(f"seed {seed}: test reward {out['reward_mean']:.3f} +/- "
          f"{out['reward_std']:.3f} (fill {out['fill_rate']:.3f}, "
          f"waste {out['waste_rate']:.4f})")
    return out


def plot_curves(config_path: Path = CONFIG_PATH):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = yaml.safe_load(config_path.read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for seed in cfg["train_seeds"]:
        mon = RESULTS_DIR / f"monitor_seed{seed}.csv.monitor.csv"
        if not mon.exists():
            continue
        df = pd.read_csv(mon, skiprows=1)
        steps = df["l"].cumsum()
        rw = df["r"].rolling(50, min_periods=1).mean()
        ax.plot(steps, rw, label=f"seed {seed}", alpha=0.8)
    ax.set_xlabel("training timesteps")
    ax.set_ylabel("episode reward (rolling mean, 50 ep)")
    ax.set_title("PPO training curves (5 seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CURVE_PNG, dpi=150)
    plt.close(fig)
    print(f"wrote {CURVE_PNG}")
    if EVAL_CSV.exists():
        df = pd.read_csv(EVAL_CSV)
        print(f"PPO across {len(df)} seeds: reward "
              f"{df['reward_mean'].mean():.3f} +/- "
              f"{df['reward_mean'].std():.3f} (std across seeds)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--plot":
        plot_curves(Path(sys.argv[2]) if len(sys.argv) > 2 else CONFIG_PATH)
    else:
        train_one(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
