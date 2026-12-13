"""Phase 7: evaluation and ablations.

Two questions, answered with real runs:

1. Small-case optimality (research question 3): how close does PPO get to
   the exact DP optimum? Rolls all 5 trained PPO models through the same
   small-case episodes Phase 5 solved with DP, same noise.
   -> results/evaluation/small_case.csv

2. Sensitivity (assumptions as features): does the PPO > tuned-baseline
   conclusion survive when the stated assumptions move? Ablations:
   unit cost 0.6 / 0.75, shelf life 2 days, g(a) flatter [1.0,0.9,0.8] and
   steeper [1.0,0.75,0.5], eps at the low/high ends of its Phase 3 interval
   (applied consistently to BOTH base-demand construction and the markdown
   lift). Per ablation: baselines are RE-TUNED on that ablation's train
   episodes (cheap, honest); the 5 PPO models are evaluated as TRAINED
   (policy transfer - retraining per ablation is noted as a limitation).
   -> results/evaluation/ablations.csv + ablations.png

Usage:
    python -m src.evaluate
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.baselines import (RULES, build_env, evaluate_policy, grid_search,
                           summarise)
from src.dp_solver import pick_small_episodes
from src.env import sanity_policy
from src.seed import set_seed

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "configs" / "phase7_evaluation.yaml"
PPO_CFG_PATH = ROOT / "configs" / "phase6_ppo.yaml"
PPO_DIR = ROOT / "results" / "ppo"
RESULTS_DIR = ROOT / "results" / "evaluation"
SMALL_CASE_CSV = RESULTS_DIR / "small_case.csv"
ABLATIONS_CSV = RESULTS_DIR / "ablations.csv"
ABLATIONS_PNG = RESULTS_DIR / "ablations.png"


def rollout_ppo(model, env, seed: int) -> dict:
    obs, _ = env.reset(seed=int(seed))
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
    return {"reward": total, "fill_rate": sales / demand if demand else 1.0,
            "waste_rate": waste / ordered if ordered else 0.0}


def eval_ppo_models(env, test_seeds, model_paths=None) -> dict:
    from stable_baselines3 import PPO
    paths = model_paths or sorted(PPO_DIR.glob("ppo_seed*.zip"))
    rewards, fills, wastes = [], [], []
    for mp in paths:
        model = PPO.load(str(mp))
        rows = [rollout_ppo(model, env, s) for s in test_seeds]
        rewards.append(np.mean([r["reward"] for r in rows]))
        fills.append(np.mean([r["fill_rate"] for r in rows]))
        wastes.append(np.mean([r["waste_rate"] for r in rows]))
    return {"reward_mean": float(np.mean(rewards)),
            "reward_std": float(np.std(rewards)),   # std across seeds
            "fill_rate": float(np.mean(fills)),
            "waste_rate": float(np.mean(wastes))}


# ---------------------------------------------------------------------------
# 1. small-case optimality gap
# ---------------------------------------------------------------------------

def small_case(cfg) -> pd.DataFrame:
    from stable_baselines3 import PPO
    env = build_env(cfg)
    episodes = pick_small_episodes(env, float(cfg["dp_max_mean_base"]),
                                   int(cfg["n_dp_episodes"]), int(cfg["seed"]))
    dp_table = pd.read_csv(ROOT / "results" / "baselines" / "dp_eval.csv")
    rows = []
    for j, (key, start) in enumerate(episodes):
        seed_j = int(cfg["test_seed_start"]) + j
        ppo_rewards = []
        for mp in sorted(PPO_DIR.glob("ppo_seed*.zip")):
            model = PPO.load(str(mp))
            obs, _ = env.reset(seed=seed_j,
                               options={"series_key": key, "start": start})
            done, total = False, 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                _, r, done, _, _ = env.step(action)
                total += r
            ppo_rewards.append(total)
        rows.append({"episode": j,
                     "dp_optimal": dp_table.loc[j, "dp"],
                     "ppo_mean": float(np.mean(ppo_rewards)),
                     "ppo_std": float(np.std(ppo_rewards)),
                     "best_baseline": dp_table.loc[
                         j, ["newsvendor", "fixed_rule", "order_up_to"]].max(),
                     "sanity": dp_table.loc[j, "sanity"]})
    df = pd.DataFrame(rows)
    df.to_csv(SMALL_CASE_CSV, index=False)
    print("small cases (10 episodes, same noise):")
    for k in ["dp_optimal", "ppo_mean", "best_baseline", "sanity"]:
        print(f"  {k:14s} {df[k].mean():.3f}")
    print(f"  PPO achieves {100 * df['ppo_mean'].mean() / df['dp_optimal'].mean():.0f}%"
          f" of DP optimal; best baseline "
          f"{100 * df['best_baseline'].mean() / df['dp_optimal'].mean():.0f}%")
    return df


def ppo_paths_for(env, ablation_name: str, cfg):
    """Trained PPO models for this ablation's env. The main-config models
    transfer when the observation shape matches; a shape-changing ablation
    (shelf life) retrains 5 seeds on its own env (same hyperparameters)."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    main_paths = sorted(PPO_DIR.glob("ppo_seed*.zip"))
    probe = PPO.load(str(main_paths[0]))
    if probe.observation_space.shape == env.observation_space.shape:
        return main_paths
    out_dir = PPO_DIR / f"ablation_{ablation_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    ppo_cfg = yaml.safe_load(PPO_CFG_PATH.read_text())
    for seed in ppo_cfg["train_seeds"]:
        mp = out_dir / f"ppo_seed{seed}.zip"
        if not mp.exists():
            menv = Monitor(env)
            model = PPO("MlpPolicy", menv, seed=seed, verbose=0,
                        policy_kwargs=dict(net_arch=list(ppo_cfg["net_arch"])),
                        n_steps=int(ppo_cfg["n_steps"]),
                        batch_size=int(ppo_cfg["batch_size"]),
                        learning_rate=float(ppo_cfg["learning_rate"]),
                        ent_coef=float(ppo_cfg["ent_coef"]),
                        gamma=float(ppo_cfg["gamma"]))
            model.learn(total_timesteps=int(ppo_cfg["total_timesteps"]))
            model.save(str(mp))
        paths.append(mp)
    print(f"  (shape changed: retrained 5 PPO seeds for {ablation_name})")
    return paths


# ---------------------------------------------------------------------------
# 2. sensitivity / ablations
# ---------------------------------------------------------------------------

def ablation_cfg(base: dict, override: dict) -> dict:
    cfg = dict(base)
    cfg.update({k: v for k, v in override.items() if k != "eps_column"})
    return cfg


def run_ablations(cfg, only=None) -> pd.DataFrame:
    train_seeds = range(cfg["train_seed_start"],
                        cfg["train_seed_start"] + int(cfg["n_train_episodes"]))
    test_seeds = range(cfg["test_seed_start"],
                       cfg["test_seed_start"] + int(cfg["n_eval_episodes"]))
    rows = []
    for name, override in cfg["ablations"].items():
        if only and name not in only:
            continue
        override = override or {}
        acfg = ablation_cfg(cfg, override)
        env = build_env(acfg, eps_column=override.get("eps_column", "eps"))
        # baselines re-tuned under THIS ablation
        for rule_name, (fn, grid) in RULES.items():
            params, _ = grid_search(env, fn, grid, train_seeds)
            df = evaluate_policy(env, fn, params, test_seeds)
            rows.append({"ablation": name, "policy": rule_name,
                         **summarise(df)})
        df = evaluate_policy(env, sanity_policy, {}, test_seeds)
        rows.append({"ablation": name, "policy": "sanity", **summarise(df)})
        # PPO: transfer the trained models when the shape allows, else
        # retrain 5 seeds for the shape-changing ablation
        paths = ppo_paths_for(env, name, cfg)
        rows.append({"ablation": name, "policy": "ppo",
                     **eval_ppo_models(env, test_seeds, model_paths=paths)})
        print(f"ablation {name}: done")
    new = pd.DataFrame(rows)
    if ABLATIONS_CSV.exists():
        old = pd.read_csv(ABLATIONS_CSV)
        old = old[~old["ablation"].isin(new["ablation"])]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(ABLATIONS_CSV, index=False)
    return new


def plot_ablations(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(dict.fromkeys(df["ablation"]))
    ppo = [df[(df.ablation == n) & (df.policy == "ppo")]["reward_mean"].iloc[0]
           for n in names]
    base = [df[(df.ablation == n) & (df.policy.isin(RULES))]
            .groupby("policy")["reward_mean"].mean().max() for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - 0.2, base, width=0.4, label="best tuned baseline")
    ax.bar(x + 0.2, ppo, width=0.4, label="PPO (5 seeds, as trained)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("mean test reward")
    ax.set_title("PPO vs best tuned baseline across assumption ablations")
    ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ABLATIONS_PNG, dpi=150)
    plt.close(fig)
    print(f"wrote {ABLATIONS_PNG}")


def main(config_path: Path = CONFIG_PATH, parts=("small", "ablations")):
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg["seed"]))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if "small" in parts:
        small_case(cfg)
    if "ablations" in parts:
        only = [p for p in parts
                if p not in ("small", "ablations", "plot")] or None
        run_ablations(cfg, only=only)
    if "plot" in parts or "ablations" in parts:
        df = pd.read_csv(ABLATIONS_CSV)
        done = set(df["ablation"])
        if set(cfg["ablations"]) <= done:
            plot_ablations(df)
            # verdict
            print("\nablation verdict (PPO vs best re-tuned baseline):")
            for name in dict.fromkeys(df["ablation"]):
                part = df[df.ablation == name]
                ppo_r = part[part.policy == "ppo"]["reward_mean"].iloc[0]
                best = part[part.policy.isin(RULES)]["reward_mean"].max()
                print(f"  {name:12s} PPO {ppo_r:6.2f} vs best baseline "
                      f"{best:6.2f} -> "
                      f"{'PPO wins' if ppo_r > best else 'baseline wins'}")
            print(f"wrote {ABLATIONS_CSV}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0].endswith(".yaml"):
        main(Path(args[0]), tuple(args[1:]) or ("small", "ablations"))
    else:
        main(CONFIG_PATH, tuple(args) or ("small", "ablations"))
