"""Phase 2 ground-truth test: the re-censoring check.

The data never shows true demand, so we manufacture a case where we know it:

1. Take series-days with no stockout in any hour - their sales ARE true demand.
2. Pretend a stockout happened: pick a random hour h and zero all sales from h
   onward (flagging those hours), exactly the censoring the real data shows.
3. Run raw sales (no correction), Method A and Method B on the censored days.
4. Compare recovered daily demand against the known true daily demand:
   bias% = 100 * sum(recovered - true) / sum(true)   (systematic over/under)
   WAPE  = sum |recovered - true| / sum(true)         (typical error size)
5. A method is useful only if it beats raw sales on both.

Leakage control: the split is by DATE, never random. Method A's hourly profile
and Method B's LightGBM (including its series-mean feature) are fit only on
days before `eval_start`; the re-censoring test uses clean days on/after it.
No future day touches training.

Known limitation (stated in the report): no-stockout days are not a random
sample of days - they skew toward lower demand - so these numbers are the
methods' accuracy on that subpopulation, not on all days.

Command line:
    python -m src.evaluate_recovery   # writes results/recovery_eval.csv and
                                      # results/recovery/recovered_vs_true.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.demand_recovery import (DAY_KEYS, RECOVERED_PATH, ROOT, day_level,
                                 hourly_profile, load_subset, recover,
                                 train_lightgbm)

RESULTS_DIR = ROOT / "results"
EVAL_CSV = RESULTS_DIR / "recovery_eval.csv"
PLOT_PATH = RESULTS_DIR / "recovery" / "recovered_vs_true.png"
CONFIG_PATH = ROOT / "configs" / "phase2_recovery.yaml"


def split_by_date(df: pd.DataFrame, eval_start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Date-wise split: everything strictly before eval_start is training."""
    train = df[df["dt"] < eval_start]
    future = df[df["dt"] >= eval_start]
    if train.empty or future.empty:
        raise ValueError(f"bad eval_start {eval_start}: one side is empty")
    return train, future


def recensor_days(df: pd.DataFrame, eval_start: str, seed: int = 42,
                  hour_lo: int = 6, hour_hi: int = 22) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Artificially censor clean eval-period days.

    Returns (censored hourly frame, truth frame). The truth frame has one row
    per censored series-day with the true daily demand and the censor hour.
    Censor hours are drawn uniformly from [hour_lo, hour_hi): the 6:00-21:00
    operating window the dataset itself uses for stockout reporting (overnight
    hours carry ~no sales, so censoring them would test nothing).
    """
    day = day_level(df)
    clean = day[(day["had_stockout"] == 0) & (day["observed_sales"] > 0)
                & (day["dt"] >= eval_start)].copy()
    if clean.empty:
        raise ValueError("no clean days in the eval period to censor")
    rng = np.random.default_rng(seed)
    clean["censor_hour"] = rng.integers(hour_lo, hour_hi, size=len(clean))

    cens = df.merge(clean[DAY_KEYS + ["censor_hour"]], on=DAY_KEYS)
    after = cens["hour"] >= cens["censor_hour"]
    cens.loc[after, "sales"] = 0.0
    cens.loc[after, "stockout_flag"] = 1
    cens = cens.drop(columns=["censor_hour"])

    truth = clean[DAY_KEYS + ["observed_sales", "censor_hour"]].rename(
        columns={"observed_sales": "true_demand"})
    return cens, truth


def bias_wape(recovered: pd.Series, true: pd.Series) -> tuple[float, float]:
    """bias% = 100*sum(recovered-true)/sum(true); WAPE = sum|err|/sum(true)."""
    err = recovered.to_numpy() - true.to_numpy()
    total = true.to_numpy().sum()
    return 100.0 * err.sum() / total, np.abs(err).sum() / total


def evaluate(config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text())
    seed = int(cfg.get("seed", 42))
    eval_start = str(cfg["eval_start"])
    scale_cap = float(cfg.get("scale_cap", 3.0))
    hour_lo, hour_hi = (int(x) for x in cfg.get("censor_hour_range", [6, 22]))
    lgb_params = dict(cfg.get("lightgbm", {}))

    df = load_subset()
    train_df, _ = split_by_date(df, eval_start)
    cens, truth = recensor_days(df, eval_start, seed=seed,
                                hour_lo=hour_lo, hour_hi=hour_hi)
    print(f"train period: dt < {eval_start} "
          f"({train_df['dt'].nunique()} days); eval: {len(truth):,} clean "
          f"series-days artificially censored (seed {seed}, hours {hour_lo}-{hour_hi - 1})")

    runs = {}
    # raw sales: no correction at all
    raw = cens.groupby(DAY_KEYS, as_index=False).agg(
        recovered_demand=("sales", "sum"))
    runs["raw_sales"] = raw
    # Method A: profile fit on the TRAIN period only
    profile = hourly_profile(train_df)
    runs["A_profile_scaling"] = recover(cens, "profile_scaling",
                                        profile=profile, scale_cap=scale_cap)
    # Method B: LightGBM fit on the TRAIN period only
    model, sm = train_lightgbm(train_df, seed=seed, params=lgb_params)
    runs["B_lightgbm"] = recover(cens, "lightgbm", model=model, series_mean=sm,
                                 train_df=train_df)

    rows = []
    merged_truth = truth.set_index(DAY_KEYS)
    for method, part in runs.items():
        m = part.set_index(DAY_KEYS).join(merged_truth, how="inner")
        bias, wape = bias_wape(m["recovered_demand"], m["true_demand"])
        rows.append({"method": method, "n_days": len(m),
                     "bias_pct": round(bias, 3), "wape": round(wape, 4)})
        print(f"  {method:18s} bias {bias:+6.2f}%   WAPE {wape:.4f}   (n={len(m):,})")

    table = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(EVAL_CSV, index=False)
    print(f"wrote {EVAL_CSV}")
    return table


def plot_recovered_vs_true(config_path: Path = CONFIG_PATH) -> Path:
    """Scatter recovered vs true daily demand for raw, A and B, with y=x."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import yaml

    cfg = yaml.safe_load(Path(config_path).read_text())
    seed = int(cfg.get("seed", 42))
    eval_start = str(cfg["eval_start"])
    scale_cap = float(cfg.get("scale_cap", 3.0))
    hour_lo, hour_hi = (int(x) for x in cfg.get("censor_hour_range", [6, 22]))
    lgb_params = dict(cfg.get("lightgbm", {}))

    df = load_subset()
    train_df, _ = split_by_date(df, eval_start)
    cens, truth = recensor_days(df, eval_start, seed=seed,
                                hour_lo=hour_lo, hour_hi=hour_hi)
    profile = hourly_profile(train_df)
    parts = {
        "raw sales": cens.groupby(DAY_KEYS, as_index=False).agg(
            recovered_demand=("sales", "sum")),
        "A: profile scaling": recover(cens, "profile_scaling", profile=profile,
                                      scale_cap=scale_cap),
    }
    model, sm = train_lightgbm(train_df, seed=seed, params=lgb_params)
    parts["B: lightgbm"] = recover(cens, "lightgbm", model=model, series_mean=sm,
                                   train_df=train_df)

    t = truth.set_index(DAY_KEYS)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    lim = None
    for ax, (name, part) in zip(axes, parts.items()):
        m = part.set_index(DAY_KEYS).join(t, how="inner")
        bias, wape = bias_wape(m["recovered_demand"], m["true_demand"])
        ax.scatter(m["true_demand"], m["recovered_demand"], s=4, alpha=0.3)
        hi = float(np.quantile(m[["true_demand", "recovered_demand"]].to_numpy(), 0.99))
        lim = max(lim or 0, hi)
        ax.plot([0, hi], [0, hi], "r--", lw=1)
        ax.set_title(f"{name}\nbias {bias:+.1f}%, WAPE {wape:.3f}", fontsize=10)
        ax.set_xlabel("true daily demand")
    axes[0].set_ylabel("recovered daily demand")
    fig.suptitle("re-censoring test: recovered vs known true demand (eval period)")
    fig.tight_layout()
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=120)
    plt.close(fig)
    print(f"wrote {PLOT_PATH}")
    return PLOT_PATH


def main() -> None:
    evaluate()
    plot_recovered_vs_true()


if __name__ == "__main__":
    sys.exit(main())
