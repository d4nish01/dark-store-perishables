"""Phase 3: discount elasticity per product category, from recovered demand.

The simulator's demand model (Phase 4) is

    D(d, a) = D0 * (1 - d) ** (-eps) * g(a)

d = markdown depth (0.2 = 20% off). The raw `discount` column is a price RATIO
(1.0 = full price, 0.9 = 10% off - verified in Phase 1), so d = 1 - ratio and
the regressor is ln(1 - d) = ln(ratio). D0 = recovered base demand (Phase 2,
LightGBM method), g(a) = age factor (no age data; an assumption set in
configs/phase3_elasticity.yaml and stress-tested in Phase 7).

Estimation, per first-level category (playbook step 2):
    ln D_it = alpha_i - eps * ln(ratio_it) + beta' X_it + u_it
with store-product fixed effects alpha_i (within transformation, so the 810
dummies never materialise) and X = weekday dummies, holiday, activity,
temperature, precipitation. Standard errors clustered by store (statsmodels
OLS, cov_type="cluster"). eps = -(coefficient on ln ratio): a discount lowers
ln(ratio) below 0, demand should rise, so the coefficient should be negative.

Stated assumptions and confounding risks (playbook steps 1 and 4):
  * Rows with ratio <= 0 are dropped: a zero ratio has no price interpretation
    (~1.8% of rows; counted and printed, never silently dropped).
  * Discounts were NOT assigned at random - promotions coincide with holidays
    and platform activities - so eps can be biased even with those controls.
    The LightGBM partial-dependence cross-check exists for this reason.
  * Recovered demand is an estimate (Phase 2), so eps inherits its error.
  * Few clusters per category (42-43 stores) - treat intervals with care.

Outputs:
  data/processed/elasticity.csv        category, eps, se, 95% interval, n, flags
  results/elasticity/pdp.csv           LightGBM partial dependence on d
  results/elasticity/log_demand_vs_log_price.png
  results/elasticity/simulator_values.md   the eps and g(a) Phase 4 should use

Command line:
    python -m src.elasticity
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "elasticity"
CONFIG_PATH = ROOT / "configs" / "phase3_elasticity.yaml"
SUBSET_PATH = PROCESSED_DIR / "subset.parquet"
RECOVERED_PATH = PROCESSED_DIR / "demand_recovered.parquet"
ELASTICITY_CSV = PROCESSED_DIR / "elasticity.csv"
PDP_CSV = RESULTS_DIR / "pdp.csv"
SCATTER_PATH = RESULTS_DIR / "log_demand_vs_log_price.png"
SIM_VALUES_MD = RESULTS_DIR / "simulator_values.md"

SERIES_KEYS = ["store_id", "product_id"]
DAY_KEYS = SERIES_KEYS + ["dt"]
COVARIATES = ["holiday_flag", "activity_flag", "avg_temperature", "precpt"]

#: PDP grid over the price ratio (1.0 = full price .. 0.65 = 35% off).
PDP_RATIO_GRID = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65]


def ratio_to_markdown(discount_ratio: pd.Series) -> pd.Series:
    """Convert the raw price ratio (0.9 = 10% off) to markdown depth d in [0,1)."""
    return 1.0 - discount_ratio


# ---------------------------------------------------------------------------
# Data assembly
# ---------------------------------------------------------------------------

def build_daily_frame(subset_path: Path = SUBSET_PATH,
                      recovered_path: Path = RECOVERED_PATH,
                      method: str = "lightgbm") -> pd.DataFrame:
    """Day-level analysis frame: recovered demand + discount + calendar/weather.

    Uses the Phase-2 recovered demand of the configured method (LightGBM by
    default - it won the re-censoring test). Rows with ratio <= 0 are invalid
    prices and dropped; the count is printed because silent drops hide bugs.
    """
    rec = pd.read_parquet(recovered_path)
    rec = rec[rec["method"] == method].drop(columns=["method"])
    sub = pd.read_parquet(subset_path)
    day = (
        sub.groupby(DAY_KEYS, as_index=False)
        .agg(discount=("discount", "first"),
             holiday_flag=("holiday_flag", "first"),
             activity_flag=("activity_flag", "first"),
             avg_temperature=("avg_temperature", "first"),
             precpt=("precpt", "first"),
             first_category_id=("first_category_id", "first"))
    )
    df = rec.merge(day, on=DAY_KEYS, how="left")

    dist = df["discount"].round(3).value_counts().head(8)
    print("raw discount (price ratio) distribution, top values:")
    print(dist.to_string())
    invalid = int((df["discount"] <= 0).sum())
    print(f"rows with ratio <= 0 (invalid price, dropped): {invalid:,} "
          f"of {len(df):,} ({invalid / len(df):.2%})")
    df = df[df["discount"] > 0].copy()

    df["d"] = ratio_to_markdown(df["discount"])
    df["ln_ratio"] = np.log(df["discount"])          # = ln(1 - d)
    df["ln_demand"] = np.log(df["recovered_demand"] + 1.0)
    df["weekday"] = pd.to_datetime(df["dt"]).dt.dayofweek.astype(np.int8)
    print(f"assumption: discount is a price ratio, so d = 1 - ratio and "
          f"ln(1 - d) = ln(ratio); rows kept: {len(df):,}")
    return df


# ---------------------------------------------------------------------------
# Fixed-effects log-log regression (playbook step 2)
# ---------------------------------------------------------------------------

def demean(frame: pd.DataFrame, cols: list[str], group: list[str]) -> pd.DataFrame:
    """Within transformation: subtract store-product means (absorbs the FE)."""
    means = frame.groupby(group)[cols].transform("mean")
    return frame[cols] - means


def fit_category(df_cat: pd.DataFrame) -> dict:
    """Fit ln D = -eps * ln(ratio) + controls with series FE, cluster by store.

    Returns eps (positive = demand rises when price falls), its clustered SE,
    the 95% interval and sample sizes.
    """
    import statsmodels.api as sm

    work = pd.get_dummies(
        df_cat, columns=["weekday"], prefix="wd", dtype=float)
    regressor_cols = (["ln_ratio"] + COVARIATES
                      + [c for c in work.columns if c.startswith("wd_")][1:])
    cols = ["ln_demand"] + regressor_cols
    dm = demean(work, cols, SERIES_KEYS)

    y = dm["ln_demand"]
    x = dm[regressor_cols]
    model = sm.OLS(y.to_numpy(), x.to_numpy())
    fit = model.fit(cov_type="cluster",
                    cov_kwds={"groups": df_cat["store_id"].to_numpy()})

    coef = fit.params[0]
    se = fit.bse[0]
    eps, eps_se = -coef, se
    return {
        "eps": eps,
        "se": eps_se,
        "ci_lo": eps - 1.96 * se,
        "ci_hi": eps + 1.96 * se,
        "n_rows": len(df_cat),
        "n_series": int(df_cat.groupby(SERIES_KEYS).ngroups),
        "n_stores": int(df_cat["store_id"].nunique()),
        "share_discounted": float((df_cat["d"] > 0).mean()),
        "r2_within": float(fit.rsquared),
    }


def estimate_elasticity(df: pd.DataFrame, flag_below: float = 0.2,
                        flag_above: float = 5.0) -> pd.DataFrame:
    """One row per category: eps, SE, 95% interval, n, and sanity flags.

    Playbook: expect positive eps; flag anything below `flag_below` or above
    `flag_above` - a negative or tiny value means confounding or too little
    discount variation.
    """
    rows = []
    for cat, part in df.groupby("first_category_id"):
        stats = fit_category(part)
        stats["first_category_id"] = int(cat)
        stats["flag"] = ("low" if stats["eps"] < flag_below
                         else "high" if stats["eps"] > flag_above else "")
        rows.append(stats)
        print(f"category {cat}: eps {stats['eps']:+.3f} "
              f"[{stats['ci_lo']:+.3f}, {stats['ci_hi']:+.3f}] "
              f"(n={stats['n_rows']:,}, series={stats['n_series']}, "
              f"stores={stats['n_stores']}, within R2={stats['r2_within']:.3f})"
              + (f"  FLAG {stats['flag']}" if stats["flag"] else ""))
    out = pd.DataFrame(rows)[
        ["first_category_id", "eps", "se", "ci_lo", "ci_hi", "n_rows",
         "n_series", "n_stores", "share_discounted", "r2_within", "flag"]]
    return out.sort_values("first_category_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# LightGBM cross-check (playbook step 4)
# ---------------------------------------------------------------------------

def cross_check_lightgbm(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Partial dependence of predicted demand on the markdown depth d.

    Trains LightGBM on daily recovered demand with d among the features, then
    sweeps d over a grid while every other feature stays as observed, and
    averages predictions per category. If the log-log eps is right in sign,
    mean predicted demand must RISE as d rises (ratio falls).
    """
    import lightgbm as lgb

    features = ["d", "weekday", "holiday_flag", "activity_flag",
                "avg_temperature", "precpt", "first_category_id",
                "series_mean_daily"]
    work = df.copy().reset_index(drop=True)
    work["series_mean_daily"] = (
        work.groupby(SERIES_KEYS)["recovered_demand"].transform("mean"))
    for col in ["weekday", "holiday_flag", "activity_flag", "first_category_id"]:
        work[col] = work[col].astype("category")

    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05,
                              num_leaves=31, subsample=0.8, random_state=seed,
                              n_jobs=2, verbose=-1)
    model.fit(work[features], work["recovered_demand"],
              categorical_feature=["weekday", "holiday_flag", "activity_flag",
                                   "first_category_id"])

    rows = []
    for ratio in PDP_RATIO_GRID:
        swept = work.copy()
        swept["d"] = 1.0 - ratio
        pred = model.predict(swept[features])
        for cat, idx in work.groupby("first_category_id",
                                     observed=True).groups.items():
            rows.append({"first_category_id": int(cat), "ratio": ratio,
                         "d": 1.0 - ratio,
                         "mean_predicted_demand": float(pred[idx].mean())})
    pdp = pd.DataFrame(rows)
    for cat, part in pdp.groupby("first_category_id"):
        full = part.loc[part["ratio"] == 1.0, "mean_predicted_demand"].iloc[0]
        deep = part.loc[part["ratio"] == PDP_RATIO_GRID[-1],
                        "mean_predicted_demand"].iloc[0]
        direction = "rises" if deep > full else "FALLS (sign conflict!)"
        print(f"PDP category {cat}: demand at 35% off vs full price "
              f"{direction} ({full:.3f} -> {deep:.3f})")
    return pdp


# ---------------------------------------------------------------------------
# Plots and simulator values (playbook steps 3, 5, 6)
# ---------------------------------------------------------------------------

def plot_scatter(df: pd.DataFrame, table: pd.DataFrame) -> Path:
    """ln demand vs ln price multiplier per category, with the fitted slope."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = sorted(df["first_category_id"].unique())
    fig, axes = plt.subplots(1, len(cats), figsize=(4.5 * len(cats), 4),
                             sharey=True)
    for ax, cat in zip(np.atleast_1d(axes), cats):
        part = df[df["first_category_id"] == cat]
        ax.scatter(part["ln_ratio"], part["ln_demand"], s=3, alpha=0.15)
        eps = table.loc[table["first_category_id"] == cat, "eps"].iloc[0]
        xs = np.linspace(part["ln_ratio"].min(), 0.0, 50)
        center_x, center_y = part["ln_ratio"].mean(), part["ln_demand"].mean()
        ax.plot(xs, center_y - eps * (xs - center_x), "r-", lw=1.5,
                label=f"slope = -eps, eps={eps:.2f}")
        ax.set_title(f"category {cat}", fontsize=11)
        ax.set_xlabel("ln price multiplier  ln(1 - d)")
        ax.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("ln(recovered demand + 1)")
    fig.suptitle("log demand vs log price multiplier, fitted elasticity slope")
    fig.tight_layout()
    SCATTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SCATTER_PATH, dpi=120)
    plt.close(fig)
    print(f"wrote {SCATTER_PATH}")
    return SCATTER_PATH


def write_simulator_values(table: pd.DataFrame, cfg: dict) -> Path:
    """Playbook steps 5-6: fix the eps and g(a) the simulator will use.

    Use the per-category estimate when it is positive with a reasonable
    interval (ci_lo > 0 and not flagged); otherwise fall back to the stated
    range and run low/mid/high. g(a) has no data at all - it is an assumption,
    and Phase 7 re-runs everything with the alternatives.
    """
    lo, hi = cfg["fallback_eps_range"]
    g = cfg["age_factor_g"]
    lines = [
        "# Simulator demand values (from Phase 3)",
        "",
        "Model: D(d, a) = D0 * (1 - d)^(-eps) * g(a). Chosen 2026-11-28 from",
        "data/processed/elasticity.csv; every experiment also runs the low/high",
        "end of its interval or fallback range (Phase 7 sensitivity).",
        "",
        "| category | eps used | source |",
        "|---|---|---|",
    ]
    for _, row in table.iterrows():
        cat = int(row["first_category_id"])
        usable = (row["ci_lo"] > 0) and not row["flag"]
        if usable:
            lines.append(f"| {cat} | {row['eps']:.3f} "
                         f"[{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] | estimated |")
        else:
            lines.append(f"| {cat} | {lo}-{hi} (estimate {row['eps']:+.3f} "
                         f"unusable: ci_lo={row['ci_lo']:+.3f}, "
                         f"flag={row['flag'] or 'none'}) | fallback range |")
    lines += [
        "",
        f"Fallback eps range (stated assumption): {lo} to {hi}, run at "
        f"{lo}, {(lo + hi) / 2:g}, {hi}.",
        f"Age factor g(a) (stated assumption, no age data): fresh {g[0]}, "
        f"one day left {g[1]}, last day {g[2]}; alternatives to test: "
        + ", ".join(str(a) for a in cfg.get("age_factor_alternatives", [])),
    ]
    SIM_VALUES_MD.parent.mkdir(parents=True, exist_ok=True)
    SIM_VALUES_MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {SIM_VALUES_MD}")
    return SIM_VALUES_MD


def main() -> None:
    import yaml

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    df = build_daily_frame(method=str(cfg.get("method", "lightgbm")))
    table = estimate_elasticity(df, flag_below=float(cfg.get("flag_below", 0.2)),
                                flag_above=float(cfg.get("flag_above", 5.0)))
    ELASTICITY_CSV.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(ELASTICITY_CSV, index=False)
    print(f"wrote {ELASTICITY_CSV}")

    pdp = cross_check_lightgbm(df, seed=int(cfg.get("seed", 42)))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pdp.to_csv(PDP_CSV, index=False)
    print(f"wrote {PDP_CSV}")

    plot_scatter(df, table)
    write_simulator_values(table, cfg)


if __name__ == "__main__":
    sys.exit(main())
