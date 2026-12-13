"""Phase 2: recover latent demand from stockout-censored sales.

Why: when an item is out of stock, sales stop but demand does not. Raw sales
therefore understate demand (the paper reports 7.37% underestimation on this
dataset when forecasting on raw sales). This module produces two estimates of
true daily demand per series-day:

    Method A - profile scaling (recover_profile_scaling)
        Learn each series' typical share of daily sales by hour from days with
        NO stockout. On a stockout day, recovered daily demand =
        (sales before the first stockout hour) / (share of hours before it),
        with the scale factor capped at `scale_cap` (default 3) so a stockout
        late in the day cannot explode the estimate. If a day is stocked out
        from hour 0 (or the profile share before it is ~0), scaling is
        impossible and we fall back to the series' clean-day average, flagged
        in the `fallback` column.

    Method B - LightGBM imputation (recover_lightgbm)
        Train LightGBM on in-stock hours only: hourly sales from hour, weekday,
        discount, holiday, activity, weather, the series mean (in-stock hours)
        and store/product/category ids. For stockout hours use
        max(observed, predicted); in-stock hours keep observed sales. Daily
        demand is the sum over hours.

    recover(df, method) - common entry point returning one row per
        series-day with observed_sales and recovered_demand.

Nothing here decides which method is better - that is the re-censoring test in
src/evaluate_recovery.py. This module never splits randomly; callers pass the
exact frames (train period vs evaluation period) they want used.

Command line:
    python -m src.demand_recovery   # fit A and B on the full subset, write
                                    # data/processed/demand_recovered.parquet
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
CONFIG_PATH = ROOT / "configs" / "phase2_recovery.yaml"
SUBSET_PATH = PROCESSED_DIR / "subset.parquet"
RECOVERED_PATH = PROCESSED_DIR / "demand_recovered.parquet"

SERIES_KEYS = ["store_id", "product_id"]
DAY_KEYS = SERIES_KEYS + ["dt"]

#: Operating window of the dark store: hours 6:00-21:00, the same window the
#: dataset's own stock_hour6_22_cnt reports. Overnight hours carry ~no sales
#: (~43% of them are flagged while selling essentially nothing = store closed,
#: not demand-censoring stockout), so Method A reasons about stockouts inside
#: this window only and keeps overnight sales as observed. See docs/data_note.md.
OPERATING_HOURS = list(range(6, 22))

# Method B features. hour/weekday/ids are categorical, the rest numeric.
FEATURES = [
    "hour", "weekday", "store_id", "product_id", "first_category_id",
    "holiday_flag", "activity_flag",
    "discount", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level",
    "series_mean_hour",
]
CATEGORICAL = ["hour", "weekday", "store_id", "product_id",
               "first_category_id", "holiday_flag", "activity_flag"]


def load_subset(path: Path = SUBSET_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python -m src.data_load subset`")
    return pd.read_parquet(path)


def day_level(df: pd.DataFrame) -> pd.DataFrame:
    """One row per series-day: observed sales (24h and operating window),
    stockout presence (any hour, strict), and the first stockout hour inside
    the 6:00-21:00 operating window (NaN when the window is fully in stock)."""
    day = (
        df.groupby(DAY_KEYS, as_index=False)
        .agg(observed_sales=("sales", "sum"), had_stockout=("stockout_flag", "max"))
    )
    window = df[df["hour"].isin(OPERATING_HOURS)]
    window_sales = (
        window.groupby(DAY_KEYS)["sales"].sum().rename("window_sales")
    )
    first_flag = (
        window[window["stockout_flag"] == 1]
        .groupby(DAY_KEYS)["hour"].min()
        .rename("first_stockout_hour")
    )
    return (day.merge(window_sales, on=DAY_KEYS, how="left")
               .merge(first_flag, on=DAY_KEYS, how="left"))


# ---------------------------------------------------------------------------
# Method A: profile scaling
# ---------------------------------------------------------------------------

def hourly_profile(df: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    """Each series' typical share of daily sales per hour, from clean days only.

    A day is clean when it has no stockout hour in any of the 24 hours and
    positive sales. The profile covers operating hours only and is
    volume-weighted: share_h = (sales in hour h over clean days) / (window
    sales over clean days). Shares sum to 1 over the 16 operating hours.
    """
    keys = keys or SERIES_KEYS
    day = day_level(df)
    clean = day[(day["had_stockout"] == 0) & (day["observed_sales"] > 0)]
    clean_days = clean.groupby(keys)["dt"].count().rename("clean_days")
    c = df.merge(clean[keys + ["dt"]], on=keys + ["dt"])
    c = c[c["hour"].isin(OPERATING_HOURS)]
    num = c.groupby(keys + ["hour"])["sales"].sum().rename("hour_sales")
    den = c.groupby(keys)["sales"].sum().rename("clean_sales")
    prof = num.reset_index().merge(den.reset_index(), on=keys)
    prof["share"] = prof["hour_sales"] / prof["clean_sales"]
    return prof.merge(clean_days.reset_index(), on=keys)[
        keys + ["hour", "share", "clean_days"]
    ]


def _pre_share_matrix(profile: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Pivot profile to series x 24 and return (index frame, cumshare matrix)
    where cumshare[:, h] = share of hours strictly before h (h in 0..24)."""
    piv = (
        profile.pivot_table(index=SERIES_KEYS, columns="hour", values="share")
        .reindex(columns=range(24))
        .fillna(0.0)
    )
    cum = np.concatenate(
        [np.zeros((len(piv), 1)), piv.to_numpy().cumsum(axis=1)], axis=1
    )
    return piv.index.to_frame(index=False), cum


def recover_profile_scaling(df: pd.DataFrame, profile: pd.DataFrame | None = None,
                            scale_cap: float = 3.0) -> pd.DataFrame:
    """Method A. One row per series-day with observed_sales, recovered_demand.

    recovered = overnight_sales + pre_sales * min(1 / pre_share, scale_cap),
    where pre_sales is the operating-window sales before the first window
    stockout hour, pre_share the profile share of those hours, and
    overnight_sales the observed sales outside the window (carried as-is).
    Days without a window stockout keep observed sales. Days that cannot be
    scaled (stockout from the 6:00 opening, or ~0 profile share / sales before
    it) fall back to the series' clean-day average, marked fallback=True.
    """
    if profile is None:
        profile = hourly_profile(df)
    day = day_level(df)

    idx, cum = _pre_share_matrix(profile)
    day = day.merge(idx.assign(_row=np.arange(len(idx))), on=SERIES_KEYS, how="left")
    h0 = day["first_stockout_hour"].fillna(24).astype(int).to_numpy()
    row = day["_row"].to_numpy()
    row_safe = np.where(np.isnan(row), 0, row).astype(int)
    day["pre_share"] = np.where(np.isnan(row), 0.0, cum[row_safe, h0])

    dfx = df.merge(day[DAY_KEYS + ["first_stockout_hour"]], on=DAY_KEYS)
    pre = (
        dfx[dfx["first_stockout_hour"].notna()
            & (dfx["hour"].isin(OPERATING_HOURS))
            & (dfx["hour"] < dfx["first_stockout_hour"])]
        .groupby(DAY_KEYS)["sales"].sum()
        .rename("pre_sales")
    )
    day = day.merge(pre, on=DAY_KEYS, how="left")
    day["pre_sales"] = day["pre_sales"].fillna(0.0)

    clean = day[(day["had_stockout"] == 0) & (day["observed_sales"] > 0)]
    clean_mean = clean.groupby(SERIES_KEYS)["observed_sales"].mean().rename("clean_mean")
    day = day.merge(clean_mean, on=SERIES_KEYS, how="left")

    scale = (1.0 / day["pre_share"].replace(0.0, np.nan)).clip(upper=scale_cap)
    overnight = day["observed_sales"] - day["window_sales"]
    scaled = overnight + day["pre_sales"] * scale
    valid = day["first_stockout_hour"].notna() & (day["pre_share"] > 1e-9) & (day["pre_sales"] > 0)
    fallback = day["clean_mean"].fillna(day["observed_sales"])

    cannot_scale = day["first_stockout_hour"].notna() & ~valid
    day["recovered_demand"] = np.where(
        valid, scaled,
        np.where(cannot_scale, fallback, day["observed_sales"]))
    day["fallback"] = cannot_scale
    day["method"] = "profile_scaling"
    return day[DAY_KEYS + ["observed_sales", "recovered_demand", "method", "fallback"]]


# ---------------------------------------------------------------------------
# Method B: LightGBM imputation
# ---------------------------------------------------------------------------

def series_mean_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Mean hourly sales per series over in-stock hours of the given frame."""
    return (
        df[df["stockout_flag"] == 0]
        .groupby(SERIES_KEYS)["sales"].mean()
        .rename("series_mean_hour")
        .reset_index()
    )


def add_features(df: pd.DataFrame, series_mean: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(series_mean, on=SERIES_KEYS, how="left")
    out["weekday"] = pd.to_datetime(out["dt"]).dt.dayofweek.astype(np.int8)
    return out


def _set_categoricals(df: pd.DataFrame, categories: dict) -> pd.DataFrame:
    for col in CATEGORICAL:
        df[col] = pd.Categorical(df[col], categories=categories[col])
    return df


def _category_universe(*frames: pd.DataFrame) -> dict:
    """Fixed category sets so train and predict see identical encodings."""
    cats = {"hour": list(range(24)), "weekday": list(range(7)),
            "holiday_flag": [0, 1], "activity_flag": [0, 1]}
    for col in ["store_id", "product_id", "first_category_id"]:
        cats[col] = sorted(set().union(*[set(f[col].unique()) for f in frames]))
    return cats


def train_lightgbm(train_df: pd.DataFrame, seed: int = 42,
                   params: dict | None = None,
                   categories: dict | None = None):
    """Train on IN-STOCK hours of train_df only. Returns (model, series_mean).

    The series mean is computed inside this function from train_df, so no
    information from outside the training frame can leak into the features.
    """
    import lightgbm as lgb

    series_mean = series_mean_hourly(train_df)
    tr = add_features(train_df[train_df["stockout_flag"] == 0], series_mean)
    categories = categories or _category_universe(train_df)
    tr = _set_categoricals(tr, categories)

    p = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31,
         "subsample": 0.8, "random_state": seed, "n_jobs": 2, "verbose": -1}
    p.update(params or {})
    model = lgb.LGBMRegressor(**p)
    model.fit(tr[FEATURES], tr["sales"], categorical_feature=CATEGORICAL)
    return model, series_mean


def recover_lightgbm(df: pd.DataFrame, model=None,
                     series_mean: pd.DataFrame | None = None,
                     seed: int = 42, train_df: pd.DataFrame | None = None,
                     params: dict | None = None) -> pd.DataFrame:
    """Method B. One row per series-day with observed_sales, recovered_demand.

    In-stock hours keep observed sales; stockout hours get
    max(observed, predicted). Daily demand is the hourly sum.
    """
    if model is None:
        model, series_mean = train_lightgbm(train_df if train_df is not None else df,
                                            seed=seed, params=params)
    x = add_features(df, series_mean)
    x = _set_categoricals(x, _category_universe(train_df if train_df is not None else df, df))
    pred = np.clip(model.predict(x[FEATURES]), 0.0, None)
    x["recovered_hourly"] = np.where(x["stockout_flag"] == 1,
                                     np.maximum(x["sales"], pred), x["sales"])
    out = (
        x.groupby(DAY_KEYS, as_index=False, observed=True)
        .agg(observed_sales=("sales", "sum"),
             recovered_demand=("recovered_hourly", "sum"))
    )
    out["fallback"] = False
    out["method"] = "lightgbm"
    return out[DAY_KEYS + ["observed_sales", "recovered_demand", "method", "fallback"]]


# ---------------------------------------------------------------------------
# Common entry point
# ---------------------------------------------------------------------------

def recover(df: pd.DataFrame, method: str = "profile_scaling", **kwargs) -> pd.DataFrame:
    """recover(df, method) -> per series-day observed_sales + recovered_demand."""
    if method in ("profile_scaling", "A"):
        return recover_profile_scaling(df, **kwargs)
    if method in ("lightgbm", "B"):
        return recover_lightgbm(df, **kwargs)
    raise ValueError(f"unknown method {method!r}; use 'profile_scaling' or 'lightgbm'")


# ---------------------------------------------------------------------------
# Production run: fit both methods on the full subset
# ---------------------------------------------------------------------------

def main() -> None:
    import yaml

    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    seed = int(cfg.get("seed", 42))
    scale_cap = float(cfg.get("scale_cap", 3.0))
    lgb_params = dict(cfg.get("lightgbm", {}))

    df = load_subset()
    print(f"subset: {len(df):,} hourly rows")

    a = recover(df, "profile_scaling", scale_cap=scale_cap)
    print(f"method A: {int(a['fallback'].sum()):,} of "
          f"{int((a['observed_sales'] != a['recovered_demand']).sum()):,} "
          f"stockout days used the clean-day fallback")

    b = recover(df, "lightgbm", seed=seed, params=lgb_params)

    out = pd.concat([a, b], ignore_index=True)
    RECOVERED_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(RECOVERED_PATH, index=False)
    n_stockout = (a["observed_sales"] != a["recovered_demand"]).sum()
    print(f"wrote {RECOVERED_PATH}: {len(out):,} rows "
          f"({out['method'].nunique()} methods x {len(a):,} series-days; "
          f"{n_stockout:,} series-days had stockout)")
    for m, part in out.groupby("method"):
        uplift = (part["recovered_demand"].sum() / part["observed_sales"].sum() - 1) * 100
        print(f"  {m}: recovered total is {uplift:+.2f}% vs observed sales")


if __name__ == "__main__":
    sys.exit(main())
