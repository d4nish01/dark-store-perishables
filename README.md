# Perishables in Dark Stores

A dark store, the small warehouse behind 10-minute grocery delivery, decides every morning how much fresh stock to order and through the day when to discount what is about to expire. Both decisions are hard for the same reason: when the shelf empties, sales stop being recorded, so the demand you are trying to serve is the one thing the data hides.

This repo is a simulator for that problem built on the public FreshRetailNet-50K dataset, plus the pipeline that feeds it: censored-demand recovery, price elasticity, tuned rule baselines, an exact dynamic-programming optimum on small cases, and a PPO policy that chooses the order quantity and the markdown together.

## The problem

Order too much and fresh stock expires unsold. Order too little and customers see empty shelves. Discount deeply and you clear expiring stock but lose margin, and the discount itself lifts demand, which changes what you should have ordered. Because stockouts censor sales, a policy trained on raw sales systematically under-orders: in this data about 51% of demand on censored days never appears in the sales column.

So the pipeline has to answer three questions before any policy can be trusted:

1. Can we recover the demand that stockouts hid?
2. How much does demand respond to a discount?
3. Do learned policies beat well-tuned simple rules, and by how much?

## Pipeline

```
FreshRetailNet-50K (Hugging Face)
        |
        v
pandas / NumPy  ->  PyArrow Parquet ETL  ->  validation (dtypes, ranges, invariants)
        |
        +--> LightGBM demand recovery (de-censoring)  ->  daily true-demand estimate
        +--> OLS log-log elasticity by category      ->  price response per category
        |
        v
30-day FIFO simulator (gymnasium env, 3-day expiry, age-dependent acceptance)
        |
        +--> tuned rule baselines (newsvendor, fixed rule, order-up-to)
        +--> exact DP (backward induction) on small cases  = ground truth
        +--> PPO (stable-baselines3) joint order + markdown policy
        |
        v
held-out evaluation + 8 ablations
```

**1. ETL and validation.** The raw dataset is downloaded from Hugging Face, converted to Parquet with PyArrow, and checked before use: column dtypes, value ranges, and invariants such as "the 24 hourly sales values sum exactly to the daily total" and "the stockout-hour count equals the count of stockout flags in the operating window". A working subset is cut (one city, three top categories, top 30 products per category, 810 series, 1.75M hourly rows) so experiments iterate quickly; the pipeline itself is not subset-specific.

**2. Demand recovery.** Three estimates of true daily demand are compared on days with any censoring: raw sales, a profile-scaling correction, and a LightGBM imputation model. All three are validated on a re-censoring test with known ground truth.

**3. Elasticity.** Per-category log-log regression with product fixed effects and store-clustered standard errors, `ln D = a_i - eps * ln(1 - d) + b'X`, where `d` is the discount depth (the dataset stores `discount` as a price ratio, so 1.0 is full price). The sign is cross-checked with a LightGBM partial-dependence curve.

**4. Simulator.** One episode is one real store-product series over 30 days: morning order with zero lead time, demand drawn from the recovered base demand and the discount lift with lognormal noise, FIFO sales with age-dependent customer acceptance (1.0 / 0.85 / 0.70 for age 0 / 1 / 2 days), expiry after 3 days, reward = revenue - 0.7 * order cost - 0.1 * waste. Unit cost, shelf life and acceptance are stated assumptions (the dataset has none of them) and every experiment is repeated at low, mid and high values.

**5. Policies.** Tuned rule baselines by grid search on 60 training episodes, an exact DP solved by backward induction on small cases (the optimum for the discretised model), and a PPO agent trained on 5 seeds.

**6. Evaluation.** One pass on 200 held-out test episodes with different seeds than tuning, plus 8 ablations (shelf life, cost, acceptance, demand noise, discount range, episode length, and two others) to see where the learned policy's advantage holds.

## Results

| stage | result |
|---|---|
| demand recovery (6,047 censored days) | WAPE **0.513 -> 0.200** with LightGBM; bias **-51.3% -> +3.9%** |
| elasticity by category | **0.41** (category 21) to **2.0** (category 29); category 4 = 0.79, all positive, cross-checked by partial dependence |
| exact DP vs best tuned rule (small cases) | **9.07** vs **4.90** mean reward: the tuned rules capture about 54% of the optimum |
| PPO vs best tuned rule (200 held-out episodes) | **10.63** vs **10.28** mean reward (**+3.4%**), fill rate **0.72**, waste 0.005 |
| test suite | **66 tests** passing |

The PPO margin is small and the repo says so plainly. Across the 8 ablations the learned policy wins 7; with a 2-day shelf life the tuned rule wins by 16%. That is the honest shape of the result: a learned joint order-and-markdown policy helps when there is room to trade margin against waste, and a tuned rule is hard to beat when stock perishes almost immediately.

Per-seed PPO test rewards were 10.90, 10.02, 11.46, 10.42 and 10.37, so the mean is reported with its spread across seeds (+/- 0.56), not just the best seed.

## Dataset

[FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (paper: [arXiv 2505.16319](https://arxiv.org/abs/2505.16319)), licence CC BY 4.0. 50,000 store-product series across 898 dark stores in 18 Chinese cities, 90 days, with hourly sales, hourly stockout flags and daily discounts.

The dataset is public and is **not committed here**: `data/` is git-ignored and the pipeline downloads it. Results, plots and trained model zips are regenerated by the runs and are also git-ignored, so the repo holds code, configs, tests and docs only.

## How to run

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # pins the CPU build of torch
```

One command per stage:

```bash
python -m src.data_load download     # fetch FreshRetailNet-50K to data/raw/
python -m src.data_load explore      # verify columns and invariants, exploration plots
python -m src.data_load subset       # build the working subset parquet
python -m pytest tests/ -q           # 66 tests
python -m src.evaluate_recovery      # re-censoring test
python -m src.demand_recovery        # LightGBM demand recovery
python -m src.elasticity             # per-category elasticity
python -m src.env                    # simulator smoke run
python -m src.baselines              # tuned rule baselines
python -m src.dp_solver              # exact DP on small cases
python -m src.train_ppo 0            # PPO, one seed (0-4), then --plot
python -m src.evaluate               # held-out comparison + ablations
```

`make setup data explore subset plots test` runs the data stages. Every run is seeded from `src/seed.py` and every table in this README names the config and seed that produced it.

## Layout

```
src/          one module per stage: data_load, demand_recovery, elasticity,
              env (simulator), baselines, dp_solver, train_ppo, evaluate,
              evaluate_recovery, seed
configs/      one YAML per experiment (subset, recovery, elasticity, simulator,
              baselines, ppo, evaluation)
tests/        pytest suite, 66 tests
docs/         data note (column-by-column verification) and a file-by-file walkthrough
notebooks/    exploration only, nothing the pipeline depends on
report/       the written report (Markdown)
data/         git-ignored: raw download and processed parquet
results/      git-ignored: tables, plots, trained models
```

## Assumptions and limits

* Unit cost, shelf life and age-dependent acceptance are not in the dataset. They are stated assumptions, tested at low, mid and high values rather than tuned to make the policy look good.
* The exact DP is exact for a discretised demand and stock model, not for the continuous problem, and it only runs on small cases (mean base demand <= 2.0).
* Elasticity is estimated per category from observational data, so it carries whatever confounding the fixed effects do not absorb; the partial-dependence check confirms the sign, not the magnitude.
* The subset is one city and three categories, chosen for iteration speed. Numbers are reported for that subset.
* No result here was invented: every table comes from a run in `results/`, and the repo records the config and seed for each.
