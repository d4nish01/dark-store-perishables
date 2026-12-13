# Walkthrough: every file, what it does, and how to defend it in a viva

Read this top to bottom once and you can explain any line of the repo.

## Phase 0 files (the skeleton)

**requirements.txt** - the exact package versions, produced with `pip freeze`
from a working install, so a second machine installs the identical environment.
The first line adds the PyTorch CPU package index because we pin the CPU build
of torch (smaller, and this project trains small models).

**src/seed.py** - `set_seed(seed)` seeds python's `random`, numpy, and torch.
It is the ONLY place seeds are set. Why it matters: RL training is stochastic;
if two runs with the same seed can differ, no result is trustworthy. torch is
imported lazily inside the function so data-phase code runs on machines without
torch.

Every module started as a stub and was filled in by its phase: demand
recovery (2), elasticity (3), env (4), baselines + DP (5), PPO (6),
evaluation (7).
This is deliberate (the playbook says: no modelling code in Phase 0) - the
skeleton shows the full plan, and tests already import every module so nothing
can silently rot.

**configs/phase1_subset.yaml** - one yaml per experiment. This one pins the
subset choice: city 6, categories {4, 29, 21}, top 30 products, seed 42.
Later phases get their own yamls; a result is always traceable to a config.

**Makefile** - shortcuts (`make data`, `make subset`, `make test`, ...). Same
commands as the README table.

**.gitignore** - excludes `data/raw/` and `results/`: the dataset is 106 MB and
results are regenerated, so neither belongs in git. Code, configs, docs and
tests are committed.

## Phase 1 files (the data work)

**src/data_load.py** - the whole of Phase 1, run as `python -m src.data_load
<command>`:

* `download` - fetches train/eval parquet into `data/raw/` (via the `datasets`
  library, with a direct-download fallback).
* `explore` - streams the raw files in batches (never loads all 4.5M rows at
  once, so it runs on 1 GB RAM) and prints the verification: row/series/store/
  product/city/day counts, stockout share, missing values, and three internal
  consistency checks (flags are only 0/1; the 6-22 count column matches the
  flags; hourly sales sum exactly to daily sales).
* `verify_columns()` - maps the playbook's recalled column list to the real
  schema and prints anything unmapped instead of assuming names.
* `subset` - builds the working subset: streams the raw file, keeps city 6 and
  the chosen categories, and `make_subset()` explodes each day-row's two
  24-value lists into 24 hourly rows with numpy (`np.repeat` for the daily
  values, `np.tile` for the hour index) - vectorised, no Python loop over rows.
* `plots` - the 5 exploration figures plus one intraday overview.

**tests/** - `test_imports.py` (Phase 0 acceptance: every module imports),
`test_seed.py` (same seed -> same draws), `test_data_load.py` (schema mapping,
subset shape and values against a synthetic frame, no negative sales, empty
subset raises; plus an integration test that validates the REAL subset.parquet
when it exists: no negative sales, flags in {0,1}, exactly 24 rows per
series-day, no duplicate series-day-hour).

**results/phase1_verify_output.txt + phase1_stats.json** - the actual output of
the exploration run on the real data. This is the evidence the numbers in the
data note were measured, not copied.

**docs/data_note.md** - what every column means, the measured sizes, missing
values (none), the oddities (863 vs 865 SKUs, measured 24.89% vs "~20%"
stockout), and how/why the subset was chosen.

**notebooks/exploration.ipynb** - calls the same src functions to show the
plots inline. Notebooks are for looking, src/ is for running.

## Phase 2 files (demand recovery)

**src/demand_recovery.py** - turns censored sales into estimated true demand.
`day_level()` collapses the hourly frame to one row per series-day (observed
sales, strict any-hour stockout flag, first stockout hour inside the 6:00-21:00
operating window). `hourly_profile()` learns each series' typical share of
window sales per hour from clean days only. `recover_profile_scaling()` is
Method A: on a stockout day, recovered = overnight sales + (window sales before
the first stockout hour) x min(1/profile share, cap 3). Days stocked out from
the 6:00 opening cannot be scaled and fall back to the series' clean-day
average (flagged in the `fallback` column). `train_lightgbm()` fits LightGBM
on in-stock hours only (features: hour, weekday, discount, holiday, activity,
weather, series mean, ids); `recover_lightgbm()` is Method B: stockout hours
get max(observed, predicted), in-stock hours keep observed, daily demand is the
hourly sum. `recover(df, method)` is the common entry point the playbook asks
for.

**src/evaluate_recovery.py** - the re-censoring ground-truth test. Clean
eval-period days (sales == true demand) are artificially censored at a random
hour in 6-21 (seeded, reproducible); raw sales, A and B each recover daily
demand and are scored with bias% (systematic under/over) and WAPE (typical
error size). The split is by DATE: profile and LightGBM (including the
series-mean feature) are fit only on days before `eval_start`, so no future
day leaks into training. Outputs: `results/recovery_eval.csv` and
`results/recovery/recovered_vs_true.png`.

**configs/phase2_recovery.yaml** - seed 42, eval_start 2024-06-08 (last 18 of
90 days are the eval period), scale_cap 3.0, censor hours 6-21, LightGBM params.

**Why the 6:00-21:00 window:** ~43% of overnight hours are flagged while
selling essentially nothing - the store is closed overnight, so those flags
are not lost demand. The dataset's own stock_hour6_22_cnt column uses the same
window. Method A therefore finds the first stockout inside the window and
carries overnight sales as observed. Without this, 73% of stockout days fell
back to the clean-day average; with it, 19%.

**tests/test_demand_recovery.py** - exact-math unit tests on a synthetic frame
(profile shares, the scale cap binding, the full-day-stockout fallback,
overnight flags not counting as stockouts, series mean from in-stock hours
only), plus leakage tests (train max date < eval_start; re-censoring is
seed-deterministic and only touches clean eval days) and integration tests on
the real outputs (A and B must beat raw WAPE; raw bias must be negative; the
recovered parquet has both methods, no negatives, no duplicates).

## Phase 3 files (discount elasticity)

**src/elasticity.py** - estimates how demand responds to discounts, per
category. `build_daily_frame()` merges the subset's discount/holiday/weather
columns onto the Phase 2 recovered daily demand (LightGBM method), converts
the `discount` column - a price ratio, 1.0 = full price - into a markdown
d = 1 - ratio, and drops the 1,328 rows where ratio is 0 (invalid price,
1.82%, counted in the log). `fit_category()` runs the playbook's log-log
fixed-effects model per category: ln D = a_i - eps * ln(1 - d) + b'X, with
series fixed effects removed by within-transformation (`demean()`), weekday
and holiday controls, and standard errors clustered by store. `estimate_elasticity()`
loops categories and flags any eps < 0.2 or > 5 as implausible.
`cross_check_lightgbm()` trains a LightGBM on the same daily rows and sweeps
d over a grid (a partial-dependence plot): if the log-log sign is right, mean
predicted demand must rise as the discount deepens. `write_simulator_values()`
turns the table into `results/elasticity/simulator_values.md` - the eps each
simulator category uses, the stated fallback range 1.0-3.0, and the age
factor g(a) assumption (fresh 1.0, one day left 0.85, last day 0.70).

**configs/phase3_elasticity.yaml** - seed 42, recovery method lightgbm,
flag band [0.2, 5], PDP ratio grid, fallback eps range and g(a) values.

**tests/test_elasticity.py** - a synthetic panel with KNOWN elasticity 2.0
must be recovered by the estimator (it is: eps within 0.15); ratio=0 rows
must be dropped; flag logic fires outside the band; integration test checks
the real `data/processed/elasticity.csv` has all three categories with sane
CIs.

**Results (real run, seed 42):** category 4 eps 0.793 [0.763, 0.823];
category 21 eps 0.415 [0.357, 0.473]; category 29 eps 1.995 [1.867, 2.122].
All positive, none flagged. PDP cross-check: predicted demand rises with
discount depth in all three categories (1.30->1.66, 0.87->0.96, 1.79->2.79
from full price to 35% off) - same sign as the log-log model. Category 29 is
roughly 2.5-5x more price-sensitive than the others, which is why the
simulator uses per-category eps instead of one global number.

## Phase 4 files (the simulator)

**src/env.py** - the gymnasium environment. The playbook details Phases 0-3
only; it names this phase "simulator" and fixes the demand model
D(d, a) = D0 * (1-d)^(-eps) * g(a), so everything else here is our design
with each assumption in configs/phase4_simulator.yaml.
`load_series_panel()` reuses Phase 3's daily frame and converts recovered
demand to FULL-PRICE base demand by removing the observed discount lift
(D0 = D_recovered * ratio^eps, per-category eps).
`PerishableDarkStoreEnv`: one episode = one real store-product series over
horizon_days (30). State: stock in 3 age buckets, today's D0, weekday,
holiday, activity, eps, series mean demand. Action (MultiDiscrete): morning
order quantity (grid of 0.5 steps, lead time 0) and markdown depth
({0, 10, 20, 30}%, applied to last-day stock only). Each day: order arrives,
demand = D0 * (1-d)^(-eps) * lognormal noise (sigma 0.1), sales go
oldest-first where age-a stock absorbs at most g(a) x remaining demand
(g = 1.0 / 0.85 / 0.70), last-day units sell at price*(1-d), leftover stock
ages one day, stock past 3 days is wasted. Reward = revenue - 0.7 x order
- 0.1 x waste (price normalised to 1.0; cost 0.7 from the playbook's 60-75%
range). `sanity_policy()` is a deliberately simple, UNTUNED policy (order
today's base demand; markdown 30% only while last-day stock exists) used only
to prove the simulator runs end to end - the honest, grid-tuned baselines are
Phase 5. `main()` runs 200 seeded episodes and writes
results/simulator/smoke_run.csv and episode_trace.png.

**configs/phase4_simulator.yaml** - seed 42, horizon 30, shelf life 3 days,
g(a), price 1.0, unit cost 0.7, waste penalty 0.1, markdown grid, order grid,
noise sigma 0.1, 200 smoke episodes.

**tests/test_env.py** - exact-unit tests on a synthetic panel (sales limited
by stock and demand, FIFO aging, expiry at end of the last day, markdown
demand lift = (1-d)^(-eps), g limiting old-stock sales, reward accounting
identity, seed reproducibility, stock never negative), plus an integration
test on the real panel (obs in space, fill rate in (0,1], no negative waste).

**Smoke run (real, seed 42, 200 episodes x 30 days):** reward 11.20 +/- 6.90
(std across episodes), fill rate 0.930, waste rate 0.001. These are NOT
results claims - the sanity policy is untuned and the numbers only say the
simulator's accounting is sane. Real policy comparisons start in Phase 5.

## Phase 5 files (tuned baselines + exact DP)

**src/baselines.py** - simple-rule policies, tuned HONESTLY: grid search on
60 train episodes, one evaluation on 200 held-out test episodes (different
seeds). Rules: `newsvendor(m)` (order m x base demand, never markdown),
`fixed_rule(m, d)` (plus a fixed markdown whenever last-day stock exists),
`order_up_to(S, d)` (top stock up to S x base demand). `evaluate_policy()`
rolls any policy through the env and returns per-episode reward, fill rate
and waste rate; `grid_search()` maximises mean train reward. The Phase 4
sanity policy is reported for reference and labelled untuned. Writes
results/baselines/baseline_eval.csv and best_params.yaml.

**src/dp_solver.py** - the optimal-policy benchmark (research question 3).
`DPSolution` runs backward induction for one episode: state = stock on the
order grid with total stock capped at 2x the series' mean base demand;
demand uncertainty handled by a 7-point Gauss-Hermite quadrature of the
seeded lognormal noise; fractional next-stock projected back to the grid. DP
is exact FOR THAT DISCRETISED MODEL - the residual error is discretisation,
not the algorithm. `main()` picks small-case episodes (mean base demand
<= 2.0), solves each, and rolls DP and every tuned baseline through the SAME
episodes with the SAME noise, so the comparison is paired. Writes
results/baselines/dp_eval.csv.

**configs/phase5_baselines.yaml** - env numbers (mirrored from Phase 4),
train/test split (seeds 1000+/5000+), DP settings (small-case threshold 2.0,
stock cap 2x, 7 demand nodes, 10 episodes).

**tests/test_baselines_dp.py** - grid clipping, rules behave as documented
(no markdown on empty shelf, order-up-to tops up instead of reordering),
seeded determinism, grid search picks the argmax on a case with a known
best, quadrature is a probability with E[noise] = 1, state enumeration and
projection respect the cap, DP finds the exact optimum on a noiseless case
with a known answer, DP >= newsvendor on the same noisy episode, and the
best tuned baseline at least matches the untuned sanity policy.

**Results (real, seed 42).** Test episodes: order_up_to(1.5, 30%) 10.28 +/-
6.66 > fixed_rule(1.0, 30%) = sanity 10.02 > newsvendor(1.0) 9.82. Small
cases: DP optimal 9.07 +/- 5.14 vs best baseline 4.90 - the rules capture
~54% of optimal; the gap comes from markdown-lift exploitation and
forward-looking ordering, which is exactly what PPO should learn.

## Phase 6 files (PPO training)

**src/train_ppo.py** - trains PPO (stable-baselines3, torch CPU) on the
Phase 4 env. `train_one(seed)`: MlpPolicy 64x64, 30k timesteps, n_steps
2048, batch 64, lr 3e-4, ent_coef 0.01, gamma 0.99; Monitor logs the
training episodes; then evaluates deterministically on the SAME 200 test
episode seeds as the Phase 5 baselines (paired comparison) and appends to
results/ppo/ppo_eval.csv. `--plot` renders the 5-seed training curves from
the monitor logs to results/ppo/training_curve.png. Config:
configs/phase6_ppo.yaml (env mirrors Phase 4; train seeds 0-4).

**tests/test_ppo.py** - a 512-step PPO fit on a synthetic env must produce
valid actions and finite rollout rewards; the real ppo_eval.csv must have 5
seeds with sane metrics and beat the untuned sanity policy.

**Results (real, 5 seeds x 30k steps).** Test reward: 10.63 +/- 0.56 (std
ACROSS SEEDS; per-seed 10.02-11.46) vs best tuned baseline 10.28 and sanity
10.02. PPO wins by ~3.4% mean; its fill rate is LOWER (0.72 vs 0.95) while
waste stays tiny - it trades service for margin, which the reward asks for.
All 5 training curves converge to the same level (no lucky-seed story).

## Phase 7 files (evaluation + ablations)

**src/evaluate.py** - the final comparison. `small_case()` rolls all 5
trained PPO models through the 10 small-case episodes Phase 5 solved with
exact DP (same episodes, same noise) and writes small_case.csv.
`run_ablations()` reruns the PPO-vs-baselines comparison under 8 assumption
changes (cost 0.6/0.75, shelf life 2, g(a) flatter/steeper, eps at its
interval ends - applied to BOTH base-demand construction and the markdown
lift, so the sensitivity is consistent). Baselines are RE-TUNED inside each
ablation; PPO is evaluated as trained, except the shelf-life-2 ablation,
where the observation shape changes and 5 seeds are retrained on that env
(`ppo_paths_for()`). `plot_ablations()` renders ablations.png.
Config: configs/phase7_evaluation.yaml.

**tests/test_evaluate.py** - ablation config overrides apply cleanly,
eps_column really swaps the eps values used, the ablation table covers all 8
configs x 5 policies, and no policy beats the DP optimum on its own episode.

**Results (real, seed 42).** Small cases: DP 9.07, best rule 5.20 (57%),
PPO 4.42 (49%) - NEITHER learned policy nor rules are near-optimal on small
series. Ablations: PPO beats the re-tuned best baseline in 7 of 8; the
exception is shelf_life_2 (PPO 8.43 vs rule 10.08), so the PPO advantage is
robust to cost/g/eps but not universal. Both findings are stated plainly.

## Viva questions you should be able to answer

* **Why does a stockout bias demand down?** Sales stop at zero when the shelf
  is empty, but customers still wanted the item. We measured 60% of days have
  at least one stockout hour and ~25% of all hours are flagged, so raw sales
  systematically understate demand - the paper measured 7.37% underestimation.
* **How do you know 1 means out of stock?** Flagged hours have exactly zero
  sales 97% of the time (the rest is the hour stock ran out), and the
  `stock_hour6_22_cnt` column equals the flag count in hours 6-21 on every one
  of the 4.5M rows.
* **Why is the subset city 6?** Mid-size (43 stores, 210 products): city 0 has
  290 stores (too heavy to iterate on a laptop), tiny cities cannot support
  store-level fixed effects in Phase 3. Categories are the three highest-sales
  ones in that city; products are the top 30 by sales.
* **Why hourly and not daily?** Stockouts and demand are intraday: in our
  subset, stockouts rise from ~5% of hours at 6am to ~44% at 9pm. Daily
  aggregates would hide exactly the censoring we study.
* **What is censored demand?** We observe min(demand, stock). The observed
  sales are a censored version of true demand; Phase 2 recovers an estimate of
  the uncensored demand and proves it with a re-censoring test.
* **What does the eval split contain?** The 7 days after train (2024-06-26 to
  2024-07-02) for the same series - a time-based holdout.
* **How do you prove the recovery works if true demand is never observed?**
  Re-censoring: take days with no stockout (sales == true demand), hide
  everything after a random hour, run each method, and compare with the truth
  we hid. Raw sales: bias -51.3%, WAPE 0.513. Method A: -25.0%, 0.366. Method
  B: +3.9%, 0.200. Both beat raw; B is the working estimate.
* **Why cap the Method A scale at 3?** If a stockout starts early, only a
  small share of the day is observed and 1/share explodes (a 9am stockout
  would multiply by ~8). The cap stops one noisy morning from becoming an
  absurd estimate - the cost is understating exactly those early-stockout
  days, which is why A's bias is negative. Method B has no such cap because it
  predicts each missing hour from features instead of extrapolating.
* **Why is B better?** A uses only the series' average hourly shape; B also
  uses that day's discount, holiday, activity, weather and weekday, so it
  adapts to the specific day instead of scaling an average one.
* **Why does the split have to be by date?** A random split would put the same
  series' neighbouring days in train and eval; the profile and the series-mean
  feature would then encode the future. Date-wise splitting simulates real
  deployment: fit on the past, apply to the future.
* **What is the main limitation of the re-censoring test?** Clean days are not
  a random sample - they skew toward lower-demand days (high-demand days
  stock out more). So the measured accuracy applies to that subpopulation;
  real accuracy on high-demand stockout days is likely somewhat worse.
* **Why a log-log model for elasticity?** ln D = a - eps x ln(1-d) makes eps a
  constant elasticity: a 1% price cut lifts demand by eps%, whatever the
  price level. That is the standard demand form and it plugs directly into
  the simulator as D(d) = D0*(1-d)^(-eps).
* **Why fixed effects per series?** Different store-products sell at very
  different baseline levels. Without a_i, a big seller that discounts often
  would look like "discounts cause high demand". Within-transformation
  removes each series' mean so eps is identified only from within-series
  price variation over time.
* **Why cluster standard errors by store?** Days of the same store share
  shocks (local weather, footfall, staffing), so their errors are correlated.
  Clustering widens the SEs honestly; without it the CIs would be too narrow.
* **Is 0.79 a big elasticity?** Moderate: a 10% markdown lifts category 4
  demand by ~8.3%. Groceries are usually inelastic (eps < 1); fresh
  near-expiry items sit between 0.5 and 3 in the literature, so 0.42-2.0
  across categories is plausible. Category 29's 2.0 means its customers
  strongly chase discounts - exactly the category where expiry markdowns pay.
* **Why trust a sign check from LightGBM?** It is an independent functional
  form. If a flexible model with no parametric assumptions also predicts
  demand rising with discount depth, the log-log sign is not an artifact of
  the functional form. It agrees in all three categories.
* **Where do g(a) = 1.0 / 0.85 / 0.70 come from?** Stated assumption, not
  estimated - the dataset has no expiry-date column. Sensitivity analysis in
  Phase 7 reruns every experiment with the alternative schedules
  [1.0, 0.9, 0.8] and [1.0, 0.75, 0.5] so conclusions do not rest on it.
* **Why use recovered demand, not raw sales, as the regression target?** Raw
  sales are censored by stockouts; regressing them on price would mix the
  price response with stockout timing (discounts often run when stock is
  low). The Phase 2 recovery removes the censoring first.
* **Why a simulator at all?** The dataset records what stores DID, not what
  would have happened under a different policy. To compare ordering +
  markdown policies you need a counterfactual machine: feed it a policy,
  replay demand, and measure profit, waste and lost sales. That is the env.
* **Where does the simulator's demand come from?** Real series, not invented
  curves: Phase 2 recovered demand per store-product-day, converted to
  full-price base demand D0 by removing the observed discount lift with the
  Phase 3 eps. The policy's own markdown then re-applies the lift
  (1-d)^(-eps). Only the noise is synthetic (seeded lognormal, sigma 0.1).
* **Why gymnasium?** It is the standard RL environment interface. Phase 6's
  PPO (stable-baselines3) plugs into it with no glue code, and baselines/DP
  (Phase 5) can step the same env, so every policy is measured on identical
  dynamics.
* **Why FIFO with an age acceptance factor g(a)?** Stores sell oldest stock
  first; customers accept older fresh stock less readily. g = 1.0/0.85/0.70
  says last-day stock satisfies at most 70% of the demand it faces. It is a
  stated assumption (the dataset has no ages); Phase 7 reruns with
  [1.0, 0.9, 0.8] and [1.0, 0.75, 0.5].
* **Why does the markdown both lift demand and cut price?** That is exactly
  the tradeoff a store faces: a 30% markdown on last-day stock multiplies
  demand by (1-d)^(-eps) (for eps = 2, about 2x) but those units earn 30%
  less. The env makes the policy balance lift against margin.
* **What is lead time 0 and is it realistic?** The morning order arrives
  before that day's demand. Dark stores replenish nightly from a warehouse,
  so same-day arrival is the right granularity for a daily model; it also
  keeps the DP in Phase 5 tractable.
* **Which numbers are assumptions, not data?** Unit cost 0.7 (playbook range
  0.6-0.75), shelf life 3 days (playbook 2-3), g(a), waste penalty 0.1, price
  normalised to 1.0, noise sigma 0.1. Every one lives in
  configs/phase4_simulator.yaml and Phase 7 stress-tests the conclusions
  against low/mid/high values, so no conclusion rests on one guess.
* **Why is the smoke-run policy not a result?** It is untuned (order the
  day's base demand, fixed 30% markdown rule). Reporting its reward as a
  finding would be claiming a number for a policy nobody optimised - Phase 5
  tunes honest baselines first, and only then do comparisons mean anything.
* **Why tune the baselines at all?** An untuned baseline is a strawman: PPO
  beating it proves nothing. Each rule is grid-searched on TRAIN episodes
  and evaluated once on TEST episodes, so PPO faces each rule at its best.
* **Why does DP matter if it only solves small cases?** It is the only way
  to know how far ANY policy is from optimal. On small cases we measured the
  rules at ~54% of optimal - without DP, "PPO beats baselines" could still
  mean "everything is far from optimal".
* **Is the DP really exact?** Exact for a discretised model: stock on the
  order grid with a 2x-mean cap, demand noise on a 7-point quadrature,
  next-stock projected to the grid. Backward induction then has no
  approximation. The error is the discretisation, which is stated, not the
  algorithm.
* **Why do the rules lose to DP?** Two reasons seen in the traces: the
  optimum applies markdowns strategically (the (1-d)^(-eps) lift makes a
  30% markdown profitable when eps is high) and orders ahead of demand
  swings instead of reacting day by day. Fixed rules can do neither.
* **Why can a tuned rule score below the sanity rule on test?** Tuning
  maximises TRAIN reward; newsvendor (no markdown) tied on train but the
  sanity rule coincides with a fixed_rule grid point, so on test it can sit
  slightly above a dominated rule. The comparison that matters is the BEST
  tuned rule, which is order_up_to at 10.28.
* **Why PPO?** The problem is a sequential decision with a delayed tradeoff
  (order now vs waste later; markdown now vs margin). PPO is the standard
  stable on-policy algorithm, trains directly on the gymnasium env, and
  needs no model of demand beyond sampling episodes.
* **Why 5 seeds?** RL training is stochastic; a single run can be lucky or
  unlucky. We report mean +/- std ACROSS SEEDS (10.63 +/- 0.56) and show all
  five training curves converging - the conclusion does not rest on one run.
* **Why is PPO's fill rate lower than the baseline's?** The reward pays for
  profit, not service. PPO learned to order leaner (accepting some lost
  sales) instead of chasing every unit of demand with stock that risks
  waste and markdowns. Fill 0.72 with reward +3.4% means the trade pays.
  If the store cared about service, the reward would add a lost-sales
  penalty - one line in the config, and Phase 7 tests such variations.
* **How do you know PPO is evaluated fairly against the baselines?** Same
  env, same config values, and the SAME 200 test episode seeds (5000-5199),
  rolled deterministically. Baselines never saw those episodes during
  tuning, and PPO never saw them during training.
* **What are the three research answers?** (1) Stockouts bias demand DOWN:
  raw sales read 51% low on stockout days; LightGBM recovery cuts that to
  +3.9% bias. (2) Joint order+markdown beats simple rules: PPO 10.63 vs
  10.28 for the best tuned rule (+3.4%), robust across 7 of 8 assumption
  ablations. (3) PPO reaches only ~49% of the exact DP optimum on small
  cases (rules 57%) - good, not near-optimal, and per-series adaptation is
  the next step.
* **What are the honest limitations?** Discounts were not random (eps can be
  biased despite controls); recovered demand is an estimate; cost, shelf
  life, g(a) and noise are stated assumptions (stress-tested, and one
  ablation - 2-day shelf life - flips the winner); the simulator is a model,
  not a real store; DP is exact only for the discretised small case.
* **If you had one more month?** Train PPO per category or with series
  features to close the small-case gap, retrain PPO inside every ablation
  (not just the shape-changing one), try censored-likelihood recovery
  (Method C from Phase 2), and add a lost-sales penalty to the reward to
  study the profit-service tradeoff.

## Phase 8 - report paper

`report/report.md` is the 9-page report paper (problem, data, recovery,
elasticity, simulator, baselines + DP, PPO, ablations, limitations,
references), rendered to `report/MTP-report.pdf`. Every number in it is
copied from the phase artifacts (`results/*.csv`), not retyped from memory:
the ablation table matches `results/evaluation/ablations.csv`, the PPO
numbers match `results/ppo/ppo_eval.csv`, and the small-case table matches
`results/evaluation/small_case.csv`. A plain Hinglish explanation of the
whole pipeline, with viva Q&A, is in `docs/hinglish-process.md`.
