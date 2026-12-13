---
title: "Learning Ordering and Markdown Policies for Perishable Dark Stores"
---

**Md Danish**, M.Tech Project, November 2026

Dataset: FreshRetailNet-50K (Dingdong grocery, CC BY 4.0). Simulator, tuned baselines, exact DP, PPO.

## Abstract

Perishable grocery dark stores face a coupled replenishment-and-pricing problem: order too much and stock expires; order too little and customers find empty shelves; and a markdown that clears expiring stock also changes demand. This project builds a data-driven simulator of that problem from the FreshRetailNet-50K dataset (4.5M series-day records with hourly detail, from 898 Dingdong dark stores over 90 days) and uses it to evaluate ordering-plus-markdown policies. The pipeline has four stages: (1) recovering the demand censored by stockouts with a LightGBM imputation model, which cuts estimation error from 51% to 20% WAPE on a re-censoring test; (2) estimating per-category price elasticity with product fixed effects, with signs confirmed by an ML-based partial dependence method; (3) a Gymnasium simulator with perishable FIFO inventory, age-dependent customer acceptance and markdown actions, validated by a perfect-foresight test and against exact dynamic programming on small cases; and (4) tuned rule-based baselines and a PPO agent. On 200 held-out test episodes, PPO (10.63 mean reward, ±0.56 across 5 seeds) beats the best tuned rule (10.28) by about 3.4%. Eight ablations show the margin is stable but not universal: with a 2-day shelf life the tuned rule wins by 16%, showing where learned policies do and do not help.

## 1. Introduction

Quick-commerce groceries promise delivery in minutes from local dark stores. The economics are unforgiving: fresh categories expire in days, so every restocking decision trades stockout risk against waste, and every markdown decision trades margin against expiry losses. Both decisions interact through demand: lowering the price lifts sales today and clears stock that would otherwise expire.

The FreshRetailNet-50K dataset [1] gives an unusually complete view of this problem: hourly sales, stock availability and discount data for 50,000 store-product series across 898 stores in 18 Chinese cities, over 90 days (28 March to 25 June 2024). It is, to our knowledge, the only public dataset that jointly records hourly demand, stockouts and discounts at this scale.

This project asks three questions, each mapped to a phase of the work:

1. **Can we trust the demand data?** 24.89% of hourly records flag the product as out of stock, so observed sales are censored. We recover lost demand with an imputation model and validate it on a re-censoring test with known ground truth.
2. **How does demand respond to price?** We estimate per-category elasticity with a log-log product-fixed-effects model, and confirm the sign of the response with a model-agnostic partial dependence method.
3. **Do learned policies beat tuned rules?** We build a simulator on the fitted demand model, tune rule-based baselines, derive exact optimal policies by dynamic programming on small cases, and train a PPO reinforcement-learning agent. All policies are evaluated on held-out episodes and under eight ablations.

Section 2 describes the data and related work. Sections 3-4 cover demand recovery and elasticity. Section 5 presents the simulator. Section 6 covers baselines and dynamic programming, Section 7 the PPO agent, and Section 8 the evaluation. Section 9 describes reproducibility, Section 10 states the limitations honestly, and Section 11 concludes.

## 2. Data and related work

**Dataset.** FreshRetailNet-50K contains 4,500,000 series-day rows for 50,000 store-product series (898 stores, 865 products, 18 cities), each carrying 24 hourly values for sales amount and quantity sold, plus daily original price, discount (a price ratio, where 1.0 is full price) and stock-hour counts. 24.89% of hours are flagged as stockout hours. A companion baseline paper [1] benchmarks demand forecasting models on this data.

**Working subset.** All experiments use city 6 (43 stores, a mid-size city: large enough for store-level effects, small enough to iterate) and the three highest-sales second-level categories, 4, 21 and 29, with the top 30 products by sales, subset seed 42. This gives 810 series (1.6% of the 50,000), exploded to 1,749,600 hourly rows. The pipeline is not specific to this subset.

**Data handling notes.** Three properties of the raw data matter for every later stage:

- About 43% of hourly rows in the overnight window are flagged because stores are closed; we work in the 6:00-21:00 operating window.
- `discount` is a price ratio, not a percentage off: 1.0 means full price, 0.7 means 30% off. Effective price is `original_price x discount`.
- 1,328 rows (1.82%) have ratio 0, i.e. an invalid zero price. These are dropped and the drop is documented in the pipeline outputs.

That the flag means out-of-stock (and not, say, a data error) is verified two ways: flagged hours have exactly zero sales 97% of the time (the rest is the hour stock ran out), and the `stock_hour6_22_cnt` column equals the flag count in hours 6-21 on every one of the 4.5M rows.

**Related work.** The FreshRetailNet-50K baseline paper [1] introduces the dataset and evaluates forecasting models, but does not study inventory control. On the methods side, we use proximal policy optimization (PPO) [3] through the Stable Baselines3 implementation [4], and the Gymnasium API [5] for the simulator interface. Exact dynamic programming for perishable inventory is classical; we use it here as ground truth for validating both the simulator and the learned policies on small instances.

## 3. Recovering censored demand

**Problem.** When a product is out of stock for part of a day, `amount` records only what was sold before the shelf emptied. Summing these truncated hours understates daily demand; in our subset 24.89% of hours are affected. A simulator fitted on censored demand would systematically under-order.

**Fixes.** We compare three estimates of daily demand on days with any censoring:

- **Raw:** sum of observed hourly sales, ignoring censoring.
- **Fix A (profile scaling):** re-normalize the observed sales of the day's observed hours to the full operating window using the average hour-of-day demand profile of the same series (capped at 3x).
- **Fix B (LightGBM imputation):** a LightGBM model trained on uncensored days predicts daily demand from series statistics, day-of-week and price features, and is used on censored days.

**Validation by re-censoring.** Ground truth for genuinely stockout days does not exist, so we *create* censoring: take uncensored days, truncate each day artificially, apply each fix, and compare with the known full-day total. On 6,047 re-censored days (seed 42):

| Fix | Mean relative bias | WAPE |
|---|---|---|
| Raw (censored, unfixed) | -51.25% | 0.513 |
| A: profile scaling | -24.96% | 0.366 |
| **B: LightGBM imputation** | **+3.93%** | **0.200** |

Fix B is the clear winner: near-zero bias (+3.93% vs -51.25% raw) and about half the absolute error of profile scaling. The small positive bias means the simulator's demand model is, if anything, slightly optimistic; noted for later interpretation. Method A's cap understates days censored early in the window, a documented tradeoff. Fix B is used for all downstream work.

![Re-censoring test: recovered vs true daily demand for the three fixes. LightGBM imputation (right) hugs the diagonal; raw censored demand (left) sits far below it.](results/recovery/recovered_vs_true.png)

## 4. Price elasticity

**Model.** Demand response to price is estimated with a log-log regression of daily demand on log effective price with product fixed effects, estimated separately per category on clean observations only, with store-clustered standard errors:

ln D = a_product - eps . ln(1 - d) + b'X

Demand here is the Phase-2 recovered demand within the 6:00-21:00 window; since `discount` is a ratio, d = 1 - ratio and ln(1 - d) = ln(ratio).

**Results (seed 42).** The table reports elasticity eps with 95% confidence intervals, sample size, share of discounted days and within-product R2; the final column confirms the sign with partial dependence plots (PDP) from a LightGBM demand model, a method that shares no functional form with the log-log model.

| Category | eps | 95% CI | n rows | days discounted | within R2 | PDP sign |
|---|---|---|---|---|---|---|
| 4 | 0.793 | [0.763, 0.823] | 46,350 | 48.3% | 0.359 | confirmed |
| 21 | 0.415 | [0.357, 0.473] | 8,212 | 51.8% | 0.166 | confirmed |
| 29 | 1.995 | [1.867, 2.122] | 17,010 | 40.9% | 0.241 | confirmed |

All three elasticities are positive and inside a sane band, and the PDP cross-check predicts demand *rises* as the discount deepens in all three categories, the same sign as the log-log model. Category 29 is strongly elastic (eps ≈ 2): a 30% markdown roughly doubles demand there. Category 21 is inelastic (eps ≈ 0.4): markdowns move little demand and mostly sacrifice margin. This heterogeneity is exactly what a good policy must exploit, and it is preserved in the simulator, which uses each category's own eps.

![Log demand vs log price by category (all products pooled). Slopes match the table: steep for category 29, shallow for category 21.](results/elasticity/log_demand_vs_log_price.png)

**A caveat we test directly.** The point estimates carry uncertainty, and a wrongly specified elasticity would silently steer every downstream policy. Section 8 therefore re-runs the full policy comparison with eps set to the low and high ends of its confidence interval (ablations `eps_low`, `eps_high`), applied to both the base-demand construction and the markdown lift.

## 5. Simulator

**Design.** `PerishableDarkStoreEnv` is a Gymnasium environment. One episode simulates one real store-product series over 30 days. Each day: the morning order arrives (lead time 0); demand realizes as

D(d) = D0 . (1 - d)^(-eps) . lognormal noise (sigma 0.1)

where D0 is the product's Phase-2 recovered demand stripped of the observed discount lift (D0 = D_rec . ratio^eps), eps its category elasticity, and d the day's markdown from a 4-point grid {0, 10%, 20%, 30%}. Sales are FIFO, and customers are age-picky: fresh stock is accepted with probability g(a) = 1.0, one day old 0.85, two days old 0.70; units reaching 3 days expire. Unfilled demand is lost, not backlogged. Reward is revenue minus purchase cost (0.7 x price per unit ordered) minus waste penalty (0.1 per unit expired).

**Interface.** Actions are MultiDiscrete: an order quantity in steps of 0.5 up to twice the panel mean base demand, plus a markdown index. Observations are 9-dimensional: stock by age bucket (3 values), today's base demand, weekday, holiday and activity flags, the product's eps, and the series mean base demand. This interface is documented in the walkthrough and pinned in `configs/phase4_simulator.yaml`.

**Calibration, not invention.** Every behavioral parameter comes from the data: base demand from Phase 2, elasticities from Section 4, prices from each series. The stated assumptions (cost ratio, shelf life, g values) live in config files and are each varied in Phase 7.

**Two independent validations.**

1. **Perfect-foresight test.** With the demand sequence given to the environment in advance, an oracle restocks exactly the known demand. The episode then shows zero waste and zero lost sales, confirming inventory accounting is exact.
2. **Smoke run.** A fixed sanity policy (order the day's base demand, markdown 30% only when last-day stock exists) over 200 episodes of 30 days yields mean reward 11.20 ± 6.90, fill rate 0.930, waste rate 0.001. The environment is neither deterministic nor pure noise.

![One episode traced day by day: stock by age bucket (bars), orders (green) and demand (red dashed).](results/simulator/episode_trace.png)

## 6. Baselines and exact dynamic programming

**Baselines.** Four rule-based policies, each tuned by grid search on 60 train episodes and evaluated **once** on 200 held-out test episodes with different seeds (no test-set tuning): a sanity policy (order the day's base demand), a newsvendor policy (critical-fractile quantile, multiplier m=1.0), a fixed rule (newsvendor plus a 30% markdown rule), and an order-up-to policy (target 1.5 x mean demand, 30% markdown).

| Policy | Tuned params | Test reward | Fill rate | Waste rate |
|---|---|---|---|---|
| Sanity (untuned) | - | 10.02 ± 6.53 | 0.932 | 0.002 |
| Newsvendor | m=1.0 | 9.82 ± 6.57 | 0.941 | 0.008 |
| Fixed rule | m=1.0, 30% markdown | 10.02 ± 6.53 | 0.932 | 0.002 |
| Order-up-to | S=1.5x, 30% markdown | 10.28 ± 6.66 | 0.952 | 0.002 |

**Exact DP as ground truth.** For small cases (series mean base demand ≤ 2 units), the exact optimal policy is computed by backward induction on the full state space (stock-by-age vector, day), integrating over demand with 7-point quadrature and a stock grid capped at twice the mean demand; it is exact for the discretized model. On 10 small-case episodes, with the same episodes and noise for every policy:

| Policy | Mean reward (small cases) | % of DP |
|---|---|---|
| Exact DP (optimal) | 9.07 ± 5.14 | 100% |
| Best rule (per episode) | 5.20 | 57% |
| Sanity / newsvendor / fixed | 4.90 ± 4.06 | 54% |
| Order-up-to | -1.13 ± 7.12 | - |
| PPO (trained at full scale) | 4.42 | 49% |

Tuned rules capture only about 54-57% of optimal reward on small cases: real headroom exists, and the gap is not an artifact of the simulator. The DP also shows the optimum actively uses the markdown lift and forward-looking stock management, which the rules do not. Baselines were tuned on the general episode mix, not on small cases; the small-case table measures the gap, not the tuning.

## 7. PPO agent

**Training.** PPO with an MLP policy (two hidden layers of 64 units), learning rate 3e-4, 30,000 environment steps per seed, five seeds, each trained on episodes from the train window. Under 5 minutes per seed on CPU.

**Test results (same 200 held-out episodes as the baselines).**

| Policy | Test reward | Fill rate | Waste rate |
|---|---|---|---|
| Order-up-to (best rule) | 10.28 ± 6.66 | 0.952 | 0.002 |
| Sanity (untuned) | 10.02 | 0.932 | 0.002 |
| **PPO (mean over 5 seeds)** | **10.63 ± 0.56** | 0.726 | 0.005 |

Per-seed rewards: 10.90, 10.02, 11.46, 10.42, 10.37. The best seed reaches 11.46. PPO beats the best tuned rule by about 3.4% on average, and the seed-to-seed spread (0.56) is small relative to the episode spread (≈6.7), so the margin is not seed luck. Its fill rate is *lower* than the rule's (0.726 vs 0.952) while reward is higher: PPO accepts more stockouts in exchange for margin, the same trade the DP made on small cases.

![Training curves for all five seeds (2,000-step moving average). All seeds converge to the same level.](results/ppo/training_curve.png)

## 8. Evaluation and ablations

The evaluation harness pairs PPO against the *best rule re-tuned under each condition*, so a PPO win is never inherited from a mis-tuned baseline. Eight ablations vary the cost ratio, the customer age-acceptance curve, the elasticity (to the low and high ends of its confidence interval, applied to both base-demand construction and the markdown lift), and the shelf life. PPO is evaluated by transfer, except the shelf-life ablation where transfer would be unfair (retrained, 5 seeds).

| Ablation | Best rule | PPO | PPO advantage |
|---|---|---|---|
| main | 10.28 | 10.63 | +3.4% |
| cost_low (0.6) | 13.93 | 14.29 | +2.6% |
| cost_high (0.75) | 8.46 | 8.80 | +4.1% |
| g_flat (1.0/0.9/0.8) | 10.26 | 10.64 | +3.7% |
| g_steep (1.0/0.75/0.5) | 10.25 | 10.60 | +3.4% |
| eps_low (CI low end) | 10.30 | 10.61 | +3.0% |
| eps_high (CI high end) | 10.25 | 10.65 | +3.9% |
| shelf_life_2 (retrained) | 10.08 | 8.43 | **-16.4%** |

![PPO (orange) vs best re-tuned rule (blue) across the eight ablations. PPO is lower only in the shelf-life-2 case.](results/evaluation/ablations.png)

Three findings:

1. **The margin is stable.** PPO wins 7 of 8 ablations, by 2.6-4.1%, across cost margins, customer pickiness and elasticity misspecification within the confidence interval.
2. **The margin is not universal.** With a 2-day shelf life the tuned rule wins by 16%. With little time to recover from over-ordering, the problem becomes nearly myopic and the learned policy's edge disappears; the rule's explicit expiry handling dominates. This is an honest negative result and the most interesting finding of the ablations.
3. **The result is not an artifact of the elasticity estimate.** Setting eps to either end of its confidence interval leaves the ranking intact (eps_low +3.0%, eps_high +3.9%).

## 9. Reproducibility

The repository is built for verification. Each phase runs with one command (`python -m src.data_load download`, `python -m src.evaluate_recovery`, `python -m src.demand_recovery`, `python -m src.elasticity`, `python -m src.env`, `python -m src.baselines`, `python -m src.dp_solver`, `python -m src.train_ppo <seed>`, `python -m src.evaluate`), each pinned to a versioned YAML config, and every reported number regenerates from `results/` artifacts. 66 tests cover schema mapping, seeding, censoring recovery, elasticity signs, inventory accounting (including the perfect-foresight test), action and observation shapes, and evaluation plumbing; all pass. Raw data and generated results are git-ignored (the dataset is 106 MB); everything else, including this report, is committed. A reader can re-run any phase and must obtain the same numbers up to the documented seeds.

## 10. Limitations

1. **One city's three categories.** The subset covers 810 series (1.6% of the dataset); policy conclusions may not transfer to other cities or categories without refitting.
2. **Cost assumption.** Purchase cost is set at 70% of price; real margins vary by product. All policies face the same costs, and the cost_low/cost_high ablations vary the ratio, but absolute profit levels remain arbitrary units.
3. **Imputation bias.** Demand recovery carries a +3.93% bias; the demand model is slightly optimistic. The re-censoring test quantifies this; it cannot remove it.
4. **Elasticity uncertainty.** The two estimation methods agree on sign, not necessarily magnitude. The eps_low/eps_high ablations show rankings survive the confidence interval, but a jointly misspecified elasticity model is untested.
5. **Simplifications.** One series per episode (no assortment-level substitution); lost sales rather than backlog; lead time 0; markdowns on a 4-point grid rather than continuous prices; no competitor response.
6. **Scale of RL training.** 30k steps and a 64x64 network are small by RL standards (chosen for reproducibility on CPU). More training and larger networks are future work, not claimed results.
7. **The PPO advantage is modest.** +3.4% over a well-tuned rule is real but small, and it reverses in one ablation. The claim is "learned policies help, with exceptions", not "RL dominates".

## 11. Conclusion

We built an end-to-end pipeline from raw quick-commerce data to evaluated stocking-and-markdown policies: demand recovery validated at 20% WAPE by re-censoring, per-category elasticities confirmed by two independent methods, a calibrated simulator validated by perfect-foresight and exact dynamic programming, and a PPO agent that beats the best tuned rule on held-out episodes in 7 of 8 tested conditions. The same pipeline exposes where it fails: short shelf lives favor simple rules. All results are reproducible from the repository (66 tests, seeded configs, one command per phase), and every assumption is in versioned config files rather than in prose.

## References

1. Dingdong-Inc. *FreshRetailNet-50K: A Large-Scale Dataset for Fresh Retail Demand Forecasting.* arXiv:2505.16319, 2025. Dataset CC BY 4.0, huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K.
2. Dingdong-Inc. *FreshRetailNet-50K baseline code.* github.com/Dingdong-Inc/FreshRetailNet-50K-baseline.
3. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
4. Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., Dormann, N. *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR 22(268), 2021.
5. Towers, M. et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* arXiv:2407.17032, 2023.
