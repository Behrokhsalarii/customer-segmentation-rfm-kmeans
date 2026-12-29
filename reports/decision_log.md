---
chosen_k: 4
transform: quantile_normal
features: [recency_days, frequency, monetary]
rule_version: "1"
monetary_policy: net
weights: {recency_days: 1.0, frequency: 1.0, monetary: 1.0}
seed: 42
backtest: {t0: "2011-07-01", t1: "2011-10-01"}
source_outputs: reports/decision_rules_output.json
---

# Decision log: transform, k, features, monetary policy

This log records the choices behind the shipped model. `train` reads the front-matter
above and refuses to run unless `chosen_k` and `transform` match `config/default.yaml`.

## 0. Provenance and honesty notes (read first)

- The decision rules (`config/default.yaml`, `decision` and `naming` sections) were
  committed in `b0377cc`. That commit message says "before any experiment result", which
  is only partly true. A provisional smoke-test k-scan (n_init=10, transforms cap_standard,
  log_robust, quantile_normal, k=2..6) ran before that commit. No rule was changed after it.
- The mechanical rule code in `src/customer_segmentation/experiments.py` was written after
  `b0377cc`. The runner was executed three times. Runs 1 and 2 differed from run 3 only in
  E1 (a gross-monetary variant was added) and E3 (a duplicate recency-weight row was
  removed). Run 3 also changed the backtest expectation baseline to a customer-weighted
  overall rate. The transform and k decisions were identical in all three runs.
- The operational meaning of "gross is shown better" (R1) was set by me after run 1 and
  before any gross number existed: gross is adopted only if its backtest repurchase
  separation is strictly higher than net's. Gross came out lower (47.98 pp vs 48.40 pp).
- Source of every number below: `reports/*.csv` and `reports/experiment_summary.json`
  (git `b0377cc`, raw SHA-256 `43465a06…4676d`). Hardware: 2 vCPU Xeon 2.6 GHz, 2 GB RAM.

## 1. Cleaning and monetary policy (E1)

Source: `reports/cleaning_policy_ablation.csv`, `reports/cleaning_audit.csv`.

| Variant | Customers | Monetary median | Backtest separation (pp) |
|---|---:|---:|---:|
| legacy_repo_deletions (original repo filters, not comparable on separation) | 4,338 | 668.57 | n/a |
| net, no non-product exclusion | 4,322 | 653.33 | 48.11 |
| **net + non-product exclusion (default)** | **4,325** | **648.41** | **48.40** |
| gross + non-product exclusion | 4,334 | 662.57 | 47.98 |

Decision: **monetary policy = net**. Gross is not shown better on the backtest.
The legacy row is a different pipeline (snapshot = last timestamp + 1 day, no return
netting), so its ARI against the default is not a cleaning-only effect.

## 2. Transform (E2 rule 1, E3)

Pre-registered rule: highest mean refit stability ARI over k in {4, 5, 6}; ties go to lower mean absolute skew.
Source: `reports/k_scan.csv`, `reports/transform_ablation.csv`, `reports/decision_rules_output.json`.

| Transform | Mean stability ARI (k=4,5,6) | Mean abs skew after transform |
|---|---:|---:|
| cap_standard | 0.9578 | 2.766 |
| log_robust | 0.9196 | 0.602 |
| **quantile_normal** | **0.9651** | **0.204** |

Decision: **quantile_normal**. Skew before and after is in `reports/skewness_before_after.csv`
(raw skew: recency 1.246, frequency 11.941, monetary 21.555).

Caveat that changes how the result should be read: the transforms do not give the same
segments. At k=4, the label agreement (ARI) between quantile_normal and cap_standard is
0.297, and between quantile_normal and log_robust is 0.293. Each transform is stable on
its own, but the segment boundaries depend on the transform. The segments are a
transform-specific partition, not an intrinsic one.

## 3. k (E2 rule 2)

Pre-registered rule: business band 4..6 (campaign playbook); smallest segment at least 3% of customers;
mean stability ARI at least 0.80; among survivors take the largest silhouette (ties: lower Davies-Bouldin).
Silhouette is compared only within the chosen transform (quantile_normal space).

| k | Silhouette (quantile_normal space, coverage 100%) | Davies-Bouldin | Min segment share | Stability mean ARI | Feasible |
|---:|---:|---:|---:|---:|:---:|
| 2 | 0.7361 | 0.3761 | 34.64% | 1.0000 | no (band) |
| 3 | 0.5079 | 0.7811 | 25.16% | 0.9965 | no (band) |
| **4** | **0.3782** | 1.0252 | 17.04% | 0.9897 | **yes, chosen** |
| 5 | 0.3251 | 1.0946 | 17.29% | 0.9371 | yes |
| 6 | 0.3288 | 1.0254 | 12.62% | 0.9686 | yes |
| 7 | 0.3163 | 0.9983 | 9.71% | 0.9635 | no (band) |

Disclosure: the silhouette maximum over all k is **k=2 (0.736)**. It is outside the
pre-declared 4–6 band, which exists so that the output has actionable segments. I did
not choose k=2. Within the band, k=4 has the largest silhouette.

Stability at the chosen k (`reports/stability.csv`): refit ARI mean 0.9897 (min 0.9848,
max 0.9950) over 5 refits on 80% subsamples; seed ARI mean 0.9943 over 4 seed pairs.

Decision: **k = 4**.

## 4. Features (E6)

Pre-registered rule: adopt tenure, average basket and orders per month only if the backtest
separation improves by at least 2.0 pp and stability holds at 0.80 or above.
Source: `reports/feature_ablation.csv`.

| Feature set | Stability ARI | Backtest separation (pp) |
|---|---:|---:|
| RFM core | 0.9897 | 48.40 |
| RFM + tenure + basket + orders/month | 0.9660 | 47.47 |

Decision: **RFM core only**. The extras lower the separation by 0.93 pp, so the rule
does not adopt them.

## 5. Algorithms (E4): K-Means ships

Source: `reports/algorithm_comparison.csv`, `reports/algorithm_agreement.csv`, `reports/dbscan_eps_scan.csv`.

| Algorithm | Clusters | Coverage | Silhouette (assigned) | ARI vs K-Means | Verdict |
|---|---:|---:|---:|---:|---|
| K-Means (k=4) | 4 | 100% | 0.3782 | 1.000 | **ship** |
| GMM (k=4) | 4 | 100% | 0.3533 | 0.471 | no-ship (ARI below 0.80) |
| Ward agglomerative (k=4) | 4 | 100% | 0.3307 | 0.661 | no-ship (ARI below 0.80) |
| DBSCAN (eps=0.4554, min_samples=10) | 2 | 98.06% | 0.7443 | 0.487 | no-ship (ARI below 0.80) |

DBSCAN eps was set at the knee of the sorted 10-distance curve (`reports/figures/dbscan_kdistance.png`).
Its silhouette (0.7443, k=2 clusters, 98.06% coverage) is not comparable with the
K-Means silhouette of 0.3782 at k=4. Metrics are computed on assigned points only, and
coverage is reported with them. At eps=0.4554 DBSCAN finds two clusters that cover 98% of
customers, so it does not produce the 4-6 actionable segments the business band requires.

## 6. Sensitivity (E3, E5)

- Recency weight 0.5 (quantile_normal, k=4): stability ARI mean 0.787, min 0.488. The
  segmentation is **sensitive to the recency weight**. Equal weights are a choice made
  because no weight was justified by the data, not a finding.
- Recency weight 2.0: stability mean 0.9865, min 0.9793. Its ARI to the chosen labels is 0.655.
- Note: K-Means is invariant to a common scale factor, so "recency 2" is identical to
  "frequency and monetary 0.5". Only the two rows above are distinct.

## 7. Monetary and naming outputs

- Final segments (`reports/experiment_summary.json`, `reports/segment_profiles_preview.csv`):
  - Champions: 1,088 customers (25.16%), 74.86% of net revenue, median recency 10.4 days, median frequency 7, median monetary 2,728.70.
  - Cluster A (lapsed, frequent, high-value): 1,739 customers (40.21%), 18.65% of net revenue, median frequency 3, median monetary 686.63.
  - Lost / Hibernating: 737 customers (17.04%), 100% one-time buyers, median recency 262.3 days.
  - Cluster B (lapsed, infrequent, low-value): 761 customers (17.60%), 100% one-time buyers, median monetary 308.94.
- Naming rule (`reports/naming_audit.csv`): the legacy rule names by mean monetary rank alone. It
  gives "At Risk" to Cluster B, where 100% of members are one-time buyers. The all-dimensions
  rule does not assign "At Risk" to it. Clusters A and B get neutral names because no
  archetype fits, as R4 requires.
- High-value one-time buyers (`reports/whale_examples.csv`): the top ten one-time buyers by
  Monetary are not isolated by k=4. Nine sit in Cluster B and one in Lost / Hibernating.
  None is named Champions. The "High-Value One-Off Buyers" archetype does not match any cluster.

## 8. Temporal backtest (E8, R8)

Source: `reports/backtest.csv`, `reports/backtest_migration.csv`, `reports/figures/backtest_repurchase.png`.
T0 = 2011-07-01 (about 60% of the window). Segments are built with pre-T0 data only, using the same
code path as production. Outcomes are taken from transactions on or after T0.
The overall customer-weighted repurchase rate is 67.12%.

| T0 segment | Customers | Repurchase rate after T0 | Name check |
|---|---:|---:|---|
| Champions | 639 | 94.05% | above overall: consistent |
| Loyal Customers | 956 | 73.22% | above overall: consistent |
| Cluster A (recent, infrequent, low-value at T0) | 584 | 55.99% | no expectation |
| Lost / Hibernating | 771 | 45.65% | below overall: consistent |

Separation between the best and worst segment: 48.40 pp. The rate in the lowest group is
still 45.65%, so "Lost" describes a recency state at T0, not permanent churn. No name was
contradicted by the future in the relative sense the check tests, so no rename was made.

The T0 segment names are derived at T0 by the same rule. The T0 names are not identical
to the production names, because the T0 population and recency values differ. The backtest
tests the frozen T0 rule, not the production names.

Rule baseline (E7, `reports/rfm_baseline_comparison.csv`): classic quintile-sum RFM rules
give a separation of 45.19 pp on the same T0 customers, and their ARI against K-Means is 0.504.

## 9. Decision summary

- `chosen_k: 4`, `transform: quantile_normal`, `features: [recency_days, frequency, monetary]`, `monetary_policy: net`, `rule_version: "1"`.
- The config fields `clustering.k` and `transform` are set to these values in `config/default.yaml`.
