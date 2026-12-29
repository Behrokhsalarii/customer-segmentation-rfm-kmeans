# Customer Segmentation: RFM + K-Means on UCI Online Retail

**Data scope.** This is a segmentation of the 4,325 identified customers in the UCI *Online Retail* file (541,909 rows, 2010-12-01 to 2011-12-09, 38 countries). The file is dominated by UK trade customers: 91.43% of rows are UK (`reports/cleaning_audit.csv` and `reports/experiment_summary.json`). It is a wholesale-style customer base, not a consumer retail population, and the segments describe that base only. 24.9% of rows have no CustomerID and are excluded from customer-level results.

## Verdict

- **Final model:** K-Means, k = 4, quantile-normal transform, RFM core features, net monetary (returns subtracted). Chosen by a decision log that was written from the experiment outputs (`reports/decision_log.md`).
- **Segments are transform-specific.** The three transforms are each stable across refits, but they assign customers to different segments (label ARI 0.29–0.30 between transforms). Treat the segments as one defensible partition, not as the only one.
- **Not a causal result.** The temporal backtest measures how segments frozen at T0 behave afterwards. It does not estimate the effect of any campaign.
- **Container and notebook validation are not done.** Docker was unavailable in the build environment. No notebook is shipped in this release.

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-lock.txt && pip install -e .
python scripts/download_data.py                  # UCI archive, SHA-256 checked, to data/raw/
python -m customer_segmentation.experiments      # E0-E9: writes reports/*.csv and reports/figures/
python -m customer_segmentation.train            # refuses to run unless reports/decision_log.md matches the config
python -m customer_segmentation.score --input "data/raw/Online Retail.xlsx" --output reports/customer_segments.csv
pytest -q                                        # 14 named tests
```

The CLIs do not need Jupyter. The score CLI reads raw transactions in the column layout stored in the artifact's adapter (UCI, or the renamed layout; see `schema.py`) and writes one row per customer.

## Results

Each number below comes from the file named beside it.

**Chosen configuration** (`reports/decision_rules_output.json`, `reports/decision_log.md`)
- Transform quantile_normal: mean stability ARI 0.965 over k = 4, 5, 6, against 0.958 for cap_standard and 0.920 for log_robust (`reports/transform_ablation.csv`, `reports/k_scan.csv`). Mean absolute skew after transform 0.204, against 2.766 for cap_standard and 0.602 for log_robust (`reports/skewness_before_after.csv`).
- k = 4: silhouette 0.378 in quantile-normal space, coverage 100%, smallest segment 17.04% of customers (`reports/k_scan.csv`). The silhouette maximum over all k is at k = 2 (0.736), outside the pre-declared 4–6 band. The 4–6 band is in `config/default.yaml`, committed in `b0377cc` before the experiments were run.
- Stability at k = 4: refit ARI mean 0.990 (min 0.985) over 5 refits on 80% subsamples; seed ARI mean 0.994 (`reports/stability.csv`).
- Monetary: net. Gross gives a backtest separation of 47.98 pp against 48.40 pp for net (`reports/cleaning_policy_ablation.csv`).
- Features: RFM core. Adding tenure, basket and orders per month lowers the backtest separation by 0.93 pp (`reports/feature_ablation.csv`).

**Segments** (`reports/segment_profiles.csv`; actual values, mean and median)

| Segment | Customers | % customers | % net revenue | Median recency (days) | Median frequency | Median monetary |
|---|---:|---:|---:|---:|---:|---:|
| Champions | 1,088 | 25.16 | 74.86 | 10.4 | 7 | 2,728.70 |
| Cluster A: lapsed, frequent, high-value | 1,739 | 40.21 | 18.65 | 59.3 | 3 | 686.63 |
| Lost / Hibernating | 737 | 17.04 | 2.43 | 262.3 | 1 | 200.16 |
| Cluster B: lapsed, infrequent, low-value | 761 | 17.60 | 4.05 | 52.5 | 1 | 308.94 |

Clusters A and B get neutral names because no archetype fits them (rule R4). Lost / Hibernating and Cluster B are 100% one-time buyers (`pct_frequency_eq_1`).

**Temporal backtest** (`reports/backtest.csv`, T0 = 2011-07-01, T1 = 2011-10-01, pre-T0 data only)
- Repurchase after T0: Champions 94.05%, Loyal Customers 73.22%, Cluster A 55.99%, Lost / Hibernating 45.65%. Customer-weighted overall 67.12%.
- Separation between best and worst segment: 48.40 pp. Classic quintile-sum RFM rules give 45.19 pp on the same customers (`reports/rfm_baseline_comparison.csv`).
- "Lost / Hibernating" describes a recency state at T0, not permanent churn: 45.65% of its members purchased again after T0.

**Algorithm checks** (`reports/algorithm_comparison.csv`, `reports/algorithm_agreement.csv`)
- GMM (ARI 0.47 vs K-Means) and Ward agglomerative (ARI 0.66) do not agree closely enough to ship.
- DBSCAN at eps = 0.4554 (knee of the sorted 10-distance curve, `reports/figures/dbscan_kdistance.png`) finds two clusters with 98.06% coverage. Its silhouette (0.744) is computed on two clusters and is not comparable with the K-Means silhouette of 0.378. It is not shipped.

**Naming audit** (`reports/naming_audit.csv`). The legacy rule (rank by mean monetary) labels Cluster B "At Risk", although 100% of its members bought once. The all-dimensions rule does not.

**High-value one-time buyers** (`reports/whale_examples.csv`). The top ten one-time buyers are not isolated by k = 4. Nine sit in Cluster B and one in Lost / Hibernating. None is named Champions.

**Cleaning** (`reports/cleaning_audit.csv`): missing CustomerID 135,080 rows (24.93%); exact duplicates 5,225 rows (0.96%); non-positive price 40 rows; non-product stock codes 1,908 rows (0.35%); cancellation lines kept as negative revenue 8,506 rows. Final rows 399,656; 4,325 customers in the clustering universe.

**Runtime and hardware** (`reports/runtime.csv`, `reports/hardware.json`). The full experiment runner takes about 80 s in total, of which about 40 s is reading the xlsx. Hardware: 2 vCPU Intel Xeon 2.6 GHz, 2 GB RAM. The original review's runtime gate was written for 4 cores, so this environment cannot test it as stated.

## Data and licence

- Source: UCI Machine Learning Repository, dataset 352 *Online Retail* (Daqing Chen). DOI 10.24432/C5BW33. Licence CC BY 4.0. The intro paper per the UCI page is Chen, Sain & Guo (2012), *Journal of Database Marketing and Customer Strategy Management* 19(3).
- The file is not committed. `scripts/download_data.py` fetches it and checks SHA-256 (`43465a06…4676d` for the xlsx).
- **Hash-verified, but the UCI page says "Has Missing Values? No"**, which contradicts the 135,080 missing CustomerIDs in this file.

## Borrowed practice and own work

- *Borrowed:* RFM features and the quintile-sum RFM scoring baseline (the UCI page cites Chen et al. 2012 for RFM-based segmentation on this dataset); K-Means with k-means++; silhouette, Davies-Bouldin and Calinski-Harabasz scores; the sklearn transforms (quantile, robust scaler, standard scaler).
- *Own work:* the cleaning policy and its audit; the pre-registered decision rules and their mechanical application; the decision log with a refusal gate; the temporal backtest with pre-T0 data only; the rule-based naming over three dimensions; the single joblib artifact and the raw-data score CLI; the named tests.

## Limitations

- The segments depend on the transform and the recency weight. Recency weight 0.5 drops the stability minimum to 0.488 (`reports/transform_ablation.csv`). Equal weights were chosen because the data does not justify another weight.
- The data covers one year of a UK wholesale-style base. Results do not transfer to other retail populations without a new run.
- Scoring uses the snapshot rule (last transaction day + 1). Scoring a later file moves Recency for every customer, so refit before reading an old segment as current.
- The high-value one-time buyers are not isolated as a segment.
- Notebooks, the report PDF, the Streamlit app and Docker are not in this release. Dockerfile and docker-compose.yml are unvalidated.

## Layout

```
config/default.yaml                 pre-registered rules and the chosen k and transform
src/customer_segmentation/          package: schema, cleaning, rfm, preprocessing, clustering,
                                    validation, segments, baseline, experiments, train, score, plots
reports/                            CSV outputs, decision_log.md, figures/, customer_segments.csv
tests/                              named tests; tests/fixtures/ is a hand-built transaction fixture
scripts/download_data.py            UCI download with hash checks
```

## Licence

MIT (see `LICENSE`). The data is CC BY 4.0 and is not redistributed here.
