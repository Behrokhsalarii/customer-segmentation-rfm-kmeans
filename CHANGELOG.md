# Changelog

## 1.0.0 (unreleased)

- Rebuilt around an installable `src/customer_segmentation` package. Notebooks only orchestrate.
- Decision log (`reports/decision_log.md`): transform quantile_normal, k=4, RFM core features, net monetary. `train` refuses to run without a matching log.
- Experiment runner (`customer_segmentation.experiments`) for cleaning, transform, k, algorithm, stability, feature, baseline, backtest and naming audits. Writes `reports/*.csv` and figures.
- One joblib artifact (`artifacts/model.joblib`) and a `score` CLI that works from raw transactions. Scoring reproduces `reports/customer_segments.csv` byte for byte.
- Exports actual values; capped copies carry a `_capped` suffix.
- DBSCAN eps from a k-distance curve; metrics on non-noise points with coverage reported.
- Named tests: refusal, fresh-process fixture scoring, determinism, score reproduces CSV, cleaning and naming rules.
- Not done in this release: executed notebooks, report PDF, Streamlit app, and container validation (Docker unavailable).
