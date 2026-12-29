"""Experiment runner for E1-E10. Writes every table and figure from code.

The transform and k are chosen by the pre-registered rules in config/default.yaml:

1. Transform: highest mean stability ARI at k in ``decision.transform_stability_ks``;
   ties go to the lower mean absolute skewness.
2. k: among k in [business_k_min, business_k_max] whose smallest segment has at least
   ``min_segment_share`` of customers and whose mean stability ARI reaches
   ``stability_min_ari``, take the largest silhouette (ties: lower Davies-Bouldin).
3. Features: extras are adopted only if the backtest repurchase separation improves by
   at least ``feature_adoption_min_separation_gain_pp`` and stability still holds.

The runner does not write the decision log. A person writes it from these outputs,
and the train CLI checks that it matches the config.
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.metrics import adjusted_rand_score

from customer_segmentation import plots
from customer_segmentation.baseline import classic_score_segments, legacy_names_by_monetary_rank, legacy_repo_rfm
from customer_segmentation.cleaning import CleaningPolicy, clean_transactions
from customer_segmentation.clustering import (
    fit_agglomerative,
    fit_dbscan,
    fit_gmm,
    fit_kmeans,
    kdistance_curve,
    knee_eps,
)
from customer_segmentation.preprocessing import TRANSFORM_NAMES, RFMTransform, skewness_report
from customer_segmentation.rfm import build_rfm, resolve_snapshot
from customer_segmentation.schema import check_contract, read_raw, standardize
from customer_segmentation.segments import (
    ARCHETYPE_LABELS,
    name_clusters,
    population_thresholds,
    profile_segments,
    violation_counts,
)
from customer_segmentation.utils import git_sha, library_versions, sha256_file, timer, write_json
from customer_segmentation.validation import (
    agreement,
    future_outcomes,
    internal_metrics,
    refit_stability,
    repurchase_separation_pp,
    seed_stability,
    temporal_backtest,
)

CORE_FEATURES = ("recency_days", "frequency", "monetary")
EXTRA_FEATURES = ("tenure_days", "avg_basket", "orders_per_month")


def _mean_abs_skew_matrix(matrix: np.ndarray) -> float:
    return float(np.mean([abs(float(skew(matrix[:, j], bias=False))) for j in range(matrix.shape[1])]))


def _weights(cfg: dict[str, Any], features: tuple[str, ...]) -> dict[str, float]:
    return {name: float(cfg["weights"].get(name, 1.0)) for name in features}


def _stability(features_matrix: np.ndarray, k: int, reference: np.ndarray, cfg: dict[str, Any], seed: int) -> list[float]:
    val = cfg["validation"]
    return refit_stability(
        features_matrix,
        k,
        reference,
        seed=seed,
        n_refits=int(val["stability_refits"]),
        fraction=float(val["stability_subsample_fraction"]),
        n_init=int(cfg["clustering"]["n_init"]),
    )


def run_experiments(cfg: dict[str, Any], reports_dir: str | Path, figures_dir: str | Path) -> dict[str, Any]:
    reports = Path(reports_dir)
    figures = Path(figures_dir)
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["project"]["seed"])
    n_init = int(cfg["clustering"]["n_init"])
    timings: dict[str, float] = {}
    decision: dict[str, Any] = {"rule_version": "1", "seed": seed}

    raw_path = cfg["data"]["raw_path"]
    with timer(timings, "E0_load_standardize_contract"):
        raw = read_raw(raw_path, csv_encoding=cfg["data"]["csv_encoding"])
        frame = standardize(raw, cfg["data"]["schema_profile"])
        contract = check_contract(frame, cfg["data"]["expected_rows"])
        del raw

    with timer(timings, "E0_cleaning_and_rfm"):
        policy = CleaningPolicy.from_config(cfg["cleaning"])
        cleaned = clean_transactions(frame, policy)
        cleaned.audit.to_csv(reports / "cleaning_audit.csv", index=False)
        snapshot = resolve_snapshot(cleaned.clean, cfg["rfm"]["snapshot"], cfg["rfm"]["snapshot_offset_days"])
        rfm, exclusions = build_rfm(cleaned.clean, snapshot, cfg["rfm"]["monetary_policy"])

    features = CORE_FEATURES
    weights = _weights(cfg, features)
    val_cfg = cfg["validation"]
    ks = [int(k) for k in cfg["clustering"]["k_scan"]]
    t0 = pd.Timestamp(cfg["backtest"]["t0"])
    t1 = pd.Timestamp(cfg["backtest"]["t1"])
    naming = cfg["naming"]
    dec = cfg["decision"]

    # E2: k scan for each transform, with stability at every k.
    scan_rows: list[dict[str, Any]] = []
    matrices: dict[str, np.ndarray] = {}
    with timer(timings, "E2_k_scan_and_stability"):
        for method in TRANSFORM_NAMES:
            transform = RFMTransform(method, features=features, weights=weights, random_state=seed)
            matrix = transform.fit_transform(rfm)
            matrices[method] = matrix
            for k in ks:
                model = fit_kmeans(matrix, k, seed, n_init=n_init)
                labels = model.labels_
                metrics = internal_metrics(matrix, labels)
                sizes = np.bincount(labels, minlength=k) / len(labels)
                stab = _stability(matrix, k, labels, cfg, seed)
                scan_rows.append(
                    {
                        "transform": method,
                        "k": k,
                        "inertia": round(float(model.inertia_), 2),
                        "silhouette": round(metrics["silhouette_assigned"], 4),
                        "davies_bouldin": round(metrics["davies_bouldin_assigned"], 4),
                        "calinski_harabasz": round(metrics["calinski_harabasz_assigned"], 2),
                        "min_segment_share_pct": round(100 * float(sizes.min()), 2),
                        "max_segment_share_pct": round(100 * float(sizes.max()), 2),
                        "stability_mean_ari": round(float(np.mean(stab)), 4),
                        "stability_min_ari": round(float(np.min(stab)), 4),
                        "stability_max_ari": round(float(np.max(stab)), 4),
                        "business_feasible": bool(dec["business_k_min"] <= k <= dec["business_k_max"]),
                        "min_share_ok": bool(sizes.min() >= dec["min_segment_share"]),
                        "stability_ok": bool(np.mean(stab) >= dec["stability_min_ari"]),
                    }
                )
    scan = pd.DataFrame(scan_rows)
    scan.to_csv(reports / "k_scan.csv", index=False)
    plots.kscan(scan, figures / "kscan.png")

    # Rule 1: transform by stability over the configured ks; ties by lower skew.
    stab_ks = [int(k) for k in dec["transform_stability_ks"]]
    transform_scores = {}
    for method in TRANSFORM_NAMES:
        subset = scan[(scan["transform"] == method) & (scan["k"].isin(stab_ks))]
        transform_scores[method] = {
            "mean_stability_ari": round(float(subset["stability_mean_ari"].mean()), 4),
            "mean_abs_skew": round(_mean_abs_skew_matrix(matrices[method]), 4),
        }
    chosen_transform = max(
        TRANSFORM_NAMES,
        key=lambda m: (transform_scores[m]["mean_stability_ari"], -transform_scores[m]["mean_abs_skew"]),
    )
    decision["transform_scores"] = transform_scores
    decision["transform"] = chosen_transform

    # Rule 2: k by feasibility, stability and silhouette, inside the chosen transform.
    candidates = scan[(scan["transform"] == chosen_transform) & scan["business_feasible"] & scan["min_share_ok"] & scan["stability_ok"]]
    decision["feasible_k"] = [int(k) for k in candidates["k"]]
    if candidates.empty:
        decision["chosen_k"] = None
        decision["k_rule_outcome"] = "no feasible k; a human decision is required"
    else:
        best = candidates.sort_values(["silhouette", "davies_bouldin"], ascending=[False, True]).iloc[0]
        decision["chosen_k"] = int(best["k"])
        metric_winner = scan[scan["transform"] == chosen_transform].sort_values("silhouette", ascending=False).iloc[0]
        decision["silhouette_argmax_k_all_k"] = int(metric_winner["k"])
        decision["k_rule_outcome"] = "chosen by the pre-registered feasibility rule"
    chosen_k = decision["chosen_k"]
    if chosen_k is None:
        write_json(reports / "decision_rules_output.json", decision)
        raise RuntimeError("no k satisfies the pre-registered rule; stop and write a manual override")

    X = matrices[chosen_transform]
    reference_model = fit_kmeans(X, chosen_k, seed, n_init=n_init)
    labels_ref = reference_model.labels_

    # E1: cleaning-policy and monetary-policy ablation, same transform and k for every variant.
    # Net monetary is the default; gross is adopted only if its backtest separation is higher.
    with timer(timings, "E1_cleaning_ablation"):
        legacy_rfm, legacy_info = legacy_repo_rfm(frame)
        no_nonproduct = CleaningPolicy(
            exact_duplicates=policy.exact_duplicates,
            non_positive_price=policy.non_positive_price,
            returns=policy.returns,
        )
        cleaned_no_np = clean_transactions(frame, no_nonproduct)
        rfm_no_np, _ = build_rfm(cleaned_no_np.clean, snapshot, "net")
        rfm_gross, _ = build_rfm(cleaned.clean, snapshot, "gross")
        e1_sets = [
            ("legacy_repo_deletions", legacy_rfm, None, None),
            ("net_no_nonproduct_exclusion", rfm_no_np, cleaned_no_np.clean, "net"),
            ("net_plus_nonproduct_exclusion (default)", rfm, cleaned.clean, "net"),
            ("gross_plus_nonproduct_exclusion", rfm_gross, cleaned.clean, "gross"),
        ]
        e1_rows = []
        reference_labels = None
        for label, table, clean_df, mpolicy in e1_sets:
            transform = RFMTransform(chosen_transform, features=features, weights=weights, random_state=seed)
            matrix = transform.fit_transform(table)
            labels = fit_kmeans(matrix, chosen_k, seed, n_init=n_init).labels_
            labels_series = pd.Series(labels, index=table["customer_id"].astype(str).to_numpy())
            if reference_labels is None:
                reference_labels = labels_series
            common = reference_labels.index.intersection(labels_series.index)
            if clean_df is not None:
                bt = temporal_backtest(
                    clean_df,
                    t0=t0,
                    t1=t1,
                    transform_method=chosen_transform,
                    features=features,
                    weights=weights,
                    k=chosen_k,
                    seed=seed,
                    n_init=n_init,
                    naming=naming,
                    monetary_policy=mpolicy,
                )
                separation = repurchase_separation_pp(bt.table)
            else:
                separation = None
            e1_rows.append(
                {
                    "policy": label,
                    "customers": int(len(table)),
                    "total_monetary": round(float(table["monetary"].sum()), 2),
                    "monetary_median": round(float(table["monetary"].median()), 2),
                    "recency_median_days": round(float(table["recency_days"].median()), 2),
                    "pct_frequency_eq_1": round(100 * float((table["frequency"] == 1).mean()), 2),
                    "ari_vs_default_labels_common_customers": round(
                        float(adjusted_rand_score(reference_labels.loc[common], labels_series.loc[common])), 4
                    ),
                    "common_customers": int(len(common)),
                    "backtest_repurchase_separation_pp": separation,
                }
            )
        e1 = pd.DataFrame(e1_rows)
        e1.to_csv(reports / "cleaning_policy_ablation.csv", index=False)
        net_sep = float(e1.loc[e1["policy"] == "net_plus_nonproduct_exclusion (default)", "backtest_repurchase_separation_pp"].iloc[0])
        gross_sep = float(e1.loc[e1["policy"] == "gross_plus_nonproduct_exclusion", "backtest_repurchase_separation_pp"].iloc[0])
        monetary_policy_final = "gross" if gross_sep > net_sep else "net"
        decision["monetary_policy"] = {"chosen": monetary_policy_final, "net_separation_pp": net_sep, "gross_separation_pp": gross_sep}

    # E3: transform ablation at the chosen k, plus weight sensitivity for the chosen transform.
    with timer(timings, "E3_transform_and_weights"):
        e3_rows = []
        variants = [(m, weights) for m in TRANSFORM_NAMES]
        variants += [
            (chosen_transform, {**weights, "recency_days": 0.5}),
            (chosen_transform, {**weights, "recency_days": 2.0}),
        ]
        for method, w in variants:
            transform = RFMTransform(method, features=features, weights=w, random_state=seed)
            matrix = transform.fit_transform(rfm)
            model = fit_kmeans(matrix, chosen_k, seed, n_init=n_init)
            labels = model.labels_
            stab = _stability(matrix, chosen_k, labels, cfg, seed)
            backtest = temporal_backtest(
                cleaned.clean,
                t0=t0,
                t1=t1,
                transform_method=method,
                features=features,
                weights=w,
                k=chosen_k,
                seed=seed,
                n_init=n_init,
                naming=naming,
                monetary_policy=cfg["rfm"]["monetary_policy"],
            )
            e3_rows.append(
                {
                    "transform": method,
                    "weights": ",".join(f"{name}={w[name]:g}" for name in features),
                    "role": "chosen transform"
                    if method == chosen_transform and w == weights
                    else ("weight sensitivity" if method == chosen_transform else "transform candidate"),
                    "mean_abs_skew_transformed": round(_mean_abs_skew_matrix(matrix), 4),
                    "stability_mean_ari": round(float(np.mean(stab)), 4),
                    "stability_min_ari": round(float(np.min(stab)), 4),
                    "backtest_repurchase_separation_pp": repurchase_separation_pp(backtest.table),
                    "ari_vs_chosen_labels": round(float(adjusted_rand_score(labels_ref, labels)), 4),
                    "silhouette_same_space_only": round(internal_metrics(matrix, labels)["silhouette_assigned"], 4),
                    "silhouette_note": "not comparable across transforms; reported within-space only",
                }
            )
        e3 = pd.DataFrame(e3_rows)
        e3.to_csv(reports / "transform_ablation.csv", index=False)
        skew_table = skewness_report(rfm, features, TRANSFORM_NAMES)
        skew_table.to_csv(reports / "skewness_before_after.csv", index=False)
        plots.skew_before_after(skew_table, figures / "skewness_before_after.png")

    # E4: algorithm comparison at the chosen transform and k, with DBSCAN justified by its k-distance curve.
    with timer(timings, "E4_algorithms"):
        min_samples = int(cfg["clustering"]["dbscan_min_samples"])
        curve = kdistance_curve(X, min_samples)
        eps = knee_eps(curve)
        plots.dbscan_kdistance(curve, eps, min_samples, figures / "dbscan_kdistance.png")
        algorithms = {
            "kmeans": labels_ref,
            "gmm": fit_gmm(X, chosen_k, seed).predict(X),
            "agglomerative_ward": fit_agglomerative(X, chosen_k),
            "dbscan": fit_dbscan(X, eps, min_samples),
        }
        agree_rows = []
        names_list = list(algorithms)
        for a in names_list:
            for b in names_list:
                if a < b:
                    scores = agreement(algorithms[a], algorithms[b])
                    agree_rows.append({"algorithm_a": a, "algorithm_b": b, **scores})
        pd.DataFrame(agree_rows).to_csv(reports / "algorithm_agreement.csv", index=False)
        e4_rows = []
        for name, labels in algorithms.items():
            metrics = internal_metrics(X, labels)
            vs_km = agreement(labels_ref, labels)
            if name == "kmeans":
                verdict = "ship (final model)"
            elif name == "dbscan":
                ok = metrics["coverage"] >= 0.95 and vs_km["ari"] >= 0.8
                verdict = "ship as secondary check" if ok else "no-ship: coverage below 95% or ARI below 0.80 vs K-Means"
            else:
                verdict = "agreement check only" if vs_km["ari"] >= 0.8 else "no-ship: ARI below 0.80 vs K-Means"
            e4_rows.append(
                {
                    "algorithm": name,
                    "n_clusters": metrics["n_clusters"],
                    "coverage": metrics["coverage"],
                    "noise_share": metrics["noise_share"],
                    "silhouette_assigned": round(metrics["silhouette_assigned"], 4),
                    "davies_bouldin_assigned": round(metrics["davies_bouldin_assigned"], 4),
                    "calinski_harabasz_assigned": round(metrics["calinski_harabasz_assigned"], 2),
                    "ari_vs_kmeans": vs_km["ari"],
                    "nmi_vs_kmeans": vs_km["nmi"],
                    "verdict": verdict,
                }
            )
        pd.DataFrame(e4_rows).to_csv(reports / "algorithm_comparison.csv", index=False)
        eps_rows = []
        for grid_eps in cfg["clustering"]["dbscan_eps_grid"]:
            labels = fit_dbscan(X, float(grid_eps), min_samples)
            metrics = internal_metrics(X, labels)
            eps_rows.append(
                {
                    "eps": float(grid_eps),
                    "n_clusters": metrics["n_clusters"],
                    "coverage": metrics["coverage"],
                    "silhouette_assigned": round(metrics["silhouette_assigned"], 4),
                    "davies_bouldin_assigned": round(metrics["davies_bouldin_assigned"], 4),
                }
            )
        eps_rows.append(
            {
                "eps": round(eps, 4),
                "n_clusters": int(internal_metrics(X, algorithms["dbscan"])["n_clusters"]),
                "coverage": internal_metrics(X, algorithms["dbscan"])["coverage"],
                "silhouette_assigned": round(internal_metrics(X, algorithms["dbscan"])["silhouette_assigned"], 4),
                "davies_bouldin_assigned": round(internal_metrics(X, algorithms["dbscan"])["davies_bouldin_assigned"], 4),
            }
        )
        pd.DataFrame(eps_rows).to_csv(reports / "dbscan_eps_scan.csv", index=False)

    # E5: stability at the chosen k and at k=2, k=3.
    with timer(timings, "E5_stability"):
        e5_rows = []
        for k in sorted({chosen_k, 2, 3}):
            labels = fit_kmeans(X, k, seed, n_init=n_init).labels_
            refit = _stability(X, k, labels, cfg, seed)
            seeds = [int(s) for s in val_cfg["seed_check_seeds"]]
            seed_scores = seed_stability(X, k, seeds, n_init=n_init)
            e5_rows.append(
                {
                    "k": k,
                    "role": "chosen" if k == chosen_k else "reference",
                    "refit_ari_mean": round(float(np.mean(refit)), 4),
                    "refit_ari_min": round(float(np.min(refit)), 4),
                    "refit_ari_max": round(float(np.max(refit)), 4),
                    "seed_ari_mean": round(float(np.mean(seed_scores)), 4),
                    "seed_ari_min": round(float(np.min(seed_scores)), 4),
                    "seeds_compared": len(seeds) - 1,
                }
            )
        pd.DataFrame(e5_rows).to_csv(reports / "stability.csv", index=False)

    # E6: RFM core versus core plus tenure, basket and orders per month.
    with timer(timings, "E6_feature_ablation"):
        e6_rows = []
        base_labels = None
        for label, feats in [("rfm_core", CORE_FEATURES), ("rfm_plus_tenure_basket_opm", CORE_FEATURES + EXTRA_FEATURES)]:
            w = {name: float(cfg["weights"].get(name, 1.0)) for name in feats}
            matrix = RFMTransform(chosen_transform, features=feats, weights=w, random_state=seed).fit_transform(rfm)
            labels = fit_kmeans(matrix, chosen_k, seed, n_init=n_init).labels_
            if base_labels is None:
                base_labels = labels
            stab = _stability(matrix, chosen_k, labels, cfg, seed)
            backtest = temporal_backtest(
                cleaned.clean,
                t0=t0,
                t1=t1,
                transform_method=chosen_transform,
                features=feats,
                weights=w,
                k=chosen_k,
                seed=seed,
                n_init=n_init,
                naming=naming,
                monetary_policy=cfg["rfm"]["monetary_policy"],
            )
            e6_rows.append(
                {
                    "feature_set": label,
                    "features": ",".join(feats),
                    "stability_mean_ari": round(float(np.mean(stab)), 4),
                    "backtest_repurchase_separation_pp": repurchase_separation_pp(backtest.table),
                    "ari_vs_rfm_core": round(float(adjusted_rand_score(base_labels, labels)), 4),
                    "distinct_names": int(backtest.table["segment"].nunique()),
                }
            )
        e6 = pd.DataFrame(e6_rows)
        core_sep = float(e6.loc[e6["feature_set"] == "rfm_core", "backtest_repurchase_separation_pp"].iloc[0])
        extra_row = e6.loc[e6["feature_set"] == "rfm_plus_tenure_basket_opm"].iloc[0]
        gain = float(extra_row["backtest_repurchase_separation_pp"]) - core_sep
        adopt = bool(gain >= dec["feature_adoption_min_separation_gain_pp"] and extra_row["stability_mean_ari"] >= dec["stability_min_ari"])
        e6.to_csv(reports / "feature_ablation.csv", index=False)
        decision["feature_adoption"] = {"adopt_extras": adopt, "separation_gain_pp": round(gain, 2)}
        decision["features"] = list(CORE_FEATURES + EXTRA_FEATURES) if adopt else list(CORE_FEATURES)

    final_features = tuple(decision["features"])
    final_weights = {name: float(cfg["weights"].get(name, 1.0)) for name in final_features}
    final_matrix = RFMTransform(chosen_transform, features=final_features, weights=final_weights, random_state=seed).fit_transform(rfm)
    final_labels = fit_kmeans(final_matrix, chosen_k, seed, n_init=n_init).labels_

    # E8: temporal backtest with the final features (the frozen T0 model is the one shipped).
    with timer(timings, "E8_backtest"):
        backtest = temporal_backtest(
            cleaned.clean,
            t0=t0,
            t1=t1,
            transform_method=chosen_transform,
            features=final_features,
            weights=final_weights,
            k=chosen_k,
            seed=seed,
            n_init=n_init,
            naming=naming,
            monetary_policy=cfg["rfm"]["monetary_policy"],
        )
        table = backtest.table.copy()
        weights_n = table["n_customers_t0"].to_numpy(dtype=float)
        overall = float(np.average(table["repurchase_rate_pct"].to_numpy(dtype=float), weights=weights_n))
        expectation = {
            "Champions": "above median",
            "Loyal Customers": "above median",
            "At Risk": "below median",
            "Lost / Hibernating": "below median",
        }
        table["overall_repurchase_rate_pct_customer_weighted"] = round(overall, 2)
        checks = []
        for _, row in table.iterrows():
            expected = expectation.get(row["segment"], "no expectation")
            if expected == "above median":
                consistent = bool(row["repurchase_rate_pct"] > overall)
            elif expected == "below median":
                consistent = bool(row["repurchase_rate_pct"] < overall)
            else:
                consistent = True
            checks.append({"name_expectation": expected, "name_consistent_with_future": consistent})
        table = pd.concat([table, pd.DataFrame(checks)], axis=1)
        table.to_csv(reports / "backtest.csv", index=False)
        backtest.migration.to_csv(reports / "backtest_migration.csv")
        plots.backtest_bars(backtest.table, figures / "backtest_repurchase.png")
        plots.migration_heatmap(backtest.migration, figures / "migration_heatmap.png")
        decision["backtest"] = {
            "t0": str(t0.date()),
            "t1": str(t1.date()),
            "repurchase_separation_pp": repurchase_separation_pp(backtest.table),
        }

    # E7: classic RFM scoring rules versus clustering, on the same customers and the same backtest.
    with timer(timings, "E7_rule_baseline"):
        rules_full = pd.Series(classic_score_segments(rfm).to_numpy(), index=rfm["customer_id"].astype(str).to_numpy())
        kmeans_full = pd.Series(final_labels, index=rfm["customer_id"].astype(str).to_numpy())
        rfm_t0, _ = build_rfm(cleaned.clean, t0, cfg["rfm"]["monetary_policy"])
        rules_t0 = pd.Series(classic_score_segments(rfm_t0).to_numpy(), index=rfm_t0["customer_id"].astype(str).to_numpy())
        outcome_t0 = future_outcomes(cleaned.clean, rfm_t0["customer_id"], t0)
        outcome_t0["segment"] = rules_t0.to_numpy()
        rule_table = outcome_t0.groupby("segment")["repurchased"].mean().mul(100).round(2)
        e7 = pd.DataFrame(
            [
                {
                    "method": "kmeans (chosen)",
                    "n_segments": int(len(set(final_labels))),
                    "ari_vs_kmeans": 1.0,
                    "backtest_repurchase_separation_pp": repurchase_separation_pp(backtest.table),
                    "backtest_best_segment_pct": round(float(backtest.table["repurchase_rate_pct"].max()), 2),
                    "backtest_worst_segment_pct": round(float(backtest.table["repurchase_rate_pct"].min()), 2),
                },
                {
                    "method": "rfm quintile-sum rules",
                    "n_segments": int(rules_full.nunique()),
                    "ari_vs_kmeans": round(float(adjusted_rand_score(kmeans_full.loc[rules_full.index], rules_full)), 4),
                    "backtest_repurchase_separation_pp": round(float(rule_table.max() - rule_table.min()), 2),
                    "backtest_best_segment_pct": round(float(rule_table.max()), 2),
                    "backtest_worst_segment_pct": round(float(rule_table.min()), 2),
                },
            ]
        )
        e7.to_csv(reports / "rfm_baseline_comparison.csv", index=False)

    # Profiles, naming, and E9 naming audit on the final model.
    thresholds = population_thresholds(rfm, naming)
    profile = profile_segments(rfm, final_labels)
    names = name_clusters(profile, thresholds)
    with timer(timings, "E9_naming_audit"):
        legacy_names = legacy_names_by_monetary_rank(profile)
        capped = rfm.copy()
        lower, upper = capped["monetary"].quantile(0.01), capped["monetary"].quantile(0.99)
        capped["monetary_capped"] = capped["monetary"].clip(lower, upper)
        capped_profile = profile.copy()
        capped_means = capped.assign(cluster_id=final_labels).groupby("cluster_id")["monetary_capped"].mean()
        capped_profile["monetary_mean"] = capped_profile["cluster_id"].map(capped_means)
        legacy_capped_names = legacy_names_by_monetary_rank(capped_profile)
        audit_rows = []
        for scheme, mapping in [
            ("legacy_monetary_rank_actual_means", legacy_names),
            ("legacy_monetary_rank_capped_means (repository)", legacy_capped_names),
            ("rule_based_all_dimensions (final)", names),
        ]:
            audit = violation_counts(profile, mapping)
            for _, row in profile.iterrows():
                cid = int(row["cluster_id"])
                audit_rows.append(
                    {
                        "scheme": scheme,
                        "cluster_id": cid,
                        "name": mapping[cid],
                        "n_customers": int(row["n_customers"]),
                        "pct_frequency_eq_1": row["pct_frequency_eq_1"],
                        "pct_recency_gt_180": row["pct_recency_gt_180"],
                        "monetary_median": row["monetary_median"],
                        "champion_whale_violation": bool(mapping[cid] == ARCHETYPE_LABELS["champions"] and row["pct_frequency_eq_1"] > 0),
                    }
                )
            audit_rows.append(
                {
                    "scheme": scheme,
                    "cluster_id": -1,
                    "name": "SUMMARY",
                    "n_customers": audit["champions_members"],
                    **{k: v for k, v in audit.items() if k != "champions_members"},
                }
            )
        pd.DataFrame(audit_rows).to_csv(reports / "naming_audit.csv", index=False)
        whales = rfm.assign(cluster_id=final_labels)
        whales = whales.loc[whales["frequency"] == 1].nlargest(10, "monetary")
        whales = whales.assign(
            segment_rule=whales["cluster_id"].map(names),
            segment_legacy_monetary_rank=whales["cluster_id"].map(legacy_names),
        )[["customer_id", "recency_days", "frequency", "monetary", "segment_rule", "segment_legacy_monetary_rank"]]
        whales.to_csv(reports / "whale_examples.csv", index=False)

    profile_out = profile.assign(segment=profile["cluster_id"].map(names))
    profile_out = profile_out[["cluster_id", "segment"] + [c for c in profile_out.columns if c not in ("cluster_id", "segment")]]
    profile_out.to_csv(reports / "segment_profiles.csv", index=False)
    plots.share_customers_vs_revenue(profile, names, figures / "segment_share_vs_revenue.png")
    plots.pca_segments(final_matrix, np.array([names[int(c)] for c in final_labels]), figures / "pca_segments.png")

    runtime = {
        "stages_seconds": timings,
        "total_seconds": round(sum(timings.values()), 3),
        "hardware": {
            "cpu": _cpu_model(),
            "logical_cpus": os.cpu_count(),
            "memory_total_mb": _memory_mb(),
            "platform": platform.platform(),
        },
    }
    pd.DataFrame([{"stage": s, "seconds": v} for s, v in timings.items()]).to_csv(reports / "runtime.csv", index=False)
    write_json(reports / "hardware.json", runtime["hardware"])

    summary = {
        "contract": contract,
        "funnel": cleaned.funnel,
        "snapshot": str(snapshot),
        "exclusions": exclusions,
        "legacy": legacy_info,
        "chosen_transform": chosen_transform,
        "chosen_k": chosen_k,
        "final_features": list(final_features),
        "raw_sha256": sha256_file(raw_path),
        "git_sha": git_sha(),
        "library_versions": library_versions(),
        "eps_knee": round(eps, 4),
        "names": {str(k): v for k, v in names.items()},
    }
    decision["summary_path"] = str(reports / "experiment_summary.json")
    write_json(reports / "decision_rules_output.json", decision)
    write_json(reports / "experiment_summary.json", summary)
    return {"decision": decision, "summary": summary, "timings": timings}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _memory_mb() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) // 1024
    except OSError:
        return None
    return None


def dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def main(argv: list[str] | None = None) -> int:
    import argparse

    from customer_segmentation.config import load_config

    parser = argparse.ArgumentParser(description="Run experiments E0-E9 and write reports/ and figures/.")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    result = run_experiments(cfg, cfg["paths"]["reports"], cfg["paths"]["figures"])
    print(json.dumps(result["decision"], indent=2, sort_keys=True, default=str))
    print(json.dumps({"timings": result["timings"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
