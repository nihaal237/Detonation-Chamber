"""Train and evaluate final binary models on SHA-matched static/dynamic features.

Run from repository root:
    python src/models/train_binary_final.py

Requires the outputs of prepare_dataset.py and build_dynamic_features.py.
Only sanitized features are loaded; no binaries or raw logs are executed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "final_dataset_validation"
STATIC_COLUMNS = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports", "entry_point",
    "average_section_entropy", "maximum_section_entropy", "minimum_section_entropy",
    "high_entropy_sections", "registry_api_count", "network_api_count", "process_api_count",
    "file_api_count", "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]
SEED = 42


def make_estimator(algorithm: str) -> Pipeline:
    if algorithm == "Random Forest":
        model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1,
                                       class_weight="balanced")
    else:
        model = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "reports" / "final_binary_comparison")
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    static_file = data_dir / "static_ready.csv"
    dynamic_file = data_dir / "dynamic_features_final.csv"
    schema_file = data_dir / "dynamic_feature_schema.json"
    for file in (static_file, dynamic_file, schema_file):
        if not file.is_file():
            raise SystemExit(f"Missing {file}. Run final dataset validation and dynamic feature extraction first.")

    s = pd.read_csv(static_file, dtype={"sha256": str})
    d = pd.read_csv(dynamic_file, dtype={"sha256": str})
    schema = json.loads(schema_file.read_text(encoding="utf-8"))
    dynamic_columns = schema["model_feature_columns"]
    assert len(STATIC_COLUMNS) == 17
    assert len(dynamic_columns) == 8
    if s.sha256.duplicated().any() or d.sha256.duplicated().any():
        raise SystemExit("Duplicate SHA-256 in feature tables: aborting to prevent data leakage.")
    required_s = ["sha256", "is_malware", "class_label", *STATIC_COLUMNS]
    required_d = ["sha256", "is_malware", "class_label", *dynamic_columns]
    for name, df, req in (("static", s, required_s), ("dynamic", d, required_d)):
        missing = set(req) - set(df.columns)
        if missing:
            raise SystemExit(f"{name} is missing columns: {sorted(missing)}")

    paired = s[required_s].merge(d[required_d], on="sha256", how="inner", validate="one_to_one",
                                     suffixes=("_static", "_dynamic"))
    if (paired.is_malware_static != paired.is_malware_dynamic).any():
        raise SystemExit("Contradictory malware labels for matched hashes.")
    if (paired.class_label_static != paired.class_label_dynamic).any():
        raise SystemExit("Contradictory category labels for matched hashes.")
    for col in STATIC_COLUMNS + dynamic_columns:
        paired[col] = pd.to_numeric(paired[col], errors="coerce")
        paired[col] = paired[col].replace([np.inf, -np.inf], np.nan)
    if paired[dynamic_columns].isna().any().any():
        raise SystemExit("Missing dynamic features: do not treat unavailable observations as zero.")
    if (paired[dynamic_columns] < 0).any().any():
        raise SystemExit("Log-count features must be nonnegative.")

    y = paired.is_malware_static.astype(int).to_numpy()
    if len(set(y)) != 2:
        raise SystemExit("Both benign and malware classes must be present.")
    train_idx, test_idx = train_test_split(np.arange(len(paired)), test_size=0.25,
                                           stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    output_dir.mkdir(parents=True, exist_ok=True)
    results, predictions = [], []
    feature_groups = {
        "static": STATIC_COLUMNS,
        "dynamic": dynamic_columns,
        "combined": STATIC_COLUMNS + dynamic_columns,
    }

    print("Detonation Chamber | FINAL paired binary detection (same holdout/CV folds)")
    print(f"Static records: {len(s)} | Dynamic records: {len(d)} | Paired records: {len(paired)}")
    print(f"Paired classes: benign {(y == 0).sum()}, malware {(y == 1).sum()}")
    print(f"Training: {len(train_idx)} | Held-out: {len(test_idx)}")
    print("Network event counts and status/label metadata are NOT model features.")
    for algorithm in ("Random Forest", "Gradient Boosting"):
        for group, features in feature_groups.items():
            X = paired[features].to_numpy(dtype=float)
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            pipeline = make_estimator(algorithm)
            # sklearn GB has no class_weight parameter; use balanced sample_weight.
            fit_params = ({"model__sample_weight": compute_sample_weight("balanced", y_train)}
                          if algorithm == "Gradient Boosting" else {})
            # Weighted CV, with weights computed within each fold, avoiding test-set dependence.
            cv_scores = []
            for cv_train, cv_val in cv.split(X_train, y_train):
                fold_model = make_estimator(algorithm)
                cv_params = ({"model__sample_weight": compute_sample_weight("balanced", y_train[cv_train])}
                             if algorithm == "Gradient Boosting" else {})
                fold_model.fit(X_train[cv_train], y_train[cv_train], **cv_params)
                fold_pred = fold_model.predict(X_train[cv_val])
                cv_scores.append(f1_score(y_train[cv_val], fold_pred, average="macro", zero_division=0))
            pipeline.fit(X_train, y_train, **fit_params)
            pred = pipeline.predict(X_test)
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            entry = {
                "model": algorithm, "feature_group": group,
                "n_total": int(len(paired)), "n_train": len(train_idx), "n_test": len(test_idx),
                "n_features": len(features),
                "cv_macro_f1_mean": float(np.mean(cv_scores)),
                "cv_macro_f1_std": float(np.std(cv_scores)),
                "test_accuracy": float(accuracy_score(y_test, pred)),
                "test_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
                "test_macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
                "test_fpr": float(fp / (fp + tn)),
                "false_positives": int(fp), "false_negatives": int(fn),
                "confusion_matrix": cm.tolist(),
                "classification_report": classification_report(y_test, pred, target_names=["Benign", "Malware"],
                                                              output_dict=True, zero_division=0),
            }
            results.append(entry)
            print(f"{algorithm:18s} {group:8s} | CV macro-F1 {entry['cv_macro_f1_mean']:.3f}"
                  f" +/- {entry['cv_macro_f1_std']:.3f} | test macro-F1 {entry['test_macro_f1']:.3f}"
                  f" | bal-acc {entry['test_balanced_accuracy']:.3f} | FPR {entry['test_fpr']:.3f}"
                  f" | FP {fp} FN {fn}")
            for i, predicted in zip(test_idx, pred):
                predictions.append({"sha256": paired.iloc[i].sha256, "actual": int(y[i]),
                                    "model": algorithm, "feature_group": group,
                                    "prediction": int(predicted)})
    display_cols = ["model", "feature_group", "n_total", "n_train", "n_test", "n_features",
                    "cv_macro_f1_mean", "cv_macro_f1_std", "test_accuracy",
                    "test_balanced_accuracy", "test_macro_f1", "test_fpr",
                    "false_positives", "false_negatives"]
    pd.DataFrame(results)[display_cols].to_csv(output_dir / "model_comparison.csv", index=False)
    pd.DataFrame(predictions).to_csv(output_dir / "holdout_predictions.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps({
        "description": "Preliminary held-out comparisons of six models on one SHA-matched cohort",
        "dataset": {"static_n": len(s), "dynamic_n": len(d), "paired_n": len(paired),
                    "paired_benign": int((y == 0).sum()), "paired_malware": int((y == 1).sum())},
        "split": {"test_size": 0.25, "seed": SEED, "stratified": True, "cv_folds": 5},
        "method": "Balanced RF class_weight / GB training-fold sample weights; 17 PE features and 8 log1p behavior features",
        "caveats": ["Reported MalwareBazaar labels not independently verified",
                    "Multiple versions of some benign programs may share behavior and lead to optimistic scores",
                    "Thin and crash-dominated runs included; quality sensitivity still required",
                    "No observed network-attempt features", "No in-sample dashboard model evaluation"],
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"Saved results to: {output_dir}")
    print("CAUTION: Same-data comparison is fair across feature groups, but not a real-world accuracy estimate.")


if __name__ == "__main__":
    main()
