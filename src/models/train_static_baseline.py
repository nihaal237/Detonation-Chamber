"""Train an initial real-data static-only malware detector on Handoff 3.

Run from the Detonation-Chamber repository root:
    python train_static_baseline.py

This is a preliminary research baseline: the malware labels are repository-supplied,
not independently verified, and the benign/malware sources may differ substantially.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

INPUT = Path("handoff3_validation/static_ready.csv")
OUTPUT_DIR = Path("reports/real_static_baseline")
SEED = 42

# Explicit allowlist prevents accidentally training on labels, dataset sources,
# statuses, hashes, log counts, or other metadata that can leak answers.
FEATURES = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports",
    "entry_point", "average_section_entropy", "maximum_section_entropy",
    "minimum_section_entropy", "high_entropy_sections", "registry_api_count",
    "network_api_count", "process_api_count", "file_api_count",
    "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]


def main():
    if not INPUT.is_file():
        raise SystemExit(f"Missing {INPUT}. Run prepare_handoff3.py first.")
    df = pd.read_csv(INPUT, dtype={"sha256": "string"})
    required = FEATURES + ["sha256", "is_malware"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    if df["sha256"].isna().any() or df["sha256"].duplicated().any():
        raise SystemExit("SHA-256 values must be present and unique.")
    if df["is_malware"].isna().any() or not set(df["is_malware"].unique()).issubset({0, 1}):
        raise SystemExit("is_malware must contain only binary labels 0 and 1.")
    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().all(axis=0).any():
        raise SystemExit(f"Entirely empty feature columns: {list(X.columns[X.isna().all(axis=0)])}")
    y = df["is_malware"].astype(int)
    if y.value_counts().min() < 10:
        raise SystemExit("Too few examples in one class for this evaluation setup.")

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED,
            n_jobs=-1, min_samples_leaf=2,
        )),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(
        model, X_train, y_train, cv=cv,
        scoring={"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
        n_jobs=1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        "dataset": "Handoff 3 static_ready.csv (preliminary)",
        "sample_count": int(len(df)),
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "features": FEATURES,
        "seed": SEED,
        "cv_macro_f1_mean": float(scores["test_macro_f1"].mean()),
        "cv_macro_f1_std": float(scores["test_macro_f1"].std()),
        "cv_balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
        "test_accuracy": float(accuracy_score(y_test, pred)),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
        "test_malware_precision": float(precision_score(y_test, pred, zero_division=0)),
        "test_malware_recall": float(recall_score(y_test, pred, zero_division=0)),
        "test_confusion_matrix_rows_true_benign_malware": matrix.tolist(),
        "limitations": [
            "Malware family labels are MalwareBazaar tags, not independently verified.",
            "Small benign class and source differences may inflate performance.",
            "No dynamic features are used in this experiment.",
            "Repeated model tuning on this test split would invalidate it as an untouched holdout.",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame({
        "sha256": df.iloc[test_idx]["sha256"].to_numpy(),
        "true_is_malware": y_test.to_numpy(),
        "predicted_is_malware": pred,
        "predicted_malware_probability": model.predict_proba(X_test)[:, 1],
    }).to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False)

    print("Detonation Chamber | REAL static-only baseline (preliminary)")
    print(f"Samples: {len(df)}  |  Train: {len(train_idx)}  |  Held-out test: {len(test_idx)}")
    print(f"Classes: {dict(y.value_counts().sort_index())}  (0=benign, 1=malware)")
    print(f"5-fold CV macro-F1 (training set only): {metrics['cv_macro_f1_mean']:.4f} +/- {metrics['cv_macro_f1_std']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test balanced accuracy: {metrics['test_balanced_accuracy']:.4f}")
    print(f"Test macro-F1: {metrics['test_macro_f1']:.4f}")
    print("Confusion matrix [actual benign, actual malware] by [pred benign, pred malware]:")
    print(matrix)
    print(classification_report(y_test, pred, labels=[0,1], target_names=["Benign", "Malware"], zero_division=0))
    print(f"Saved metrics and holdout predictions in {OUTPUT_DIR}")
    print("CAUTION: Preliminary scores are not a reliable estimate of real-world detection performance.")


if __name__ == "__main__":
    main()
