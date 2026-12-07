"""Final-dataset leave-one-reported-family-out (LOFO) binary detection.

Run from the Detonation-Chamber repository root:
    python src/evaluation/leave_one_family_out_final.py

Uses SHA-256-matched static+dynamic features; never opens or runs executables.
Each of four sufficiently represented malware families is wholly withheld from
training and tested against the SAME reserved benign test subset. Models train
on other malware categories (including Smoke Loader) and benign training rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FAMILIES = ("AgentTesla", "CoinMiner", "LockBit", "RemcosRAT")
STATIC_COLUMNS = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports", "entry_point",
    "average_section_entropy", "maximum_section_entropy", "minimum_section_entropy",
    "high_entropy_sections", "registry_api_count", "network_api_count", "process_api_count",
    "file_api_count", "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]


def classifier(name: str) -> Pipeline:
    if name == "Random Forest":
        model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1,
                                       class_weight="balanced")
    else:
        model = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "final_dataset_validation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "final_leave_one_family_out")
    args = parser.parse_args()
    data_dir, out_dir = args.data_dir.resolve(), args.output_dir.resolve()
    files = [data_dir / n for n in ("static_ready.csv", "dynamic_features_final.csv", "dynamic_feature_schema.json")]
    for p in files:
        if not p.is_file():
            raise SystemExit(f"Missing {p}; run final dataset preparation and dynamic extraction first.")
    static = pd.read_csv(files[0], dtype={"sha256": str})
    dynamic = pd.read_csv(files[1], dtype={"sha256": str})
    dynamic_cols = json.loads(files[2].read_text(encoding="utf-8"))["model_feature_columns"]
    if len(dynamic_cols) != 8 or len(STATIC_COLUMNS) != 17:
        raise SystemExit("Unexpected final-model feature schema; inspect before proceeding.")
    for name, table, features in (("static", static, STATIC_COLUMNS), ("dynamic", dynamic, dynamic_cols)):
        required = {"sha256", "class_label", "is_malware", *features}
        missing = required.difference(table.columns)
        if missing:
            raise SystemExit(f"Missing {name} columns: {sorted(missing)}")
        table["sha256"] = table.sha256.str.strip().str.lower()
        if table.sha256.isna().any() or table.sha256.duplicated().any():
            raise SystemExit(f"Missing/duplicate SHA-256 in {name} table.")

    paired = static[["sha256", "class_label", "is_malware", *STATIC_COLUMNS]].merge(
        dynamic[["sha256", "class_label", "is_malware", *dynamic_cols, "thin_data"]],
        on="sha256", how="inner", validate="one_to_one", suffixes=("_static", "_dynamic"),
    )
    if (paired.class_label_static != paired.class_label_dynamic).any() or (
        paired.is_malware_static != paired.is_malware_dynamic
    ).any():
        raise SystemExit("Static/dynamic category or binary label disagreement for matching hash.")
    paired = paired.reset_index(drop=True)
    y = pd.to_numeric(paired.is_malware_static, errors="raise").astype(int).to_numpy()
    if not set(np.unique(y)) == {0, 1}:
        raise SystemExit("Binary labels must be exactly 0 and 1.")
    label = paired.class_label_static
    if (label[y == 0] != "Benign").any() or (label[y == 1] == "Benign").any():
        raise SystemExit("Inconsistent benign/malware category labels.")
    known_families = set(label[y == 1].unique())
    if known_families != set(FAMILIES) | {"Smoke Loader"}:
        raise SystemExit(f"Unexpected malware categories: {sorted(known_families)}")

    features = STATIC_COLUMNS + dynamic_cols
    for col in features:
        paired[col] = pd.to_numeric(paired[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if paired[dynamic_cols].isna().any().any() or (paired[dynamic_cols] < 0).any().any():
        raise SystemExit("Missing/negative log1p behavior features; cannot conflate missing with zero.")
    if paired[STATIC_COLUMNS].isna().all(axis=0).any():
        raise SystemExit("Some static feature columns have no observations.")

    benign_indices = np.flatnonzero(y == 0)
    benign_train, benign_test = train_test_split(benign_indices, test_size=0.25,
                                                  shuffle=True, random_state=SEED)
    feature_groups = {"static": STATIC_COLUMNS, "dynamic": dynamic_cols, "combined": features}
    metrics, predictions = [], []
    print("Detonation Chamber | FINAL leave-one-family-out binary detection")
    print(f"SHA-paired samples: {len(paired)} | benign {sum(y == 0)} | malware {sum(y == 1)}")
    print(f"Fixed benign split: train {len(benign_train)} | test {len(benign_test)}")
    print("Held-out malware family completely absent from training; all its paired samples tested.")
    print("Four main families tested. Smoke Loader used as other-family training data, not held out.")
    print("Family labels are unverified MalwareBazaar tags. This is binary detection, NOT family identification.")

    for family in FAMILIES:
        family_idx = np.flatnonzero((y == 1) & (label.to_numpy() == family))
        other_idx = np.flatnonzero((y == 1) & (label.to_numpy() != family))
        if len(family_idx) < 15:
            raise SystemExit(f"Not enough paired samples for {family}: {len(family_idx)}")
        train_idx = np.r_[benign_train, other_idx]
        test_idx = np.r_[benign_test, family_idx]
        if np.intersect1d(train_idx, test_idx).size or (label.iloc[train_idx] == family).any():
            raise SystemExit(f"Train/test leakage detected for {family}.")
        y_train, y_test = y[train_idx], y[test_idx]
        for alg in ("Random Forest", "Gradient Boosting"):
            for group, cols in feature_groups.items():
                model = classifier(alg)
                xtrain = paired.iloc[train_idx][cols].to_numpy(dtype=float)
                xtest = paired.iloc[test_idx][cols].to_numpy(dtype=float)
                fit_kwargs = ({"model__sample_weight": compute_sample_weight("balanced", y_train)}
                              if alg == "Gradient Boosting" else {})
                model.fit(xtrain, y_train, **fit_kwargs)
                predicted = model.predict(xtest).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_test, predicted, labels=[0, 1]).ravel()
                result = {
                    "heldout_family": family, "model": alg, "feature_group": group,
                    "train_benign": len(benign_train), "train_other_malware": len(other_idx),
                    "test_benign": len(benign_test), "test_unseen_family": len(family_idx),
                    "true_negatives": int(tn), "false_positives": int(fp),
                    "false_negatives": int(fn), "true_positives": int(tp),
                    "unseen_family_recall": float(tp / (tp + fn)),
                    "benign_false_positive_rate": float(fp / (fp + tn)),
                    "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
                    "macro_f1": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
                    "accuracy": float(accuracy_score(y_test, predicted)),
                }
                metrics.append(result)
                print(f"{family:12s} | {alg:17s} {group:8s} | unseen recall {result['unseen_family_recall']:.3f}"
                      f" ({tp}/{len(family_idx)}) | benign FPR {result['benign_false_positive_rate']:.3f}"
                      f" ({fp}/{len(benign_test)}) | macro-F1 {result['macro_f1']:.3f}")
                for idx, prediction in zip(test_idx, predicted):
                    predictions.append({"sha256": paired.at[idx, "sha256"],
                                        "heldout_family": family, "model": alg, "feature_group": group,
                                        "actual": int(y[idx]), "prediction": int(prediction),
                                        "reported_category": label.iloc[idx],
                                        "thin_data": bool(paired.iloc[idx].thin_data)})

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(out_dir / "family_results.csv", index=False)
    pd.DataFrame(predictions).to_csv(out_dir / "predictions.csv", index=False)
    report = {
        "description": "LOFO binary detection: all examples of one reported malware family held out; same benign subset for all folds.",
        "n_paired": len(paired), "n_benign_train": len(benign_train), "n_benign_test": len(benign_test),
        "random_state": SEED, "folds": list(FAMILIES), "excluded_as_heldout": "Smoke Loader",
        "method": "200-tree balanced RF or weighted GB, median imputation, 17 static and 8 log1p dynamic features",
        "caveats": ["Family labels are unverified MalwareBazaar tags", "This is binary detection, not family identification",
                    "Benign program versions may overlap across training/test",
                    "Network-behavior features excluded due to unobservable coverage",
                    "Each fold has a different malware prevalence and fixed benign test set; compare recall and FPR separately",
                    "Smoke Loader is included in other-malware training examples, but is not evaluated as an unseen family"],
        "results": metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved results to: {out_dir}")
    print("Existing model artifacts, earlier experiments, and the dashboard were not modified.")


if __name__ == "__main__":
    main()
