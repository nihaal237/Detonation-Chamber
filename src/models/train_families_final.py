"""Four-family final malware classification on SHA-matched rich observations.

From the repository root:
    python src/models/train_families_final.py

Loads only sanitized CSV feature tables from final_dataset_validation/.
Does not open, execute or extract malware binaries, alter previous models, or
change dashboard state. Smoke Loader is reported as an insufficient-data cohort.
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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
FAMILIES = ["AgentTesla", "CoinMiner", "LockBit", "RemcosRAT"]
STATIC_COLUMNS = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports", "entry_point",
    "average_section_entropy", "maximum_section_entropy", "minimum_section_entropy",
    "high_entropy_sections", "registry_api_count", "network_api_count", "process_api_count",
    "file_api_count", "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]


def estimator(kind: str) -> Pipeline:
    if kind == "Random Forest":
        model = RandomForestClassifier(n_estimators=200, random_state=SEED,
                                       n_jobs=-1, class_weight="balanced")
    else:
        # GradientBoostingClassifier does not accept class_weight directly.
        model = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def fit(kind: str, X: np.ndarray, y: np.ndarray) -> Pipeline:
    pipe = estimator(kind)
    kw = ({"model__sample_weight": compute_sample_weight(class_weight="balanced", y=y)}
          if kind == "Gradient Boosting" else {})
    pipe.fit(X, y, **kw)
    return pipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "final_dataset_validation")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "reports" / "final_family_classification")
    args = parser.parse_args()
    data = args.data_dir.resolve()
    out = args.output_dir.resolve()
    paths = [data / "static_ready.csv", data / "dynamic_features_final.csv",
             data / "dynamic_feature_schema.json"]
    for path in paths:
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run dataset validation and feature extraction first.")
    static = pd.read_csv(paths[0], dtype={"sha256": str})
    dynamic = pd.read_csv(paths[1], dtype={"sha256": str})
    schema = json.loads(paths[2].read_text(encoding="utf-8"))
    dyn_cols = schema["model_feature_columns"]
    if len(dyn_cols) != 8 or not all(c.startswith("log1p_") for c in dyn_cols):
        raise SystemExit("Unexpected dynamic-feature schema: expected eight log1p features.")
    for name, df in (("static", static), ("dynamic", dynamic)):
        if df.sha256.duplicated().any():
            raise SystemExit(f"Duplicate SHA-256 values in {name}; stop to prevent leakage.")
    require_s = ["sha256", "class_label", "is_malware", *STATIC_COLUMNS]
    require_d = ["sha256", "class_label", "is_malware", "thin_data", *dyn_cols]
    if set(require_s) - set(static.columns) or set(require_d) - set(dynamic.columns):
        raise SystemExit("Missing required columns from final feature tables.")

    paired = static[require_s].merge(dynamic[require_d], on="sha256", validate="one_to_one",
                                    suffixes=("_static", "_dynamic"))
    if (paired.class_label_static != paired.class_label_dynamic).any() or (paired.is_malware_static != paired.is_malware_dynamic).any():
        raise SystemExit("Static and dynamic labels disagree for at least one SHA-256.")
    rich = paired.loc[paired.thin_data.astype(int).eq(0)].copy()
    rich_malware = rich.loc[rich.is_malware_static.astype(int).eq(1)].copy()
    excluded_smoke = rich_malware.loc[rich_malware.class_label_static.eq("Smoke Loader")]
    work = rich_malware.loc[rich_malware.class_label_static.isin(FAMILIES)].copy()
    work = work.sort_values("sha256").reset_index(drop=True)
    counts = work.class_label_static.value_counts().reindex(FAMILIES, fill_value=0)
    if (counts < 10).any():
        raise SystemExit(f"Insufficient per-family data for evaluation: {counts.to_dict()}")
    for col in STATIC_COLUMNS + dyn_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if work[dyn_cols].isna().any().any() or (work[dyn_cols] < 0).any().any():
        raise SystemExit("Missing or invalid transformed dynamic features; cannot assume zero.")

    y = work.class_label_static.to_numpy()
    train, test = train_test_split(np.arange(len(work)), test_size=0.25,
                                   stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    groups = {"static": STATIC_COLUMNS, "dynamic": dyn_cols,
              "combined": STATIC_COLUMNS + dyn_cols}
    out.mkdir(parents=True, exist_ok=True)
    result_rows, details, pred_rows, per_family_rows, conf_rows = [], [], [], [], []
    print("Detonation Chamber | FINAL four-family classification (rich paired samples)")
    print(f"Paired rich malware included: {len(work)} | training {len(train)} | held-out {len(test)}")
    print("Included family counts: " + ", ".join(f"{k}={int(v)}" for k, v in counts.items()))
    print(f"Smoke Loader rich paired: {len(excluded_smoke)} (descriptive only; excluded from models)")
    print("No benign samples in this four-way experiment; not a binary malware detector.")
    print("MalwareBazaar family tags are unverified; results may overestimate real-world generalization.")
    for kind in ("Random Forest", "Gradient Boosting"):
        for group, columns in groups.items():
            X = work[columns].to_numpy(dtype=float)
            Xtr, Xte = X[train], X[test]
            ytr, yte = y[train], y[test]
            cv_scores = []
            for tr_fold, va_fold in cv.split(Xtr, ytr):
                m = fit(kind, Xtr[tr_fold], ytr[tr_fold])
                guess = m.predict(Xtr[va_fold])
                cv_scores.append(float(f1_score(ytr[va_fold], guess, labels=FAMILIES,
                                                average="macro", zero_division=0)))
            model = fit(kind, Xtr, ytr)
            guess = model.predict(Xte)
            cm = confusion_matrix(yte, guess, labels=FAMILIES)
            report = classification_report(yte, guess, labels=FAMILIES,
                                           target_names=FAMILIES, output_dict=True, zero_division=0)
            entry = {
                "model": kind, "features": group, "n_train": len(train), "n_test": len(test),
                "cv_macro_f1_mean": float(np.mean(cv_scores)),
                "cv_macro_f1_std": float(np.std(cv_scores)),
                "test_accuracy": float(accuracy_score(yte, guess)),
                "test_balanced_accuracy": float(balanced_accuracy_score(yte, guess)),
                "test_macro_f1": float(f1_score(yte, guess, labels=FAMILIES, average="macro", zero_division=0)),
            }
            result_rows.append(entry)
            details.append({**entry, "confusion_matrix": cm.tolist(), "classification_report": report})
            print(f"{kind:18s} {group:8s} | CV macro-F1 {entry['cv_macro_f1_mean']:.3f}"
                  f" +/- {entry['cv_macro_f1_std']:.3f} | held-out macro-F1 {entry['test_macro_f1']:.3f}"
                  f" | accuracy {entry['test_accuracy']:.3f}")
            for i, predicted in zip(test, guess):
                pred_rows.append({"sha256": work.iloc[i].sha256,
                                  "actual_tag": str(y[i]), "predicted_tag": str(predicted),
                                  "model": kind, "features": group})
            for fam in FAMILIES:
                per_family_rows.append({"model": kind, "features": group, "family": fam,
                                        "precision": report[fam]["precision"],
                                        "recall": report[fam]["recall"],
                                        "f1": report[fam]["f1-score"],
                                        "test_support": int(report[fam]["support"])})
            for r, true_fam in enumerate(FAMILIES):
                for c, predicted_fam in enumerate(FAMILIES):
                    conf_rows.append({"model": kind, "features": group,
                                      "actual_tag": true_fam, "predicted_tag": predicted_fam,
                                      "count": int(cm[r, c])})
    pd.DataFrame(result_rows).to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(out / "holdout_predictions.csv", index=False)
    pd.DataFrame(per_family_rows).to_csv(out / "per_family_metrics.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(out / "confusion_matrix_long.csv", index=False)
    (out / "metrics.json").write_text(json.dumps({
        "dataset": {"paired_total": len(paired), "rich_paired_four_family": len(work),
                    "family_counts": {k: int(v) for k, v in counts.items()},
                    "smoke_loader_rich_paired_excluded": len(excluded_smoke)},
        "splits": {"seed": SEED, "heldout_fraction": 0.25, "cv_splits": 5,
                   "test_is_shared_across_models": True},
        "label_order_for_confusions": FAMILIES,
        "method": "Four-family malware-only, rich SHA-matched samples; balanced RF class weights and training-fold GB sample weights; identical splits for all feature groups",
        "caveats": ["MalwareBazaar tags unverified", "Smoke Loader excluded due to only four rich paired samples",
                    "Related binaries or versions may make performance optimistic", "Limited sample sizes yield unstable per-class metrics",
                    "No network-attempt features", "Thin observations excluded from this specific family study",
                    "No benign class; not a binary malware-detection evaluation",
                    "Holdout metrics are preliminary and should not be used to tune model choice"],
        "results": details,
    }, indent=2), encoding="utf-8")
    print(f"Saved results to: {out}")
    print("No existing models, dashboard or previous reports were modified.")


if __name__ == "__main__":
    main()
