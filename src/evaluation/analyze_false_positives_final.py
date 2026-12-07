"""Analyze false alarms and thin-log policies on the final SHA-matched dataset.

Run from repository root:
    python src/evaluation/analyze_false_positives_final.py

Uses the same seed, 25% SHA-level holdout, and input features as
src/models/train_binary_final.py. Selects the thin-run policy using training
cross-validation only. Reports holdout once, without altering saved models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
STATIC = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports", "entry_point",
    "average_section_entropy", "maximum_section_entropy", "minimum_section_entropy",
    "high_entropy_sections", "registry_api_count", "network_api_count", "process_api_count",
    "file_api_count", "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]
SEED = 42


def model():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=200, random_state=SEED,
                                               n_jobs=-1, class_weight="balanced")),
    ])


def fit_predict_policy(train, predict, static, dynamic, policy):
    """Models fit solely on `train`; return 0/1 on `predict`.

    Policies:
      all_dynamic: dynamic RF trained on all runs.
      rich_dynamic_static_fallback: dynamic RF trained on rich runs only;
        static RF trained on all training runs makes predictions for thin runs.
      all_static: static RF for all runs (control).
    """
    if policy == "all_dynamic":
        m = model().fit(train[dynamic], train["is_malware"])
        return m.predict(predict[dynamic]).astype(int)
    if policy == "all_static":
        m = model().fit(train[static], train["is_malware"])
        return m.predict(predict[static]).astype(int)
    if policy != "rich_dynamic_static_fallback":
        raise ValueError(policy)
    rich_train = train.loc[~train["thin"]]
    # If the rich training fold has insufficient data for both classes,
    # gracefully use the static model rather than fail or invent dynamic data.
    out = np.empty(len(predict), dtype=int)
    static_model = model().fit(train[static], train["is_malware"])
    thin_pred = predict["thin"].to_numpy(dtype=bool)
    if np.any(thin_pred):
        out[thin_pred] = static_model.predict(predict.loc[thin_pred, static]).astype(int)
    if np.any(~thin_pred):
        if rich_train["is_malware"].nunique() == 2:
            dynamic_model = model().fit(rich_train[dynamic], rich_train["is_malware"])
            out[~thin_pred] = dynamic_model.predict(predict.loc[~thin_pred, dynamic]).astype(int)
        else:
            out[~thin_pred] = static_model.predict(predict.loc[~thin_pred, static]).astype(int)
    return out


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "benign": int(np.sum(y == 0)), "malware": int(np.sum(y == 1)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "fpr": float(fp / (tn + fp)) if (tn + fp) else None,
        "benign_recall": float(recall_score(y, p, pos_label=0, zero_division=0)),
        "malware_recall": float(recall_score(y, p, pos_label=1, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def load_frame(data_dir):
    static = pd.read_csv(data_dir / "static_ready.csv", dtype={"sha256": str})
    dyn = pd.read_csv(data_dir / "dynamic_features_final.csv", dtype={"sha256": str})
    schema = json.loads((data_dir / "dynamic_feature_schema.json").read_text(encoding="utf-8"))
    dynamic = schema["model_feature_columns"]
    if len(dynamic) != 8:
        raise SystemExit("Expected 8 transformed dynamic features")
    if static.sha256.duplicated().any() or dyn.sha256.duplicated().any():
        raise SystemExit("Duplicate SHA-256 in one of the input tables")
    needed_s = ["sha256", "is_malware", "class_label", *STATIC]
    needed_d = ["sha256", "is_malware", "class_label", "thin_data", "total_observed_events",
                "crash_events", "run_id", *dynamic]
    for frame, required in [(static, needed_s), (dyn, needed_d)]:
        missing = set(required) - set(frame.columns)
        if missing:
            raise SystemExit(f"Missing columns: {sorted(missing)}")
    x = static[needed_s].merge(dyn[needed_d], on="sha256", validate="one_to_one",
                                suffixes=("_static", "_dynamic"))
    if not (x.is_malware_static == x.is_malware_dynamic).all():
        raise SystemExit("Conflicting binary labels")
    if not (x.class_label_static == x.class_label_dynamic).all():
        raise SystemExit("Conflicting category labels")
    x["is_malware"] = x["is_malware_static"].astype(int)
    x["thin"] = x["thin_data"].astype(str).str.strip().str.lower().isin(["yes", "true", "1"])
    # Derive thin status from actual JSON event count, not a label or model feature.
    count = pd.to_numeric(x["total_observed_events"], errors="raise")
    if not (x["thin"] == (count <= 10)).all():
        raise SystemExit("Thin status conflicts with actual event counts")
    for col in STATIC + dynamic:
        x[col] = pd.to_numeric(x[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if x[dynamic].isna().any().any():
        raise SystemExit("Missing dynamic features; do not impute missing coverage as zero")
    return x.reset_index(drop=True), dynamic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "final_dataset_validation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "final_false_positives")
    args = parser.parse_args()
    frame, dynamic = load_frame(args.data_dir)
    y = frame["is_malware"].to_numpy()
    train_idx, test_idx = train_test_split(np.arange(len(frame)), test_size=.25,
                                           stratify=y, random_state=SEED)
    train = frame.iloc[train_idx].reset_index(drop=True)
    holdout = frame.iloc[test_idx].reset_index(drop=True)
    policies = ["all_dynamic", "rich_dynamic_static_fallback", "all_static"]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_rows = []
    for policy in policies:
        oof = np.full(len(train), -1, dtype=int)
        for tr, val in folds.split(np.zeros(len(train)), train["is_malware"]):
            oof[val] = fit_predict_policy(train.iloc[tr], train.iloc[val], STATIC, dynamic, policy)
        cv_rows.append({"policy": policy, "stage": "train_oof_cv", **metrics(train["is_malware"].to_numpy(), oof)})
    # Policy selection is based only on training folds: maximize macro-F1;
    # break ties toward lower false-positive rate, then deterministic name order.
    chosen = sorted(cv_rows, key=lambda r: (-r["macro_f1"], r["fpr"], r["policy"]))[0]["policy"]
    # Holdout is evaluated ONCE for each predeclared policy for analysis, NOT
    # used for choosing policy. Never tune again on these scores.
    test_rows, prediction_rows = [], []
    for policy in policies:
        pred = fit_predict_policy(train, holdout, STATIC, dynamic, policy)
        test_rows.append({"policy": policy, "stage": "heldout_exploratory", **metrics(holdout["is_malware"].to_numpy(), pred)})
        for row, prediction in zip(holdout.itertuples(index=False), pred):
            prediction_rows.append({
                "sha256": row.sha256, "run_id": row.run_id,
                "reported_category": row.class_label_static, "actual": row.is_malware,
                "prediction": int(prediction), "thin": bool(row.thin),
                "events": int(row.total_observed_events), "crash_events": row.crash_events,
                "policy": policy, "false_positive": bool(row.is_malware == 0 and prediction == 1),
                "false_negative": bool(row.is_malware == 1 and prediction == 0),
            })
    pred_frame = pd.DataFrame(prediction_rows)
    errs = []
    for policy in policies:
        p = pred_frame[pred_frame.policy == policy]
        for thin_status, g in p[p.actual == 0].groupby("thin"):
            errs.append({"policy": policy, "benign_thin": bool(thin_status),
                         "benign_count": int(len(g)), "false_positives": int(g.false_positive.sum()),
                         "false_positive_rate": float(g.false_positive.mean())})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows + test_rows).to_csv(args.output_dir / "policy_comparison.csv", index=False)
    pred_frame.to_csv(args.output_dir / "holdout_predictions.csv", index=False)
    pd.DataFrame(errs).to_csv(args.output_dir / "benign_thin_false_positives.csv", index=False)
    metadata = {
        "n_paired": len(frame), "n_train": len(train), "n_test": len(holdout),
        "thin_all": int(frame.thin.sum()), "thin_benign": int(((frame.is_malware == 0) & frame.thin).sum()),
        "thin_malware": int(((frame.is_malware == 1) & frame.thin).sum()),
        "selection_metric": "train-only 5-fold OOF macro-F1, FPR tie-break",
        "cv_selected_policy": chosen,
        "important_caveats": [
            "Thin threshold evaluated for sensitivity, not a security rule",
            "Repeated versions of benign programs may have similar behavior across splits",
            "The held-out split was evaluated by previous experiments, so findings are exploratory",
            "Rich-only dynamic models have fewer benign training samples",
            "Network coverage unavailable; excluded",
            "Unverified MalwareBazaar family labels",
        ],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("Detonation Chamber | FINAL false-positive and thin-data study")
    print(f"Paired records: {len(frame)} | training: {len(train)} | held-out: {len(holdout)}")
    print(f"Thin overall: {metadata['thin_all']} | benign thin: {metadata['thin_benign']} | malware thin: {metadata['thin_malware']}")
    print("Training-only cross-validated policy comparison:")
    for r in cv_rows:
        print(f"  {r['policy']:30s} macro-F1 {r['macro_f1']:.3f} | FPR {r['fpr']:.3f} | FP {r['fp']} FN {r['fn']}")
    print(f"CV-selected policy: {chosen}")
    print("Held-out descriptive results (NOT used to select policy):")
    for r in test_rows:
        print(f"  {r['policy']:30s} macro-F1 {r['macro_f1']:.3f} | FPR {r['fpr']:.3f} | FP {r['fp']} FN {r['fn']}")
    print("Held-out benign false alarms by behavior richness:")
    for r in errs:
        print(f"  {r['policy']:30s} thin={str(r['benign_thin']):5s} FP {r['false_positives']}/{r['benign_count']}")
    print(f"Saved to: {args.output_dir}")
    print("No existing models or dashboard were changed.")


if __name__ == "__main__":
    main()
