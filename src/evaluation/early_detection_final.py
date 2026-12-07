"""Compare detection from cumulative 10/30/60/180-second sandbox observations.

Run from Detonation-Chamber repository root after final dataset preparation:
    python src/evaluation/early_detection_final.py Detonation_Chamber_Dataset_FINAL.zip

Uses selected sanitized JSON paths from final_dataset_validation/dynamic_manifest.csv
and the final paired static cohort. At each cutoff, a separate dynamic-only
classifier is trained on events seen UP TO that cutoff (never later events).
Does not execute any malware, change dashboard artifacts, or change prior reports.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = (10, 30, 60, 180)
EVENT_TYPES = ("process_create", "file_create", "file_modify", "file_delete", "registry_set", "registry_delete")
COUNT_COLUMNS = [f"{name}_count" for name in EVENT_TYPES]
UNIQUE_COLUMNS = ["unique_file_paths_written", "unique_registry_keys_written"]
RAW_COLUMNS = COUNT_COLUMNS + UNIQUE_COLUMNS
FEATURES = [f"log1p_{name}" for name in RAW_COLUMNS]
SEED = 42


def normalized(value):
    if not isinstance(value, str):
        return None
    value = value.strip().replace("/", "\\").casefold()
    return value or None


def features_at_cutoff(log, cutoff, path):
    duration = float(log.get("observation_seconds", 0))
    if not math.isfinite(duration) or duration < max(WINDOWS):
        raise ValueError(f"Expected 180 seconds observed in {path}; got {duration}")
    if log.get("run_status") != "completed":
        raise ValueError(f"Expected completed log: {path}")
    coverage = log.get("monitoring_coverage")
    if not isinstance(coverage, dict) or any(coverage.get(kind) is not True for kind in EVENT_TYPES):
        raise ValueError(f"Required behavior channels not confirmed observable: {path}")
    events = log.get("events")
    if not isinstance(events, list):
        raise ValueError(f"Expected list of events: {path}")
    counts = Counter()
    file_paths, registry_keys = set(), set()
    for event in events:
        if not isinstance(event, dict):
            raise ValueError(f"Malformed event in {path}")
        timestamp = float(event.get("t_seconds", -1))
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp > duration + 1e-6:
            raise ValueError(f"Invalid timestamp in {path}: {timestamp}")
        kind = event.get("type")
        if kind not in EVENT_TYPES and kind != "network_attempt":
            raise ValueError(f"Unknown event type {kind!r} in {path}")
        if timestamp > cutoff or kind == "network_attempt":
            continue
        counts[kind] += 1
        details = event.get("details") or {}
        if not isinstance(details, dict):
            raise ValueError(f"Invalid details in {path}")
        if kind in ("file_create", "file_modify", "file_delete"):
            obj = normalized(details.get("path"))
            if obj:
                file_paths.add(obj)
        if kind in ("registry_set", "registry_delete"):
            obj = normalized(details.get("key"))
            if obj:
                registry_keys.add(obj)
    raw = {f"{k}_count": counts[k] for k in EVENT_TYPES}
    raw["unique_file_paths_written"] = len(file_paths)
    raw["unique_registry_keys_written"] = len(registry_keys)
    return {**raw, **{f"log1p_{key}": round(math.log1p(value), 8) for key, value in raw.items()},
            "events_used": sum(counts.values())}


def make_model(algorithm):
    if algorithm == "Random Forest":
        return RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1,
                                      class_weight="balanced")
    return GradientBoostingClassifier(random_state=SEED)


def fit_model(model, algorithm, x, y):
    if algorithm == "Gradient Boosting":
        model.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    else:
        model.fit(x, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Final sanitized dataset ZIP")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "final_dataset_validation")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "final_early_detection")
    args = parser.parse_args()
    source = args.data_dir.resolve()
    manifest_path = source / "dynamic_manifest.csv"
    static_path = source / "static_ready.csv"
    final_dynamic_path = source / "dynamic_features_final.csv"
    for required in [args.archive, manifest_path, static_path, final_dynamic_path]:
        if not required.is_file():
            parser.error(f"Missing {required}. Complete Steps 1-2 before this experiment.")
    static = pd.read_csv(static_path, dtype={"sha256": str})
    manifest = pd.read_csv(manifest_path, dtype={"sha256": str})
    prepared = pd.read_csv(final_dynamic_path, dtype={"sha256": str})
    for name, table in [("static", static), ("manifest", manifest), ("prepared dynamic", prepared)]:
        if table.sha256.duplicated().any() or table.sha256.isna().any():
            raise SystemExit(f"Duplicate/missing SHA-256 in {name}")
    for table in [static, manifest, prepared]:
        table["sha256"] = table.sha256.str.lower()
    paired = static[["sha256", "is_malware", "class_label"]].merge(
        prepared[["sha256", "is_malware", "class_label"]], on="sha256", how="inner",
        validate="one_to_one", suffixes=("_static", "_dynamic"))
    if (paired.is_malware_static != paired.is_malware_dynamic).any() or (paired.class_label_static != paired.class_label_dynamic).any():
        raise SystemExit("Inconsistent labels for paired samples")
    cohort = paired[["sha256", "is_malware_static"]].rename(columns={"is_malware_static": "is_malware"})
    manifest_by_sha = manifest.set_index("sha256")
    if not set(cohort.sha256).issubset(set(manifest_by_sha.index)):
        raise SystemExit("Some paired dynamic samples are missing audited log paths")
    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        for item in cohort.itertuples(index=False):
            selected = manifest_by_sha.loc[item.sha256]
            path = selected["json_path"]
            if not path.startswith("dynamic/") or not path.endswith(".json") or path not in names:
                raise SystemExit(f"Selected log unavailable: {path}")
            log = json.loads(archive.read(path))
            if str(log.get("sha256", "")).lower() != item.sha256:
                raise ValueError(f"SHA-256 mismatch for {path}")
            for cutoff in WINDOWS:
                feat = features_at_cutoff(log, cutoff, path)
                rows.append({"sha256": item.sha256, "is_malware": int(item.is_malware),
                             "window_seconds": cutoff, **feat})
    frame = pd.DataFrame(rows)
    final_180 = frame[frame.window_seconds == 180].set_index("sha256")
    ref = prepared.set_index("sha256")
    for feature in FEATURES:
        if not np.allclose(final_180.loc[cohort.sha256, feature].to_numpy(float),
                           ref.loc[cohort.sha256, feature].to_numpy(float), atol=1e-7, rtol=0):
            raise SystemExit(f"180s feature disagreement with Step 2: {feature}")
    for name in RAW_COLUMNS:
        pivot = frame.pivot(index="sha256", columns="window_seconds", values=name)
        if (pivot[list(WINDOWS)].diff(axis=1).iloc[:, 1:] < 0).any().any():
            raise SystemExit(f"Non-monotone cumulative feature: {name}")
    y = cohort.is_malware.to_numpy(int)
    train_idx, test_idx = train_test_split(np.arange(len(cohort)), test_size=0.25,
                                           stratify=y, random_state=SEED)
    train_sha = cohort.sha256.iloc[train_idx].tolist()
    test_sha = cohort.sha256.iloc[test_idx].tolist()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, predictions = [], []
    print("Detonation Chamber | FINAL cumulative early-detection study")
    print(f"Paired samples: {len(cohort)} | train {len(train_sha)} | held-out {len(test_sha)}")
    print(f"Held-out benign {(y[test_idx] == 0).sum()} | malware {(y[test_idx] == 1).sum()}")
    print("Fixed SHA split/CV folds; separate models fitted to ONLY events up to each cutoff.")
    print("Network counts, status/label indicators and later-window features excluded.")
    for algorithm in ("Random Forest", "Gradient Boosting"):
        for cutoff in WINDOWS:
            part = frame[frame.window_seconds == cutoff].set_index("sha256")
            xtrain = part.loc[train_sha, FEATURES].to_numpy(float)
            xtest = part.loc[test_sha, FEATURES].to_numpy(float)
            ytrain, ytest = y[train_idx], y[test_idx]
            cv_scores = []
            for itrain, ival in cv.split(xtrain, ytrain):
                model = make_model(algorithm)
                fit_model(model, algorithm, xtrain[itrain], ytrain[itrain])
                pred = model.predict(xtrain[ival])
                cv_scores.append(f1_score(ytrain[ival], pred, average="macro", zero_division=0))
            model = make_model(algorithm)
            fit_model(model, algorithm, xtrain, ytrain)
            pred = model.predict(xtest)
            tn, fp, fn, tp = confusion_matrix(ytest, pred, labels=[0, 1]).ravel()
            entry = {"algorithm": algorithm, "window_seconds": cutoff, "samples": len(cohort),
                     "train_samples": len(train_sha), "test_samples": len(test_sha),
                     "cv_macro_f1_mean": float(np.mean(cv_scores)),
                     "cv_macro_f1_std": float(np.std(cv_scores)),
                     "accuracy": float(accuracy_score(ytest, pred)),
                     "balanced_accuracy": float(balanced_accuracy_score(ytest, pred)),
                     "macro_f1": float(f1_score(ytest, pred, average="macro", zero_division=0)),
                     "false_positives": int(fp), "false_negatives": int(fn),
                     "false_positive_rate": float(fp / (fp + tn)),
                     "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
                     "holdout_without_observed_events": int((part.loc[test_sha, "events_used"] == 0).sum())}
            metrics.append(entry)
            print(f"{algorithm:18s} {cutoff:3d}s | CV F1 {entry['cv_macro_f1_mean']:.3f}"
                  f" +/- {entry['cv_macro_f1_std']:.3f} | held-out F1 {entry['macro_f1']:.3f}"
                  f" | bal-acc {entry['balanced_accuracy']:.3f} | FPR {entry['false_positive_rate']:.3f}"
                  f" | FP {fp} FN {fn} | zero-event holdout {entry['holdout_without_observed_events']}")
            for sha, actual, guess in zip(test_sha, ytest, pred):
                predictions.append({"sha256": sha, "algorithm": algorithm,
                                    "window_seconds": cutoff, "actual": int(actual),
                                    "predicted": int(guess), "events_used": int(part.loc[sha, "events_used"])})
    pd.DataFrame([{k: v for k, v in row.items() if k != "confusion_matrix"}
                  for row in metrics]).to_csv(output_dir / "window_comparison.csv", index=False)
    pd.DataFrame(predictions).to_csv(output_dir / "holdout_predictions.csv", index=False)
    frame.to_csv(output_dir / "window_features_audit.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps({
        "description": "Retrospective early detection using 180s runs cut at earlier timestamps",
        "windows_seconds": list(WINDOWS), "model_features": FEATURES,
        "paired_samples": len(cohort), "train_sha256": train_sha, "test_sha256": test_sha,
        "results": metrics,
        "limitations": [
            "Retrospective event prefixes, not separate physical early-terminated executions",
            "All four cutoffs use the same held-out executable identities and train/CV partitions",
            "All eight log1p count features recomputed independently at each cutoff",
            "Unverified reported malware-family labels; multiple benign versions may share behavior",
            "Network activity not reliably observable; no network features included",
            "The experiment's end-of-run cohort selection is retrospective; no claim of live deployment",
            "Small number of benign examples and thin-run observations"
        ]}, indent=2), encoding="utf-8")
    print(f"Saved results to: {output_dir}")
    print("No existing trained models or dashboard were modified.")


if __name__ == "__main__":
    main()
