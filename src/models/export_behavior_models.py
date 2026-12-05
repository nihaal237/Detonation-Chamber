"""Train/export demonstration dynamic-only and static+dynamic models.

Run from Detonation-Chamber repo root:
    python src/models/export_behavior_models.py

Input: Handoff3_for_Nihaal.zip and handoff3_validation/static_ready.csv.
Output: artifacts/behavior_predictors/*.joblib and model_info.json.

This trains on all available samples ONLY for a local, labeled demonstration.
Do not evaluate these models on their training samples or load untrusted joblib files.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ZIP_PATH = Path("Handoff3_for_Nihaal.zip")
STATIC_PATH = Path("handoff3_validation/static_ready.csv")
OUTPUT = Path("artifacts/behavior_predictors")
WINDOW = 180
EVENT_TYPES = (
    "process_create", "file_create", "file_modify", "file_delete",
    "registry_set", "registry_delete",
)
DYNAMIC_FEATURES = [f"{kind}_count" for kind in EVENT_TYPES]
STATIC_FEATURES = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports",
    "entry_point", "average_section_entropy", "maximum_section_entropy",
    "minimum_section_entropy", "high_entropy_sections", "registry_api_count",
    "network_api_count", "process_api_count", "file_api_count",
    "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]


def validate_hash(value: object) -> str:
    sha = str(value).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise ValueError(f"Invalid SHA-256: {value!r}")
    return sha


def load_dynamic() -> pd.DataFrame:
    with zipfile.ZipFile(ZIP_PATH) as archive:
        labels = pd.read_csv(io.BytesIO(archive.read("dataset_all.csv")), dtype={"sha256": str})
        if labels.sha256.isna().any():
            raise ValueError("Missing SHA-256 in dataset_all.csv")
        labels["sha256"] = labels.sha256.map(validate_hash)
        if labels.sha256.duplicated().any():
            raise ValueError("Repeated SHA-256 in dataset_all.csv")
        lookup = labels.set_index("sha256")
        json_names = [name for name in archive.namelist()
                      if name.startswith("dynamic/") and name.endswith(".json")]
        if not json_names:
            raise ValueError("No dynamic JSON files in the ZIP")
        rows = []
        for name in json_names:
            doc = json.loads(archive.read(name))
            sha = validate_hash(doc.get("sha256"))
            if Path(name).stem.lower() != sha:
                raise ValueError(f"JSON filename/hash mismatch: {name}")
            if sha not in lookup.index:
                raise ValueError(f"Dynamic hash absent from dataset_all.csv: {sha}")
            if doc.get("run_status") != "completed":
                raise ValueError(f"Run not complete: {sha}")
            duration = float(doc["observation_seconds"])
            if not math.isfinite(duration) or duration < WINDOW:
                raise ValueError(f"Incomplete {WINDOW}s observation: {sha}")
            if any(doc["monitoring_coverage"].get(kind) is not True for kind in EVENT_TYPES):
                raise ValueError(f"Insufficient monitoring coverage: {sha}")
            events = doc["events"]
            counts = Counter()
            for event in events:
                t = float(event["t_seconds"])
                if not math.isfinite(t) or t < 0 or t > duration + 1e-6:
                    raise ValueError(f"Invalid event timestamp: {sha}")
                if t <= WINDOW and event.get("type") in EVENT_TYPES:
                    counts[event["type"]] += 1
            y = int(lookup.loc[sha, "is_malware"])
            if y not in (0, 1):
                raise ValueError(f"Invalid class label: {sha}")
            rows.append({"sha256": sha, "is_malware": y,
                         **{f"{kind}_count": counts[kind] for kind in EVENT_TYPES}})
    df = pd.DataFrame(rows).sort_values("sha256").reset_index(drop=True)
    if df.sha256.duplicated().any():
        raise ValueError("Multiple dynamic logs for the same SHA-256")
    return df


def create_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        )),
    ])


def fit_and_save(df: pd.DataFrame, features: list[str], filename: str) -> dict:
    x = df[features].apply(pd.to_numeric, errors="raise").replace([np.inf, -np.inf], np.nan)
    if x.isna().all(axis=0).any():
        raise ValueError("Entirely missing input feature")
    y = df["is_malware"].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Both classes required")
    pipeline = create_pipeline()
    pipeline.fit(x, y)
    joblib.dump(pipeline, OUTPUT / filename)
    return {
        "file": filename,
        "training_samples": len(df),
        "malware_samples": int(y.sum()),
        "benign_samples": int((y == 0).sum()),
        "feature_columns_in_order": features,
    }


def main() -> None:
    if not ZIP_PATH.is_file() or not STATIC_PATH.is_file():
        raise SystemExit("Run from repo root; required Handoff 3 ZIP or static_ready.csv is missing")

    dynamic = load_dynamic()
    static = pd.read_csv(STATIC_PATH, dtype={"sha256": str})
    static["sha256"] = static.sha256.map(validate_hash)
    if static.sha256.duplicated().any():
        raise ValueError("Duplicate SHA-256 values in static_ready.csv")
    missing = set(["sha256", "is_malware", *STATIC_FEATURES]) - set(static.columns)
    if missing:
        raise ValueError(f"Missing static columns: {sorted(missing)}")
    merged = static[["sha256", "is_malware", *STATIC_FEATURES]].merge(
        dynamic[["sha256", "is_malware", *DYNAMIC_FEATURES]],
        on="sha256", how="inner", validate="one_to_one", suffixes=("_static", "_dynamic"),
    ).sort_values("sha256").reset_index(drop=True)
    if not (merged.is_malware_static == merged.is_malware_dynamic).all():
        raise ValueError("Static/dynamic labels disagree")
    merged["is_malware"] = merged.is_malware_static.astype(int)
    if len(merged) < 30:
        raise ValueError("Too few matched records")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    info_dynamic = fit_and_save(dynamic, DYNAMIC_FEATURES, "dynamic_random_forest.joblib")
    info_combined = fit_and_save(merged, STATIC_FEATURES + DYNAMIC_FEATURES,
                                 "combined_random_forest.joblib")
    info = {
        "purpose": "LOCAL DEMONSTRATION ONLY; not an independently evaluated security product",
        "training_source": str(ZIP_PATH),
        "training_zip_sha256": hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest(),
        "static_csv_sha256": hashlib.sha256(STATIC_PATH.read_bytes()).hexdigest(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_seconds": WINDOW,
        "models": {"dynamic": info_dynamic, "combined": info_combined},
        "warnings": [
            "These models train on ALL eligible Handoff 3 rows; predictions on them are in-sample demonstrations.",
            "Do not interpret Random Forest prediction scores as calibrated probabilities.",
            "Network event counts excluded due to unreliable coverage.",
            "Missing dynamic logs are unavailable, not zero activity; combined prediction requires both records.",
            "Malware family tags are not independently validated; thin and crash-dominated observations remain.",
            "Only load joblib artifacts created locally from trusted code.",
        ],
    }
    (OUTPUT / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Detonation Chamber | exported behavior demonstration models")
    print(f"Dynamic-only: {len(dynamic)} samples | 6 behavioral features")
    print(f"Combined: {len(merged)} SHA-256-matched samples | 23 features")
    print(f"Saved: {OUTPUT / info_dynamic['file']}")
    print(f"Saved: {OUTPUT / info_combined['file']}")
    print(f"Metadata: {OUTPUT / 'model_info.json'}")
    print("DEMO ONLY: In-sample predictions are not unbiased tests or security verdicts.")


if __name__ == "__main__":
    main()
