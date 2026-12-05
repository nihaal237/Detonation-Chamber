"""Export a static-only demonstration model for Detonation Chamber.

From the repository root:
    python src/models/export_static_model.py

This fits the final demonstration model on ALL current labeled static records.
It is NOT an evaluation: use separate, untrained-on data for honest model testing.
Do not load joblib files from untrusted sources.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATA = Path("handoff3_validation/static_ready.csv")
OUT = Path("artifacts/static_predictor")
FEATURES = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports",
    "entry_point", "average_section_entropy", "maximum_section_entropy",
    "minimum_section_entropy", "high_entropy_sections", "registry_api_count",
    "network_api_count", "process_api_count", "file_api_count",
    "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]


def main():
    if not DATA.is_file():
        raise SystemExit(f"Missing {DATA}; run the Handoff 3 preparation script first.")
    df = pd.read_csv(DATA, dtype={"sha256": "string"})
    missing = sorted(set(["sha256", "is_malware", *FEATURES]) - set(df.columns))
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")
    if df.sha256.isna().any() or df.sha256.duplicated().any():
        raise SystemExit("SHA-256 values must be present and unique")
    if df["is_malware"].isna().any() or set(df["is_malware"].unique()) != {0, 1}:
        raise SystemExit("Expected both classes, labeled is_malware=0 or 1")
    X = df[FEATURES].apply(pd.to_numeric, errors="raise")
    X = X.replace([np.inf, -np.inf], np.nan)
    if X.isna().all().any():
        raise SystemExit("One or more static features are entirely missing")
    y = df["is_malware"].astype(int)
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", min_samples_leaf=2,
            random_state=42, n_jobs=-1,
        )),
    ])
    pipeline.fit(X, y)
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = OUT / "static_random_forest.joblib"
    joblib.dump(pipeline, model_path)
    info = {
        "model_type": "static_random_forest",
        "purpose": "research demonstration; no real-world security guarantees",
        "training_dataset": str(DATA),
        "training_sha256_of_csv": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_samples": int(len(df)),
        "malware_samples": int(y.sum()),
        "benign_samples": int((y == 0).sum()),
        "feature_columns_in_order": FEATURES,
        "label_definition": {"0": "benign", "1": "malware"},
        "warning": "This model was fitted on all current static rows for demo use. Do not evaluate it on these rows or report training accuracy as test accuracy. Malware family tags are not independently verified.",
    }
    (OUT / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("Detonation Chamber | exported static prediction model")
    print(f"Training samples: {len(df)} (malware: {int(y.sum())}, benign: {int((y == 0).sum())})")
    print(f"Features: {len(FEATURES)}")
    print(f"Model saved: {model_path}")
    print(f"Metadata saved: {OUT / 'model_info.json'}")
    print("NOTE: Model is for demonstration; earlier held-out results remain the evaluation evidence.")


if __name__ == "__main__":
    main()
