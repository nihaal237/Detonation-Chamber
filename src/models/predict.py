"""Make a demo static-only prediction from a sanitized feature record.

Run from repository root:
    python src/models/predict.py --input path/to/static_features.json

For a quick plumbing test using an EXISTING TRAINING ROW (not an evaluation):
    python src/models/predict.py --input handoff3_validation/static_ready.csv --sha256 FULL_SHA256

Only load the model you trained yourself: joblib deserialization is unsafe for untrusted files.
No executable is read or launched.
"""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL_DIR = Path("artifacts/static_predictor")
HASH_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")


def load_record(path: Path, sha: str | None):
    if not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".json":
        if sha is not None:
            raise ValueError("--sha256 is for selecting a row in a CSV, not JSON")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("JSON must contain one flat object with static features")
        return data
    if path.suffix.lower() == ".csv":
        if not sha or not HASH_PATTERN.fullmatch(sha):
            raise ValueError("For CSV input, provide a full 64-character --sha256")
        df = pd.read_csv(path, dtype={"sha256": "string"})
        if "sha256" not in df.columns:
            raise ValueError("CSV is missing its sha256 column")
        hits = df[df["sha256"].str.lower() == sha.lower()]
        if len(hits) != 1:
            raise ValueError(f"Expected exactly one CSV row for that SHA-256; found {len(hits)}")
        return hits.iloc[0].to_dict()
    raise ValueError("Input must be a sanitized .json or .csv feature file, not an executable")


def main():
    ap = argparse.ArgumentParser(description="Detonation Chamber | static demo prediction")
    ap.add_argument("--input", required=True, type=Path, help="Flat static feature JSON, or validated static CSV")
    ap.add_argument("--sha256", help="Full SHA-256 to select one row when --input is CSV")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = ap.parse_args()

    try:
        info_path = args.model_dir / "model_info.json"
        model_path = args.model_dir / "static_random_forest.joblib"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info["feature_columns_in_order"]
        if len(features) != 17 or len(set(features)) != 17:
            raise ValueError("Expected 17 unique static feature names in model metadata")
        record = load_record(args.input, args.sha256)
        missing = [name for name in features if name not in record]
        if missing:
            raise ValueError(f"Feature record is missing columns: {missing}")
        row = pd.DataFrame([{name: record[name] for name in features}], columns=features)
        for name in features:
            row[name] = pd.to_numeric(row[name], errors="raise")
        if not np.isfinite(row.to_numpy(dtype=float)).all():
            raise ValueError("Feature values must be finite numbers; missing/NaN/inf values are not accepted")
        # Security: load only the trusted joblib model created locally by export_final_models.py.
        model = joblib.load(model_path)
        pred = int(model.predict(row)[0])
        names = {0: "Benign", 1: "Malware"}
        print("Detonation Chamber | STATIC demonstration prediction")
        if isinstance(record.get("sha256"), str):
            print(f"SHA-256: {record['sha256']}")
        print(f"Prediction: {names[pred]}")
        if hasattr(model, "predict_proba"):
            classes = list(model.classes_)
            probs = model.predict_proba(row)[0]
            p_malware = float(probs[classes.index(1)])
            print(f"Model score for malware class: {p_malware:.3f} (not a calibrated probability)")
        print("DEMO ONLY: This is not a security verdict or an unbiased evaluation.")
        print("If the input is a row from static_ready.csv, it was used to train the exported model.")
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as exc:
        ap.exit(2, f"Input/model error: {exc}\n")


if __name__ == "__main__":
    main()

