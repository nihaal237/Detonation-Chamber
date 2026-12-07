"""Make offline demo predictions using the locally trained FINAL detector models.

From the repository root:
    python src/models/predict.py --input final_dataset_validation/static_ready.csv --sha256 FULL_SHA256
    python src/models/predict.py --input final_dataset_validation/static_ready.csv --sha256 FULL_SHA256 --model all
    python src/models/predict.py --input final_dataset_validation/dynamic_features_final.csv --sha256 FULL_SHA256 --model dynamic

For --model dynamic/combined/all with a static-only CSV, the script looks up the
matching SHA-256 in final_dataset_validation/dynamic_features_final.csv; and
vice versa for a dynamic-only CSV. Flat JSON files containing precomputed
features are also supported (these are NOT event-trace JSON files).

Never feed raw executables into this tool or load untrusted joblib models.
The exported models were trained on the final examples: scores on those
examples are in-sample demonstrations, not independent security verdicts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "final_dataset_validation"
DEFAULT_MODEL_DIR = ROOT / "artifacts" / "final_predictors"
HASH_PATTERN = re.compile(r"^[a-fA-F0-9]{64}$")


def read_record(path: Path, sha256: str | None) -> dict:
    if not path.is_file():
        raise ValueError(f"Missing input file: {path}")
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Feature JSON must be a flat object")
        if "events" in data:
            raise ValueError("Event-trace JSON is not a feature record. Run build_dynamic_features.py first.")
        if sha256 and str(data.get("sha256", "")).lower() != sha256.lower():
            raise ValueError("JSON SHA-256 does not match --sha256")
        return data
    if path.suffix.lower() != ".csv":
        raise ValueError("Only sanitized .csv or flat feature .json inputs are supported")
    if not sha256 or not HASH_PATTERN.fullmatch(sha256):
        raise ValueError("CSV inputs require --sha256 with a full 64-character hash")
    df = pd.read_csv(path, dtype={"sha256": "string"})
    if "sha256" not in df.columns:
        raise ValueError(f"{path.name} has no sha256 column")
    hits = df.loc[df["sha256"].str.lower() == sha256.lower()]
    if len(hits) != 1:
        raise ValueError(f"Expected one row for SHA-256 in {path.name}; found {len(hits)}")
    return hits.iloc[0].to_dict()


def construct_features(spec: dict, record: dict) -> pd.DataFrame:
    columns = spec["feature_columns_in_order"]
    if not isinstance(columns, list) or not columns or len(columns) != len(set(columns)):
        raise ValueError("Invalid model feature metadata")
    missing = [key for key in columns if key not in record]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    data = pd.DataFrame([{col: record[col] for col in columns}], columns=columns)
    for col in columns:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    numeric = data.to_numpy(dtype=float)
    if np.isinf(numeric).any():
        raise ValueError("Infinite feature values are invalid")
    if np.isnan(numeric).all():
        raise ValueError("All features missing; cannot predict")
    return data


def main() -> None:
    ap = argparse.ArgumentParser(description="Detonation Chamber | FINAL offline demo prediction")
    ap.add_argument("--input", required=True, type=Path, help="Sanitized feature CSV or flat feature JSON")
    ap.add_argument("--sha256", help="Full 64-character SHA-256 required to select CSV row")
    ap.add_argument("--model", choices=["static", "dynamic", "combined", "all"], default="static")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR,
                    help="Local trusted final_predictors directory")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR,
                    help="Final validated CSV directory for supplemental features")
    args = ap.parse_args()

    try:
        if args.sha256 and not HASH_PATTERN.fullmatch(args.sha256):
            raise ValueError("--sha256 must have exactly 64 hexadecimal characters")
        model_dir = args.model_dir.resolve()
        info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
        models = info["models"]
        wanted = ["static", "dynamic", "combined"] if args.model == "all" else [args.model]
        record = read_record(args.input, args.sha256)
        sha = args.sha256 or record.get("sha256")
        if sha and not HASH_PATTERN.fullmatch(str(sha)):
            raise ValueError("Feature record contains invalid SHA-256")
        sha = str(sha).lower() if sha else None

        # Supplemental lookup is by executable hash, never row number or run ID.
        required = {feature for kind in wanted for feature in models[kind]["feature_columns_in_order"]}
        if not required.issubset(record) and sha:
            for filename in ("static_ready.csv", "dynamic_features_final.csv"):
                if required.issubset(record):
                    break
                path = (args.data_dir / filename).resolve()
                if path == args.input.resolve() or not path.is_file():
                    continue
                try:
                    extra = read_record(path, sha)
                except ValueError as exc:
                    if "Expected one row" in str(exc):
                        continue
                    raise
                for key, value in extra.items():
                    if key not in record or pd.isna(record[key]):
                        record[key] = value
        print("Detonation Chamber | FINAL demonstration prediction")
        if sha:
            print(f"SHA-256: {sha}")
        for kind in wanted:
            spec = models[kind]
            filename = spec["file"]
            if Path(filename).name != filename or not filename.endswith(".joblib"):
                raise ValueError(f"Unsafe model filename for {kind}")
            X = construct_features(spec, record)
            # joblib deserializes Python objects: load ONLY self-trained, trusted artifacts.
            model = joblib.load(model_dir / filename)
            result = int(model.predict(X)[0])
            if result not in (0, 1):
                raise ValueError(f"Unexpected label for {kind}: {result}")
            print(f"{kind.capitalize()}: {'Malware' if result else 'Benign'}")
            if hasattr(model, "predict_proba") and 1 in model.classes_:
                score = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
                print(f"  Malware-class model score: {score:.3f} (NOT calibrated)")
        print("DEMO ONLY: Exported models are trained on the available final dataset.")
        print("Use the held-out reports to evaluate detection performance.")
    except (ValueError, KeyError, OSError, json.JSONDecodeError, TypeError) as exc:
        ap.exit(2, f"Input/model error: {exc}\n")


if __name__ == "__main__":
    main()
