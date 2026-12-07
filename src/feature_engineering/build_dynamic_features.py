"""Build reproducible dynamic features from the audited final sandbox logs.

Run from repository root AFTER prepare_dataset.py:
    python src/feature_engineering/build_dynamic_features.py \
        Detonation_Chamber_Dataset_FINAL.zip

Reads selected JSON paths from final_dataset_validation/dynamic_manifest.csv.
Never extracts or launches an executable. Does not train a model.
"""

import argparse
import csv
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path

EVENT_TYPES = (
    "process_create", "file_create", "file_modify", "file_delete",
    "registry_set", "registry_delete",
)
RAW_COUNTS = tuple(f"{kind}_count" for kind in EVENT_TYPES)
UNIQUE_COUNTS = ("unique_file_paths_written", "unique_registry_keys_written")
COUNT_FEATURES = RAW_COUNTS + UNIQUE_COUNTS
TRANSFORMED_FEATURES = tuple(f"log1p_{column}" for column in COUNT_FEATURES)
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def normalize_object(value):
    """Normalize path/key case and separators for *distinct* object counting."""
    if not isinstance(value, str):
        return None
    value = value.strip().replace("/", "\\").casefold()
    return value if value else None


def row_for_log(record, log):
    sha = record["sha256"].strip().lower()
    if log.get("sha256", "").strip().lower() != sha:
        raise ValueError(f"JSON SHA mismatch: {record['json_path']}")
    if log.get("run_status") != "completed":
        raise ValueError(f"Expected completed run: {record['json_path']}")
    observation = float(log.get("observation_seconds", 0))
    if not math.isfinite(observation) or observation <= 0:
        raise ValueError(f"Invalid observation duration: {record['json_path']}")
    coverage = log.get("monitoring_coverage")
    if not isinstance(coverage, dict):
        raise ValueError(f"Missing monitoring coverage: {record['json_path']}")
    if not isinstance(log.get("events"), list):
        raise ValueError(f"Events missing: {record['json_path']}")

    # These six features must be observable in the run; an unobserved category
    # is UNKNOWN, not zero. Fail loudly instead of inventing absent activity.
    not_observed = [k for k in EVENT_TYPES if coverage.get(k) is not True]
    if not_observed:
        raise ValueError(f"Unobserved behavior categories for {sha}: {not_observed}")

    counts = Counter()
    paths, registry_keys = set(), set()
    for event in log["events"]:
        if not isinstance(event, dict):
            raise ValueError(f"Malformed event for {sha}")
        kind = event.get("type")
        timestamp = float(event.get("t_seconds", -1))
        if not math.isfinite(timestamp) or timestamp < 0 or timestamp > observation:
            raise ValueError(f"Invalid event timestamp for {sha}: {timestamp}")
        if kind not in EVENT_TYPES and kind != "network_attempt":
            raise ValueError(f"Unexpected event type for {sha}: {kind}")
        if kind == "network_attempt":
            continue  # unavailable/partially observed, even if some logs contain it
        counts[kind] += 1
        details = event.get("details") or {}
        if not isinstance(details, dict):
            raise ValueError(f"Malformed event details for {sha}")
        if kind in ("file_create", "file_modify", "file_delete"):
            path = normalize_object(details.get("path"))
            if path is not None:
                paths.add(path)
        if kind in ("registry_set", "registry_delete"):
            key = normalize_object(details.get("key"))
            if key is not None:
                registry_keys.add(key)

    result = {
        "sha256": sha,
        "run_id": record["run_id_in_path"],
        "class_label": record["class_label"],
        "is_malware": int(record["is_malware"]),
        "json_path": record["json_path"],
        "observation_seconds": observation,
        "total_observed_events": len(log["events"]),
        "excluded_network_events": sum(e.get("type") == "network_attempt" for e in log["events"]),
        "thin_data": int(len(log["events"]) <= 10),
        "crash_events": record.get("crash_events", ""),
        "static_available": record.get("static_available", ""),
    }
    for kind in EVENT_TYPES:
        result[f"{kind}_count"] = counts[kind]
    result["unique_file_paths_written"] = len(paths)
    result["unique_registry_keys_written"] = len(registry_keys)
    for feature in COUNT_FEATURES:
        result[f"log1p_{feature}"] = round(math.log1p(result[feature]), 8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Final handoff archive ZIP")
    parser.add_argument("--manifest", type=Path, default=Path("final_dataset_validation/dynamic_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("final_dataset_validation"))
    args = parser.parse_args()
    if not args.archive.is_file() or not args.manifest.is_file():
        parser.error("Missing ZIP or audited dynamic manifest; run prepare_dataset.py first")
    manifest = read_csv(args.manifest)
    if not manifest:
        raise SystemExit("No dynamic records in manifest")
    paths = [r["json_path"] for r in manifest]
    shas = [r["sha256"].strip().lower() for r in manifest]
    if len(shas) != len(set(shas)) or any(not SHA256.fullmatch(s) for s in shas):
        raise SystemExit("Duplicate or malformed SHA-256 in dynamic manifest")
    if len(paths) != len(set(paths)):
        raise SystemExit("The same JSON path was selected more than once")

    rows = []
    with zipfile.ZipFile(args.archive) as archive:
        archive_members = set(archive.namelist())
        for record in manifest:
            path = record["json_path"]
            if path not in archive_members or not path.startswith("dynamic/") or not path.endswith(".json"):
                raise SystemExit(f"Selected JSON missing or invalid path: {path}")
            log = json.loads(archive.read(path))
            rows.append(row_for_log(record, log))
    columns = [
        "sha256", "run_id", "class_label", "is_malware", "json_path",
        "observation_seconds", "total_observed_events", "excluded_network_events",
        "thin_data", "crash_events", "static_available",
        *COUNT_FEATURES, *TRANSFORMED_FEATURES,
    ]
    csv_path = args.output_dir / "dynamic_features_final.csv"
    write_csv(csv_path, rows, columns)
    feature_config = {
        "source_manifest": str(args.manifest),
        "input_samples": len(rows),
        "raw_feature_columns": list(COUNT_FEATURES),
        "model_feature_columns": list(TRANSFORMED_FEATURES),
        "transform": "numpy.log1p equivalent: natural log(1 + count), applied independently to nonnegative event and distinct-object counts",
        "excluded": ["network_attempt", "run_id", "json_path", "is_malware", "class_label", "thin_data", "crash_events", "total_observed_events", "observation_seconds"],
        "notes": [
            "Reported category labels are MalwareBazaar tags, not independently verified.",
            "Counts represent normalized/coalesced captured writes and child process creations, not raw Windows operations.",
            "No dynamic records were synthesized for missing or incomplete runs.",
            "The CSV contains both raw and log-transformed counts for audit; use only model_feature_columns as model input.",
            "Unlike standardization, log1p uses no fitted parameters and can safely be computed before a train/test split.",
            "Normalization of Windows file paths is approximate; different aliases may still name the same path.",
        ],
    }
    config_path = args.output_dir / "dynamic_feature_schema.json"
    config_path.write_text(json.dumps(feature_config, indent=2), encoding="utf-8")
    print("Detonation Chamber | FINAL dynamic feature engineering")
    print(f"Audited completed logs: {len(rows)}")
    print(f"Rich logs (>10 events): {sum(x['total_observed_events'] > 10 for x in rows)}")
    print(f"Thin logs (<=10 events): {sum(x['total_observed_events'] <= 10 for x in rows)}")
    print(f"Network-tagged events excluded: {sum(x['excluded_network_events'] for x in rows)}")
    print(f"Dynamic input features: {len(TRANSFORMED_FEATURES)} log1p-transformed features")
    print(f"Maximum captured file-modify count: {max(x['file_modify_count'] for x in rows)}")
    print(f"Saved features: {csv_path}")
    print(f"Saved schema: {config_path}")
    print("No model was trained. Existing dashboard/models/reports were not changed.")


if __name__ == "__main__":
    main()
