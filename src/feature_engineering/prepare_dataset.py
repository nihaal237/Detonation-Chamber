"""Prepare and audit the Detonation Chamber final handoff (data only).

Run from the repository root:
    python src/feature_engineering/prepare_dataset.py Detonation_Chamber_Dataset_FINAL.zip

No executable samples are extracted or run. This step does NOT train a model.
Outputs are saved under final_dataset_validation/ unless --output-dir is supplied.

Important: the handover summary and the included CSV currently differ in their
counts. This script reports what is actually present without silently changing it.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SHA = re.compile(r"^[a-f0-9]{64}$")
FEATURES = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports",
    "entry_point", "average_section_entropy", "maximum_section_entropy",
    "minimum_section_entropy", "high_entropy_sections", "registry_api_count",
    "network_api_count", "process_api_count", "file_api_count",
    "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]
EVENT_TYPES = {
    "process_create", "file_create", "file_modify", "file_delete",
    "registry_set", "registry_delete", "network_attempt",
}


def csv_rows(zf, name):
    with zf.open(name) as fh:
        return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", newline="")))


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha_value(value):
    return str(value or "").strip().lower()


def usable_static(row):
    values = [str(row.get(k, "") or "").strip() for k in FEATURES]
    if not all(values):
        return False
    try:
        return all(math.isfinite(float(v)) for v in values)
    except (ValueError, TypeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Final dataset ZIP")
    parser.add_argument("--output-dir", type=Path, default=Path("final_dataset_validation"))
    args = parser.parse_args()
    if not args.archive.is_file():
        parser.error(f"Archive not found: {args.archive}")

    issues = []
    with zipfile.ZipFile(args.archive) as zf:
        names = set(zf.namelist())
        for required in ("dataset_all.csv", "superseded_runs.csv"):
            if required not in names:
                raise SystemExit(f"Required file missing: {required}")
        table = csv_rows(zf, "dataset_all.csv")
        duplicates = csv_rows(zf, "superseded_runs.csv")
        if not table:
            raise SystemExit("dataset_all.csv is empty")
        required_columns = set(FEATURES + ["sha256", "class_label", "is_malware", "superseded", "dynamic_status", "event_count", "run_id"])
        missing = required_columns - set(table[0])
        if missing:
            raise SystemExit(f"Missing required CSV columns: {sorted(missing)}")

        by_sha = defaultdict(list)
        for row in table:
            row["sha256"] = sha_value(row["sha256"])
            if not SHA.fullmatch(row["sha256"]):
                raise SystemExit(f"Malformed SHA-256 in CSV: {row['sha256']!r}")
            if row["is_malware"] not in ("0", "1"):
                raise SystemExit(f"Invalid malware label: {row['run_id']}")
            if (row["class_label"] == "Benign") != (row["is_malware"] == "0"):
                raise SystemExit(f"Class mismatch: {row['run_id']}")
            by_sha[row["sha256"]].append(row)

        active = [r for r in table if str(r["superseded"]).strip().lower() == "no"]
        other_status = sorted({str(r["superseded"]).strip().lower() for r in table} - {"yes", "no"})
        if other_status:
            raise SystemExit(f"Unknown superseded values: {other_status}")
        active_sha = [r["sha256"] for r in active]
        if len(active_sha) != len(set(active_sha)):
            raise SystemExit("Duplicate active SHA-256 after filtering; review before modeling")
        by_active_sha = {r["sha256"]: r for r in active}
        run_ids = {r["run_id"] for r in table}
        active_run_id_counts = Counter(r["run_id"] for r in active)
        reused_run_ids = {k: n for k, n in active_run_id_counts.items() if n > 1}
        if reused_run_ids:
            issues.append(f"Run IDs reused for distinct active SHA-256 values: {reused_run_ids}")

        # Duplicate audit: most of the 9 historical runs are represented ONLY
        # by JSONs, not additional rows in dataset_all.csv.
        audit = []
        excluded_run_names = set()
        for d in duplicates:
            old, keep = d["superseded_run"], d["keep_run"]
            excluded_run_names.add(old)
            audit.append({
                "superseded_run": old,
                "keep_run": keep,
                "sha256": d["sha256"],
                "old_present_in_csv": str(old in run_ids).lower(),
                "keep_present_in_csv": str(keep in run_ids).lower(),
                "reason": d.get("reason", ""),
            })

        static = [r for r in active if usable_static(r)]
        for r in active:
            if r not in static and any(str(r.get(k, "") or "").strip() for k in FEATURES):
                issues.append(f"Partial/invalid static features: {r['run_id']}")
        static_shas = {r["sha256"] for r in static}

        # Process only JSON records referenced by active completed CSV rows.
        # Never let a pilot replay or unrelated test become a model example.
        log_by_sha = defaultdict(list)
        json_total = 0
        invalid_logs = []
        for name in sorted(names):
            if not (name.startswith("dynamic/") and name.endswith(".json")):
                continue
            json_total += 1
            parts = Path(name).parts
            if len(parts) != 3:
                invalid_logs.append(f"Unexpected JSON layout: {name}")
                continue
            run_id = parts[1]
            try:
                log = json.loads(zf.read(name))
                sha = sha_value(log.get("sha256"))
                if not SHA.fullmatch(sha) or sha != Path(name).stem.lower():
                    raise ValueError("SHA in JSON differs from filename")
                if not isinstance(log.get("events"), list):
                    raise ValueError("Missing events list")
                seconds = float(log.get("observation_seconds", 0))
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid observation_seconds")
                if not isinstance(log.get("monitoring_coverage"), dict):
                    raise ValueError("Missing monitoring_coverage")
                for ev in log["events"]:
                    if not isinstance(ev, dict) or ev.get("type") not in EVENT_TYPES:
                        raise ValueError("Invalid event type")
                    t = float(ev.get("t_seconds", -1))
                    if not math.isfinite(t) or not 0 <= t <= seconds:
                        raise ValueError("Event timestamp outside observation")
                log_by_sha[sha].append({"sha256": sha, "run_id_in_path": run_id,
                                        "json_path": name, "observation_seconds": seconds,
                                        "event_count_from_json": len(log["events"]),
                                        "run_status_from_json": str(log.get("run_status", ""))})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                invalid_logs.append(f"{name}: {exc}")
        if invalid_logs:
            raise SystemExit("Invalid JSON logs:\n" + "\n".join(invalid_logs[:20]))

        dynamic = []
        missing_dynamic = []
        duplicates_resolved = []
        for row in active:
            sha = row["sha256"]
            options = [x for x in log_by_sha.get(sha, []) if x["run_id_in_path"] not in excluded_run_names]
            if row["dynamic_status"] != "completed":
                if options:
                    issues.append(f"JSON exists but CSV status is {row['dynamic_status']}: {row['run_id']}")
                continue
            if not options:
                missing_dynamic.append(row["run_id"])
                continue
            # Prefer the exact run ID claimed by the current dataset row.
            matching = [x for x in options if x["run_id_in_path"] == row["run_id"]]
            if len(matching) == 1:
                selected = matching[0]
            elif len(options) == 1:
                selected = options[0]
                issues.append(f"No matching run_id path; accepted sole log for {row['run_id']}")
            else:
                raise SystemExit(f"Ambiguous logs for active sample {row['run_id']} ({sha})")
            if len(log_by_sha[sha]) > 1:
                duplicates_resolved.append(row["run_id"])
            count_from_csv = str(row.get("event_count", "") or "").strip()
            if count_from_csv and int(float(count_from_csv)) != selected["event_count_from_json"]:
                issues.append(f"CSV vs JSON event count differs: {row['run_id']} ({count_from_csv} vs {selected['event_count_from_json']})")
            dynamic.append({**selected, "class_label": row["class_label"],
                            "is_malware": row["is_malware"],
                            "static_available": str(sha in static_shas).lower(),
                            "thin_data": str(row.get("thin_data", "")),
                            "crash_events": str(row.get("crash_events", "")),
                            "dynamic_status": row["dynamic_status"]})

        present_active = set(by_active_sha)
        outside = [(sha, r["run_id_in_path"]) for sha, logs in log_by_sha.items()
                   for r in logs if sha not in present_active]
        if missing_dynamic:
            issues.append(f"Completed rows missing matching JSON: {missing_dynamic}")
        active_rich = [r for r in dynamic if r["event_count_from_json"] > 10]
        by_family = Counter(r["class_label"] for r in dynamic)
        rich_family = Counter(r["class_label"] for r in active_rich)
        dyn_cols = ["sha256", "class_label", "is_malware", "run_id_in_path", "json_path",
                    "observation_seconds", "event_count_from_json", "run_status_from_json",
                    "static_available", "thin_data", "crash_events", "dynamic_status"]
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        save_csv(output / "filtered_dataset_all.csv", active, list(table[0]))
        save_csv(output / "static_ready.csv", static, ["sha256", "class_label", "is_malware"] + FEATURES)
        save_csv(output / "dynamic_manifest.csv", dynamic, dyn_cols)
        save_csv(output / "combined_manifest.csv", [r for r in dynamic if r["static_available"] == "true"], dyn_cols)
        save_csv(output / "missing_static_for_dynamic.csv", [r for r in dynamic if r["static_available"] == "false"], dyn_cols)
        save_csv(output / "superseded_audit.csv", audit, ["superseded_run", "keep_run", "sha256", "old_present_in_csv", "keep_present_in_csv", "reason"])
        counts = []
        for label in sorted({r["class_label"] for r in active}):
            counts.append({"class_label": label,
                           "active_rows": sum(r["class_label"] == label for r in active),
                           "completed_json": by_family[label],
                           "rich_gt_10_events": rich_family[label]})
        save_csv(output / "family_counts.csv", counts, ["class_label", "active_rows", "completed_json", "rich_gt_10_events"])
        report = [
            "Detonation Chamber | FINAL handoff audit (no model training)",
            f"Archive: {args.archive.name}",
            f"Archive SHA-256: {hashlib.sha256(args.archive.read_bytes()).hexdigest()}",
            f"CSV rows (all): {len(table)}",
            f"CSV rows flagged superseded: {len(table) - len(active)}",
            f"Active unique CSV samples: {len(active)}",
            f"Active reused run IDs: {reused_run_ids}",
            f"Superseded-run manifest entries: {len(duplicates)} (some log-only)",
            f"Static ready: {len(static)}",
            f"JSON files in ZIP: {json_total}",
            f"Completed active samples with selected JSON: {len(dynamic)}",
            f"Rich completed runs (>10 events): {len(active_rich)}",
            f"Matched static + dynamic: {sum(r['static_available']=='true' for r in dynamic)}",
            f"Logs outside active CSV (including lab tests): {len(outside)}",
            "Counts by category (completed / rich):",
            *[f"  {r['class_label']}: {r['completed_json']} / {r['rich_gt_10_events']}" for r in counts],
            "Handover brief reports 231 completed and 133 usable; compare before final reporting.",
            f"Audit notices: {len(issues)}",
            *[f"  - {issue}" for issue in issues[:40]],
            "No malware binaries were extracted or executed.",
        ]
        (output / "validation_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
        (output / "audit_details.json").write_text(json.dumps({"source": str(args.archive),
                     "counts_by_family": counts, "outside_active_logs": outside,
                     "duplicates_resolved": duplicates_resolved,
                     "notices": issues}, indent=2), encoding="utf-8")
        print("\n".join(report))
        print(f"Saved audit files to: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
