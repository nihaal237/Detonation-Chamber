"""Export per-sample data for the website's Sample analysis page.

From the repository root, after Steps 1, 2 and export_final_models.py:
    python src/dashboard/export_website_samples.py

Writes sanitized metadata only (no executables) to website/data/:
  samples.json/.js      every static record: 17 static features, behavior
                        features, cumulative 10/30/60/180 s counts and the
                        in-sample demo predictions of the three exported models
  events/<sha256>.json  first 200 observed events of each behavioral log

Mirrors src/dashboard/app.py. Models and the archive are optional: without
them the page still shows features, just no predictions or timeline.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "final_dataset_validation"
MODELS_DIR = ROOT / "artifacts" / "final_predictors"
ARCHIVE = ROOT / "Detonation_Chamber_Dataset_FINAL.zip"
OUT = ROOT / "website" / "data"
EVENT_TYPES = ["process_create", "file_create", "file_modify", "file_delete", "registry_set", "registry_delete"]
WINDOWS = (10, 30, 60, 180)
MAX_EVENTS = 200
STATIC_FEATURES = [
    "file_size", "machine_type", "number_of_sections", "number_of_imports", "entry_point",
    "average_section_entropy", "maximum_section_entropy", "minimum_section_entropy",
    "high_entropy_sections", "registry_api_count", "network_api_count", "process_api_count",
    "file_api_count", "imports_registry_api", "imports_network_api", "imports_process_api",
    "imports_file_api",
]
BEHAVIOR_FIELDS = ["total_observed_events", "observation_seconds", "thin_data",
                   "unique_file_paths_written", "unique_registry_keys_written",
                   *[f"{k}_count" for k in EVENT_TYPES]]


def num(value):
    """JSON-safe number: NaN/inf become null, integral floats become ints."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return int(v) if v.is_integer() else round(v, 6)


def load_models(models_dir):
    info_path = models_dir / "model_info.json"
    if not info_path.is_file():
        return None, {}
    import joblib  # Pickle-based: only load the project's own trusted export.
    info = json.loads(info_path.read_text(encoding="utf-8"))
    models = {}
    for kind in ("static", "dynamic", "combined"):
        spec = info["models"][kind]
        path = models_dir / spec["file"]
        if path.parent.resolve() != models_dir.resolve() or path.suffix != ".joblib" or not path.is_file():
            raise SystemExit(f"Missing/unsafe model path for {kind}")
        models[kind] = (joblib.load(path), spec["feature_columns_in_order"])
    return info, models


def infer(model_entry, values):
    model, cols = model_entry
    if any(c not in values for c in cols):
        return None
    x = pd.DataFrame([{c: values[c] for c in cols}], columns=cols).apply(pd.to_numeric, errors="coerce")
    label = int(model.predict(x)[0])
    score = None
    if hasattr(model, "predict_proba") and 1 in list(model.classes_):
        score = float(model.predict_proba(x)[0][list(model.classes_).index(1)])
    return {"label": "Malware" if label == 1 else "Benign", "score": None if score is None else round(score, 4)}


def read_log(archive, entry, sha):
    if not entry.startswith("dynamic/") or not entry.endswith("/" + sha + ".json") or ".." in Path(entry).parts:
        raise ValueError(f"Unsafe or mismatched JSON path: {entry}")
    info = archive.getinfo(entry)
    if info.file_size > 32_000_000:
        raise ValueError("Log exceeds 32 MB safety limit")
    doc = json.loads(archive.read(info))
    if str(doc.get("sha256", "")).lower() != sha or not isinstance(doc.get("events"), list):
        raise ValueError(f"Log hash/events invalid: {entry}")
    return doc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--archive", type=Path, default=ARCHIVE)
    ap.add_argument("--output-dir", type=Path, default=OUT)
    args = ap.parse_args()
    static_csv, dynamic_csv = args.data_dir / "static_ready.csv", args.data_dir / "dynamic_features_final.csv"
    for p in (static_csv, dynamic_csv):
        if not p.is_file():
            raise SystemExit(f"Missing {p}. Run Steps 1 and 2 first.")
    static = pd.read_csv(static_csv, dtype={"sha256": str})
    dynamic = pd.read_csv(dynamic_csv, dtype={"sha256": str})
    for t in (static, dynamic):
        t["sha256"] = t.sha256.str.strip().str.lower()
    if static.sha256.duplicated().any() or dynamic.sha256.duplicated().any():
        raise SystemExit("Duplicate hashes in final feature tables")
    dyn_index = dynamic.set_index("sha256", drop=False)
    info, models = load_models(args.models_dir.resolve())
    archive = zipfile.ZipFile(args.archive) if args.archive.is_file() else None

    out = args.output_dir.resolve()
    (out / "events").mkdir(parents=True, exist_ok=True)
    samples = []
    for row in static.itertuples(index=False):
        r = row._asdict()
        sha = r["sha256"]
        item = {"sha256": sha, "class_label": r.get("class_label") or "Unknown",
                "is_malware": int(r["is_malware"]),
                "static": {f: num(r[f]) for f in STATIC_FEATURES},
                "behavior": None, "windows": None, "events": False, "predictions": {}}
        values = {f: r[f] for f in STATIC_FEATURES}
        if models:
            item["predictions"]["static"] = infer(models["static"], values)
        if sha in dyn_index.index:
            b = dyn_index.loc[sha]
            item["behavior"] = {f: num(b[f]) for f in BEHAVIOR_FIELDS}
            if models:
                values.update({c: b[c] for c in models["dynamic"][1]})
                item["predictions"]["dynamic"] = infer(models["dynamic"], values)
                item["predictions"]["combined"] = infer(models["combined"], values)
            if archive is not None:
                log = read_log(archive, str(b["json_path"]), sha)
                observed = sorted((e for e in log["events"] if e.get("type") in EVENT_TYPES),
                                  key=lambda e: float(e["t_seconds"]))
                duration = float(log.get("observation_seconds", 180))
                item["windows"] = {str(w): {k: sum(1 for e in observed if e["type"] == k and float(e["t_seconds"]) <= w)
                                            for k in EVENT_TYPES} for w in WINDOWS if w <= duration}
                events = [{"t": round(float(e["t_seconds"]), 3), "type": e["type"], "source": e.get("source", ""),
                           "details": json.dumps(e.get("details", {}), ensure_ascii=False)[:260]}
                          for e in observed[:MAX_EVENTS]]
                (out / "events" / f"{sha}.json").write_text(
                    json.dumps({"total": len(observed), "events": events}, ensure_ascii=False), encoding="utf-8")
                item["events"] = True
        samples.append(item)
    if archive is not None:
        archive.close()

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "static_records": len(static), "behavioral_records": len(dynamic),
        "has_models": bool(models), "has_logs": archive is not None,
        "cohorts": {k: v.get("training_samples") for k, v in (info or {}).get("models", {}).items()},
        "static_features": STATIC_FEATURES, "event_types": EVENT_TYPES,
        "samples": samples,
    }
    (out / "samples.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    # Same data as a script, so sample.html also works when opened as a local file.
    (out / "samples.js").write_text("window.DC_SAMPLES = " + json.dumps(payload, ensure_ascii=False) + ";\n",
                                    encoding="utf-8")
    print(f"Exported {len(samples)} samples to {out} | models: {bool(models)} | logs: {archive is not None}")
    print("Sanitized metadata only. Predictions are in-sample demonstrations, not held-out results.")


if __name__ == "__main__":
    main()
