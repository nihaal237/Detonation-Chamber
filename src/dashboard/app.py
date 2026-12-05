"""Detonation Chamber â€” static, dynamic, and combined demonstration dashboard (Step 19).

From repository root:
    python -m streamlit run src/dashboard/app.py

Only reads sanitized static features, behavioral JSON, and a locally trusted model.
It never opens or executes an .exe file.
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "handoff3_validation" / "static_ready.csv"
MODEL_DIR = ROOT / "artifacts" / "static_predictor"
MODEL = MODEL_DIR / "static_random_forest.joblib"
INFO = MODEL_DIR / "model_info.json"
HANDOFF = ROOT / "Handoff3_for_Nihaal.zip"
BEHAVIOR_DIR = ROOT / "artifacts" / "behavior_predictors"
BEHAVIOR_INFO = BEHAVIOR_DIR / "model_info.json"
EVENT_TYPES = ["process_create", "file_create", "file_modify", "file_delete", "registry_set", "registry_delete"]
WINDOWS = [10, 30, 60, 180]
HASH_RE = re.compile(r"[a-f0-9]{64}")

st.set_page_config(page_title="Detonation Chamber", page_icon="ðŸ›¡ï¸", layout="wide")
st.title("ðŸ›¡ï¸ Detonation Chamber")
st.caption("Static + behavioral analysis â€¢ Research demonstration â€¢ No executable files opened or run")

@st.cache_data(show_spinner=False)
def read_dataset(path: str, modified: float) -> pd.DataFrame:
    del modified
    frame = pd.read_csv(path, dtype={"sha256": "string"})
    if "sha256" not in frame or frame.sha256.isna().any() or frame.sha256.duplicated().any():
        raise ValueError("Sample hashes must be unique and nonempty")
    return frame

@st.cache_resource(show_spinner=False)
def load_trusted_model(path: str, modified: float):
    del modified
    # joblib uses pickle: load ONLY the locally exported, trusted file.
    return joblib.load(path)

if not DATA.is_file() or not MODEL.is_file() or not INFO.is_file():
    st.error("Required local files not found. Run prepare_dataset.py and export_static_model.py first.")
    st.code("handoff3_validation/static_ready.csv\nartifacts/static_predictor/static_random_forest.joblib\nartifacts/static_predictor/model_info.json")
    st.stop()

try:
    info = json.loads(INFO.read_text(encoding="utf-8"))
    features = info["feature_columns_in_order"]
    if len(features) != 17 or len(features) != len(set(features)):
        raise ValueError("Expected 17 unique static feature names in metadata")
    df = read_dataset(str(DATA), DATA.stat().st_mtime)
    missing = set(features).difference(df.columns)
    if missing:
        raise ValueError(f"Missing dataset features: {sorted(missing)}")
    model = load_trusted_model(str(MODEL), MODEL.stat().st_mtime)
except (ValueError, OSError, KeyError, json.JSONDecodeError, ImportError) as exc:
    st.error(f"Could not initialize dashboard: {exc}")
    st.stop()

def predict_from_saved_model(model_file: Path, names: list[str], values: dict[str, float]) -> tuple[str, float | None]:
    """Use only our locally generated trusted models, in their saved feature order."""
    if not model_file.is_file():
        raise FileNotFoundError(f"Missing demonstration model: {model_file.name}")
    if len(names) != len(set(names)) or not names:
        raise ValueError("Invalid feature list in saved model metadata")
    missing = set(names) - set(values)
    if missing:
        raise ValueError(f"Missing input features: {sorted(missing)}")
    input_frame = pd.DataFrame([{name: values[name] for name in names}], columns=names)
    input_frame = input_frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(input_frame.to_numpy(dtype=float)).all():
        raise ValueError("Feature input contains invalid numbers")
    saved = load_trusted_model(str(model_file), model_file.stat().st_mtime)
    result = int(saved.predict(input_frame)[0])
    raw_score = None
    if hasattr(saved, "predict_proba") and 1 in list(saved.classes_):
        classes = list(saved.classes_)
        raw_score = float(saved.predict_proba(input_frame)[0][classes.index(1)])
    return ("Malware" if result == 1 else "Benign", raw_score)


def show_prediction_comparison(static_label: str, static_score: float | None,
                               dynamic_counts: dict[str, int] | None) -> None:
    st.subheader("Static vs dynamic vs combined predictions")
    st.caption("Locally trained Random Forest demonstration models. Scores are not calibrated probabilities.")
    columns = st.columns(3)
    with columns[0]:
        st.markdown("**Static**")
        st.metric("Prediction", static_label)
        st.caption("Score: " + (f"{static_score:.3f}" if static_score is not None else "unavailable"))
    if dynamic_counts is None:
        for box, kind in zip(columns[1:], ["Dynamic", "Combined"]):
            with box:
                st.markdown(f"**{kind}**")
                st.metric("Prediction", "Unavailable")
                st.caption("No matching 180-second behavioral record")
        return
    if not BEHAVIOR_INFO.is_file():
        for box, kind in zip(columns[1:], ["Dynamic", "Combined"]):
            with box:
                st.markdown(f"**{kind}**")
                st.metric("Prediction", "Unavailable")
                st.caption("Run export_behavior_models.py first")
        return
    try:
        metadata = json.loads(BEHAVIOR_INFO.read_text(encoding="utf-8"))
        if int(metadata.get("window_seconds", 0)) != 180:
            raise ValueError("Expected 180-second behavioral models")
        values = {name: float(record[name]) for name in features}
        values.update(dynamic_counts)
        for box, kind in zip(columns[1:], ["dynamic", "combined"]):
            spec = metadata["models"][kind]
            names = spec["feature_columns_in_order"]
            model_file = BEHAVIOR_DIR / spec["file"]
            # Avoid unintentionally loading any model outside our artifact folder.
            if model_file.parent.resolve() != BEHAVIOR_DIR.resolve() or model_file.suffix != ".joblib":
                raise ValueError("Unexpected artifact path")
            label, score_value = predict_from_saved_model(model_file, names, values)
            with box:
                st.markdown(f"**{kind.title()}**")
                st.metric("Prediction", label)
                st.caption("Score: " + (f"{score_value:.3f}" if score_value is not None else "unavailable"))
    except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
        st.warning(f"Dynamic/combined prediction unavailable: {exc}")
    st.caption("Models use different training cohorts (155 static / 85 dynamic / 77 paired). "
               "Their displayed scores are not directly comparable measures of accuracy. "
               "Current selected records were used for training: these are in-sample demonstrations, NOT security verdicts.")

with st.sidebar:
    st.header("Sample selection")
    st.caption(f"{len(df)} samples with static features")
    class_choice = st.selectbox("Show", ["All samples", "Benign only", "Malware only"])
    subset = df
    if class_choice == "Benign only":
        subset = df[df["is_malware"] == 0]
    elif class_choice == "Malware only":
        subset = df[df["is_malware"] == 1]
    if subset.empty:
        st.info("No samples in this category")
        st.stop()
    hashes = subset["sha256"].astype(str).tolist()
    chosen = st.selectbox("Executable SHA-256", hashes, format_func=lambda s: f"{s[:12]}â€¦{s[-8:]}")
    st.caption("The selected file is a sanitized feature record, not an executable.")

sample_tab, evaluation_tab = st.tabs(["Sample analysis", "Experiments & Evaluation"])

with sample_tab:
    record = subset.loc[subset["sha256"] == chosen].iloc[0]
    try:
        X = pd.DataFrame([record[features]], columns=features).apply(pd.to_numeric, errors="raise")
        if not np.isfinite(X.to_numpy(dtype=float)).all():
            raise ValueError("Feature record contains NaN or infinity")
        pred = int(model.predict(X)[0])
        score = None
        if hasattr(model, "predict_proba"):
            classes = list(model.classes_)
            if 1 in classes:
                score = float(model.predict_proba(X)[0][classes.index(1)])
    except (ValueError, TypeError, KeyError) as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()
    
    st.subheader("Selected sample")
    st.code(chosen, language=None)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model prediction", "Malware" if pred == 1 else "Benign")
    col2.metric("Malware model score", f"{score:.3f}" if score is not None else "N/A")
    col3.metric("File size", f"{int(record['file_size']):,} bytes")
    col4.metric("PE sections", int(record["number_of_sections"]))
    
    st.warning("Demonstration only: these samples were used to train the saved model. This prediction is NOT an independent test, a calibrated probability, or a security verdict.")
    
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Static PE characteristics")
        detail = {
            "Machine type": str(int(record["machine_type"])),
            "Imported functions": int(record["number_of_imports"]),
            "Entry point": int(record["entry_point"]),
            "Mean section entropy": round(float(record["average_section_entropy"]), 3),
            "Maximum section entropy": round(float(record["maximum_section_entropy"]), 3),
            "High-entropy sections": int(record["high_entropy_sections"]),
        }
        st.dataframe(pd.DataFrame(detail.items(), columns=["Attribute", "Value"]), hide_index=True, use_container_width=True)
    with right:
        st.subheader("Imported API groups")
        api_counts = pd.DataFrame({
            "API group": ["Registry", "Network", "Process", "File"],
            "Count": [int(record[x]) for x in ["registry_api_count", "network_api_count", "process_api_count", "file_api_count"]],
        }).set_index("API group")
        if int(api_counts["Count"].sum()) == 0:
            st.info("No imports from these four API groups were detected in the static record.")
        else:
            st.bar_chart(api_counts)
    
    with st.expander("All 17 model input features"):
        st.dataframe(pd.DataFrame({"Feature": features, "Value": [float(X.iloc[0][f]) for f in features]}), hide_index=True, use_container_width=True)
    
    with st.expander("Model information and limitations"):
        st.write(f"Model type: {info.get('model_type', 'unknown')}")
        st.write(f"Training samples: {info.get('training_samples', 'unknown')}")
        st.write(f"Reported label: {record.get('class_label', 'unknown')} (not an independently validated malware family)")
        st.caption("Model trained on this dataset: displayed predictions are demonstrations, not independent performance results.")
    
    
    # Behavioral data is read from the sanitized Handoff 3 archive by hash.
    # Do not extract unknown paths or open executable files.
    @st.cache_data(show_spinner=False)
    def dynamic_index(zip_path: str, modified: float) -> dict[str, str]:
        del modified
        mapping = {}
        with zipfile.ZipFile(zip_path) as archive:
            for item in archive.infolist():
                name = item.filename
                if not name.startswith("dynamic/") or not name.endswith(".json"):
                    continue
                sample_hash = Path(name).stem.lower()
                if not HASH_RE.fullmatch(sample_hash):
                    continue
                if sample_hash in mapping:
                    raise ValueError(f"Duplicate dynamic log for {sample_hash}")
                if item.file_size > 8_000_000:
                    raise ValueError(f"Unexpectedly large normalized JSON for {sample_hash}")
                mapping[sample_hash] = name
        return mapping
    
    @st.cache_data(show_spinner=False)
    def load_behavior(zip_path: str, modified: float, entry_name: str, selected_hash: str) -> dict:
        del modified
        with zipfile.ZipFile(zip_path) as archive:
            payload = json.loads(archive.read(entry_name))
        if not isinstance(payload, dict) or str(payload.get("sha256", "")).lower() != selected_hash:
            raise ValueError("Dynamic JSON SHA-256 does not match the selected static sample")
        if payload.get("schema_version") != "1.0":
            raise ValueError("Unsupported normalized behavior schema")
        events = payload.get("events")
        coverage = payload.get("monitoring_coverage")
        if not isinstance(events, list) or not isinstance(coverage, dict):
            raise ValueError("Missing events or monitoring coverage")
        duration = float(payload.get("observation_seconds", 0))
        if not 0 < duration <= 3600:
            raise ValueError("Invalid observation duration")
        if len(events) > 300_000:
            raise ValueError("Unexpected event count")
        for event in events:
            if not isinstance(event, dict) or event.get("type") not in EVENT_TYPES + ["network_attempt"]:
                raise ValueError("Unexpected event type")
            t = float(event.get("t_seconds", -1))
            if not 0 <= t <= duration:
                raise ValueError("Event time outside observation window")
        return payload
    
    st.divider()
    st.subheader("Dynamic sandbox behavior")
    if not HANDOFF.is_file():
        show_prediction_comparison("Malware" if pred == 1 else "Benign", score, None)
        st.info("Behavioral data unavailable: Handoff3_for_Nihaal.zip is not in the project root. Static predictions still work.")
    else:
        try:
            log_lookup = dynamic_index(str(HANDOFF), HANDOFF.stat().st_mtime)
            selected_key = str(chosen).lower()
            if selected_key not in log_lookup:
                show_prediction_comparison("Malware" if pred == 1 else "Benign", score, None)
                st.info("Behavioral data unavailable for this sample. This does NOT mean zero activity.")
            else:
                log = load_behavior(str(HANDOFF), HANDOFF.stat().st_mtime, log_lookup[selected_key], selected_key)
                events = log["events"]
                coverage = log["monitoring_coverage"]
                duration = float(log["observation_seconds"])
                observed = [e for e in events if e["type"] in EVENT_TYPES]
                if (log.get("run_status") == "completed" and duration >= 180
                    and all(coverage.get(kind) is True for kind in EVENT_TYPES)):
                    dynamic_counts = {f"{kind}_count": sum(
                        e["type"] == kind and float(e["t_seconds"]) <= 180 for e in observed
                    ) for kind in EVENT_TYPES}
                else:
                    dynamic_counts = None
                show_prediction_comparison("Malware" if pred == 1 else "Benign", score, dynamic_counts)
                run_metadata = log.get("run_metadata", {})
                a, b, c, d = st.columns(4)
                a.metric("Observation", f"{duration:g} s")
                b.metric("Recorded events", len(observed))
                c.metric("Processes created", sum(e["type"] == "process_create" for e in observed))
                d.metric("Run status", str(log.get("run_status", "unknown")))
    
                st.caption("Counts are normalized/coalesced observations, not raw Windows operation totals. Root process creation is excluded by the converter.")
                counts = pd.DataFrame({
                    "Event type": EVENT_TYPES,
                    "Count": [sum(e["type"] == kind for e in observed) for kind in EVENT_TYPES],
                    "Coverage": ["Yes" if coverage.get(kind) is True else "No" if coverage.get(kind) is False else "Unknown" for kind in EVENT_TYPES],
                })
                left2, right2 = st.columns([1, 1])
                with left2:
                    st.markdown("**Behavior counts**")
                    st.dataframe(counts, hide_index=True, use_container_width=True)
                with right2:
                    st.markdown("**Event totals**")
                    if counts["Count"].sum():
                        st.bar_chart(counts.set_index("Event type")[["Count"]])
                    else:
                        st.info("No recorded events in the six monitored categories during this run.")
    
                st.markdown("**Cumulative behavior across observation windows**")
                available_windows = [w for w in WINDOWS if w <= duration]
                timeline = pd.DataFrame([
                    {"Window (s)": w, **{kind: sum(e["type"] == kind and float(e["t_seconds"]) <= w for e in observed) for kind in EVENT_TYPES}}
                    for w in available_windows
                ]) if available_windows else pd.DataFrame()
                if not timeline.empty:
                    # Numerical seconds on the x-axis prevent alphabetic ordering (10, 180, 30, 60).
                    long_timeline = timeline.melt(id_vars="Window (s)", var_name="Event type", value_name="Cumulative count")
                    chart = alt.Chart(long_timeline).mark_line(point=True).encode(
                        x=alt.X("Window (s):Q", axis=alt.Axis(values=available_windows, title="Observation window (seconds)")),
                        y=alt.Y("Cumulative count:Q", title="Cumulative recorded events", scale=alt.Scale(zero=True)),
                        color=alt.Color("Event type:N", sort=EVENT_TYPES),
                        tooltip=["Window (s):Q", "Event type:N", "Cumulative count:Q"],
                    ).properties(height=320)
                    st.altair_chart(chart, use_container_width=True)
                    with st.expander("Window-by-window counts"):
                        st.dataframe(timeline, hide_index=True, use_container_width=True)
                else:
                    st.info("No complete standard observation window for this run.")
    
                st.caption("Network monitoring was not available in the offline VM; network absence is unknown, not zero.")
                if isinstance(run_metadata, dict) and run_metadata.get("tracked_process_count") is not None:
                    st.caption(f"Tracked processes in converter: {run_metadata['tracked_process_count']}")
    
                with st.expander(f"Recorded event details ({len(observed)} non-network events)"):
                    st.caption("Showing up to the first 200 events. Details are from sanitized JSON, not raw monitoring files.")
                    filtered_events = sorted(observed, key=lambda e: float(e["t_seconds"]))
                    event_table = pd.DataFrame([
                        {"Time (s)": round(float(e["t_seconds"]), 3),
                         "Event": e["type"],
                         "Source": str(e.get("source", "")),
                         "Details": json.dumps(e.get("details", {}), ensure_ascii=False)[:350]}
                        for e in filtered_events[:200]
                    ], columns=["Time (s)", "Event", "Source", "Details"])
                    st.dataframe(event_table, hide_index=True, use_container_width=True)
                    if len(observed) > 200:
                        st.caption(f"{len(observed) - 200} additional events not displayed.")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, zipfile.BadZipFile) as exc:
            show_prediction_comparison("Malware" if pred == 1 else "Benign", score, None)
            st.error(f"Could not read behavioral data: {exc}")

with evaluation_tab:
    st.header("Experiments & Evaluation")
    st.caption("Read directly from local reports/ â€¢ Handoff 3 preliminary research results")
    st.warning("Small, non-representative dataset; reported malware categories are not independently verified. Avoid interpreting test scores as real-world detection performance.")

    REPORTS = ROOT / "reports"

    @st.cache_data(show_spinner=False)
    def read_report_csv(path: str, modified: float) -> pd.DataFrame:
        del modified
        return pd.read_csv(path)

    @st.cache_data(show_spinner=False)
    def read_report_json(path: str, modified: float) -> dict:
        del modified
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def csv_report(relative: str) -> pd.DataFrame | None:
        path = REPORTS / relative
        if not path.is_file():
            st.info(f"Report not found: reports/{relative}. Run the corresponding evaluation script.")
            return None
        try:
            return read_report_csv(str(path), path.stat().st_mtime)
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            st.error(f"Could not load reports/{relative}: {exc}")
            return None

    def json_report(relative: str) -> dict | None:
        path = REPORTS / relative
        if not path.is_file():
            st.info(f"Report not found: reports/{relative}. Run the corresponding evaluation script.")
            return None
        try:
            return read_report_json(str(path), path.stat().st_mtime)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            st.error(f"Could not load reports/{relative}: {exc}")
            return None

    def percent(v: float) -> str:
        return f"{float(v)*100:.1f}%"

    st.subheader("1. Static vs dynamic vs combined â€” matched samples")
    st.caption("Fair feature comparison: every model is tested on the same 20 held-out executables from 77 paired records.")
    paired = csv_report("real_paired_comparison/model_comparison.csv")
    if paired is not None:
        required = {"algorithm", "feature_group", "test_macro_f1", "test_balanced_accuracy", "test_accuracy", "false_positives", "false_negatives"}
        if required.issubset(paired.columns):
            paired = paired.copy()
            paired["Feature group"] = paired["feature_group"].map({"static": "Static", "dynamic": "Dynamic", "combined": "Combined"}).fillna(paired["feature_group"])
            paired["Macro-F1 (%)"] = paired["test_macro_f1"].astype(float)*100
            grouped = alt.Chart(paired).mark_bar().encode(
                x=alt.X("Feature group:N", sort=["Static", "Dynamic", "Combined"], title="Input features"),
                xOffset="algorithm:N",
                y=alt.Y("Macro-F1 (%):Q", title="Held-out macro-F1 (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("algorithm:N", title="Algorithm"),
                tooltip=["algorithm:N", "Feature group:N", alt.Tooltip("Macro-F1 (%):Q", format=".1f"), "false_positives:Q", "false_negatives:Q"],
            ).properties(height=300)
            st.altair_chart(grouped, use_container_width=True)
            st.dataframe(paired[["algorithm", "Feature group", "test_accuracy", "test_balanced_accuracy", "test_macro_f1", "false_positives", "false_negatives"]].rename(columns={
                "algorithm": "Model", "test_accuracy": "Accuracy", "test_balanced_accuracy": "Balanced accuracy", "test_macro_f1": "Macro-F1", "false_positives": "False positives", "false_negatives": "False negatives"
            }), hide_index=True, use_container_width=True, column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Balanced accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Macro-F1": st.column_config.NumberColumn(format="%.3f"),
            })
        else:
            st.error(f"Paired report missing columns: {sorted(required - set(paired.columns))}")

    st.subheader("2. Early detection â€” observation windows")
    st.caption("All windows use the same 85 log identities and the same 22 held-out samples; models are fitted separately at each window.")
    early = csv_report("real_early_detection/window_comparison.csv")
    if early is not None:
        required = {"algorithm", "window_seconds", "macro_f1", "false_positives", "false_negatives"}
        if required.issubset(early.columns):
            early = early.copy()
            early["Macro-F1 (%)"] = early["macro_f1"].astype(float)*100
            line = alt.Chart(early).mark_line(point=True).encode(
                x=alt.X("window_seconds:Q", axis=alt.Axis(values=[10,30,60,180]), title="Observation window (seconds)"),
                y=alt.Y("Macro-F1 (%):Q", title="Held-out macro-F1 (%)", scale=alt.Scale(domain=[0,100])),
                color=alt.Color("algorithm:N", title="Algorithm"),
                tooltip=["algorithm:N", "window_seconds:Q", alt.Tooltip("Macro-F1 (%):Q", format=".1f"), "false_positives:Q", "false_negatives:Q"],
            ).properties(height=300)
            st.altair_chart(line, use_container_width=True)
            with st.expander("Early-detection numerical results"):
                st.dataframe(early[["algorithm", "window_seconds", "macro_f1", "false_positives", "false_negatives"]], hide_index=True, use_container_width=True)
        else:
            st.error(f"Early detection report missing columns: {sorted(required - set(early.columns))}")

    st.subheader("3. Unseen reported-category detection")
    st.caption("Leave-one-category-out binary detection using static features. Recall alone can conceal false alarms on benign programs.")
    lofo = csv_report("real_leave_one_family_out/family_results.csv")
    if lofo is not None:
        required = {"heldout_family", "algorithm", "heldout_malware_recall", "benign_false_positive_rate", "balanced_accuracy", "macro_f1"}
        if required.issubset(lofo.columns):
            lofo = lofo.copy()
            lofo["Recall (%)"] = lofo["heldout_malware_recall"].astype(float)*100
            bar = alt.Chart(lofo).mark_bar().encode(
                x=alt.X("heldout_family:N", title="Withheld reported category"),
                xOffset="algorithm:N",
                y=alt.Y("Recall (%):Q", scale=alt.Scale(domain=[0,100]), title="Unseen malware detected (%)"),
                color=alt.Color("algorithm:N", title="Algorithm"),
                tooltip=["heldout_family:N", "algorithm:N", alt.Tooltip("Recall (%):Q", format=".1f"), alt.Tooltip("benign_false_positive_rate:Q", format=".2f"), alt.Tooltip("balanced_accuracy:Q", format=".2f")],
            ).properties(height=300)
            st.altair_chart(bar, use_container_width=True)
            st.dataframe(lofo[["heldout_family", "algorithm", "heldout_malware_recall", "benign_false_positive_rate", "balanced_accuracy", "macro_f1"]].rename(columns={
                "heldout_family": "Withheld category", "algorithm": "Model", "heldout_malware_recall": "Detection recall", "benign_false_positive_rate": "Benign false-positive rate", "balanced_accuracy": "Balanced accuracy", "macro_f1": "Macro-F1"
            }), hide_index=True, use_container_width=True)
        else:
            st.error(f"LOFO report missing columns: {sorted(required - set(lofo.columns))}")

    st.subheader("4. Reported malware-category classification")
    categories = json_report("real_malware_categories/metrics.json")
    if categories is not None:
        try:
            models = categories["models"]
            families = categories["reported_categories"]
            summary_rows = [{"Model": name, "Accuracy": value["test_accuracy"], "Balanced accuracy": value["test_balanced_accuracy"], "Macro-F1": value["test_macro_f1"]} for name, value in models.items()]
            st.dataframe(pd.DataFrame(summary_rows), hide_index=True, use_container_width=True)
            chosen_model = st.selectbox("Confusion matrix â€” model", list(models.keys()), key="category_matrix_model")
            matrix = models[chosen_model]["confusion_matrix"]
            if len(matrix) != len(families) or any(len(r) != len(families) for r in matrix):
                raise ValueError("Confusion matrix dimensions do not match the category list")
            confusion_long = pd.DataFrame([{"Actual": actual, "Predicted": predicted, "Count": int(matrix[i][j])} for i, actual in enumerate(families) for j, predicted in enumerate(families)])
            heat = alt.Chart(confusion_long).mark_rect().encode(
                x=alt.X("Predicted:N", sort=families, title="Predicted reported category"),
                y=alt.Y("Actual:N", sort=families, title="Actual reported category"),
                color=alt.Color("Count:Q", title="Samples"),
                tooltip=["Actual:N", "Predicted:N", "Count:Q"],
            ).properties(height=300)
            labels = alt.Chart(confusion_long).mark_text().encode(
                x=alt.X("Predicted:N", sort=families), y=alt.Y("Actual:N", sort=families),
                text="Count:Q", color=alt.value("white"),
            )
            st.altair_chart(heat + labels, use_container_width=True)
            st.caption("This task classifies MalwareBazaar-reported categories, NOT independently established family identities.")
        except (KeyError, TypeError, ValueError) as exc:
            st.error(f"Category classification report has an unexpected format: {exc}")

    st.caption("Reports are read from the local reports/ folder. New evaluations appear after rerunning their scripts and refreshing this page. Tests with different sample cohorts should not be compared as if they shared a test set.")
