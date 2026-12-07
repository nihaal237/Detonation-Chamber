# Detonation Chamber

**Behavioral Malware Classification in an Isolated Sandbox**  
CS3002 Information Security · Fall 2026

Detonation Chamber is a research prototype for analyzing Windows Portable Executable (PE) files using **static PE features** and **behavioral observations** collected in a controlled, isolated virtual machine. It compares Random Forest and Gradient Boosting across static-only, dynamic-only, and combined feature sets, and includes an interactive Streamlit dashboard, a prediction CLI, and evaluation of false positives, malware-category identification, previously unseen categories, and early observation windows.

> **Safety:** This repository's analytics and dashboard operate on *sanitized metadata and JSON event logs*. They do **not** execute malware. Do not run suspicious binaries on a host machine or load untrusted serialized model (`.joblib`/pickle) files.

## Project overview

```text
Windows isolated analysis VM
    │  Sysmon + Process Monitor; 180-second observation
    ▼
Offline log extraction and normalization
    │  JSON events + PE metadata; joined by SHA-256
    ▼
Dataset audit ──> Static features (17)
    │
    └────────────> Dynamic features (8 log1p-transformed counts)
                         │
                         ▼
                 Binary / category experiments
                         │
                         ▼
             Evaluation reports + final model export
                         │
                         ▼
                  Streamlit dashboard / CLI
```

The sandbox collection was carried out separately in an isolated Windows VM. The analysis VM used a Null network adapter, restored clean snapshots, and no shared folders or clipboard. Sysmon and Process Monitor recorded activity for 180 seconds. Logs were converted offline to normalized events, then supplied to the modeling pipeline.

## Dataset

The final handoff archive is expected at the repository root as:

```text
Detonation_Chamber_Dataset_FINAL.zip
```

It contains `dataset_all.csv`, behavioral logs under `dynamic/`, static PE feature records under `static/`, and supporting tracking files. **The archive and its raw event traces are not committed to GitHub.**

The local validation of the supplied final ZIP produced:

| Measure | Observed count |
|---|---:|
| CSV rows, including superseded records | 256 |
| Active unique CSV samples | 253 |
| Static-feature records | 242 |
| Completed active behavioral logs | 232 |
| Rich behavioral logs (>10 observed events) | 133 |
| Thin behavioral logs (≤10 observed events) | 99 |
| Samples with both static and dynamic features | 224 |

**Count reconciliation:** The handover guide reports 231 completed samples and 133 usable samples. The audited ZIP contains 232 completed active sample records and 133 rich logs. `remcosrat_25` occurs under two different SHA-256 values and requires clarification before treating the completed-run total as final. Some legacy CSV event counts differ from the corresponding JSON logs; the feature builder derives activity from the JSON logs. Run identity and duplicate records are audited, and superseded entries are excluded before modeling.

Family/category labels originate from **unverified MalwareBazaar tags**; family-classification results must be interpreted with that caveat.

## Setup

Requirements: Python 3.11 (used during development), PowerShell or another terminal, and the final sanitized dataset ZIP. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install streamlit altair
```

The `streamlit` and `altair` installation line is included in case the project's requirements file does not already list these dashboard dependencies.

## Reproduce the final analysis

Run each command from the repository root, in the following order.

**1. Validate and audit the final archive**

```powershell
python src/feature_engineering/prepare_dataset.py Detonation_Chamber_Dataset_FINAL.zip
```

Creates `final_dataset_validation/`, including `static_ready.csv`, `dynamic_manifest.csv`, `combined_manifest.csv`, per-family counts, and audit files.

**2. Build behavioral features**

```powershell
python src/feature_engineering/build_dynamic_features.py Detonation_Chamber_Dataset_FINAL.zip
```

Creates `dynamic_features_final.csv` and `dynamic_feature_schema.json` in `final_dataset_validation/`. The model uses eight `log1p`-transformed behavioral features, including activity counts and unique affected file/Registry paths. Unobservable network behavior is excluded.

**3. Run detection and evaluation experiments**

```powershell
python src/models/train_binary_final.py
python src/evaluation/analyze_false_positives_final.py
python src/models/train_families_final.py
python src/evaluation/leave_one_family_out_final.py
python src/evaluation/early_detection_final.py Detonation_Chamber_Dataset_FINAL.zip
```

Reports are written to `reports/final_binary_comparison/`, `reports/final_false_positives/`, `reports/final_family_classification/`, `reports/final_leave_one_family_out/`, and `reports/final_early_detection/` respectively. Experiments use stratified evaluation and compare model types and feature groups. The early-window experiment fits distinct models using only cumulative observations up to 10, 30, 60, or 180 seconds.

**4. Export models for the local demonstration**

```powershell
python src/models/export_final_models.py
```

This produces `artifacts/final_predictors/` with separate static, dynamic, and combined Random Forest demonstration models plus `model_info.json`. **The exporter refuses to overwrite an existing output folder.** These exported models are fitted on all available examples; do not use their scores as independent performance estimates.

**5. Launch the dashboard**

```powershell
python -m streamlit run src/dashboard/app.py
```

Open `http://localhost:8501`. The dashboard offers a SHA-256 sample browser, PE metadata, behavior counts, cumulative timelines, predictions and final evaluation reports. Event-table display is capped to keep high-volume LockBit samples responsive.

**6. Use the optional prediction CLI**

```powershell
python src/models/predict.py --input final_dataset_validation/static_ready.csv --sha256 <FULL_64_CHARACTER_SHA256> --model all
```

Supported model selections are `static`, `dynamic`, `combined`, and `all`. This operates on **sanitized feature records**, not executable binaries.

## Results

All results below are from local held-out experiments on the final dataset. They are **not** real-world detection guarantees.

### Binary malware detection

Each model used the same 224 SHA-matched executable records: **168 training and 56 held-out** (18 benign, 38 malware).

| Algorithm | Feature group | Held-out macro-F1 | Benign false-positive rate |
|---|---|---:|---:|
| Random Forest | Static | 0.855 | 22.2% |
| Random Forest | Dynamic | 0.877 | 16.7% |
| Random Forest | Combined | 0.873 | 22.2% |
| Gradient Boosting | Static | 0.873 | 22.2% |
| Gradient Boosting | Dynamic | 0.859 | 16.7% |
| Gradient Boosting | Combined | **0.893** | 22.2% |

The best held-out macro-F1 came from **combined Gradient Boosting**; it produced four benign false alarms and one missed malware sample. Its false-positive rate is not the lowest among the models.

### False-positive and thin-run analysis

Of the 224 paired records, **96 were thin** (≤10 observed events). Using training-only cross-validation, static-only classification achieved macro-F1 **0.895** and benign false-positive rate **15.4%**, compared with **0.772 / 34.6%** for dynamic-only and **0.856 / 25.0%** for rich-dynamic/static-fallback. The training-only procedure selected static-only; exploratory held-out performance favored the fallback by macro-F1 (**0.896**). Thin observations did not explain all false positives.

### Malware-category classification

The four-way family experiment included **97 rich, SHA-paired malware records**: AgentTesla (19), CoinMiner (20), LockBit (35), and RemcosRAT (23). Benign files were **not** part of this experiment. Dynamic-only Gradient Boosting achieved the highest held-out macro-F1 (**0.831**) on 25 test examples; training-fold cross-validation favored dynamic-only Random Forest (**0.881** mean macro-F1). Only **four** rich paired Smoke Loader samples were available, so Smoke Loader was excluded from the four-way classification benchmark.

### Leave-one-family-out detection

Each experiment excluded one malware family completely from training and measured **binary malware recall** on its withheld samples, with a fixed benign test set of 18. For combined Random Forest, unseen-family recall was AgentTesla **88.0%** (22/25), CoinMiner **58.3%** (14/24), LockBit **100%** (39/39), and RemcosRAT **97.7%** (43/44). These folds test recognition of malware from withheld tagged categories, not identifying the withheld family by name.

### Early observation windows

| Cumulative window | Random Forest macro-F1 | Gradient Boosting macro-F1 |
|---|---:|---:|
| 10 seconds | 0.855 | 0.823 |
| 30 seconds | 0.855 | 0.841 |
| 60 seconds | 0.859 | 0.841 |
| 180 seconds | **0.877** | **0.859** |

These windows are reconstructed from **existing 180-second captures**, not separate shortened sandbox executions. Seventeen held-out samples had no observed events by 10 seconds; nine still had none at 180 seconds. High early scores therefore do not establish reliable detection from substantive early activity.

## Known limitations

- **Network attempts were not reliably observable.** The isolated VM used a Null network adapter; missing network-attempt coverage means *unobserved*, not *zero attempts*. Network behavioral features were excluded from final modeling. An appropriately contained internal-only simulated network is a possible future extension.
- **Thin activity and false alarms.** Quiet malware and benign utilities can have similar observable traces. A short or empty trace does not establish that a program is benign.
- **Strong class and activity imbalance.** Rich benign samples are scarce, while LockBit often generates thousands of writes. Dynamic count features are log-transformed; balanced class weights are applied where supported, and gradient boosting is evaluated using sample weighting.
- **Incomplete behavior coverage.** File-system read operations were not counted; monitored file activity mainly reflects writes. The three-minute observation window also limits what can be seen.
- **Smoke Loader is underrepresented.** Only four of its 24 completed runs surpassed the rich-event threshold, plausibly due in part to absent network-dependent behavior.
- **Unverified family labels and limited generalization.** Tags were not independently confirmed, some benign programs occur in multiple versions, and held-out samples come from the same collection process. Reported metrics are research-dataset measurements, not field-validated performance.
- **Demonstration-model scores are in-sample.** The dashboard and CLI load models fitted on all available features. They are suitable for showcasing the pipeline, not for deriving accuracy figures or calibrated risk probabilities.

## Repository layout

```text
src/
  dataset/                 # Dataset acquisition/metadata utilities
  static_analysis/         # PE-feature extraction
  dynamic_analysis/        # Log validation and behavior extraction
  feature_engineering/     # Final dataset audit and feature construction
  models/                  # Binary/family experiments, export, prediction CLI
  evaluation/              # False positives, LOFO, early detection
  dashboard/app.py         # Streamlit user interface
reports/final_*/            # Generated evaluation results (local)
final_dataset_validation/  # Generated feature tables/audits (local, ignored)
artifacts/final_predictors/ # Generated demonstration models (local, ignored)
```

The final workflow uses **individual scripts in the order above**. The superseded Handoff 3 orchestration script was removed; a new one-command runner has not been included.

## Responsible use

For controlled academic evaluation only. The project does not provide instructions to deploy malware or bypass host security. Keep all malware executables and sensitive capture media outside the source repository. The analytic scripts require sanitized records only. Do not load model files from untrusted sources because serialized Python models can execute code during deserialization.

## Authors and acknowledgments

**Nihaal Durrani** — detection pipeline, feature engineering, machine learning, evaluation and dashboard.  
**Abdul Moiz Khan** — isolated sandbox, automated collection, data preparation and dataset handover.

Developed for **CS3002 Information Security, Fall 2026**.
