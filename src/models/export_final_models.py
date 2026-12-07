"""Train final dataset demonstration models without touching old Handoff 3 artifacts.

From repository root:
    python src/models/export_final_models.py

Exports three RF models to artifacts/final_predictors (refuses an existing folder).
These models are fit on all respective sanitized examples: NOT held-out evaluation.
Never load joblib files from untrusted sources.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'final_dataset_validation'
OUTPUT = ROOT / 'artifacts' / 'final_predictors'
STATIC_FEATURES = [
    'file_size', 'machine_type', 'number_of_sections', 'number_of_imports',
    'entry_point', 'average_section_entropy', 'maximum_section_entropy',
    'minimum_section_entropy', 'high_entropy_sections', 'registry_api_count',
    'network_api_count', 'process_api_count', 'file_api_count',
    'imports_registry_api', 'imports_network_api', 'imports_process_api', 'imports_file_api',
]


def checked(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={'sha256': str})
    required = {'sha256', 'is_malware', 'class_label', *columns}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'{path.name}: missing {sorted(missing)}')
    if frame.sha256.isna().any() or frame.sha256.duplicated().any():
        raise ValueError(f'{path.name}: SHA-256 values missing or duplicated')
    if not frame.sha256.str.fullmatch('[a-fA-F0-9]{64}').all():
        raise ValueError(f'{path.name}: malformed SHA-256')
    if set(frame.is_malware.dropna().unique()) != {0, 1} or frame.is_malware.isna().any():
        raise ValueError(f'{path.name}: invalid binary labels')
    if not columns:
        raise ValueError('Empty feature list')
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    if frame[columns].isna().all().any():
        raise ValueError(f'{path.name}: entirely missing feature column')
    return frame


def train(frame: pd.DataFrame, features: list[str], out: Path, name: str) -> dict:
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('model', RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                         random_state=42, n_jobs=-1)),
    ])
    X = frame[features]
    model.fit(X, frame['is_malware'].astype(int))
    joblib.dump(model, out / name)
    return {'file': name, 'algorithm': 'Random Forest', 'feature_columns_in_order': features,
            'training_samples': int(len(frame)),
            'benign_samples': int((frame.is_malware == 0).sum()),
            'malware_samples': int((frame.is_malware == 1).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()
    sources = [data_dir / name for name in ('static_ready.csv', 'dynamic_features_final.csv',
                                             'dynamic_feature_schema.json')]
    for p in sources:
        if not p.is_file():
            raise SystemExit(f'Missing {p}: run Steps 1 and 2 first')
    if output_dir.exists():
        raise SystemExit(f'Refusing to overwrite existing folder {output_dir}. Rename it to a backup first.')
    schema = json.loads(sources[2].read_text(encoding='utf-8'))
    dynamic_cols = list(schema['model_feature_columns'])
    if len(STATIC_FEATURES) != 17 or len(dynamic_cols) != 8 or len(set(dynamic_cols)) != 8:
        raise ValueError('Expected 17 static and 8 dynamic feature names')
    if not all(col.startswith('log1p_') for col in dynamic_cols):
        raise ValueError('Dynamic columns must be log1p transformed')
    s = checked(sources[0], STATIC_FEATURES)
    d = checked(sources[1], dynamic_cols)
    paired = s[['sha256','is_malware','class_label', *STATIC_FEATURES]].merge(
        d[['sha256','is_malware','class_label', *dynamic_cols]],
        how='inner', on='sha256', validate='one_to_one', suffixes=('_s','_d'))
    if not (paired.is_malware_s == paired.is_malware_d).all() or not (paired.class_label_s == paired.class_label_d).all():
        raise ValueError('Contradictory labels on joined SHA-256 values')
    paired['is_malware'] = paired.is_malware_s
    print('Detonation Chamber | Final demonstration model export')
    print(f'Static {len(s)} | dynamic {len(d)} | paired {len(paired)}')
    # Atomic folder promotion: older artifacts are never touched.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.final_predictors_build_', dir=output_dir.parent))
    try:
        models = {
            'static': train(s, STATIC_FEATURES, temp, 'static_random_forest.joblib'),
            'dynamic': train(d, dynamic_cols, temp, 'dynamic_random_forest.joblib'),
            'combined': train(paired, STATIC_FEATURES + dynamic_cols, temp, 'combined_random_forest.joblib'),
        }
        metadata = {
            'dataset': 'Detonation_Chamber_Dataset_FINAL.zip',
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'purpose': 'In-sample demonstration; NOT independent evaluation or a security verdict',
            'model_features_only': True,
            'feature_schema': '8 precomputed log1p dynamic counts; network excluded',
            'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            'models': models,
            'warnings': ['MalwareBazaar category labels are unverified',
                         'Some benign tools have multiple versions',
                         'Network behavior was not reliably observed',
                         'Prediction scores are uncalibrated and evaluated on training examples'],
        }
        (temp / 'model_info.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        temp.rename(output_dir)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    print(f'Exported 3 models and model_info.json to {output_dir}')
    print('Old Handoff 3 artifacts untouched. These are in-sample demonstration models.')

if __name__ == '__main__':
    main()
