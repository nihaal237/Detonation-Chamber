"""Preliminary dynamic-only Random Forest baseline using Handoff 3 JSON event logs.

Run from the repo root:
    python train_dynamic_baseline.py

Only six behavior counts enter the model. No source, family, hash, thin-data,
crash/status, run ID, or post-hoc flags enter the predictive features.
"""
from __future__ import annotations

import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

ZIP_PATH = Path('Handoff3_for_Nihaal.zip')
OUTPUT = Path('reports/real_dynamic_baseline')
SEED = 42
WINDOW = 180
EVENT_TYPES = ('process_create', 'file_create', 'file_modify', 'file_delete',
               'registry_set', 'registry_delete')
FEATURES = [f'{kind}_count' for kind in EVENT_TYPES]


def load_data():
    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = [n for n in archive.namelist()
                 if n.startswith('dynamic/') and n.endswith('.json')]
        if not names:
            raise ValueError('No dynamic JSON logs in ZIP.')
        labels = pd.read_csv(io.BytesIO(archive.read('dataset_all.csv')),
                             dtype={'sha256': str})
        if labels.sha256.isna().any() or labels.sha256.duplicated().any():
            raise ValueError('Missing or repeated SHA-256 in dataset_all.csv.')
        if not set(labels.is_malware.dropna().unique()).issubset({0, 1}):
            raise ValueError('Unexpected binary labels.')
        by_sha = labels.set_index(labels.sha256.str.lower())
        records = []
        for path in names:
            doc = json.loads(archive.read(path))
            sha = str(doc['sha256']).lower()
            if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
                raise ValueError(f'Invalid hash in {path}')
            if Path(path).stem.lower() != sha:
                raise ValueError(f'Filename/hash mismatch: {path}')
            if sha not in by_sha.index:
                raise ValueError(f'Log not in dataset_all.csv: {sha}')
            if str(doc['run_status']).lower() != 'completed':
                raise ValueError(f'Incomplete run: {path}')
            duration = float(doc['observation_seconds'])
            if duration < WINDOW:
                raise ValueError(f'Not enough observation time: {path}')
            coverage = doc['monitoring_coverage']
            if any(coverage.get(kind) is not True for kind in EVENT_TYPES):
                raise ValueError(f'Missing event monitoring coverage: {path}')
            counts = Counter()
            for event in doc['events']:
                t = float(event['t_seconds'])
                if not math.isfinite(t) or t < 0 or t > duration + 1e-6:
                    raise ValueError(f'Invalid event timestamp in {path}')
                if t <= WINDOW and event['type'] in EVENT_TYPES:
                    counts[event['type']] += 1
            row = {'sha256': sha, 'is_malware': int(by_sha.loc[sha, 'is_malware']),
                   'event_count_observed': len(doc['events']),
                   'thin_data': len(doc['events']) <= 10}
            row.update({f'{kind}_count': counts[kind] for kind in EVENT_TYPES})
            records.append(row)
    frame = pd.DataFrame(records).sort_values('sha256').reset_index(drop=True)
    if frame.sha256.duplicated().any():
        raise ValueError('Duplicate dynamic JSON hashes; resolve runs first.')
    return frame


def main():
    if not ZIP_PATH.exists():
        raise SystemExit(f'Cannot find {ZIP_PATH} in the current folder.')
    df = load_data()
    X = df[FEATURES].astype(float)
    y = df['is_malware'].astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                              min_samples_leaf=2, random_state=SEED,
                                              n_jobs=-1))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_validate(model, X_train, y_train, cv=cv,
                               scoring={'macro_f1':'f1_macro',
                                        'balanced_accuracy':'balanced_accuracy'})
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    results = {
        'dataset': 'Handoff 3 dynamic JSON (preliminary)',
        'sample_count': int(len(df)),
        'train_count': len(train_idx), 'test_count': len(test_idx),
        'features': FEATURES, 'window_seconds': WINDOW, 'seed': SEED,
        'class_counts': {str(i): int((y == i).sum()) for i in (0, 1)},
        'thin_run_count': int(df['thin_data'].sum()),
        'cv_macro_f1_mean': float(cv_scores['test_macro_f1'].mean()),
        'cv_macro_f1_std': float(cv_scores['test_macro_f1'].std()),
        'test_accuracy': float(accuracy_score(y_test, predictions)),
        'test_balanced_accuracy': float(balanced_accuracy_score(y_test, predictions)),
        'test_macro_f1': float(f1_score(y_test, predictions, average='macro')),
        'test_confusion_matrix_rows_true_benign_malware': matrix.tolist(),
        'limitations': ['Malware family labels from MalwareBazaar, not independently validated.',
                        'Many thin and zero-event runs; no network monitoring.',
                        'Small benign class and likely collection-source bias.',
                        'Dynamic sample subset differs from static baseline, so scores are not a controlled static-vs-dynamic comparison.'],
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'metrics.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    pd.DataFrame({
        'sha256': df.iloc[test_idx].sha256.to_numpy(),
        'true_is_malware': y_test.to_numpy(),
        'predicted_is_malware': predictions,
        'predicted_malware_probability': model.predict_proba(X_test)[:,1],
    }).to_csv(OUTPUT/'holdout_predictions.csv', index=False)
    # Audit table is *not* used as model input; helps future paired comparisons.
    df.to_csv(OUTPUT/'dynamic_features_180s.csv', index=False)
    print('Detonation Chamber | REAL dynamic-only Random Forest (preliminary)')
    print(f'Samples: {len(df)} | Train: {len(train_idx)} | Test: {len(test_idx)}')
    print('Classes:', {i: int((y == i).sum()) for i in (0,1)}, '(0=benign, 1=malware)')
    print(f'Thin runs (<=10 events): {int(df.thin_data.sum())}')
    print('Input features:', ', '.join(FEATURES))
    print(f"5-fold CV macro-F1 (training only): {results['cv_macro_f1_mean']:.4f} +/- {results['cv_macro_f1_std']:.4f}")
    print(f"Test accuracy: {results['test_accuracy']:.4f}")
    print(f"Test balanced accuracy: {results['test_balanced_accuracy']:.4f}")
    print(f"Test macro-F1: {results['test_macro_f1']:.4f}")
    print('Confusion matrix [actual benign, actual malware] by [pred benign, pred malware]:')
    print(matrix)
    print(classification_report(y_test, predictions, labels=[0,1],
                                target_names=['Benign','Malware'], zero_division=0))
    print(f'Saved results in {OUTPUT}')
    print('NOTE: Cannot directly compare this test score with the 155-sample static baseline.')


if __name__ == '__main__':
    main()
