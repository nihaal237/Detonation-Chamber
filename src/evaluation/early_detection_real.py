"""Early detection experiment on Handoff 3 real dynamic events.

Run from the repository root:
    python early_detection_real.py

Trains a separate binary Random Forest and Gradient Boosting model at each
10/30/60/180-second observation window. SHA identities and held-out samples
stay fixed across all windows. Only six event counts enter the models.
This is a small, preliminary dataset with unverified labels and thin logs.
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

ZIP_FILE = Path('Handoff3_for_Nihaal.zip')
OUT = Path('reports/real_early_detection')
SEED = 42
WINDOWS = (10, 30, 60, 180)
EVENT_TYPES = ('process_create', 'file_create', 'file_modify', 'file_delete',
               'registry_set', 'registry_delete')
FEATURES = [f'{t}_count' for t in EVENT_TYPES]


def load_windows():
    if not ZIP_FILE.is_file():
        raise FileNotFoundError(f'Cannot find {ZIP_FILE}. Put it in your repo root.')
    with zipfile.ZipFile(ZIP_FILE) as z:
        labels = pd.read_csv(io.BytesIO(z.read('dataset_all.csv')), dtype={'sha256': str})
        labels['sha256'] = labels['sha256'].str.lower()
        if labels.sha256.isna().any() or labels.sha256.duplicated().any():
            raise ValueError('Missing or duplicate SHA-256 in dataset_all.csv')
        if not set(labels.is_malware.dropna().unique()).issubset({0, 1}):
            raise ValueError('Unexpected is_malware labels')
        labels = labels.set_index('sha256')
        paths = sorted(n for n in z.namelist() if n.startswith('dynamic/') and n.endswith('.json'))
        if not paths:
            raise ValueError('No dynamic JSON logs found')
        rows = []
        used_sha = set()
        for path in paths:
            log = json.loads(z.read(path))
            sha = str(log.get('sha256', '')).lower()
            if len(sha) != 64 or any(ch not in '0123456789abcdef' for ch in sha):
                raise ValueError(f'Invalid SHA-256 in {path}')
            if Path(path).stem.lower() != sha or sha in used_sha:
                raise ValueError(f'Incorrect filename or duplicate log: {path}')
            used_sha.add(sha)
            if sha not in labels.index:
                raise ValueError(f'No binary label for {sha}')
            if str(log.get('run_status', '')).lower() != 'completed':
                raise ValueError(f'Incomplete run: {path}')
            duration = float(log['observation_seconds'])
            if duration < max(WINDOWS):
                raise ValueError(f'Observation duration below 180s: {path}')
            coverage = log['monitoring_coverage']
            if any(coverage.get(event_type) is not True for event_type in EVENT_TYPES):
                raise ValueError(f'Unknown required sensor coverage: {path}')
            events = []
            for e in log['events']:
                t = float(e['t_seconds'])
                if not math.isfinite(t) or t < 0 or t > duration + 1e-6:
                    raise ValueError(f'Invalid event timestamp: {path}')
                events.append((t, e['type']))
            for window in WINDOWS:
                counts = Counter(kind for t, kind in events if t <= window and kind in EVENT_TYPES)
                row = {'sha256': sha, 'window_seconds': window,
                       'is_malware': int(labels.loc[sha, 'is_malware']),
                       'events_observed_all': len(events),
                       'events_used_window': sum(counts.values())}
                row.update({f'{kind}_count': counts[kind] for kind in EVENT_TYPES})
                rows.append(row)
    frame = pd.DataFrame(rows).sort_values(['sha256', 'window_seconds']).reset_index(drop=True)
    if frame.groupby('sha256').window_seconds.nunique().ne(len(WINDOWS)).any():
        raise ValueError('Missing windows for one or more samples')
    for kind in EVENT_TYPES:
        values = frame.pivot(index='sha256', columns='window_seconds', values=f'{kind}_count')
        if (values[list(WINDOWS)].diff(axis=1).iloc[:, 1:] < 0).any().any():
            raise ValueError(f'Nonmonotonic cumulative event count for {kind}')
    return frame


def make_model(algorithm):
    if algorithm == 'Random Forest':
        clf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                     min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    else:
        clf = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('classifier', clf)])


def main():
    table = load_windows()
    identities = table[table.window_seconds == 180].sort_values('sha256').reset_index(drop=True)
    y = identities.is_malware.astype(int)
    train_idx, test_idx = train_test_split(np.arange(len(identities)), test_size=0.25,
                                           stratify=y, random_state=SEED)
    train_hashes = identities.iloc[train_idx].sha256.tolist()
    test_hashes = identities.iloc[test_idx].sha256.tolist()
    truth_test = y.iloc[test_idx].to_numpy()
    rows, predictions = [], []
    print('Detonation Chamber | REAL early detection, 10/30/60/180 seconds (preliminary)')
    print(f'Unique executables: {len(identities)} | train: {len(train_idx)} | test: {len(test_idx)}')
    print(f'Test benign: {(truth_test == 0).sum()}, malware: {(truth_test == 1).sum()}')
    print('Same sample IDs, train/test split and CV folds at every window.\n')
    for algorithm in ('Random Forest', 'Gradient Boosting'):
        for window in WINDOWS:
            part = table[table.window_seconds == window].set_index('sha256')
            x_train = part.loc[train_hashes, FEATURES].astype(float)
            x_test = part.loc[test_hashes, FEATURES].astype(float)
            y_train = part.loc[train_hashes, 'is_malware'].astype(int)
            y_test = part.loc[test_hashes, 'is_malware'].astype(int)
            model = make_model(algorithm)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            cv_score = cross_validate(model, x_train, y_train, cv=cv, scoring='f1_macro')['test_score']
            model.fit(x_train, y_train)
            pred = model.predict(x_test)
            proba = model.predict_proba(x_test)[:, list(model.named_steps['classifier'].classes_).index(1)]
            cm = confusion_matrix(y_test, pred, labels=[0, 1])
            result = {
                'algorithm': algorithm, 'window_seconds': window,
                'train_samples': len(train_idx), 'test_samples': len(test_idx),
                'cv_macro_f1_mean': float(cv_score.mean()),
                'cv_macro_f1_std': float(cv_score.std()),
                'accuracy': float(accuracy_score(y_test, pred)),
                'balanced_accuracy': float(balanced_accuracy_score(y_test, pred)),
                'macro_f1': float(f1_score(y_test, pred, average='macro', labels=[0, 1], zero_division=0)),
                'false_positives': int(cm[0, 1]), 'false_negatives': int(cm[1, 0]),
                'true_benign': int(cm[0].sum()), 'true_malware': int(cm[1].sum()),
                'confusion_matrix': cm.tolist(),
            }
            rows.append(result)
            for sha, true, guess, prob in zip(test_hashes, y_test, pred, proba):
                predictions.append({'sha256': sha, 'algorithm': algorithm, 'window_seconds': window,
                                    'actual': int(true), 'predicted': int(guess),
                                    'malware_probability': float(prob)})
            print(f'{algorithm:18} {window:3}s | CV F1 {result["cv_macro_f1_mean"]:.3f} '
                  f'+/- {result["cv_macro_f1_std"]:.3f} | test F1 {result["macro_f1"]:.3f} '
                  f'| bal-acc {result["balanced_accuracy"]:.3f} | acc {result["accuracy"]:.3f} '
                  f'| FP {result["false_positives"]} FN {result["false_negatives"]}')
        print()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in r.items() if k != 'confusion_matrix'} for r in rows]).to_csv(
        OUT / 'window_comparison.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT / 'holdout_predictions.csv', index=False)
    table.to_csv(OUT / 'window_features_audit.csv', index=False)
    (OUT / 'metrics.json').write_text(json.dumps({
        'dataset': 'Handoff 3 completed dynamic logs', 'windows': WINDOWS,
        'feature_columns': FEATURES, 'sample_count': len(identities),
        'train_sha256': train_hashes, 'test_sha256': test_hashes,
        'results': rows,
        'cautions': [
            'Labels are provisional; malware family tags have not been independently verified.',
            'All time windows are from the same 180-second observed runs; no genuinely stopped early executions.',
            'Six basic behavior counts only; network coverage unavailable.',
            'Many thin/zero-event logs and only 26 benign examples.',
            'Separate model trained for each window, evaluated on identical holdout identities.',
            'Not an estimate of real-world malware detection performance.',
        ]
    }, indent=2), encoding='utf-8')
    print(f'Saved results to {OUT}')
    print('CAUTION: Preliminary; early-window models use cumulative logged events, not real early termination.')


if __name__ == '__main__':
    main()
