"""Handoff 3 sensitivity analysis: impact of thin/crash-dominated runs.

Run from Detonation-Chamber repository root:
    python compare_behavior_quality.py

Uses the same SHA-256 holdout partition as compare_real_feature_groups.py.
IMPORTANT: all/filtered results on different test cohorts are NOT comparable.
The paired diagnostic evaluates models trained on different training cohorts
against the SAME rich, non-crash-dominated held-out subset, where feasible.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from train_dynamic_baseline import load_data as load_dynamic, FEATURES as DYNAMIC_FEATURES
from train_static_baseline import FEATURES as STATIC_FEATURES

SEED = 42
ZIP_FILE = Path('Handoff3_for_Nihaal.zip')
STATIC_CSV = Path('handoff3_validation/static_ready.csv')
OUT = Path('reports/real_behavior_quality')


def make_model(algorithm: str):
    if algorithm == 'Random Forest':
        clf = RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                     min_samples_leaf=2, random_state=SEED, n_jobs=-1)
    else:
        clf = GradientBoostingClassifier(random_state=SEED)
    return Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('classifier', clf)])


def main():
    if not STATIC_CSV.is_file() or not ZIP_FILE.is_file():
        raise SystemExit('Run prepare_handoff3.py and put Handoff3_for_Nihaal.zip in the repo root.')

    static = pd.read_csv(STATIC_CSV, dtype={'sha256': str})
    dynamic = load_dynamic()
    static.sha256 = static.sha256.str.lower()
    dynamic.sha256 = dynamic.sha256.str.lower()
    for name, df in (('static', static), ('dynamic', dynamic)):
        if df.sha256.isna().any() or df.sha256.duplicated().any():
            raise ValueError(f'Invalid or duplicate SHA in {name}')
    merged = static[['sha256', 'is_malware'] + STATIC_FEATURES].merge(
        dynamic[['sha256', 'is_malware', 'thin_data', 'event_count_observed'] + DYNAMIC_FEATURES],
        on='sha256', how='inner', validate='one_to_one', suffixes=('_static', '_dynamic')
    ).sort_values('sha256').reset_index(drop=True)
    if not (merged.is_malware_static == merged.is_malware_dynamic).all():
        raise ValueError('Conflicting labels')

    with zipfile.ZipFile(ZIP_FILE) as z:
        tracker = pd.read_csv(io.BytesIO(z.read('master_tracker.csv')), dtype={'sha256': str})
    tracker.sha256 = tracker.sha256.str.lower()
    if tracker.sha256.duplicated().any():
        raise ValueError('Duplicate SHA in master tracker')
    tracker['crash_events'] = pd.to_numeric(tracker['crash_events'], errors='coerce').fillna(0)
    tracker['event_count'] = pd.to_numeric(tracker['event_count'], errors='coerce')
    merged = merged.merge(tracker[['sha256', 'crash_events', 'event_count']],
                          how='left', on='sha256', validate='one_to_one')
    # A crash-dominated sample has at least one crash artifact and >= 50% of events
    # attributed to those artifacts. Do NOT mark benign samples without tracker rows.
    merged['crash_dominated'] = ((merged.crash_events > 0) &
                (merged.event_count > 0) &
                (merged.crash_events / merged.event_count >= 0.5))
    merged['rich'] = ~merged.thin_data.astype(bool)
    merged['rich_nocrash'] = merged.rich & ~merged.crash_dominated
    y = merged.is_malware_static.astype(int)
    train_idx, test_idx = train_test_split(np.arange(len(merged)), test_size=0.25,
                                           stratify=y, random_state=SEED)
    training = merged.iloc[train_idx]
    holdout = merged.iloc[test_idx]
    # Kept fixed across all training cohorts; never select features based on test outcomes.
    # Rich test cohort assesses whether all-vs-filtered training changes performance
    # on the SAME samples. Small n -> interpret descriptively only.
    common_test = holdout[holdout.rich_nocrash]
    groups = {'static': STATIC_FEATURES, 'dynamic': DYNAMIC_FEATURES,
              'combined': STATIC_FEATURES + DYNAMIC_FEATURES}
    cohorts = {
        'all': training,
        'without_thin': training[training.rich],
        'without_thin_or_crash': training[training.rich_nocrash],
    }
    print('Detonation Chamber | Behavior quality sensitivity (preliminary)')
    print(f'Matched: {len(merged)} | train {len(training)} | fixed holdout {len(holdout)}')
    print(f'Thin: {int(merged.thin_data.sum())}; crash-dominated: {int(merged.crash_dominated.sum())}')
    print('Full dataset cohorts (not model scores):')
    for label, mask in [('all', pd.Series(True, index=merged.index)),
                        ('without_thin', merged.rich),
                        ('without_thin_or_crash', merged.rich_nocrash)]:
        c = merged.loc[mask]
        print(f'  {label:23}: {len(c):2} samples | benign {(c.is_malware_static == 0).sum():2} | malware {(c.is_malware_static == 1).sum():2}')
    print(f'Common rich, non-crash TEST: {len(common_test)} '
          f'(benign {(common_test.is_malware_static == 0).sum()}, '
          f'malware {(common_test.is_malware_static == 1).sum()})')
    if common_test.is_malware_static.nunique() < 2:
        print('WARNING: Common test contains only one class. Balanced accuracy and macro-F1 are not informative.')
    print('All models are scored on the EXACT SAME common test rows. Training rows vary.\n')

    rows = []
    predictions = common_test[['sha256', 'is_malware_static', 'thin_data', 'crash_dominated']].copy()
    for algorithm in ('Random Forest', 'Gradient Boosting'):
        for group, features in groups.items():
            for cohort_name, train_data in cohorts.items():
                classes = train_data.is_malware_static.value_counts()
                if len(classes) < 2 or classes.min() < 3 or len(common_test) < 2:
                    print(f'SKIP {algorithm} {group} {cohort_name}: too few training or test observations')
                    continue
                model = make_model(algorithm)
                X_train = train_data[features].apply(pd.to_numeric, errors='raise').replace([np.inf,-np.inf], np.nan)
                X_test = common_test[features].apply(pd.to_numeric, errors='raise').replace([np.inf,-np.inf], np.nan)
                model.fit(X_train, train_data.is_malware_static.astype(int))
                pred = model.predict(X_test)
                truth = common_test.is_malware_static.astype(int)
                cm = confusion_matrix(truth, pred, labels=[0, 1])
                rec = dict(algorithm=algorithm, features=group, train_cohort=cohort_name,
                           n_train=len(train_data), n_train_benign=int(classes.get(0,0)),
                           n_train_malware=int(classes.get(1,0)), n_test=len(common_test),
                           test_benign=int((truth == 0).sum()), test_malware=int((truth == 1).sum()),
                           accuracy=float(accuracy_score(truth,pred)),
                           balanced_accuracy=float(balanced_accuracy_score(truth,pred)),
                           macro_f1=float(f1_score(truth,pred,average='macro',labels=[0,1],zero_division=0)),
                           false_positives=int(cm[0,1]), false_negatives=int(cm[1,0]),
                           confusion_matrix=cm.tolist())
                rows.append(rec)
                predictions[f'{algorithm.lower().replace(" ", "_")}_{group}_{cohort_name}'] = pred
                print(f'{algorithm:18} {group:8} train={cohort_name:23} '
                      f'n={len(train_data):2} | test F1 {rec["macro_f1"]:.3f} '
                      f'| bal-acc {rec["balanced_accuracy"]:.3f} '
                      f'| FP {rec["false_positives"]} FN {rec["false_negatives"]}')

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / 'quality_comparison.csv', index=False)
    predictions.to_csv(OUT / 'common_test_predictions.csv',index=False)
    merged[['sha256','is_malware_static','thin_data','event_count_observed',
            'crash_events','crash_dominated']].to_csv(OUT / 'quality_manifest.csv',index=False)
    (OUT/'summary.json').write_text(json.dumps({
        'note':'Exploratory only; train cohorts vary but holdout examples are identical; test cohort is small and selected for rich behavior.',
        'all_matched':len(merged), 'full_holdout':len(holdout), 'common_clean_holdout':len(common_test),
        'records':rows,
        'cautions':['This is not a replacement for independent evaluation on all 77 samples.',
                    'Filtering low-activity runs uses a post-execution property and changes the target population.',
                    'Crash artifact counts are based on the source tracker, not independently verified.',
                    'MalwareBazaar labels remain unverified.',
                    'Do not treat observed gains as generalization improvements.']
    },indent=2),encoding='utf-8')
    print(f'\nSaved to {OUT}')

if __name__ == '__main__':
    main()
