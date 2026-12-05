"""Fair paired comparison: static, dynamic and combined features, RF and GB.

Run at repository root, alongside train_dynamic_baseline.py and
train_static_baseline.py, with Handoff3_for_Nihaal.zip present:
    python compare_real_feature_groups.py

All six models are evaluated on the identical held-out SHA-256 samples.
The baseline models using 155/85 records are NOT comparable to these scores.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from train_dynamic_baseline import load_data as load_dynamic, FEATURES as DYNAMIC_FEATURES
from train_static_baseline import FEATURES as STATIC_FEATURES

STATIC_CSV = Path('handoff3_validation/static_ready.csv')
OUTPUT = Path('reports/real_paired_comparison')
SEED = 42


def main():
    if not STATIC_CSV.is_file():
        raise SystemExit('Missing static-ready CSV. Run prepare_handoff3.py first.')
    if not Path('Handoff3_for_Nihaal.zip').is_file():
        raise SystemExit('Missing Handoff3_for_Nihaal.zip in repo root.')

    static = pd.read_csv(STATIC_CSV, dtype={'sha256':str})
    dynamic = load_dynamic()
    static['sha256'] = static['sha256'].str.lower()
    dynamic['sha256'] = dynamic['sha256'].str.lower()
    for name, frame in [('static',static), ('dynamic',dynamic)]:
        if frame.sha256.isna().any() or frame.sha256.duplicated().any():
            raise ValueError(f'Duplicate/missing SHA-256 in {name} dataset')
    merged = static[['sha256','is_malware']+STATIC_FEATURES].merge(
        dynamic[['sha256','is_malware','thin_data','event_count_observed']+DYNAMIC_FEATURES],
        on='sha256', how='inner', validate='one_to_one', suffixes=('_static','_dynamic')
    ).sort_values('sha256').reset_index(drop=True)
    if not (merged.is_malware_static == merged.is_malware_dynamic).all():
        raise ValueError('Conflicting static and dynamic labels; cannot train.')
    if len(merged) < 30 or merged.is_malware_static.value_counts().min() < 10:
        raise ValueError('Not enough matched samples for this comparison')
    y = merged['is_malware_static'].astype(int)
    split_train, split_test = train_test_split(
        np.arange(len(merged)), test_size=0.25, random_state=SEED, stratify=y
    )
    groups = {
        'static': STATIC_FEATURES,
        'dynamic': DYNAMIC_FEATURES,
        'combined': STATIC_FEATURES+DYNAMIC_FEATURES,
    }
    algorithms = {
        'Random Forest': lambda: RandomForestClassifier(
            n_estimators=300, class_weight='balanced', min_samples_leaf=2,
            random_state=SEED, n_jobs=-1),
        'Gradient Boosting': lambda: GradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results = []
    predictions = pd.DataFrame({
        'sha256': merged.iloc[split_test].sha256.to_numpy(),
        'true_is_malware': y.iloc[split_test].to_numpy(),
    })
    print('Detonation Chamber | paired STATIC vs DYNAMIC vs COMBINED (preliminary)')
    print(f'Matched samples: {len(merged)} | train: {len(split_train)} | test: {len(split_test)}')
    print(f'Counts: {y.value_counts().sort_index().to_dict()} (0=benign, 1=malware)')
    print(f'Thin observations: {int(merged.thin_data.sum())} / {len(merged)}')
    print('All models use exactly the same holdout samples and CV folds.\n')

    for algorithm, create_model in algorithms.items():
        for group, features in groups.items():
            X = merged[features].apply(pd.to_numeric,errors='raise').replace([np.inf,-np.inf],np.nan)
            if X.isna().all(axis=0).any():
                raise ValueError(f'Entirely missing features in {group}')
            model = Pipeline([('imputer',SimpleImputer(strategy='median')),
                              ('classifier',create_model())])
            cv_res = cross_validate(model,X.iloc[split_train],y.iloc[split_train],cv=cv,
                                    scoring={'macro_f1':'f1_macro','balanced_accuracy':'balanced_accuracy'})
            model.fit(X.iloc[split_train], y.iloc[split_train])
            pred = model.predict(X.iloc[split_test])
            key = f"{algorithm.lower().replace(' ','_')}_{group}"
            predictions[key+'_prediction'] = pred
            predictions[key+'_malware_probability'] = model.predict_proba(X.iloc[split_test])[:,1]
            cm = confusion_matrix(y.iloc[split_test],pred,labels=[0,1])
            result = {
                'algorithm': algorithm, 'feature_group': group, 'n_features':len(features),
                'cv_macro_f1_mean':float(cv_res['test_macro_f1'].mean()),
                'cv_macro_f1_std':float(cv_res['test_macro_f1'].std()),
                'test_accuracy':float(accuracy_score(y.iloc[split_test],pred)),
                'test_balanced_accuracy':float(balanced_accuracy_score(y.iloc[split_test],pred)),
                'test_macro_f1':float(f1_score(y.iloc[split_test],pred,average='macro')),
                'confusion_matrix':cm.tolist(),
                'false_positives':int(cm[0,1]), 'false_negatives':int(cm[1,0]),
            }
            results.append(result)
            print(f"{algorithm:18} {group:8} | CV-F1 {result['cv_macro_f1_mean']:.3f} +/- {result['cv_macro_f1_std']:.3f} | test F1 {result['test_macro_f1']:.3f} | bal-acc {result['test_balanced_accuracy']:.3f} | acc {result['test_accuracy']:.3f} | FP {result['false_positives']} FN {result['false_negatives']}")

    OUTPUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(results).to_csv(OUTPUT/'model_comparison.csv',index=False)
    predictions.to_csv(OUTPUT/'holdout_predictions.csv',index=False)
    merged[['sha256','is_malware_static','thin_data','event_count_observed']].to_csv(OUTPUT/'matched_manifest.csv',index=False)
    (OUTPUT/'metrics.json').write_text(json.dumps({
        'dataset':'Handoff 3 paired matched records',
        'sample_count':len(merged), 'train_count':len(split_train), 'test_count':len(split_test),
        'seed':SEED, 'features':groups, 'results':results,
        'limitations':[
            'Only records having both static and completed dynamic data are included; selection bias possible.',
            'Malware family labels derive from MalwareBazaar and are not independently verified.',
            'Thin/zero-event samples and class imbalance affect generalizability.',
            'Network attempt counts excluded because unavailable coverage.',
            'Repeated inspection of the held-out set makes it unsuitable as a final untouched test.',
        ]},indent=2),encoding='utf-8')
    print(f'\nSaved comparison and SHA-matched predictions to {OUTPUT}')
    print('CAUTION: Do not compare these scores directly to previous 155/85-row baselines.')

if __name__=='__main__':
    main()
