"""Gradient Boosting baseline on exactly the Random Forest static data split.

From the Detonation-Chamber root:
    python train_gradient_boosting_static.py

Uses only static PE features; malware labels remain preliminary.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

# Reuse feature order and seed from the Random Forest script.
from train_static_baseline import FEATURES, SEED

INPUT = Path('handoff3_validation/static_ready.csv')
OUTPUT_DIR = Path('reports/real_gradient_boosting_static')
RF_DIR = Path('reports/real_static_baseline')


def main():
    if not INPUT.is_file():
        raise SystemExit(f'Missing {INPUT}. Run prepare_handoff3.py first.')
    df = pd.read_csv(INPUT, dtype={'sha256': 'string'})
    needed = FEATURES + ['sha256', 'is_malware']
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f'Missing columns: {missing}')
    if df['sha256'].isna().any() or df['sha256'].duplicated().any():
        raise SystemExit('SHA-256 values must be present and unique.')
    if df['is_malware'].isna().any() or not set(df['is_malware'].unique()).issubset({0, 1}):
        raise SystemExit('is_malware must contain only 0 or 1.')

    X = df[FEATURES].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    if X.isna().all(axis=0).any():
        raise SystemExit('At least one static feature column is entirely empty.')
    y = df['is_malware'].astype(int)
    if y.value_counts().min() < 10:
        raise SystemExit('Insufficient samples in one class.')

    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # GradientBoostingClassifier lacks a class_weight parameter; supply weights on fit.
    # This is the counterpart of class_weight='balanced' in our Random Forest.
    weights = compute_sample_weight(class_weight='balanced', y=y_train)
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', GradientBoostingClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=3,
            min_samples_leaf=2, random_state=SEED,
        )),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    # CV must compute training weights inside each fold; sklearn supports per-fold
    # fit params differently by version. For broad compatibility, evaluate manually.
    cv_f1 = []
    cv_bal = []
    for cv_train, cv_val in cv.split(X_train, y_train):
        x_tr, x_val = X_train.iloc[cv_train], X_train.iloc[cv_val]
        y_tr, y_val = y_train.iloc[cv_train], y_train.iloc[cv_val]
        cv_weights = compute_sample_weight(class_weight='balanced', y=y_tr)
        fold_model = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('classifier', GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=3,
                min_samples_leaf=2, random_state=SEED,
            )),
        ])
        fold_model.fit(x_tr, y_tr, classifier__sample_weight=cv_weights)
        val_pred = fold_model.predict(x_val)
        cv_f1.append(f1_score(y_val, val_pred, average='macro'))
        cv_bal.append(balanced_accuracy_score(y_val, val_pred))

    model.fit(X_train, y_train, classifier__sample_weight=weights)
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    metrics = {
        'dataset': 'Handoff 3 static_ready.csv (preliminary)',
        'algorithm': 'GradientBoostingClassifier',
        'sample_count': int(len(df)),
        'train_count': len(train_idx),
        'test_count': len(test_idx),
        'features': FEATURES,
        'seed': SEED,
        'cv_macro_f1_mean': float(np.mean(cv_f1)),
        'cv_macro_f1_std': float(np.std(cv_f1)),
        'cv_balanced_accuracy_mean': float(np.mean(cv_bal)),
        'test_accuracy': float(accuracy_score(y_test, pred)),
        'test_balanced_accuracy': float(balanced_accuracy_score(y_test, pred)),
        'test_macro_f1': float(f1_score(y_test, pred, average='macro')),
        'test_malware_precision': float(precision_score(y_test, pred, zero_division=0)),
        'test_malware_recall': float(recall_score(y_test, pred, zero_division=0)),
        'test_confusion_matrix_rows_true_benign_malware': cm.tolist(),
        'limitations': [
            'Family labels are unverified MalwareBazaar tags.',
            'Small benign set and differing collection sources may bias results.',
            'Test is a preliminary holdout, not independent final validation.',
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    current_preds = pd.DataFrame({
        'sha256': df.iloc[test_idx]['sha256'].to_numpy(),
        'true_is_malware': y_test.to_numpy(),
        'predicted_is_malware': pred,
        'predicted_malware_probability': model.predict_proba(X_test)[:, 1],
    })
    current_preds.to_csv(OUTPUT_DIR / 'holdout_predictions.csv', index=False)

    print('Detonation Chamber | REAL static Gradient Boosting (preliminary)')
    print(f'Samples: {len(df)}  |  Train: {len(train_idx)}  |  Held-out test: {len(test_idx)}')
    print(f'5-fold CV macro-F1 (training only): {metrics["cv_macro_f1_mean"]:.4f} +/- {metrics["cv_macro_f1_std"]:.4f}')
    print(f'Test accuracy: {metrics["test_accuracy"]:.4f}')
    print(f'Test balanced accuracy: {metrics["test_balanced_accuracy"]:.4f}')
    print(f'Test macro-F1: {metrics["test_macro_f1"]:.4f}')
    print('Confusion matrix [actual benign, actual malware] by [pred benign, pred malware]:')
    print(cm)
    print(classification_report(y_test, pred, labels=[0, 1], target_names=['Benign', 'Malware'], zero_division=0))

    rf_metrics_file = RF_DIR / 'metrics.json'
    rf_preds_file = RF_DIR / 'holdout_predictions.csv'
    if rf_metrics_file.is_file() and rf_preds_file.is_file():
        rf_preds = pd.read_csv(rf_preds_file, dtype={'sha256': 'string'})
        if set(rf_preds['sha256']) != set(current_preds['sha256']):
            print('WARNING: Random Forest holdout hashes differ; cannot make a fair comparison.')
        else:
            rf = json.loads(rf_metrics_file.read_text(encoding='utf-8'))
            print('\nSAME-TEST comparison (Random Forest vs Gradient Boosting):')
            print('Metric             Random Forest   Gradient Boosting')
            for key, label in [('test_accuracy', 'Accuracy'), ('test_balanced_accuracy', 'Balanced accuracy'), ('test_macro_f1', 'Macro-F1')]:
                print(f'{label:<19}{rf[key]:>8.4f}          {metrics[key]:>8.4f}')
    else:
        print('\nRandom Forest reports not found; run train_static_baseline.py to compare.')

    print(f'\nSaved metrics and predictions to {OUTPUT_DIR}')
    print('CAUTION: Results are preliminary, not real-world malware detection estimates.')


if __name__ == '__main__':
    main()
