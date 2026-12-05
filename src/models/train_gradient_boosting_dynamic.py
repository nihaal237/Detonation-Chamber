"""Handoff 3 dynamic-only Gradient Boosting; same split/features as train_dynamic_baseline.py.

Run from repository root:
    python train_gradient_boosting_dynamic.py
Requires train_dynamic_baseline.py and Handoff3_for_Nihaal.zip in repository root.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from train_dynamic_baseline import load_data, FEATURES, SEED, WINDOW

OUTPUT = Path('reports/real_gradient_boosting_dynamic')
RF_METRICS = Path('reports/real_dynamic_baseline/metrics.json')


def main():
    df = load_data()
    X = df[FEATURES].astype(float)
    y = df['is_malware'].astype(int)
    train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y, random_state=SEED)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                   max_depth=2, random_state=SEED))
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring={'macro_f1': 'f1_macro', 'balanced_accuracy': 'balanced_accuracy'})
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    matrix = confusion_matrix(y_test, pred, labels=[0,1])
    metrics = {
        'dataset':'Handoff 3 dynamic JSON (preliminary)',
        'model':'GradientBoostingClassifier',
        'samples':int(len(df)), 'train_count':int(len(train_idx)), 'test_count':int(len(test_idx)),
        'seed':SEED, 'window_seconds': WINDOW, 'features':FEATURES,
        'thin_run_count':int(df.thin_data.sum()),
        'cv_macro_f1_mean':float(scores['test_macro_f1'].mean()),
        'cv_macro_f1_std':float(scores['test_macro_f1'].std()),
        'test_accuracy':float(accuracy_score(y_test,pred)),
        'test_balanced_accuracy':float(balanced_accuracy_score(y_test,pred)),
        'test_macro_f1':float(f1_score(y_test,pred,average='macro')),
        'test_confusion_matrix_rows_true_benign_malware':matrix.tolist(),
        'limitations':['Unverified MalwareBazaar family labels', 'Many thin and zero-event logs',
                       'No dependable network coverage', 'Small benign sample; collection bias possible']
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    pd.DataFrame({'sha256':df.iloc[test_idx].sha256.to_numpy(),
                  'true_is_malware':y_test.to_numpy(),
                  'predicted_is_malware':pred,
                  'predicted_malware_probability':model.predict_proba(X_test)[:,1]
                  }).to_csv(OUTPUT/'holdout_predictions.csv',index=False)
    print('Detonation Chamber | REAL dynamic-only Gradient Boosting (preliminary)')
    print(f'Samples: {len(df)} | Train: {len(train_idx)} | Test: {len(test_idx)}')
    print('Input features:', ', '.join(FEATURES))
    print(f"5-fold CV macro-F1 (training only): {metrics['cv_macro_f1_mean']:.4f} +/- {metrics['cv_macro_f1_std']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Test balanced accuracy: {metrics['test_balanced_accuracy']:.4f}")
    print(f"Test macro-F1: {metrics['test_macro_f1']:.4f}")
    print('Confusion matrix [actual benign, actual malware] by [pred benign, pred malware]:')
    print(matrix)
    print(classification_report(y_test,pred,labels=[0,1],target_names=['Benign','Malware'],zero_division=0))
    if RF_METRICS.exists():
        rf = json.loads(RF_METRICS.read_text(encoding='utf-8'))
        print('\nSAME-TEST comparison (Random Forest vs Gradient Boosting):')
        for key,label in [('test_accuracy','Accuracy'),('test_balanced_accuracy','Balanced accuracy'),('test_macro_f1','Macro-F1')]:
            print(f'{label:20} RF {rf[key]:.4f} | GB {metrics[key]:.4f}')
    else:
        print('Random Forest metrics not found locally; comparison skipped.')
    print(f'Saved metrics and predictions to {OUTPUT}')
    print('CAUTION: Preliminary scores; not a real-world malware detection estimate.')


if __name__=='__main__':
    main()
