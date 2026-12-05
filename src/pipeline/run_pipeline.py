"""Reproducible Detonation Chamber handoff evaluation and model export.

Run from repository root:
    python src/pipeline/run_pipeline.py --handoff Handoff3_for_Nihaal.zip
    python src/pipeline/run_pipeline.py --handoff Handoff3_for_Nihaal.zip --promote

Default runs in isolation and stores versioned outputs. --promote also replaces
active reports/models, preserving backups. Uses only metadata and normalized logs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

# All stages are existing project scripts; this file orchestrates them.
STAGES = [
    'src/feature_engineering/prepare_dataset.py',
    'src/models/train_static_baseline.py',
    'src/models/train_gradient_boosting_static.py',
    'src/models/train_dynamic_baseline.py',
    'src/models/train_gradient_boosting_dynamic.py',
    'src/evaluation/compare_real_feature_groups.py',
    'src/evaluation/compare_behavior_quality.py',
    'src/evaluation/early_detection_real.py',
    'src/evaluation/leave_one_family_out_real.py',
    'src/models/train_malware_categories_real.py',
    'src/models/export_static_model.py',
    'src/models/export_behavior_models.py',
]

REPORT_DIRS = [
    'real_static_baseline', 'real_gradient_boosting_static',
    'real_dynamic_baseline', 'real_gradient_boosting_dynamic',
    'real_paired_comparison', 'real_behavior_quality',
    'real_early_detection', 'real_leave_one_family_out',
    'real_malware_categories',
]
MODEL_DIRS = ['static_predictor', 'behavior_predictors']


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_dir(src: Path, dst: Path) -> None:
    if not src.is_dir():
        raise RuntimeError(f'Missing expected output: {src}')
    shutil.copytree(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description='Validate, evaluate, and export models from one sanitized handoff ZIP.')
    parser.add_argument('--handoff', required=True, type=Path, help='Sanitized handoff ZIP with dataset_all.csv and dynamic/*.json')
    parser.add_argument('--promote', action='store_true', help='Also update active reports/models after successful staging and backup')
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    archive = args.handoff.resolve()
    if not archive.is_file():
        parser.error(f'Handoff file not found: {archive}')
    if any(not (repo / script).is_file() for script in STAGES):
        missing = [script for script in STAGES if not (repo / script).is_file()]
        parser.error(f'Missing existing scripts: {missing}')
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
        if 'dataset_all.csv' not in names or not any(n.startswith('dynamic/') and n.endswith('.json') for n in names):
            parser.error('Expected dataset_all.csv and dynamic/*.json in handoff ZIP. Check the new package layout.')
    digest = sha256_file(archive)
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + digest[:10]
    published = repo / 'reports' / 'pipeline_runs' / run_id
    if published.exists():
        parser.error(f'Run already exists: {published}')

    print(f'Detonation Chamber | reproducible pipeline\nArchive: {archive}\nSHA-256: {digest}')
    print('Existing reports and dashboard models will not be changed during training.', flush=True)
    with tempfile.TemporaryDirectory(prefix='detonation_pipeline_') as temp:
        workspace = Path(temp)
        for relative in STAGES:
            path = workspace / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / relative, path)
        shutil.copy2(archive, workspace / 'Handoff3_for_Nihaal.zip')
        env = os.environ.copy()
        env['PYTHONPATH'] = str(workspace / 'src' / 'models') + os.pathsep + env.get('PYTHONPATH', '')
        for i, relative in enumerate(STAGES, start=1):
            command = [sys.executable, str(workspace / relative)]
            if i == 1:
                command.append('Handoff3_for_Nihaal.zip')
            print(f'\n[{i}/{len(STAGES)}] {relative}', flush=True)
            subprocess.run(command, cwd=workspace, env=env, check=True)

        # Only publish when EVERY stage succeeded.
        published.mkdir(parents=True)
        try:
            shutil.copytree(workspace / 'handoff3_validation', published / 'validation')
            (published / 'reports').mkdir()
            for name in REPORT_DIRS:
                copy_dir(workspace / 'reports' / name, published / 'reports' / name)
            (published / 'models').mkdir()
            for name in MODEL_DIRS:
                copy_dir(workspace / 'artifacts' / name, published / 'models' / name)
            manifest = {
                'run_id': run_id, 'input_filename': archive.name,
                'input_sha256': digest, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'stages': STAGES, 'promoted': bool(args.promote),
                'limitations': [
                    'All models are preliminary; family tags are not independently verified.',
                    'Demo models are trained on all their available samples; do not use in-sample scores as evaluation.',
                    'Splits may differ between handoffs. Compare handoff scores with caution.',
                    'Historical scripts/metrics may still contain the literal text Handoff 3.'
                ],
            }
            (published / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
            if args.promote:
                backup = repo / 'reports' / 'pipeline_backups' / run_id
                for parent, items, source_folder in [
                    (repo / 'reports', REPORT_DIRS, published / 'reports'),
                    (repo / 'artifacts', MODEL_DIRS, published / 'models'),
                ]:
                    for name in items:
                        dest = parent / name
                        if dest.exists():
                            historical = backup / ('reports' if parent.name == 'reports' else 'models') / name
                            historical.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copytree(dest, historical)
                for parent, items, source_folder in [
                    (repo / 'reports', REPORT_DIRS, published / 'reports'),
                    (repo / 'artifacts', MODEL_DIRS, published / 'models'),
                ]:
                    for name in items:
                        dest = parent / name
                        if dest.exists():
                            shutil.rmtree(dest)
                        shutil.copytree(source_folder / name, dest)
                print(f'\nActive reports and dashboard models updated. Previous versions backed up in: {backup}')
        except Exception:
            print('Publishing failed. Staged workspace or partial outputs may need inspection.', file=sys.stderr)
            raise

    print(f'\nSUCCESS â€” versioned results: {published}')
    if not args.promote:
        print('Active reports/models UNCHANGED. Review the versioned outputs before running with --promote.')
    else:
        print('Restart Streamlit to load refreshed model artifacts.')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (subprocess.CalledProcessError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f'PIPELINE FAILED: {exc}', file=sys.stderr)
        raise SystemExit(1)

