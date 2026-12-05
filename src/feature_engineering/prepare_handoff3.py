"""Validate the Detonation Chamber Handoff ZIP without extracting any executables.

Usage:
    python prepare_handoff3.py Handoff3_for_Nihaal.zip

Outputs under handoff3_validation/: static_ready.csv, dynamic_manifest.csv,
combined_manifest.csv, missing_static_for_dynamic.csv, validation_summary.txt

This script prepares sample lists only. It does NOT train a model or infer
missing behavioral features from summary counts.
"""
import csv
import io
import json
import math
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

SHA256 = re.compile(r"[a-fA-F0-9]{64}\Z")
FEATURES = [
    'file_size', 'machine_type', 'number_of_sections', 'number_of_imports',
    'entry_point', 'average_section_entropy', 'maximum_section_entropy',
    'minimum_section_entropy', 'high_entropy_sections', 'registry_api_count',
    'network_api_count', 'process_api_count', 'file_api_count',
    'imports_registry_api', 'imports_network_api', 'imports_process_api',
    'imports_file_api',
]
META = ['sha256', 'class_label', 'is_malware']

def read_csv(zf, name):
    return list(csv.DictReader(io.StringIO(zf.read(name).decode('utf-8-sig'))))

def write_csv(path, rows, columns):
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

def main():
    if len(sys.argv) != 2:
        print('Usage: python prepare_handoff3.py Handoff3_for_Nihaal.zip')
        return 2
    archive = Path(sys.argv[1])
    if not archive.is_file():
        print('ERROR: ZIP not found:', archive)
        return 2
    output = Path('handoff3_validation')
    output.mkdir(exist_ok=True)
    warnings = []
    with zipfile.ZipFile(archive) as zf:
        data = read_csv(zf, 'dataset_all.csv')
        if not data:
            raise ValueError('dataset_all.csv is empty')
        required = set(META + FEATURES)
        missing_columns = sorted(required - set(data[0]))
        if missing_columns:
            raise ValueError('Required columns missing: ' + ', '.join(missing_columns))
        hashes = [row['sha256'].lower().strip() for row in data]
        if any(not SHA256.fullmatch(h) for h in hashes):
            raise ValueError('Malformed SHA-256 in dataset_all.csv')
        if len(hashes) != len(set(hashes)):
            raise ValueError('Duplicate SHA-256 in dataset_all.csv')
        for row, sha in zip(data, hashes):
            row['sha256'] = sha
            if row['is_malware'] not in ('0', '1'):
                raise ValueError('Invalid binary class for ' + sha)
            if row['is_malware'] == '0' and row['class_label'] != 'Benign':
                raise ValueError('Inconsistent benign label for ' + sha)
        feature_rows = []
        for row in data:
            if any(row[k].strip() == '' for k in FEATURES):
                if any(row[k].strip() for k in FEATURES):
                    warnings.append('Partially missing static fields: ' + row['sha256'])
                continue
            try:
                if not all(math.isfinite(float(row[k])) for k in FEATURES):
                    raise ValueError('Non-finite static feature')
            except ValueError as exc:
                raise ValueError('Invalid static feature for ' + row['sha256']) from exc
            feature_rows.append(row)
        static_hashes = {r['sha256'] for r in feature_rows}
        dynamic = {}
        observed_types = {'process_create', 'file_create', 'file_modify', 'file_delete',
                          'registry_set', 'registry_delete', 'network_attempt'}
        for filename in zf.namelist():
            if not filename.startswith('dynamic/') or not filename.endswith('.json'):
                continue
            log = json.loads(zf.read(filename))
            hash_from_name = Path(filename).stem.lower()
            sha = str(log.get('sha256', '')).lower()
            if sha != hash_from_name or str(log.get('sample_id', '')).lower() != sha:
                raise ValueError('SHA mismatch in ' + filename)
            if not SHA256.fullmatch(sha):
                raise ValueError('Malformed SHA in ' + filename)
            if sha in dynamic:
                raise ValueError('Duplicate dynamic SHA: ' + sha)
            if not isinstance(log.get('events'), list):
                raise ValueError('Missing events list in ' + filename)
            duration = float(log.get('observation_seconds', 0))
            if duration <= 0:
                raise ValueError('Invalid observation duration in ' + filename)
            coverage = log.get('monitoring_coverage')
            if not isinstance(coverage, dict):
                raise ValueError('Missing monitoring coverage in ' + filename)
            for ev in log['events']:
                if ev.get('type') not in observed_types:
                    raise ValueError('Unknown event type in ' + filename)
                t = float(ev['t_seconds'])
                if not math.isfinite(t) or not 0 <= t <= duration:
                    raise ValueError('Event outside observation window in ' + filename)
            dynamic[sha] = {'sha256': sha, 'json_path': filename,
                            'observation_seconds': duration,
                            'event_count_from_json': len(log['events']),
                            'run_status_from_json': log.get('run_status', '')}
        by_sha = {row['sha256']: row for row in data}
        unknown_hashes = sorted(set(dynamic) - set(by_sha))
        if unknown_hashes:
            raise ValueError('Dynamic logs absent from dataset_all.csv: ' + ', '.join(unknown_hashes))
        if len(feature_rows) != 155 or len(dynamic) != 85:
            warnings.append('Counts differ from Handoff 3 snapshot; check version before comparing.')
        dynamic_rows = []
        for sha, record in sorted(dynamic.items()):
            row = by_sha[sha]
            enriched = {**record, **{k: row[k] for k in META},
                        'static_available': str(sha in static_hashes).lower(),
                        'thin_data': row.get('thin_data', ''),
                        'crash_events': row.get('crash_events', ''),
                        'dynamic_status': row.get('dynamic_status', '')}
            if row.get('event_count', '').strip():
                if int(row['event_count']) != record['event_count_from_json']:
                    warnings.append('Event count differs for ' + sha)
            dynamic_rows.append(enriched)
        dynamic_columns = META + ['json_path', 'observation_seconds', 'event_count_from_json',
                                  'run_status_from_json', 'static_available', 'thin_data',
                                  'crash_events', 'dynamic_status']
        combined = [r for r in dynamic_rows if r['static_available'] == 'true']
        missing = [r for r in dynamic_rows if r['static_available'] == 'false']
        write_csv(output / 'static_ready.csv', feature_rows, META + FEATURES)
        write_csv(output / 'dynamic_manifest.csv', dynamic_rows, dynamic_columns)
        write_csv(output / 'combined_manifest.csv', combined, dynamic_columns)
        write_csv(output / 'missing_static_for_dynamic.csv', missing, dynamic_columns)
        count_labels = lambda rows: dict(sorted(Counter(r['class_label'] for r in rows).items()))
        report = [
            'Detonation Chamber | Handoff 3 validation',
            'Source: ' + archive.name,
            'Unique listed executable hashes: ' + str(len(data)),
            'Static-ready rows: ' + str(len(feature_rows)),
            'Completed dynamic JSON logs: ' + str(len(dynamic)),
            'Combined static + dynamic rows: ' + str(len(combined)),
            'Dynamic logs missing static features: ' + str(len(missing)),
            'Zero-event dynamic logs: ' + str(sum(r['event_count_from_json'] == 0 for r in dynamic_rows)),
            'Static class counts: ' + str(Counter(r['is_malware'] for r in feature_rows)),
            'Dynamic class counts: ' + str(Counter(r['is_malware'] for r in dynamic_rows)),
            'Combined class counts: ' + str(Counter(r['is_malware'] for r in combined)),
            'Static category counts: ' + str(count_labels(feature_rows)),
            'WARNING: MalwareBazaar family tags are not independently verified.',
            'WARNING: Do not use status, thin_data, run_id, source, or event_count summaries as static features.',
            'WARNING: Dynamic models must extract counts from JSON timestamps, not from the tracker summary.',
            'WARNING: Do not equate unavailable dynamic data with zero recorded events.',
            'WARNING: Thin and crash-dominated records need sensitivity analyses.',
            'Warnings: ' + str(len(warnings)),
            *warnings,
        ]
        (output / 'validation_summary.txt').write_text('\n'.join(report) + '\n', encoding='utf-8')
        print('\n'.join(report))
        print('\nFiles saved to:', output.resolve())
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
