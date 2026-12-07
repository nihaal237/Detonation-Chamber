"""Detonation Chamber final dataset Streamlit demonstration.

From the repository root:
    python -m streamlit run src/dashboard/app.py

Reads sanitized features and JSON logs only; never executes malware.
"""
from __future__ import annotations

import json
from pathlib import Path
import zipfile

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'final_dataset_validation'
STATIC_CSV = DATA_DIR / 'static_ready.csv'
DYNAMIC_CSV = DATA_DIR / 'dynamic_features_final.csv'
MODELS_DIR = ROOT / 'artifacts' / 'final_predictors'
MODEL_INFO = MODELS_DIR / 'model_info.json'
ARCHIVE = ROOT / 'Detonation_Chamber_Dataset_FINAL.zip'
REPORTS = ROOT / 'reports'
EVENT_TYPES = ['process_create','file_create','file_modify','file_delete','registry_set','registry_delete']
WINDOWS = (10,30,60,180)
MAX_DISPLAY_EVENTS = 200

st.set_page_config(page_title='Detonation Chamber — Final Dataset', page_icon='🛡️', layout='wide')
st.title('🛡️ Detonation Chamber')
st.caption('Final handoff • Static + behavioral malware research • Sanitized records only')

@st.cache_data(show_spinner=False)
def read_csv(path: str, modified: float) -> pd.DataFrame:
    return pd.read_csv(path, dtype={'sha256':str})

@st.cache_data(show_spinner=False)
def read_json(path: str, modified: float) -> dict:
    return json.loads(Path(path).read_text(encoding='utf-8'))

@st.cache_resource(show_spinner=False)
def read_model(path: str, modified: float):
    # Joblib contains pickle. NEVER point this at an untrusted or downloaded artifact.
    return joblib.load(path)

@st.cache_data(show_spinner=False)
def load_log(zip_filename: str, modified: float, entry: str, sha256: str) -> dict:
    # Only entries already listed in our trusted manifest may be requested.
    with zipfile.ZipFile(zip_filename) as z:
        info = z.getinfo(entry)
        if info.file_size > 32_000_000:
            raise ValueError('Log exceeds 32 MB safety limit')
        doc = json.loads(z.read(info))
    if str(doc.get('sha256','')).lower() != sha256:
        raise ValueError('Log hash does not match selected executable')
    if not isinstance(doc.get('events'),list):
        raise ValueError('Invalid events list')
    return doc

def fail_if_missing():
    paths = (STATIC_CSV, DYNAMIC_CSV, MODEL_INFO)
    missing = [str(p.relative_to(ROOT)) for p in paths if not p.is_file()]
    if missing:
        st.error('Missing final dataset or model export. Run Steps 1, 2 and export_final_models.py.')
        st.code('\n'.join(missing))
        st.stop()

fail_if_missing()
try:
    static = read_csv(str(STATIC_CSV), STATIC_CSV.stat().st_mtime)
    dynamic = read_csv(str(DYNAMIC_CSV), DYNAMIC_CSV.stat().st_mtime)
    info = read_json(str(MODEL_INFO), MODEL_INFO.stat().st_mtime)
    if static.sha256.duplicated().any() or dynamic.sha256.duplicated().any():
        raise ValueError('Duplicate hashes in final feature tables')
    if not {'static','dynamic','combined'} <= set(info['models']):
        raise ValueError('Missing model specifications')
    for group, spec in info['models'].items():
        model_path = MODELS_DIR / spec['file']
        if model_path.parent.resolve() != MODELS_DIR.resolve() or model_path.suffix != '.joblib' or not model_path.is_file():
            raise ValueError(f'Missing/unsafe model path for {group}')
    static_index = static.set_index('sha256', drop=False)
    dynamic_index = dynamic.set_index('sha256', drop=False)
except (ValueError, KeyError, OSError, json.JSONDecodeError) as err:
    st.error(f'Could not load final dashboard: {err}')
    st.stop()

def infer(kind: str, values: dict) -> tuple[str,float|None]:
    spec = info['models'][kind]
    cols = spec['feature_columns_in_order']
    missing = set(cols) - set(values)
    if missing:
        raise ValueError(f'Missing {kind} features: {sorted(missing)}')
    x = pd.DataFrame([{c:values[c] for c in cols}], columns=cols).apply(pd.to_numeric, errors='coerce')
    model_path = MODELS_DIR / spec['file']
    model = read_model(str(model_path), model_path.stat().st_mtime)
    label = int(model.predict(x)[0])
    score = None
    if hasattr(model,'predict_proba'):
        classes = list(model.classes_)
        if 1 in classes:
            score = float(model.predict_proba(x)[0][classes.index(1)])
    return ('Malware' if label == 1 else 'Benign',score)

def safe_report(rel: str) -> pd.DataFrame|None:
    p = REPORTS / rel
    if not p.is_file():
        st.info(f'Report unavailable: reports/{rel}')
        return None
    try:
        return read_csv(str(p),p.stat().st_mtime)
    except (ValueError,OSError) as err:
        st.warning(f'Cannot load {rel}: {err}')
        return None

def pretty_metric_table(df: pd.DataFrame, columns: list[str]):
    st.dataframe(df[columns],hide_index=True,use_container_width=True)

with st.sidebar:
    st.header('Sample browser')
    st.caption(f'{len(static):,} static records • {len(dynamic):,} completed behavioral records')
    selection = st.selectbox('Label',['All','Benign','Malware'])
    subset = static if selection=='All' else static[static.is_malware.eq(0 if selection=='Benign' else 1)]
    hashes = subset.sha256.tolist()
    if not hashes:
        st.warning('No matching samples')
        st.stop()
    chosen = st.selectbox('Executable SHA-256',hashes,format_func=lambda h: h[:12]+'…'+h[-8:])
    st.caption('All records are sanitized metadata, not executable files.')

sample_tab, evaluation_tab = st.tabs(['Sample analysis','Experiments & Evaluation'])
with sample_tab:
    row = static_index.loc[chosen]
    static_features = info['models']['static']['feature_columns_in_order']
    static_values = {c:row[c] for c in static_features}
    try:
        static_pred,static_score = infer('static',static_values)
    except (ValueError,KeyError,OSError) as err:
        st.error(f'Static prediction failed: {err}')
        st.stop()
    st.subheader('Selected executable')
    st.code(chosen,language=None)
    a,b,c,d = st.columns(4)
    a.metric('Static prediction', static_pred)
    b.metric('Static model score',f'{static_score:.3f}' if static_score is not None else 'N/A')
    c.metric('File size',f'{int(row.file_size):,} bytes')
    d.metric('PE sections',int(row.number_of_sections))
    st.warning('DEMONSTRATION ONLY: Saved models were fitted on these samples. The prediction is in-sample, not an independent security verdict; scores are not calibrated probabilities.')
    l,r = st.columns(2)
    with l:
        st.subheader('Static PE characteristics')
        details = {'Reported family': row.get('class_label','Unknown'), 'Machine type':str(row.machine_type),
                   'Imported functions':int(row.number_of_imports),'Entry point':int(row.entry_point),
                   'Average section entropy':round(float(row.average_section_entropy),3),
                   'High-entropy sections':int(row.high_entropy_sections)}
        st.dataframe(pd.DataFrame(list(details.items()),columns=['Attribute','Value']),hide_index=True,use_container_width=True)
    with r:
        st.subheader('Imported API groups')
        api = pd.DataFrame({'API group':['Registry','Network imports','Process','File'],
                            'Count':[int(row[k]) for k in ['registry_api_count','network_api_count','process_api_count','file_api_count']]})
        st.bar_chart(api.set_index('API group'))
        st.caption('Network API imports are static PE characteristics; they do not mean observed network connections.')
    with st.expander('All 17 static model features'):
        st.dataframe(pd.DataFrame({'Feature':static_features,'Value':[row[f] for f in static_features]}),hide_index=True)

    st.divider()
    st.subheader('Dynamic sandbox behavior')
    has_dynamic = chosen in dynamic_index.index
    behavior_row = dynamic_index.loc[chosen] if has_dynamic else None
    v1,v2,v3 = st.columns(3)
    v1.metric('Static', static_pred)
    v1.caption(f'Score {static_score:.3f}' if static_score is not None else 'Score unavailable')
    if has_dynamic:
        dyn_cols = info['models']['dynamic']['feature_columns_in_order']
        values = {**static_values, **{c: behavior_row[c] for c in dyn_cols}}
        for col, kind in [(v2,'dynamic'),(v3,'combined')]:
            try:
                label,score = infer(kind,values)
                col.metric(kind.title(),label)
                col.caption(f'Score {score:.3f}' if score is not None else 'Score unavailable')
            except (ValueError,KeyError,OSError) as err:
                col.metric(kind.title(),'Unavailable')
                col.caption(str(err))
        st.caption('Model cohorts: static 242, dynamic 232, combined 224. Displayed scores are in-sample and not directly comparable to held-out metrics.')
        m1,m2,m3,m4=st.columns(4)
        m1.metric('Observed events',int(behavior_row.total_observed_events))
        m2.metric('Processes created',int(behavior_row.process_create_count))
        m3.metric('Observation',f'{float(behavior_row.observation_seconds):g} s')
        m4.metric('Behavior quality','Thin (≤10)' if int(behavior_row.thin_data) else 'Rich (>10)')
        counts=pd.DataFrame({'Event type':EVENT_TYPES,
                             'Count':[int(behavior_row[f'{k}_count']) for k in EVENT_TYPES]})
        lc,rc=st.columns(2)
        with lc: st.dataframe(counts,hide_index=True,use_container_width=True)
        with rc: st.bar_chart(counts.set_index('Event type'))
        st.caption(f'Unique file paths written: {int(behavior_row.unique_file_paths_written)} • Unique registry keys written: {int(behavior_row.unique_registry_keys_written)}')
    else:
        v2.metric('Dynamic','Unavailable')
        v3.metric('Combined','Unavailable')
        st.info('No complete behavioral feature record for this executable. Missing observations are not interpreted as zero activity.')
    st.caption('Network attempts were not reliably observable in the Null-adapter VM; network-related dynamic features are excluded.')

    if has_dynamic and ARCHIVE.is_file():
        try:
            entry=str(behavior_row.json_path)
            if not entry.startswith('dynamic/') or not entry.endswith('/'+chosen+'.json') or '..' in Path(entry).parts:
                raise ValueError('Unsafe or mismatched JSON path in validated manifest')
            log=load_log(str(ARCHIVE),ARCHIVE.stat().st_mtime,entry,chosen)
            events=log['events']
            observed=[e for e in events if e.get('type') in EVENT_TYPES]
            if observed:
                event_frame=pd.DataFrame({'time':[float(e['t_seconds']) for e in observed],
                                          'event':[e['type'] for e in observed]})
                # Efficient aggregation without building one visual item per malware operation.
                series=[]
                for window in WINDOWS:
                    if window<=float(log.get('observation_seconds',180)):
                        sub=event_frame[event_frame.time<=window]['event'].value_counts()
                        series.extend({'Window (s)':window,'Event type':kind,'Cumulative events':int(sub.get(kind,0))} for kind in EVENT_TYPES)
                if series:
                    st.subheader('Cumulative behavior over time')
                    timeline=pd.DataFrame(series)
                    chart=alt.Chart(timeline).mark_line(point=True).encode(
                        x=alt.X('Window (s):Q',axis=alt.Axis(values=list(WINDOWS))),
                        y='Cumulative events:Q',color='Event type:N',
                        tooltip=['Window (s):Q','Event type:N','Cumulative events:Q']).properties(height=300)
                    st.altair_chart(chart,use_container_width=True)
            else:
                st.info('No file, process or registry writes were observed in this log.')
            with st.expander(f'Event details ({len(observed):,} events; first {MAX_DISPLAY_EVENTS} shown)'):
                # Slice BEFORE rendering to avoid excessive memory use for large LockBit traces.
                rows=sorted(observed,key=lambda e: float(e['t_seconds']))[:MAX_DISPLAY_EVENTS]
                table=pd.DataFrame([{'Time (s)':round(float(e['t_seconds']),3),'Type':e['type'],
                                     'Source':e.get('source',''),'Details':json.dumps(e.get('details',{}),ensure_ascii=False)[:260]}
                                    for e in rows])
                st.dataframe(table,hide_index=True,use_container_width=True)
                if len(observed)>MAX_DISPLAY_EVENTS:
                    st.caption(f'{len(observed)-MAX_DISPLAY_EVENTS:,} further events not displayed.')
        except (ValueError,KeyError,OSError,zipfile.BadZipFile,json.JSONDecodeError) as err:
            st.warning(f'Unable to show event timeline: {err}')
    elif has_dynamic:
        st.info('Final archive not in repository root; feature-based predictions still work.')

with evaluation_tab:
    st.header('Final dataset — evaluation')
    st.caption('Held-out evaluation reports, separate from the in-sample dashboard predictions.')
    st.warning('Small, selected dataset; family labels are unverified MalwareBazaar tags. Some benign programs share versions and behavior.')

    st.subheader('1. Binary detection: matched static vs dynamic vs combined')
    comparison=safe_report('final_binary_comparison/model_comparison.csv')
    if comparison is not None:
        wanted=['model','feature_group','cv_macro_f1_mean','test_macro_f1','test_balanced_accuracy','test_fpr','false_positives','false_negatives']
        if set(wanted)<=set(comparison.columns):
            st.dataframe(comparison[wanted],hide_index=True,use_container_width=True)
            st.bar_chart(comparison.pivot(index='feature_group',columns='model',values='test_macro_f1'))
            st.caption('Paired dataset: 224 SHA-unique examples, 56 held out. False-positive rate is on benign test samples.')
        else: st.warning('Unexpected binary report schema.')

    st.subheader('2. Thin-run policy and false positives')
    policy=safe_report('final_false_positives/policy_comparison.csv')
    if policy is not None:
        st.dataframe(policy,hide_index=True,use_container_width=True)
        st.caption('Policy comparison uses training-fold selection. Do not select a policy from the final held-out results.')

    st.subheader('3. Four-family classification')
    family=safe_report('final_family_classification/model_comparison.csv')
    if family is not None:
        st.dataframe(family,hide_index=True,use_container_width=True)
        st.caption('This is malware-only category identification, not binary detection. Smoke Loader excluded (four rich paired examples).')
    family_metrics=safe_report('final_family_classification/per_family_metrics.csv')
    if family_metrics is not None:
        with st.expander('Per-family precision / recall / F1'):
            st.dataframe(family_metrics,hide_index=True,use_container_width=True)
    confusion=safe_report('final_family_classification/confusion_matrix_long.csv')
    if confusion is not None:
        with st.expander('Confusion matrix records'):
            st.dataframe(confusion,hide_index=True,use_container_width=True)

    st.subheader('4. Leave-one-family-out: unseen malware categories')
    lofo=safe_report('final_leave_one_family_out/family_results.csv')
    if lofo is not None:
        st.dataframe(lofo,hide_index=True,use_container_width=True)
        st.caption('A held-out family is absent from training; the same benign holdout is reused. Smoke Loader is training-only.')

    st.subheader('5. Early detection: 10, 30, 60 and 180 seconds')
    early=safe_report('final_early_detection/window_comparison.csv')
    if early is not None:
        st.dataframe(early,hide_index=True,use_container_width=True)
        st.caption('Retrospective cumulative windows of full 180-second recordings; not independent shorter sandbox executions.')

    st.subheader('Scope and limitations')
    st.markdown('''**Network observation:** The Null-adapter VM did not reliably capture attempted connections. Missing coverage is not proof of zero attempts.  
**Writes-only event counts:** File reads are not represented.  
**Smoke Loader:** Just four rich observations; unreliable for category benchmarking.  
**Class imbalance and quiet samples:** False positives and behavior-quality differences require separate analysis.  
**Research-only:** Dashboard predictions use models fitted to all eligible demonstration rows, and cannot be interpreted as held-out evaluation results.''')
