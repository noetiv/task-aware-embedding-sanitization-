"""One-time verification of legacy healthNEW caches; no model re-encoding."""
import csv
import hashlib
import json
from pathlib import Path
from .artifacts import export_bundle, file_hash


def iter_feature_items(path):
    """Stream entries of the old large {image_path: numeric_vector} JSON cache."""
    decoder=json.JSONDecoder();buffer='';started=False;done=False
    with Path(path).open(encoding='utf-8') as f:
        while not done:
            chunk=f.read(1024*1024)
            buffer+=chunk
            while True:
                buffer=buffer.lstrip()
                if not started:
                    if not buffer:break
                    if buffer[0]!='{':raise ValueError('Expected feature dictionary')
                    buffer=buffer[1:].lstrip();started=True
                if buffer.startswith(','):buffer=buffer[1:].lstrip()
                if buffer.startswith('}'):
                    if buffer[1:].strip():raise ValueError('Trailing feature cache data')
                    done=True;break
                try:
                    key,pos=decoder.raw_decode(buffer)
                    while pos<len(buffer) and buffer[pos].isspace():pos+=1
                    if pos>=len(buffer):break
                    if buffer[pos]!=':':raise ValueError('Expected colon')
                    pos+=1
                    while pos<len(buffer) and buffer[pos].isspace():pos+=1
                    value,end=decoder.raw_decode(buffer,pos)
                except json.JSONDecodeError:break
                buffer=buffer[end:]
                yield key,value
            if not chunk and not done:raise ValueError('Truncated feature cache')


def migrate_healthnew(root, run_manifest, cohort_csv, anatomy_cache, destination):
    """Verify ordered model-input digests before linking old .npy arrays to metadata."""
    root=Path(root).resolve();run_path=Path(run_manifest).resolve();cohort_path=Path(cohort_csv).resolve()
    run=json.loads(run_path.read_text());config=run['config'];encoder=run['encoder']
    if config['representation']!='clinicalbert':raise ValueError('Legacy migration supports ClinicalBERT; export unscaled features for PCA')
    if 'text_digests' not in encoder:raise ValueError('No ordered text digests: cannot prove alignment of this old run')
    with cohort_path.open(newline='',encoding='utf-8') as f:cohort=list(csv.DictReader(f))
    by_path={r['image_path']:r for r in cohort}
    if len(by_path)!=len(cohort):raise ValueError('Duplicate cohort record')
    texts={}
    for key,vector in iter_feature_items(anatomy_cache):
        if key not in by_path:continue
        row=by_path[key]
        organs=['left lung','right lung','heart']
        summary='; '.join(f'{name} mask area fraction {value:.4f}' for name,value in zip(organs,vector[:3]))
        xs=vector[3:][::2];ys=vector[3:][1::2]
        text=(f'Anatomical annotation measurements. {summary}. Normalized contour landmarks: '
              f'x minimum {min(xs):.4f}, maximum {max(xs):.4f}, mean {sum(xs)/len(xs):.4f}; '
              f'y minimum {min(ys):.4f}, maximum {max(ys):.4f}, mean {sum(ys)/len(ys):.4f}.')
        if config['utility_mode']=='label_retention':
            state='present' if int(row['label'])==1 else 'absent'
            text+=f" Supplied clinical observation: {config['utility_label']} is {state}."
        texts[key]=text
    if set(texts)!=set(by_path):raise ValueError('Anatomy cache does not cover cohort')
    # Load the existing lightweight recoding helpers without importing any ML packages.
    import importlib.util
    spec=importlib.util.spec_from_file_location('_healthnew_grouping',root/'src/cardiolens/grouping.py')
    grouping=importlib.util.module_from_spec(spec);spec.loader.exec_module(grouping)
    profiles={}
    with (root/'data/cardiolens/analysis_joined_metadata.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            pid=row['patient_id']
            if pid in profiles:continue
            gender=row['demo_gender'].strip().lower()
            profiles[pid]=dict(gender=gender if gender in {'male','female'} else 'unknown',
                               age_group=grouping.age_group(row['demo_age_at_cxr']),race_group=grouping.race_group(row['race']))
    key=hashlib.sha256(json.dumps(encoder,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]
    splits={}
    for name in ['train','test','nonmember']:
        original=[r for r in cohort if r['split']==name]
        h=hashlib.sha256();h.update(b'[')
        for i,row in enumerate(original):
            if i:h.update(b',')
            h.update(json.dumps(texts[row['image_path']],sort_keys=True,separators=(',',':')).encode())
        h.update(b']')
        if h.hexdigest()[:20]!=encoder['text_digests'][name]:raise ValueError(f'Ordered input digest mismatch: {name}')
        rows=[dict(record_id=r['image_path'],entity_id=r['patient_id'],label=r['label'],sensitive_raw=r['sensitive_raw'],**profiles[r['patient_id']]) for r in original]
        splits[name]=dict(rows=rows,embeddings=root/f'data/cardiolens/v4_cache/raw_{key}_{name}.npy')
    return export_bundle(destination,'healthNEW_CheXmask_CheXpert',config,splits,
          provenance=dict(legacy_run=run_path.name,legacy_run_sha256=file_hash(run_path),
                          legacy_cohort=cohort_path.name,legacy_cohort_sha256=file_hash(cohort_path),
                          encoder=encoder,alignment='Verified ordered text digests against legacy encoder manifest'),copy_embeddings=False)
