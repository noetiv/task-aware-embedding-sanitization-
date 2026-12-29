"""Versioned, ordered embedding bundles. No transformer or model execution."""
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path

SCHEMA_VERSION = 1


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def identity_digest(rows):
    h=hashlib.sha256()
    for row in rows:
        h.update(json.dumps([row['record_id'],row['entity_id']],separators=(',',':')).encode());h.update(b'\n')
    return h.hexdigest()


def _json_write(path,value):
    path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False));temporary.replace(path)


def export_bundle(destination, dataset_id, config, splits, provenance=None, copy_embeddings=False):
    """Each split supplies ordered rows, an existing .npy path, and optional unscaled features.

    Canonical rows: record_id, entity_id, label (binary), sensitive_raw, optional
    gender/age_group/race_group. Caller must verify row/array alignment at creation.
    """
    import numpy as np
    destination=Path(destination).resolve();destination.mkdir(parents=True,exist_ok=True)
    entries={};entity_sets={};record_sets={}
    if not {'train','test','nonmember'}.issubset(splits):raise ValueError('Require train/test/nonmember splits')
    for name,item in splits.items():
        rows=list(item['rows']);source=Path(item['embeddings']).resolve()
        z=np.load(source,mmap_mode='r',allow_pickle=False)
        if z.ndim!=2 or len(z)!=len(rows) or not len(rows):raise ValueError(f'{name}: embedding/row shape mismatch')
        if z.dtype.kind!='f':raise ValueError('Embeddings must use a floating dtype')
        for start in range(0,len(z),4096):
            if not np.isfinite(z[start:start+4096]).all():raise ValueError('Nonfinite embeddings')
        if any(str(r.get('label')) not in {'0','1'} or not r.get('sensitive_raw') or not r.get('entity_id') or not r.get('record_id') for r in rows):
            raise ValueError('Require binary labels, nonempty IDs, and sensitive_raw')
        record_sets[name]={r['record_id'] for r in rows};entity_sets[name]={r['entity_id'] for r in rows}
        if len(record_sets[name])!=len(rows):raise ValueError('Duplicate record IDs')
        if copy_embeddings:
            target=destination/f'{name}_embeddings.npy'
            if target.resolve()!=source:shutil.copy2(source,target)
        else:target=source
        metadata=destination/f'{name}_metadata.csv'
        fields=['record_id','entity_id','label','sensitive_raw','gender','age_group','race_group']
        with metadata.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
        entry=dict(rows=len(rows),shape=list(z.shape),dtype=str(z.dtype),
                   embeddings=os.path.relpath(target,destination),embeddings_sha256=file_hash(target),
                   metadata=metadata.name,metadata_sha256=file_hash(metadata),ordered_identity_sha256=identity_digest(rows))
        if item.get('features'):
            feature_source=Path(item['features']).resolve()
            features=np.load(feature_source,mmap_mode='r',allow_pickle=False)
            if features.ndim!=2 or len(features)!=len(rows):raise ValueError('Feature/row shape mismatch')
            feature_target=destination/f'{name}_features.npy' if copy_embeddings else feature_source
            if copy_embeddings and feature_target.resolve()!=feature_source:shutil.copy2(feature_source,feature_target)
            entry.update(features=os.path.relpath(feature_target,destination),features_sha256=file_hash(feature_target))
        entries[name]=entry
    for i,a in enumerate(splits):
        for b in list(splits)[i+1:]:
            if record_sets[a]&record_sets[b] or entity_sets[a]&entity_sets[b]:raise ValueError(f'Overlapping entities/records: {a}, {b}')
    manifest=dict(schema_version=SCHEMA_VERSION,dataset_id=dataset_id,config=config,splits=entries,provenance=provenance or {})
    _json_write(destination/'manifest.json',manifest)
    return destination/'manifest.json'


def load_bundle(manifest_path, verify_hashes=True):
    import numpy as np
    path=Path(manifest_path).resolve();manifest=json.loads(path.read_text());base=path.parent
    if manifest.get('schema_version')!=SCHEMA_VERSION:raise ValueError('Unsupported embedding bundle schema')
    if not {'train','test','nonmember'}.issubset(manifest.get('splits',{})):raise ValueError('Missing cohort split')
    result=dict(manifest=manifest,manifest_path=path,raw={},parts={},profiles={},features={})
    all_records=set();entities_by_split=[];dimension=None
    for name,entry in manifest['splits'].items():
        metadata=base/entry['metadata'];embeddings=base/entry['embeddings']
        if verify_hashes:
            for file,expected in [(metadata,entry['metadata_sha256']),(embeddings,entry['embeddings_sha256'])]:
                if file_hash(file)!=expected:raise ValueError(f'Artifact checksum mismatch: {file}')
        with metadata.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        if identity_digest(rows)!=entry['ordered_identity_sha256']:raise ValueError('Ordered identities do not match manifest')
        z=np.load(embeddings,mmap_mode='r',allow_pickle=False)
        if list(z.shape)!=entry['shape'] or str(z.dtype)!=entry['dtype'] or len(rows)!=entry['rows'] or len(z)!=len(rows):raise ValueError('Embedding metadata mismatch')
        if z.ndim!=2:raise ValueError('Embeddings must be a matrix')
        if dimension is None:dimension=z.shape[1]
        if z.shape[1]!=dimension:raise ValueError('Inconsistent representation dimensions')
        normalized=[];entities=set()
        for row in rows:
            rid=row['record_id'];pid=row['entity_id']
            if rid in all_records:raise ValueError('Duplicate record across bundle')
            if row['label'] not in {'0','1'}:raise ValueError('Utility label must be binary')
            all_records.add(rid);entities.add(pid)
            profile={k:row.get(k) or 'unknown' for k in ['gender','age_group','race_group']}
            if pid in result['profiles'] and result['profiles'][pid]!=profile:raise ValueError('Conflicting entity profiles')
            result['profiles'][pid]=profile
            normalized.append(dict(image_path=rid,patient_id=pid,label=int(row['label']),sensitive_raw=row['sensitive_raw']))
        if any(entities&old for old in entities_by_split):raise ValueError('Entities overlap across splits')
        entities_by_split.append(entities)
        result['raw'][name]=z;result['parts'][name]=normalized
        if entry.get('features'):
            feature_path=base/entry['features']
            if verify_hashes and file_hash(feature_path)!=entry['features_sha256']:raise ValueError('Feature checksum mismatch')
            features=np.load(feature_path,mmap_mode='r',allow_pickle=False)
            if features.ndim!=2 or len(features)!=len(rows):raise ValueError('Feature shape mismatch')
            result['features'][name]=features
    if manifest['config'].get('representation')=='structured_pca' and not all(name in result['features'] for name in ['train','test','nonmember']):
        raise ValueError('Structured PCA requires saved unscaled features to refit within training subsets')
    return result


def make_portable(manifest_path,destination):
    """Copy referenced arrays and metadata into a self-contained transferable bundle."""
    loaded=load_bundle(manifest_path);base=Path(manifest_path).resolve().parent
    splits={}
    for name,entry in loaded['manifest']['splits'].items():
        with (base/entry['metadata']).open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        splits[name]=dict(rows=rows,embeddings=base/entry['embeddings'])
        if entry.get('features'):splits[name]['features']=base/entry['features']
    return export_bundle(destination,loaded['manifest']['dataset_id'],loaded['manifest']['config'],splits,
                         loaded['manifest'].get('provenance'),copy_embeddings=True)
