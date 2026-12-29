"""Join local CheXmask annotations to demographic and label metadata (stdlib only)."""
import csv
import re
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def patient_key(value):
    match = re.search(r'patient(\d+)', str(value), re.I)
    return 'patient' + match.group(1).zfill(5) if match else ''


def image_key(value):
    value = str(value).replace('\\', '/').strip()
    match = re.search(r'(train|valid|test)/patient\d+/study\d+/[^/]+$', value, re.I)
    return match.group(0) if match else ''


def read_table(path, key_column, key_function):
    result = {}; conflicts = 0; duplicates = 0; invalid = 0; total = 0
    with path.open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f, delimiter=';')
        if key_column not in (reader.fieldnames or []):
            raise ValueError(f'{path.name}: missing {key_column}')
        fields = reader.fieldnames
        for row in reader:
            total += 1
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'{path.name}: malformed row {total}')
            row = {k: v.strip() for k,v in row.items()}
            key = key_function(row[key_column])
            if not key: invalid += 1; continue
            if key in result:
                duplicates += 1
                if result[key] != row: conflicts += 1
            else: result[key] = row
    audit = dict(file=path.name, rows=total, unique_keys=len(result), duplicate_keys=duplicates,
                 conflicting_duplicates=conflicts, invalid_keys=invalid)
    if conflicts: raise ValueError(f'Conflicting duplicate join keys: {audit}')
    return result, fields, audit


def age_band(value):
    try: age = float(value)
    except (ValueError, TypeError): return 'missing'
    if not math.isfinite(age) or not 0 < age <= 120: return 'invalid_or_unknown'
    for limit, name in [(18,'under_18'),(40,'18_39'),(60,'40_59'),(80,'60_79')]:
        if age < limit: return name
    return '80_plus'


def analyze(base_dir, annotation_rows):
    base_dir = Path(base_dir)
    demo, _, demo_audit = read_table(base_dir/'CHEXPERT DEMO.csv', 'PATIENT', patient_key)
    sources = {}; audits = [demo_audit]; source_fields = {}
    for name in ['cheXbert', 'visualCheXbert']:
        sources[name], source_fields[name], audit = read_table(base_dir/f'train_{name}.csv','Path', image_key)
        audits.append(audit)
    label_columns = [k for k in source_fields['cheXbert'] if k not in ['Path','Sex','Age','Frontal/Lateral','AP/PA']]
    coverage = Counter(); groups = defaultdict(Counter); patient_groups = defaultdict(Counter)
    patients = {}; source_sexes = defaultdict(set); source_ages = defaultdict(set)
    label_counts = defaultdict(Counter); disagreement = Counter(); comparable = Counter()
    unknown_values = Counter(); seen = set(); joined = []
    for annotation in annotation_rows:
        key = image_key(annotation['image_path']); patient = patient_key(annotation['patient_id'])
        if not key or not patient: raise ValueError('Unparseable annotation identity')
        if key in seen: raise ValueError(f'Duplicate annotation image key: {key}')
        seen.add(key)
        d = demo.get(patient, {})
        coverage['annotation_rows'] += 1
        coverage['demographics_matched_rows'] += bool(d)
        patients[patient] = d
        row = dict(image_path=key, patient_id=patient, source_split=annotation['source_split'],
                   dice_rca_mean=annotation['Dice RCA (Mean)'],
                   demo_gender=d.get('GENDER',''), demo_age_at_cxr=d.get('AGE_AT_CXR',''),
                   race=d.get('PRIMARY_RACE',''), ethnicity=d.get('ETHNICITY',''),
                   demo_matched=bool(d))
        for name, source in sources.items():
            record = source.get(key, {})
            row[name+'_matched'] = bool(record)
            coverage[name+'_matched_rows'] += bool(record)
            for field in source_fields[name]:
                if field != 'Path': row[name+'__'+field] = record.get(field,'')
            if record.get('Sex'): source_sexes[patient].add(record['Sex'].casefold())
            if record.get('Age'): source_ages[patient].add(record['Age'])
            if d.get('GENDER') and record.get('Sex'):
                coverage[name+'_gender_comparable_rows'] += 1
                coverage[name+'_gender_disagreement_rows'] += d['GENDER'].casefold() != record['Sex'].casefold()
            if d.get('AGE_AT_CXR') and record.get('Age'):
                coverage[name+'_age_comparable_rows'] += 1
                coverage[name+'_age_difference_rows'] += d['AGE_AT_CXR'] != record['Age']
            if record:
                for label in label_columns:
                    value = record.get(label,'')
                    state = {'':'unmentioned','-1':'uncertain','-1.0':'uncertain','0':'negative','0.0':'negative','1':'positive','1.0':'positive'}.get(value,'unexpected:'+value)
                    label_counts[(name,label)][state] += 1
                    if state.startswith('unexpected'): unknown_values[name+'__'+label] += 1
        a=sources['cheXbert'].get(key); b=sources['visualCheXbert'].get(key)
        if a is not None and b is not None:
            coverage['both_label_sources_matched_rows'] += 1
            for label in label_columns:
                comparable[label] += 1
                def state(v):
                    try: return float(v)
                    except ValueError: return 'unmentioned'
                disagreement[label] += state(a[label]) != state(b[label])
        for field, value in [('gender',row['demo_gender']),('race',row['race']),('ethnicity',row['ethnicity']),('age_group',age_band(row['demo_age_at_cxr']))]:
            groups[field][value or 'missing'] += 1
        joined.append(row)
    coverage['annotation_patients'] = len(patients)
    coverage['demographics_matched_patients'] = sum(bool(d) for d in patients.values())
    coverage['patients_with_inconsistent_source_sex'] = sum(len(v)>1 for v in source_sexes.values())
    coverage['patients_with_multiple_source_ages'] = sum(len(v)>1 for v in source_ages.values())
    distributions=[]
    for d in patients.values():
        for field,value in [('gender',d.get('GENDER','')),('race',d.get('PRIMARY_RACE','')),('ethnicity',d.get('ETHNICITY','')),('age_group',age_band(d.get('AGE_AT_CXR','')))]:
            patient_groups[field][value or 'missing'] += 1
    for unit, counts in [('image',groups),('patient',patient_groups)]:
        denom=len(joined) if unit=='image' else len(patients)
        for field,values in counts.items():
            for value,count in values.most_common():
                distributions.append(dict(unit=unit,attribute=field,category=value,count=count,percent=round(100*count/denom,4)))
    balance=[]
    for field,values in patient_groups.items():
        valid={k:v for k,v in values.items() if k.casefold() != 'missing' and 'unknown' not in k.casefold() and 'refused' not in k.casefold()}
        total=sum(valid.values())
        balance.append(dict(attribute=field,known_patients=total,classes=len(valid),majority_baseline=max(valid.values())/total if total else None))
    label_summary=[dict(source=name,label=label,**dict(counts)) for (name,label),counts in label_counts.items()]
    label_disagreement=[dict(label=k,compared_rows=comparable[k],different_states=disagreement[k],fraction=disagreement[k]/comparable[k]) for k in comparable]
    result=dict(input_audits=audits,coverage=dict(coverage),distributions=distributions,patient_target_balance=balance,
                label_summary=label_summary,label_source_disagreement=label_disagreement,unexpected_label_values=dict(unknown_values))
    output=base_dir/'analysis_joined_metadata.csv'
    if joined:
        with output.open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(joined[0]));writer.writeheader();writer.writerows(joined)
    (base_dir/'demographics_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
