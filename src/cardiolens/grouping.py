"""Patient-aware grouping investigation for the joined healthNEW preparation table."""
import csv
import json
import math
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

UNKNOWN = 'unknown'

def token(value):
    return value.strip().lower()


def race_group(value):
    v = token(value)
    if not v or 'unknown' in v or 'refused' in v: return UNKNOWN
    if v in {'other', 'other, hispanic', 'other, non-hispanic'}: return 'other_recorded'
    if v.startswith('white'): return 'white'
    if v.startswith('black'): return 'black'
    if v.startswith('asian'): return 'asian'
    if v.startswith(('native hawaiian', 'pacific islander')): return 'pacific_islander'
    if v.startswith(('american indian', 'native american')): return 'american_indian_alaska_native'
    return UNKNOWN


def ethnicity_group(value):
    v = token(value)
    if v in {'non-hispanic/non-latino', 'not hispanic'}: return 'non_hispanic_latino'
    if v in {'hispanic/latino', 'hispanic'}: return 'hispanic_latino'
    return UNKNOWN


def age_group(value):
    try: age = float(value)
    except ValueError: return UNKNOWN
    if not math.isfinite(age) or not 0 < age <= 120: return UNKNOWN
    for upper, label in [(18,'under_18'),(40,'18_39'),(60,'40_59'),(80,'60_79')]:
        if age < upper: return label
    return '80_plus'


def split(patient):
    value = int(hashlib.sha256(('healthNEW-v1:'+patient).encode()).hexdigest()[:16],16)/2**64
    return 'train' if value < .6 else ('test' if value < .8 else 'nonmember')


def balance(counts, total, threshold):
    known = {k:v for k,v in counts.items() if k != UNKNOWN}
    n = sum(known.values()); k = len(known)
    probabilities = [v/n for v in known.values()] if n else []
    return dict(total=total,n=n,excluded_unknown=total-n,classes=k,
                majority_class=max(known,key=known.get) if known else '',
                majority_baseline=max(probabilities) if n else None,
                minority_share=min(probabilities) if n else None,
                classes_ge_min_count=sum(v>=threshold for v in known.values()),
                normalized_entropy=-sum(p*math.log2(p) for p in probabilities)/math.log2(k) if k>1 else 0,
                effective_classes=1/sum(p*p for p in probabilities) if n else 0)


def investigate(base_dir, min_patients=100):
    base = Path(base_dir)
    with (base/'analysis_joined_metadata.csv').open(newline='',encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    patients = {}; mapping = defaultdict(Counter)
    for r in rows:
        values = dict(gender=token(r['demo_gender']) if token(r['demo_gender']) in {'male','female'} else UNKNOWN,
                      age_group=age_group(r['demo_age_at_cxr']), race_group=race_group(r['race']),
                      ethnicity_group=ethnicity_group(r['ethnicity']))
        pid=r['patient_id']
        if pid in patients and patients[pid] != values: raise ValueError('Conflicting demographic profiles for '+pid)
        patients[pid]=values
        for field, derived in [('race',values['race_group']),('ethnicity',values['ethnicity_group'])]:
            mapping[field][(r[field],derived)] += 1
    combinations = {'age_gender_group':['age_group','gender'],
                    'age_race_group':['age_group','race_group'],
                    'gender_race_group':['gender','race_group'],
                    'demographic_profile':['age_group','gender','race_group'],
                    'race_ethnicity_group':['race_group','ethnicity_group']}
    for values in patients.values():
        for target, fields in combinations.items():
            values[target] = '|'.join(values[f] for f in fields) if all(values[f]!=UNKNOWN for f in fields) else UNKNOWN
    targets=['gender','age_group','race_group','ethnicity_group']+list(combinations)
    rare_maps={}
    for target in combinations:
        train=Counter(v[target] for p,v in patients.items() if split(p)=='train' and v[target]!=UNKNOWN)
        keep={k for k,v in train.items() if v>=min_patients}
        rare_maps[target]=dict(training_counts=dict(train),retained=sorted(keep))
        for values in patients.values():
            value=values[target]
            values[target+'_merged']=value if value==UNKNOWN or value in keep else 'other_rare'
        targets.append(target+'_merged')
    balances=[]; top=[]
    for unit in ['patient','image']:
        observations=list(patients.items()) if unit=='patient' else [(r['patient_id'],patients[r['patient_id']]) for r in rows]
        for scope in ['all','train','test','nonmember']:
            cohort=[v for p,v in observations if scope=='all' or split(p)==scope]
            for target in targets:
                counts=Counter(v[target] for v in cohort)
                balances.append(dict(unit=unit,split=scope,target=target,**balance(counts,len(cohort),min_patients)))
                if scope=='all':
                    top.extend(dict(unit=unit,target=target,group=k,count=v,share=v/len(cohort)) for k,v in counts.most_common(12))
    # Rates use only definite positive/negative labels; uncertainty and missingness stay explicit.
    guard=defaultdict(Counter); patient_support=defaultdict(set); support=defaultdict(Counter)
    clinical=[k for k in rows[0] if k.startswith('cheXbert__') and k.split('__')[1] not in {'Sex','Age','Frontal/Lateral','AP/PA'}]
    for r in rows:
        if r['source_split']!='train': continue
        for source in ['cheXbert','visualCheXbert']:
            if r[source+'_matched']!='True': continue
            for col in clinical:
                label=col.split('__')[1];value=r[source+'__'+label]
                state={'1':'positive','1.0':'positive','0':'negative','0.0':'negative','-1':'uncertain','-1.0':'uncertain','':'unmentioned'}.get(value,'unexpected')
                support[(source,label)][state]+=1
                if label not in {'Enlarged Cardiomediastinum','Cardiomegaly'}: continue
                for target in ['gender','age_group','race_group','age_gender_group_merged','age_race_group_merged','demographic_profile_merged']:
                    group=patients[r['patient_id']][target]
                    key=(source,label,target,group)
                    guard[key][state]+=1
                    if state in {'positive','negative'}: patient_support[key].add(r['patient_id'])
    guard_rows=[]
    for (source,label,target,group), counts in guard.items():
        n=counts['positive']+counts['negative']
        guard_rows.append(dict(source=source,label=label,target=target,group=group,
                               definite_images=n,definite_patients=len(patient_support[(source,label,target,group)]),
                               positive_rate=counts['positive']/n if n else None,
                               uncertain=counts['uncertain'],unmentioned=counts['unmentioned']))
    result=dict(min_class_patients=min_patients,patients=len(patients),images=len(rows),balance=balances,
                top_counts=top, rare_maps=rare_maps,
                harmonization=[dict(field=field,raw=k[0],mapped=k[1],image_rows=v) for field,c in mapping.items() for k,v in c.items()],
                clinical_support=[dict(source=s,label=l,**dict(c)) for (s,l),c in support.items()],utility_guardrails=guard_rows)
    (base/'grouping_investigation_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    # Patient-level grouping artifact; keep identity outside encoder input.
    with (base/'grouped_patient_profiles.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['patient_id','proposed_split']+targets);w.writeheader()
        for p,v in sorted(patients.items()):w.writerow(dict(patient_id=p,proposed_split=split(p),**v))
    return result
