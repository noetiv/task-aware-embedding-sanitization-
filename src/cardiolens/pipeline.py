"""healthNEW-only V4 preparation and embedding privacy experiment.

Preparation uses only the standard library. Training dependencies are imported lazily.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import random

from .grouping import age_group, race_group, ethnicity_group, split, UNKNOWN


@dataclass
class Config:
    label_source: str = 'visualCheXbert'  # or visualCheXbert; never merge sources silently
    utility_label: str = 'Cardiomegaly'
    utility_mode: str = 'label_retention'  # or anatomy_prediction; retention includes the supplied observation
    sensitive_target: str = 'age_gender_group'  # gender, age_group, race_group, ethnicity_group, demographic_profile
    min_rca: float = 0.7
    max_patients: int = None  # All eligible patients; set a cap for a debug run
    rare_train_patients: int = 100
    seed: int = 42
    representation: str = 'clinicalbert'  # structured_pca is a useful numeric baseline
    encoder_name: str = 'emilyalsentzer/Bio_ClinicalBERT'
    encoder_revision: str = 'main'  # pin a commit for a publication run
    local_files_only: bool = False  # Download missing files; cached files are reused
    max_length: int = 512
    encode_batch_size: int = 16
    pca_components: int = 64
    gaussian_sigma: float = 0.08
    semantic_k: int = 5
    semantic_reference_n: int = 5000
    lambda_privacy: float = 0.8
    sanitizer_hidden_dim: int = 256
    sanitizer_epochs: int = 10
    sanitizer_lr: float = 0.001
    batch_size: int = 128
    privacy_sample_n: int = 5000
    linkage_sample_n: int = 1500
    inference_batch_size: int = 512


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]


def fingerprint(path):
    path=Path(path);s=path.stat()
    return dict(name=path.name,size=s.st_size,mtime_ns=s.st_mtime_ns)


def sensitive_value(row, target):
    gender=row['demo_gender'].strip().lower()
    values=dict(gender=gender if gender in {'male','female'} else UNKNOWN,
                age_group=age_group(row['demo_age_at_cxr']),race_group=race_group(row['race']),
                ethnicity_group=ethnicity_group(row['ethnicity']))
    combos={'age_gender_group':['age_group','gender'], 'age_race_group':['age_group','race_group'],
            'demographic_profile':['age_group','gender','race_group']}
    if target in combos:
        parts=[values[k] for k in combos[target]]
        return UNKNOWN if UNKNOWN in parts else '|'.join(parts)
    if target not in values:raise ValueError('Unsupported sensitive target: '+target)
    return values[target]


def prepare_cohort(base_dir, cfg):
    """No validation images, uncertain labels, or unknown target values enter experiments."""
    base=Path(base_dir);source=base/'analysis_joined_metadata.csv'
    if cfg.utility_mode not in {'label_retention','anatomy_prediction'}: raise ValueError('Unknown utility mode')
    if cfg.label_source not in {'cheXbert','visualCheXbert'}: raise ValueError('Unknown label source')
    if not 0 <= cfg.min_rca <= 1: raise ValueError('min_rca must lie in [0,1]')
    if cfg.max_patients is not None and cfg.max_patients <= 0: raise ValueError('max_patients must be positive or None')
    label_col=cfg.label_source+'__'+cfg.utility_label
    counts=Counter(); candidates=[]
    with source.open(newline='',encoding='utf-8') as f:
        reader=csv.DictReader(f)
        if label_col not in reader.fieldnames:raise ValueError('Missing '+label_col)
        for row in reader:
            counts['input_rows']+=1
            if row['source_split']!='train':counts['excluded_official_nontrain']+=1;continue
            try:quality=float(row['dice_rca_mean'])
            except ValueError:quality=float('nan')
            if not math.isfinite(quality) or quality < cfg.min_rca:counts['excluded_quality']+=1;continue
            if row[cfg.label_source+'_matched']!='True':counts['excluded_unmatched_label_source']+=1;continue
            label=row[label_col]
            if label not in {'0','0.0','1','1.0'}:counts['excluded_uncertain_or_unmentioned_label']+=1;continue
            value=sensitive_value(row,cfg.sensitive_target)
            if value==UNKNOWN:counts['excluded_unknown_sensitive']+=1;continue
            patient=row['patient_id']
            candidates.append(dict(image_path=row['image_path'],patient_id=patient,split=split(patient),
                                   label=int(float(label)),sensitive_raw=value,rca=quality))
    ids=sorted({r['patient_id'] for r in candidates})
    if cfg.max_patients and len(ids)>cfg.max_patients:
        # Hash selection is independent of labels and preserves nested patient learning curves.
        ids=sorted(ids,key=lambda p:hashlib.sha256((str(cfg.seed)+':'+p).encode()).hexdigest())[:cfg.max_patients]
    chosen=set(ids);rows=[r for r in candidates if r['patient_id'] in chosen]
    counts['excluded_patient_cap']=len(candidates)-len(rows)
    train_profiles={r['patient_id']:r['sensitive_raw'] for r in rows if r['split']=='train'}
    support=Counter(train_profiles.values())
    # Merge only joint demographic targets; preserve interpretable single attributes.
    joint=cfg.sensitive_target in {'age_gender_group','age_race_group','demographic_profile'}
    retained={k for k,v in support.items() if v>=cfg.rare_train_patients} if joint else set(support)
    for row in rows:
        row['sensitive']=row['sensitive_raw'] if row['sensitive_raw'] in retained else 'other_rare'
    residual_patients={r['patient_id'] for r in rows if r['split']=='train' and r['sensitive']=='other_rare'}
    if joint and len(residual_patients)<cfg.rare_train_patients:
        counts['excluded_undersupported_residual_rows']=sum(r['sensitive']=='other_rare' for r in rows)
        rows=[r for r in rows if r['sensitive']!='other_rare']
    trained={r['sensitive'] for r in rows if r['split']=='train'}
    if any(r['sensitive'] not in trained for r in rows):
        raise ValueError('Unseen evaluation target classes: choose a coarser target or larger cohort')
    if len(trained)<2:raise ValueError('Need at least two training sensitive classes')
    splits={s:[r for r in rows if r['split']==s] for s in ['train','test','nonmember']}
    for name,part in splits.items():
        if {r['label'] for r in part}!={0,1}:raise ValueError(f'{name} needs both utility classes; enlarge/change cohort')
    sets={s:{r['patient_id'] for r in part} for s,part in splits.items()}
    assert not (sets['train'] & sets['test'] or sets['train'] & sets['nonmember'] or sets['test'] & sets['nonmember'])
    assert len({r['image_path'] for r in rows})==len(rows)
    audit=dict(config=asdict(cfg),source=fingerprint(source),exclusions=dict(counts),
               retained_joint_classes=sorted(retained),train_sensitive_patient_counts=dict(support),
               splits={s:dict(rows=len(part),patients=len(sets[s]),utility=dict(Counter(r['label'] for r in part)),
                       sensitive=dict(Counter(r['sensitive'] for r in part))) for s,part in splits.items()})
    return rows,audit


def anatomy_features(base_dir, cohort):
    """Cache compact geometric features, never textualize raw RLE or identifiers."""
    base=Path(base_dir);cache=base/'v4_cache';cache.mkdir(exist_ok=True)
    manifest=dict(version='anatomy-v1',source=fingerprint(base/'CheXpert.csv'),images=sorted(r['image_path'] for r in cohort))
    path=cache/('anatomy_'+digest(manifest)+'.json')
    if path.exists():return json.loads(path.read_text())
    wanted=set(manifest['images']);features={};expected=None
    with (base/'CheXpert.csv').open(newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            key=row['Path'].replace('\\','/')
            if key not in wanted:continue
            h,w=float(row['Height']),float(row['Width'])
            if h<=0 or w<=0:raise ValueError('Invalid mask dimensions')
            coords=[float(x) for x in row['Landmarks'].split(',')]
            if len(coords)%2 or not coords or not all(math.isfinite(x) for x in coords):raise ValueError('Invalid landmarks')
            # Coordinates are retained as ordered normalized pairs; no point anatomy is invented.
            normalized=[v/(w if i%2==0 else h) for i,v in enumerate(coords)]
            area=[]
            for organ in ['Left Lung','Right Lung','Heart']:
                tokens=[int(x) for x in row[organ].split()]
                if len(tokens)%2 or not tokens:raise ValueError('Invalid RLE')
                fraction=sum(tokens[1::2])/(h*w)
                if not 0<=fraction<=1:raise ValueError('Invalid mask area')
                area.append(fraction)
            vector=area+normalized
            if expected is None:expected=len(vector)
            if len(vector)!=expected:raise ValueError('Inconsistent landmark count')
            features[key]=vector
    if set(features)!=wanted:raise ValueError(f'Missing annotation features: {len(wanted-set(features))}')
    path.write_text(json.dumps(features,separators=(',',':')))
    return features


def anatomy_text(vector):
    organs=['left lung','right lung','heart']
    summary='; '.join(f'{name} mask area fraction {value:.4f}' for name,value in zip(organs,vector[:3]))
    # A compact summary avoids truncating a long sequence of digit tokens in ClinicalBERT.
    coords=vector[3:];xs=coords[::2];ys=coords[1::2]
    return (f'Anatomical annotation measurements. {summary}. Normalized contour landmarks: '
            f'x minimum {min(xs):.4f}, maximum {max(xs):.4f}, mean {sum(xs)/len(xs):.4f}; '
            f'y minimum {min(ys):.4f}, maximum {max(ys):.4f}, mean {sum(ys)/len(ys):.4f}.')



def encoder_text(vector, row, cfg):
    text = anatomy_text(vector)
    if cfg.utility_mode == 'label_retention':
        state = 'present' if row['label'] == 1 else 'absent'
        text += f" Supplied clinical observation: {cfg.utility_label} is {state}."
    return text


def run_experiment(base_dir, cfg, rows, features):
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from torch.nn import functional as F
    from sklearn.preprocessing import StandardScaler, normalize, LabelEncoder
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, average_precision_score, log_loss
    np.random.seed(cfg.seed);random.seed(cfg.seed);torch.manual_seed(cfg.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    base=Path(base_dir);out=base/'v4_results';out.mkdir(exist_ok=True)
    cache=base/'v4_cache';cache.mkdir(exist_ok=True)
    parts={s:[r for r in rows if r['split']==s] for s in ['train','test','nonmember']}
    X={s:np.asarray([features[r['image_path']] for r in part],dtype=np.float32) for s,part in parts.items()}
    y={s:np.array([r['label'] for r in part]) for s,part in parts.items()}
    if cfg.utility_mode == 'label_retention' and cfg.representation == 'structured_pca':
        X={s:np.column_stack((x,y[s])).astype(np.float32) for s,x in X.items()}
    le=LabelEncoder().fit([r['sensitive'] for r in parts['train']])
    sensitive={s:le.transform([r['sensitive'] for r in part]) for s,part in parts.items()}
    texts={s:[encoder_text(features[r['image_path']], r, cfg) for r in part] for s,part in parts.items()}
    identity={s:[r['image_path'] for r in part] for s,part in parts.items()}
    encoder_manifest=dict(representation=cfg.representation,model=cfg.encoder_name,revision=cfg.encoder_revision,
                          max_length=cfg.max_length,utility_mode=cfg.utility_mode,utility_label=cfg.utility_label,text_digests={s:digest(t) for s,t in texts.items()},features_version='anatomy-v1',pca_components=cfg.pca_components,
                          ordered_inputs={s:digest(X[s].tolist()) for s in X},seed=cfg.seed)
    key=digest(encoder_manifest)
    raw={};encoder=None;tokenizer=None
    if cfg.representation=='structured_pca':
        scaler=StandardScaler().fit(X['train'])
        pca=PCA(n_components=min(cfg.pca_components,X['train'].shape[1],len(X['train'])-1),random_state=cfg.seed).fit(scaler.transform(X['train']))
        raw={s:normalize(pca.transform(scaler.transform(x))).astype(np.float32) for s,x in X.items()}
    elif cfg.representation=='clinicalbert':
        for s in parts:
            path=cache/f'raw_{key}_{s}.npy'
            if path.exists():
                raw[s]=np.load(path,allow_pickle=False)
                if raw[s].ndim!=2 or len(raw[s])!=len(parts[s]) or not np.isfinite(raw[s]).all():raise ValueError('Invalid embedding cache')
                continue
            if encoder is None:
                from transformers import AutoModel, AutoTokenizer
                tokenizer=AutoTokenizer.from_pretrained(cfg.encoder_name,revision=cfg.encoder_revision,local_files_only=cfg.local_files_only)
                encoder=AutoModel.from_pretrained(cfg.encoder_name,revision=cfg.encoder_revision,local_files_only=cfg.local_files_only).to(device).eval()
            batches=[]
            for i in range(0,len(texts[s]),cfg.encode_batch_size):
                inputs=tokenizer(texts[s][i:i+cfg.encode_batch_size],padding=True,truncation=True,max_length=cfg.max_length,return_tensors='pt').to(device)
                with torch.no_grad():
                    hidden=encoder(**inputs).last_hidden_state;mask=inputs['attention_mask'].unsqueeze(-1)
                    pooled=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                    batches.append(F.normalize(pooled,dim=1).cpu().numpy())
            raw[s]=np.concatenate(batches).astype(np.float32);np.save(path,raw[s])
    else:raise ValueError('representation must be clinicalbert or structured_pca')
    (cache/f'raw_{key}_manifest.json').write_text(json.dumps(encoder_manifest,indent=2))
    if encoder is not None:del encoder
    class Reverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,weight):ctx.weight=weight;return x.view_as(x)
        @staticmethod
        def backward(ctx,g):return -ctx.weight*g,None
    class Sanitizer(nn.Module):
        def __init__(self,dim):
            super().__init__();self.projector=nn.Sequential(nn.Linear(dim,cfg.sanitizer_hidden_dim),nn.ReLU(),nn.Dropout(.1),nn.Linear(cfg.sanitizer_hidden_dim,dim))
            self.task=nn.Linear(dim,2);self.privacy=nn.Linear(dim,len(le.classes_))
        def forward(self,x):
            z=F.normalize(self.projector(x),dim=1)
            return z,self.task(z),self.privacy(Reverse.apply(z,cfg.lambda_privacy))
    def fit_sanitizer():
        torch.manual_seed(cfg.seed)
        model=Sanitizer(raw['train'].shape[1]).to(device)
        dataset=torch.utils.data.TensorDataset(torch.from_numpy(raw['train']),torch.tensor(y['train']),torch.tensor(sensitive['train']))
        loader=torch.utils.data.DataLoader(dataset,batch_size=cfg.batch_size,shuffle=True,generator=torch.Generator().manual_seed(cfg.seed))
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg.sanitizer_lr)
        model.train()
        for epoch in range(cfg.sanitizer_epochs):
            total=0
            for xb,yb,sb in loader:
                optimizer.zero_grad();_,task,priv=model(xb.to(device))
                loss=F.cross_entropy(task,yb.to(device))+F.cross_entropy(priv,sb.to(device))
                loss.backward();optimizer.step();total+=float(loss.detach())*len(xb)
            print('Sanitizer epoch',epoch+1,'loss',round(total/len(dataset),4))
        return model.eval()
    def apply(model,z):
        batches=[]
        with torch.no_grad():
            for i in range(0,len(z),cfg.inference_batch_size):batches.append(model(torch.from_numpy(z[i:i+cfg.inference_batch_size]).to(device))[0].cpu().numpy())
        return np.concatenate(batches)
    def noise(z,offset):return normalize(z+np.random.default_rng(cfg.seed+offset).normal(0,cfg.gaussian_sigma,z.shape)).astype(np.float32)
    def patient_sample(part,cap,offset):
        # One deterministic randomly selected observation per patient, then cap patients.
        rng=np.random.default_rng(cfg.seed+offset);chosen={}
        for i in rng.permutation(len(part)):chosen.setdefault(part[i]['patient_id'],int(i))
        idx=np.array(list(chosen.values()),dtype=int)
        if cap and len(idx)>cap:idx=rng.choice(idx,cap,replace=False)
        return np.sort(idx)
    attack_idx={s:patient_sample(part,cfg.privacy_sample_n,60+i) for i,(s,part) in enumerate(parts.items())}
    link_idx=patient_sample(parts['test'],cfg.linkage_sample_n,70)
    link_fit=patient_sample(parts['train'],cfg.privacy_sample_n,71)
    membership_idx={s:patient_sample(parts[s],cfg.privacy_sample_n,80+i) for i,s in enumerate(['train','nonmember'])}
    # Match class counts across member/nonmember query cohorts, never tune an attack on their labels.
    mi={s:[] for s in membership_idx}
    for label in [0,1]:
        pools={s:idx[y[s][idx]==label] for s,idx in membership_idx.items()};n=min(map(len,pools.values()))
        for s,idx in pools.items():mi[s].extend(idx[:n])
    mi={s:np.array(idx,dtype=int) for s,idx in mi.items()}
    if not all(len(v) for v in mi.values()):raise ValueError('Empty membership cohorts')
    sanitizer=fit_sanitizer();adv={s:apply(sanitizer,z) for s,z in raw.items()}
    # Fit adversarial-only/full from the same fitted projector so noise/smoothing comparisons are paired.
    noisy_adv={s:noise(z,100+i) for i,(s,z) in enumerate(adv.items())}
    reference_idx=np.random.default_rng(cfg.seed).choice(len(noisy_adv['train']),min(cfg.semantic_reference_n,len(noisy_adv['train'])),replace=False)
    reference=noisy_adv['train'][reference_idx]
    neighbors=NearestNeighbors(n_neighbors=min(cfg.semantic_k,len(reference)),metric='cosine').fit(reference)
    def smooth(z):
        output=[]
        for i in range(0,len(z),cfg.inference_batch_size):
            inds=neighbors.kneighbors(z[i:i+cfg.inference_batch_size],return_distance=False)
            output.append(normalize(reference[inds].mean(axis=1)))
        return np.concatenate(output).astype(np.float32)
    conditions={'raw':raw,'gaussian_only':{s:noise(z,200+i) for i,(s,z) in enumerate(raw.items())},
                'adversarial_only':adv,'full_framework':{s:smooth(z) for s,z in noisy_adv.items()}}
    results=[];examples=[]
    for condition,z in conditions.items():
        utility=LogisticRegression(max_iter=2000,random_state=cfg.seed).fit(z['train'],y['train'])
        prob=utility.predict_proba(z['test'])[:,1];pred=utility.predict(z['test'])
        patient_idx=attack_idx['test']
        train_major=Counter(sensitive['train'][attack_idx['train']]).most_common(1)[0][0]
        actual_test=sensitive['test'][patient_idx]
        record=dict(condition=condition,accuracy=accuracy_score(y['test'],pred),balanced_accuracy=balanced_accuracy_score(y['test'],pred),
                    f1_macro=f1_score(y['test'],pred,average='macro'),roc_auc=roc_auc_score(y['test'],prob),average_precision=average_precision_score(y['test'],prob),
                    log_loss=log_loss(y['test'],prob),patient_sample_roc_auc=roc_auc_score(y['test'][patient_idx],prob[patient_idx]),
                    utility_train_majority_test_acc=accuracy_score(y['test'],np.full(len(pred),Counter(y['train']).most_common(1)[0][0])),
                    sensitive_classes=len(le.classes_),majority_baseline=accuracy_score(actual_test,np.full(len(actual_test),train_major)),
                    test_majority_prevalence=max(Counter(actual_test).values())/len(actual_test),attacker_train_patients=len(attack_idx['train']),attacker_test_patients=len(patient_idx))
        models={'logreg':LogisticRegression(max_iter=2000,random_state=cfg.seed),
                'rf':RandomForestClassifier(n_estimators=100,n_jobs=-1,random_state=cfg.seed),
                'mlp':MLPClassifier(hidden_layer_sizes=(128,64),max_iter=120,random_state=cfg.seed),
                'knn':KNeighborsClassifier(n_neighbors=min(5,len(attack_idx['train'])))}
        for name,model in models.items():
            model.fit(z['train'][attack_idx['train']],sensitive['train'][attack_idx['train']]);sp=model.predict(z['test'][patient_idx])
            acc=accuracy_score(actual_test,sp);record['attacker_'+name+'_acc']=acc
            record['attacker_'+name+'_lift']=acc-record['majority_baseline']
            record['attacker_'+name+'_balanced_acc']=balanced_accuracy_score(actual_test,sp)
            if name=='logreg':
                for j in range(min(5,len(patient_idx))):
                    i=patient_idx[j];examples.append(dict(condition=condition,patient_id=parts['test'][i]['patient_id'],
                         utility_true=int(y['test'][i]),utility_probability=float(prob[i]),sensitive_true=le.inverse_transform([actual_test[j]])[0],
                         sensitive_predicted=le.inverse_transform([sp[j]])[0],anatomy_text=texts['test'][i],raw_first8=raw['test'][i,:8].tolist(),sanitized_first8=z['test'][i,:8].tolist()))
        gallery=raw['test'][link_idx]
        def link_rates(query):
            nn=NearestNeighbors(n_neighbors=1,metric='cosine').fit(gallery)
            match=nn.kneighbors(query,return_distance=False).ravel()
            # One observation per patient in this gallery; entity and exact linkage coincide by design.
            return float(np.mean(match==np.arange(len(link_idx))))
        record['unaligned_linkage_rate']=link_rates(z['test'][link_idx])
        alignment=Ridge(alpha=1.0).fit(z['train'][link_fit],raw['train'][link_fit])
        record['ridge_aligned_linkage_rate']=link_rates(normalize(alignment.predict(z['test'][link_idx])))
        record['linkage_gallery_patients']=len(link_idx)
        record['linkage_random_baseline']=1/len(link_idx)
        member_scores=[];member_truth=[]
        for s in ['train','nonmember']:
            idx=mi[s];p=utility.predict_proba(z[s][idx]);score=np.log(np.clip(p[np.arange(len(idx)),y[s][idx]],1e-12,1))
            member_scores.extend(score);member_truth.extend([int(s=='train')]*len(idx))
        record['membership_loss_auc']=roc_auc_score(member_truth,member_scores)
        record['membership_patients_per_cohort']=len(mi['train'])
        results.append(record)
        print(condition, 'utility AUC',round(record['roc_auc'],4),'membership loss AUC',round(record['membership_loss_auc'],4))
    results=pd.DataFrame(results)
    run_key=digest(dict(config=asdict(cfg),identities=identity,labels={s:y[s].tolist() for s in y},
                        sensitive={s:sensitive[s].tolist() for s in sensitive},encoder=encoder_manifest))
    results.to_csv(out/f'results_{run_key}.csv',index=False)
    (out/f'run_{run_key}.json').write_text(json.dumps(dict(config=asdict(cfg),device=device,encoder=encoder_manifest,
        sensitive_classes=le.classes_.tolist(),split_rows={s:len(p) for s,p in parts.items()},
        versions=dict(numpy=np.__version__,torch=torch.__version__,pandas=pd.__version__)),indent=2))
    (out/f'examples_{run_key}.json').write_text(json.dumps(examples,indent=2))
    return results,pd.DataFrame(examples)
