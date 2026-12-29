"""Reusable, isolated evaluation session. No notebook execution or encoder loading."""
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from collections import Counter
import hashlib
import json
import random
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, log_loss
from .artifacts import load_bundle, file_hash, _json_write

@dataclass
class PipelineConfig:
    label_source: str = 'visualCheXbert'
    utility_label: str = 'Cardiomegaly'
    utility_mode: str = 'label_retention'
    sensitive_target: str = 'age_gender_group'
    min_rca: float = 0.7
    max_patients: int = None
    rare_train_patients: int = 100
    seed: int = 42
    representation: str = 'clinicalbert'
    encoder_name: str = 'emilyalsentzer/Bio_ClinicalBERT'
    encoder_revision: str = 'main'
    local_files_only: bool = False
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

@dataclass
class ExtendedConfig:
    validation_fraction: float = 0.2
    validation_seed: int = 2026
    seeds: tuple = (42, 43, 44)
    pair_budgets: tuple = (0, 100, 500, 2000, 5000)
    gallery_patients: int = 1000
    evaluation_patients: int = 5000
    sigma_grid: tuple = (0.005, 0.01, 0.02)
    alpha_grid: tuple = (0.1, 0.25)
    neighbor_k: int = 5
    reference_patients: int = 5000
    utility_auc_tolerance: float = 0.01
    utility_balanced_accuracy_tolerance: float = 0.01
    selection_pairs: int = 2000
    minimum_subgroup_patients: int = 30
    bootstrap_repetitions: int = 200
    training_patient_sizes: tuple = (1000, 5000, 10000, None)
    minimum_utility_auc: float = 0.90
    minimum_utility_balanced_accuracy: float = 0.90
    nonlinear_max_iter: int = 120

@dataclass
class RefinedConfig:
    seeds: tuple = (42, 43, 44)
    training_patient_sizes: tuple = (1000, 5000, 10000, None)
    pair_budgets: tuple = (100, 500, 2000, 5000)
    ridge_alphas: tuple = (0.0001, 0.01, 1.0)
    residual_hidden_sizes: tuple = (64, 128)
    residual_components: int = 64
    residual_max_iter: int = 300
    raw_control_min_linkage: float = 0.95
    label_smoothing: float = 1.0

class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight):ctx.weight=weight;return x.view_as(x)
    @staticmethod
    def backward(ctx,gradient):return -ctx.weight*gradient,None


class ExtendedSanitizer(nn.Module):
    def __init__(self,dim,privacy_classes,config):
        super().__init__();self.config=config
        self.projector=nn.Sequential(nn.Linear(dim,config.sanitizer_hidden_dim),nn.ReLU(),nn.Dropout(.1),nn.Linear(config.sanitizer_hidden_dim,dim))
        self.task=nn.Linear(dim,2);self.privacy=nn.Linear(dim,privacy_classes)
    def forward(self,x):
        z=F.normalize(self.projector(x),dim=1)
        return z,self.task(z),self.privacy(Reverse.apply(z,self.config.lambda_privacy))


class EvaluationSession:
    def __init__(self,artifact,output_dir,extended=None,refined=None,device=None, frozen_only=False):
        self.frozen_only=frozen_only
        self.artifact=artifact
        names={f.name for f in fields(PipelineConfig)}
        self.cfg=PipelineConfig(**{k:v for k,v in artifact['manifest']['config'].items() if k in names})
        self.ext=extended or ExtendedConfig();self.ref=refined or RefinedConfig()
        self.raw=artifact['raw'];self.parts=artifact['parts'];self.features=artifact['features'];self.profiles=artifact['profiles']
        self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.output_dir=Path(output_dir);self.output_dir.mkdir(parents=True,exist_ok=True)
        self.checkpoint_dir=self.output_dir/'checkpoints';self.checkpoint_dir.mkdir(exist_ok=True)
        self.code_hash=file_hash(__file__)
        self.artifact_hash=file_hash(artifact['manifest_path'])

    @classmethod
    def from_manifest(cls,manifest_path,output_dir,extended=None,refined=None,device=None,verify_hashes=True):
        return cls(load_bundle(manifest_path,verify_hashes),output_dir,extended,refined,device)

    @staticmethod
    def digest(value):
        return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]

    @staticmethod
    def set_seed(seed):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

    def ext_demographics(self,rows):
        return {r['patient_id']:self.profiles[r['patient_id']] for r in rows}

    def _weight_path(self,rows,seed):
        # Reuse the original producer unchanged; evaluation fixes never retrain it.
        from .sanitizer_reference import EvaluationSession as FrozenSession
        if file_hash(Path(__file__).with_name('sanitizer_reference.py')) != '18e25f0ada5a1d3ab5c689009cb9ceeada0c7eb82a3c2e93e82ab6f285a2c9da':
            raise ValueError('Frozen sanitizer producer changed')
        current_hash=self.code_hash
        try:
            self.code_hash=file_hash(Path(__file__).with_name('sanitizer_reference.py'))
            path=FrozenSession._weight_path(self,rows,seed)
        finally:
            self.code_hash=current_hash
        inventory=self.checkpoint_dir/'checksums.json'
        if inventory.exists() and path.exists():
            checksums=json.loads(inventory.read_text())
            if checksums.get(path.name)!=file_hash(path):
                raise ValueError('Frozen checkpoint checksum mismatch')
        if self.frozen_only and (not path.exists() or not inventory.exists()):
            raise FileNotFoundError('Verified frozen checkpoint unavailable; automatic retraining disabled')
        return path

    def ref_fit_bundle(self,fit_idx,validation_idx,seed,taxonomy):
        from .sanitizer_reference import EvaluationSession as FrozenSession
        rows=[self.parts['train'][i] for i in fit_idx]
        hit=self._weight_path(rows,seed).exists()
        bundle=FrozenSession.ref_fit_bundle(self,fit_idx,validation_idx,seed,taxonomy)
        bundle['sanitizer_cache_hit']=hit
        return bundle

    def ext_partition(self, training_rows, validation_fraction, seed):
        ids = sorted({r['patient_id'] for r in training_rows})
        ordered = sorted(ids, key=lambda p: hashlib.sha256(f'ext-validation:{seed}:{p}'.encode()).hexdigest())
        count = max(1, int(len(ids) * validation_fraction))
        validation = set(ordered[:count])
        fit = np.asarray([i for i, r in enumerate(training_rows) if r['patient_id'] not in validation], dtype=int)
        valid = np.asarray([i for i, r in enumerate(training_rows) if r['patient_id'] in validation], dtype=int)
        assert not {training_rows[i]['patient_id'] for i in fit} & {training_rows[i]['patient_id'] for i in valid}
        return (fit, valid)

    def ext_nested_indices(self, training_rows, inner_idx, size, seed):
        ids = sorted({training_rows[i]['patient_id'] for i in inner_idx}, key=lambda p: hashlib.sha256(f'ext-nested:{seed}:{p}'.encode()).hexdigest())
        selected = set(ids if size is None else ids[:size])
        return np.asarray([i for i in inner_idx if training_rows[i]['patient_id'] in selected], dtype=int)

    def ext_one_per_patient(self, rows, cap, seed):
        rng = np.random.default_rng(seed)
        selected = {}
        for i in rng.permutation(len(rows)):
            selected.setdefault(rows[i]['patient_id'], int(i))
        idx = np.asarray(list(selected.values()), dtype=int)
        if cap and len(idx) > cap:
            idx = rng.choice(idx, cap, replace=False)
        return np.sort(idx)

    def ext_fixed_evaluation_rows(self, rows):
        return [rows[i] for i in self.ext_one_per_patient(rows, self.ext.evaluation_patients, self.ext.validation_seed)]

    def ext_sensitive_map(self, fit_rows, other_rows):
        counts = Counter({r['patient_id']: r['sensitive_raw'] for r in fit_rows}.values())
        joint = self.cfg.sensitive_target in {'age_gender_group', 'age_race_group', 'demographic_profile'}
        keep = {k for k, v in counts.items() if v >= self.cfg.rare_train_patients} if joint else set(counts)

        def mapped(r):
            return r['sensitive_raw'] if r['sensitive_raw'] in keep else 'other_rare'
        classes = sorted({mapped(r) for r in fit_rows})
        lookup = {c: i for i, c in enumerate(classes)}
        fit_s = np.asarray([lookup[mapped(r)] for r in fit_rows], dtype=int)
        other_s = [np.asarray([lookup.get(mapped(r), -1) for r in rows], dtype=int) for rows in other_rows]
        if len(classes) < 2:
            raise ValueError('Inner training cohort has fewer than two sensitive classes')
        return (fit_s, other_s, classes)

    def ext_fit_bundle(self, fit_idx, validation_idx, seed):
        self.set_seed(seed)
        train_rows = [self.parts['train'][i] for i in fit_idx]
        validation_rows = [self.parts['train'][i] for i in validation_idx]
        test_rows = self.ext_fixed_evaluation_rows(self.parts['test'])
        test_lookup = {r['image_path']: i for i, r in enumerate(self.parts['test'])}
        test_idx = np.asarray([test_lookup[r['image_path']] for r in test_rows])
        raw_inputs = {'fit': self.raw['train'][fit_idx], 'validation': self.raw['train'][validation_idx], 'test': self.raw['test'][test_idx]}
        if self.cfg.representation == 'structured_pca':
            scaler = StandardScaler().fit(self.features['train'][fit_idx])
            pca = PCA(n_components=min(self.cfg.pca_components, len(fit_idx) - 1, self.features['train'].shape[1]), random_state=seed)
            pca.fit(scaler.transform(self.features['train'][fit_idx]))
            raw_inputs = {'fit': normalize(pca.transform(scaler.transform(self.features['train'][fit_idx]))).astype(np.float32), 'validation': normalize(pca.transform(scaler.transform(self.features['train'][validation_idx]))).astype(np.float32), 'test': normalize(pca.transform(scaler.transform(self.features['test'][test_idx]))).astype(np.float32)}
        raw_inputs = {name: np.asarray(values, dtype=np.float32) for name,values in raw_inputs.items()}
        all_rows = {'fit': train_rows, 'validation': validation_rows, 'test': test_rows}
        labels = {s: np.asarray([r['label'] for r in rows], dtype=int) for s, rows in all_rows.items()}
        if any((len(np.unique(values)) < 2 for values in labels.values())):
            raise ValueError('Each utility cohort requires both clinical-label classes')
        fit_s, other_s, classes = self.ext_sensitive_map(train_rows, [validation_rows, test_rows])
        sensitive_labels = dict(fit=fit_s, validation=other_s[0], test=other_s[1])
        model = ExtendedSanitizer(raw_inputs['fit'].shape[1], len(classes), self.cfg).to(self.device)
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(raw_inputs['fit']), torch.tensor(labels['fit']), torch.tensor(fit_s))
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.cfg.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
        optimizer = torch.optim.Adam(model.parameters(), lr=self.cfg.sanitizer_lr)
        start = time.perf_counter()
        weight_path = self._weight_path(train_rows, seed)
        cache_hit = weight_path.exists()
        if cache_hit:
            model.load_state_dict(torch.load(weight_path, map_location=self.device, weights_only=True))
        else:
            model.train()
            for epoch in range(self.cfg.sanitizer_epochs):
                for xb, yb, sb in loader:
                    optimizer.zero_grad()
                    _, task, private = model(xb.to(self.device))
                    loss = F.cross_entropy(task, yb.to(self.device)) + F.cross_entropy(private, sb.to(self.device))
                    loss.backward()
                    optimizer.step()
            if self.device == 'cuda':
                torch.cuda.synchronize()
            temporary = weight_path.with_suffix('.tmp')
            torch.save(model.state_dict(), temporary)
            temporary.replace(weight_path)
        seconds = time.perf_counter() - start
        model.eval()
        transformed = {}
        for s, z in raw_inputs.items():
            batches = []
            with torch.no_grad():
                for i in range(0, len(z), self.cfg.inference_batch_size):
                    batches.append(model(torch.from_numpy(z[i:i + self.cfg.inference_batch_size]).to(self.device))[0].cpu().numpy())
            transformed[s] = np.concatenate(batches).astype(np.float32)
        del model
        return dict(raw=raw_inputs, adv=transformed, rows=all_rows, y=labels, s=sensitive_labels, sensitive_classes=classes, seed=seed, sanitizer_seconds=seconds)

    def ext_linkage_score(self, query, gallery, query_attrs=None, gallery_attrs=None):
        q = normalize(np.asarray(query, dtype=np.float32))
        g = normalize(np.asarray(gallery, dtype=np.float32))
        if len(q) != len(g):
            raise ValueError('Each query must have its true gallery counterpart')
        # Compute all similarities once instead of 1,000 small threaded BLAS calls.
        similarities = q @ g.T
        matches = []
        sizes = []
        for i in range(len(q)):
            candidates = np.arange(len(g))
            if query_attrs is not None:
                candidates = candidates[np.asarray(gallery_attrs) == query_attrs[i]]
            if i not in candidates:
                raise ValueError('True counterpart absent from filtered gallery')
            prediction = candidates[np.argmax(similarities[i, candidates])]
            matches.append(int(prediction == i))
            sizes.append(len(candidates))
        chance = float(np.mean(1 / np.asarray(sizes)))
        success = float(np.mean(matches))
        return dict(linkage_rate=success, matched_queries=sum(matches), query_patients=len(q), mean_candidates=float(np.mean(sizes)), conditional_random_baseline=chance, normalized_advantage=(success - chance) / (1 - chance) if chance < 1 else None, singleton_candidate_queries=sum((size == 1 for size in sizes)))

    def ext_pair_indices(self, bundle):
        return self.ext_one_per_patient(bundle['rows']['fit'], None, self.ext.validation_seed + 1)

    def ext_gallery_indices(self, bundle, cohort):
        return self.ext_one_per_patient(bundle['rows'][cohort], self.ext.gallery_patients, self.ext.validation_seed + 2)

    def ext_auxiliary_attacks(self, bundle, transformed, cohort, budgets=None, nonlinear=True, attributes=True):
        paired = self.ext_pair_indices(bundle)
        paired = np.asarray(sorted(paired, key=lambda i: hashlib.sha256(bundle['rows']['fit'][i]['patient_id'].encode()).hexdigest()))
        gallery_idx = self.ext_gallery_indices(bundle, cohort)
        gallery = bundle['raw'][cohort][gallery_idx]
        query = transformed[cohort][gallery_idx]
        gallery_rows = [bundle['rows'][cohort][i] for i in gallery_idx]
        profiles = self.ext_demographics(gallery_rows) if attributes else {}
        knowledge = {'none': None}
        if attributes:
            knowledge['clinical_observation'] = np.asarray([r['label'] for r in gallery_rows])
            knowledge['age_group'] = np.asarray([profiles[r['patient_id']]['age_group'] for r in gallery_rows])
        results = []
        budgets = self.ext.pair_budgets if budgets is None else budgets
        attacks = [(0, 'direct_cosine', query)]
        for budget in budgets:
            if budget == 0:
                continue
            if budget > len(paired):
                results.append(dict(pair_budget=budget, attack='unavailable', knowledge='none', status='insufficient_training_patients'))
                continue
            idx = paired[:budget]
            ridge = Ridge(alpha=1.0, solver='svd').fit(np.asarray(transformed['fit'][idx],dtype=np.float64), np.asarray(bundle['raw']['fit'][idx],dtype=np.float64))
            attacks.append((budget, 'ridge', ridge.predict(query)))
            if nonlinear:
                scaler = StandardScaler().fit(transformed['fit'][idx])
                mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=self.ext.nonlinear_max_iter, random_state=bundle['seed'], early_stopping=False)
                mlp.fit(scaler.transform(transformed['fit'][idx]), bundle['raw']['fit'][idx])
                attacks.append((budget, 'mlp', mlp.predict(scaler.transform(query))))
        for budget, attack, predicted in attacks:
            for known, values in knowledge.items():
                results.append(dict(pair_budget=budget, attack=attack, knowledge=known, status='ok', **self.ext_linkage_score(predicted, gallery, values, values)))
        return pd.DataFrame(results)

    def ext_transform(self, bundle, sigma, alpha):
        if sigma < 0 or not 0 <= alpha <= 1:
            raise ValueError('Invalid perturbation settings')
        noisy = {}
        for offset, (s, z) in enumerate(bundle['adv'].items()):
            rng = np.random.default_rng(bundle['seed'] + 100 + offset)
            noisy[s] = normalize(z + sigma * rng.standard_normal(z.shape, dtype=np.float32)).astype(np.float32)
        if alpha == 0:
            return noisy
        idx = self.ext_one_per_patient(bundle['rows']['fit'], self.ext.reference_patients, self.ext.validation_seed + 3)
        reference = noisy['fit'][idx]
        knn = NearestNeighbors(n_neighbors=min(self.ext.neighbor_k, len(reference)), metric='cosine').fit(reference)
        result = {}
        for s, z in noisy.items():
            batches = []
            for i in range(0, len(z), self.cfg.inference_batch_size):
                batch = z[i:i + self.cfg.inference_batch_size]
                neighbors = knn.kneighbors(batch, return_distance=False)
                batches.append(normalize((1 - alpha) * batch + alpha * reference[neighbors].mean(axis=1)))
            result[s] = np.concatenate(batches).astype(np.float32)
        return result

    def ext_utility(self, bundle, transformed, cohort):
        model = LogisticRegression(max_iter=2000, random_state=bundle['seed']).fit(transformed['fit'], bundle['y']['fit'])
        idx = self.ext_one_per_patient(bundle['rows'][cohort], self.ext.evaluation_patients, self.ext.validation_seed + 4)
        target = bundle['y'][cohort][idx]
        probability = model.predict_proba(transformed[cohort][idx])[:, 1]
        vi=self.ext_one_per_patient(bundle['rows']['validation'],self.ext.evaluation_patients,self.ext.validation_seed+4)
        vp=model.predict_proba(transformed['validation'][vi])[:,1]
        model.utility_threshold_=self.validation_threshold(bundle['y']['validation'][vi],vp)
        prediction=(probability>=model.utility_threshold_).astype(int)
        auc = roc_auc_score(target, probability) if len(np.unique(target)) == 2 else np.nan
        return (model, dict(roc_auc=float(auc), balanced_accuracy=float(balanced_accuracy_score(target, prediction)), f1_macro=float(f1_score(target, prediction, average='macro')), evaluation_patients=len(idx),decision_threshold=float(model.utility_threshold_)))

    @staticmethod
    def validation_threshold(target,probability):
        from sklearn.metrics import roc_curve
        fpr,tpr,thresholds=roc_curve(target,probability)
        score=tpr-fpr
        candidates=np.flatnonzero(np.isclose(score,score.max(),rtol=0,atol=1e-12))
        return float(thresholds[min(candidates,key=lambda i:abs(thresholds[i]-0.5))])

    def ext_select(self, bundle):
        _, baseline = self.ext_utility(bundle, bundle['raw'], 'validation')
        records = []
        pair_budget = min(self.ext.selection_pairs, len(self.ext_pair_indices(bundle)))
        for sigma in self.ext.sigma_grid:
            for alpha in self.ext.alpha_grid:
                transformed = self.ext_transform(bundle, sigma, alpha)
                _, utility = self.ext_utility(bundle, transformed, 'validation')
                attacks = self.ext_auxiliary_attacks(bundle, transformed, 'validation', budgets=(0, pair_budget), nonlinear=False, attributes=True)
                advantages = attacks.loc[attacks['status'] == 'ok', 'normalized_advantage'].dropna()
                risk = max(0.0, float(advantages.max())) if len(advantages) else np.nan
                eligible = np.isfinite(utility['roc_auc']) and utility['roc_auc'] >= max(self.ext.minimum_utility_auc,baseline['roc_auc'] - self.ext.utility_auc_tolerance) and (utility['balanced_accuracy'] >= max(self.ext.minimum_utility_balanced_accuracy,baseline['balanced_accuracy'] - self.ext.utility_balanced_accuracy_tolerance))
                records.append(dict(sigma=sigma, alpha=alpha, eligible=eligible, validation_risk=risk, baseline_auc=baseline['roc_auc'], baseline_balanced_accuracy=baseline['balanced_accuracy'], actual_selection_pairs=pair_budget, **utility))
                del transformed
        table = pd.DataFrame(records)
        eligible = table[table['eligible'] & table['validation_risk'].notna()]
        if eligible.empty:
            return (table, None)
        winner = eligible.sort_values(['validation_risk', 'roc_auc', 'sigma', 'alpha'], ascending=[True, False, True, True]).iloc[0]
        return (table, dict(sigma=float(winner['sigma']), alpha=float(winner['alpha'])))

    def ext_bootstrap(self, target, prediction, probability, seed):
        rng = np.random.default_rng(seed)
        aucs = []
        balanced = []
        for _ in range(self.ext.bootstrap_repetitions):
            idx = rng.integers(0, len(target), len(target))
            if len(np.unique(target[idx])) < 2:
                continue
            aucs.append(roc_auc_score(target[idx], probability[idx]))
            balanced.append(balanced_accuracy_score(target[idx], prediction[idx]))
        result = {}
        for name, values in [('roc_auc', aucs), ('balanced_accuracy', balanced)]:
            result[name + '_lo'] = float(np.quantile(values, 0.025)) if values else np.nan
            result[name + '_hi'] = float(np.quantile(values, 0.975)) if values else np.nan
        return result

    def ext_population(self, bundle, transformed):
        utility, _ = self.ext_utility(bundle, transformed, 'test')
        train_idx = self.ext_one_per_patient(bundle['rows']['fit'], self.ext.evaluation_patients, self.ext.validation_seed + 5)
        test_idx = np.arange(len(bundle['rows']['test']))
        valid_train = train_idx[bundle['s']['fit'][train_idx] >= 0]
        attack = LogisticRegression(max_iter=2000, random_state=bundle['seed'])
        attack.fit(transformed['fit'][valid_train], bundle['s']['fit'][valid_train])
        majority = Counter(bundle['s']['fit'][valid_train]).most_common(1)[0][0]
        profiles = self.ext_demographics(bundle['rows']['test'])
        train_profiles=self.ext_demographics(bundle['rows']['fit'])
        label_probability=self.ref_label_probabilities(bundle['y']['fit'][valid_train],bundle['s']['fit'][valid_train],bundle['y']['test'],len(bundle['sensitive_classes']),self.ref.label_smoothing)
        target = bundle['y']['test']
        prediction = (utility.predict_proba(transformed['test'])[:,1]>=utility.utility_threshold_).astype(int)
        probability = utility.predict_proba(transformed['test'])[:, 1]
        sensitive_truth = bundle['s']['test']
        sensitive_pred = attack.predict(transformed['test'])
        groups = {'overall': {'all': test_idx}}
        for field in ['gender', 'age_group', 'race_group']:
            groups[field] = {}
            for value in sorted({profiles[r['patient_id']][field] for r in bundle['rows']['test']}):
                groups[field][value] = np.asarray([i for i, r in enumerate(bundle['rows']['test']) if profiles[r['patient_id']][field] == value])
        records = []
        for field, values in groups.items():
            for group, idx in values.items():
                record = dict(grouping=field, group=group, patients=len(idx), positive_patients=int(target[idx].sum()))
                if len(idx) < self.ext.minimum_subgroup_patients:
                    records.append(dict(record, status='insufficient_support'))
                    continue
                known = idx[sensitive_truth[idx] >= 0]
                record.update(status='ok', roc_auc=roc_auc_score(target[idx], probability[idx]) if len(np.unique(target[idx])) == 2 else np.nan, balanced_accuracy=balanced_accuracy_score(target[idx], prediction[idx]) if len(np.unique(target[idx])) == 2 else np.nan, attacker_scored_patients=len(known), attacker_excluded_unseen_classes=len(idx) - len(known))
                if len(known):
                    acc = accuracy_score(sensitive_truth[known], sensitive_pred[known])
                    baseline = accuracy_score(sensitive_truth[known], np.full(len(known), majority))
                    group_train=valid_train if field=='overall' else np.asarray([i for i in valid_train if train_profiles[bundle['rows']['fit'][i]['patient_id']][field]==group],dtype=int)
                    group_majority=Counter(bundle['s']['fit'][group_train]).most_common(1)[0][0] if len(group_train) else majority
                    label_acc=accuracy_score(sensitive_truth[known],label_probability[known].argmax(axis=1))
                    record.update(attacker_logreg_acc=acc, majority_baseline=baseline, attacker_logreg_lift=acc - baseline,
                                  subgroup_training_majority_accuracy=float(np.mean(sensitive_truth[known]==group_majority)),
                                  clinical_label_only_accuracy=label_acc,attacker_gain_over_clinical_only=acc-label_acc)
                    rng = np.random.default_rng(bundle['seed'])
                    boot_acc = []
                    boot_lift = []
                    for _ in range(self.ext.bootstrap_repetitions):
                        sampled = rng.choice(known, size=len(known), replace=True)
                        sample_acc = np.mean(sensitive_truth[sampled] == sensitive_pred[sampled])
                        sample_baseline = np.mean(sensitive_truth[sampled] == majority)
                        boot_acc.append(sample_acc)
                        boot_lift.append(sample_acc - sample_baseline)
                    if boot_acc:
                        record.update(attacker_acc_lo=float(np.quantile(boot_acc, 0.025)), attacker_acc_hi=float(np.quantile(boot_acc, 0.975)), attacker_lift_lo=float(np.quantile(boot_lift, 0.025)), attacker_lift_hi=float(np.quantile(boot_lift, 0.975)))
                record.update(self.ext_bootstrap(target[idx], prediction[idx], probability[idx], bundle['seed']))
                records.append(record)
        return pd.DataFrame(records)

    def ref_taxonomy(self, inner_rows):
        support = Counter({r['patient_id']: r['sensitive_raw'] for r in inner_rows}.values())
        joint = self.cfg.sensitive_target in {'age_gender_group', 'age_race_group', 'demographic_profile'}
        retained = sorted((k for k, v in support.items() if not joint or v >= self.cfg.rare_train_patients))
        values = {r['sensitive_raw'] if r['sensitive_raw'] in retained else 'other_rare' for r in inner_rows}
        return dict(retained=retained, classes=sorted(values), training_patient_support=dict(support))

    def ref_encode_sensitive(self, fit_rows, other_rows, taxonomy):
        lookup = {c: i for i, c in enumerate(taxonomy['classes'])}

        def encode(rows):
            return np.asarray([lookup.get(r['sensitive_raw'] if r['sensitive_raw'] in taxonomy['retained'] else 'other_rare', -1) for r in rows], dtype=int)
        fit = encode(fit_rows)
        if (fit < 0).any():
            raise ValueError('Unexpected inner-training sensitive class')
        return (fit, [encode(rows) for rows in other_rows], taxonomy['classes'])

    def ref_label_probabilities(self, train_labels, train_sensitive, query_labels, classes, smoothing=1.0):
        if smoothing <= 0:
            raise ValueError('Label-only smoothing must be positive')
        counts = np.full((2, classes), smoothing, dtype=float)
        for label, group in zip(train_labels, train_sensitive):
            if group >= 0:
                counts[int(label), int(group)] += 1
        counts /= counts.sum(axis=1, keepdims=True)
        return counts[np.asarray(query_labels, dtype=int)]

    def ref_expand_probabilities(self, model, values, classes):
        probabilities = np.full((len(values), classes), 1e-12)
        probabilities[:, model.classes_.astype(int)] = model.predict_proba(values)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    def ref_clinical_baseline(self, bundle, vectors):
        train = self.ext_one_per_patient(bundle['rows']['fit'], self.ext.evaluation_patients, self.ext.validation_seed + 5)
        test = np.flatnonzero(bundle['s']['test'] >= 0)
        train = train[bundle['s']['fit'][train] >= 0]
        train_y = bundle['y']['fit'][train]
        train_s = bundle['s']['fit'][train]
        test_y = bundle['y']['test'][test]
        test_s = bundle['s']['test'][test]
        classes = len(bundle['sensitive_classes'])
        conditional = self.ref_label_probabilities(train_y, train_s, test_y, classes, self.ref.label_smoothing)
        majority = Counter(train_s).most_common(1)[0][0]
        majority_accuracy = accuracy_score(test_s, np.full(len(test_s), majority))
        predictors = {'clinical_label_only': conditional}
        for name, with_label in [('embedding_only', False), ('embedding_plus_clinical_label', True)]:
            fit = vectors['fit'][train]
            query = vectors['test'][test]
            if with_label:
                fit = np.column_stack((fit, train_y))
                query = np.column_stack((query, test_y))
            model = LogisticRegression(max_iter=2000, random_state=bundle['seed']).fit(fit, train_s)
            predictors[name] = self.ref_expand_probabilities(model, query, classes)
        label_acc = accuracy_score(test_s, conditional.argmax(axis=1))
        label_loss = log_loss(test_s, conditional, labels=np.arange(classes))
        records = []
        for name, probability in predictors.items():
            acc = accuracy_score(test_s, probability.argmax(axis=1))
            loss = log_loss(test_s, probability, labels=np.arange(classes))
            records.append(dict(attacker=name, patients=len(test), excluded_unseen_target_patients=len(bundle['rows']['test']) - len(test), sensitive_classes=classes, training_classes_observed=len(np.unique(train_s)), accuracy=acc, log_loss=loss, global_majority_accuracy=majority_accuracy, accuracy_gain_over_clinical_only=acc - label_acc, log_loss_reduction_over_clinical_only=label_loss - loss))
        return pd.DataFrame(records)

    def ref_fit_reconstructor(self, source, target, alpha, hidden=None, seed=42):
        if len(source) < 10:
            raise ValueError('At least ten auxiliary pairs are required')
        source=np.asarray(source,dtype=np.float64)
        target=np.asarray(target,dtype=np.float64)
        scaler = StandardScaler().fit(source)
        encoded = scaler.transform(source)
        ridge = Ridge(alpha=alpha, solver='svd').fit(encoded, target)
        state = dict(scaler=scaler, ridge=ridge, pca=None, residual_scaler=None, mlp=None)
        if hidden is not None:
            residual = target - ridge.predict(encoded)
            if np.mean(residual ** 2) > 1e-12:
                pca = PCA(n_components=min(self.ref.residual_components, len(source) - 1, target.shape[1]), random_state=seed).fit(residual)
                residual_scaler = StandardScaler().fit(pca.transform(residual))
                mlp = MLPRegressor(hidden_layer_sizes=(hidden,), max_iter=self.ref.residual_max_iter, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed)
                mlp.fit(encoded, residual_scaler.transform(pca.transform(residual)))
                state.update(pca=pca, residual_scaler=residual_scaler, mlp=mlp)
        return state

    def ref_reconstruct(self, state, query):
        encoded = state['scaler'].transform(query)
        predicted = state['ridge'].predict(encoded)
        if state['mlp'] is not None:
            residual = state['residual_scaler'].inverse_transform(state['mlp'].predict(encoded))
            predicted += state['pca'].inverse_transform(residual)
        return normalize(predicted)

    def ref_attack_scores(self, bundle, vectors, cohort, reconstructor=None):
        idx = self.ext_gallery_indices(bundle, cohort)
        gallery = bundle['raw'][cohort][idx]
        query = vectors[cohort][idx]
        if reconstructor is not None:
            query = self.ref_reconstruct(reconstructor, query)
        records = [dict(knowledge='none', **self.ext_linkage_score(query, gallery))]
        rows = [bundle['rows'][cohort][i] for i in idx]
        profiles = self.ext_demographics(rows)
        for name, values in [('clinical_observation', np.asarray([r['label'] for r in rows])), ('age_group', np.asarray([profiles[r['patient_id']]['age_group'] for r in rows]))]:
            records.append(dict(knowledge=name, **self.ext_linkage_score(query, gallery, values, values)))
        return records

    def ref_calibrated_attacks(self, bundle, vectors):
        paired = self.ext_pair_indices(bundle)
        paired = np.asarray(sorted(paired, key=lambda i: hashlib.sha256(bundle['rows']['fit'][i]['patient_id'].encode()).hexdigest()))
        validation_idx = self.ext_gallery_indices(bundle, 'validation')
        validation_gallery = bundle['raw']['validation'][validation_idx]
        validation_query = vectors['validation'][validation_idx]
        records = []
        calibration = []
        for r in self.ref_attack_scores(bundle, vectors, 'test'):
            records.append(dict(attack='direct_cosine', pair_budget=0, status='ok', **r))
        for budget in self.ref.pair_budgets:
            if budget > len(paired):
                records.append(dict(attack='unavailable', pair_budget=budget, status='insufficient_training_patients'))
                continue
            idx = paired[:budget]
            for family in ['ridge', 'residual_mlp']:
                candidates = []
                for alpha in self.ref.ridge_alphas:
                    for hidden in [None] if family == 'ridge' else self.ref.residual_hidden_sizes:
                        started=time.perf_counter()
                        print(f'  Attack {family}: pairs={budget}, alpha={alpha}, hidden={hidden}',flush=True)
                        state = self.ref_fit_reconstructor(vectors['fit'][idx], bundle['raw']['fit'][idx], alpha, hidden, bundle['seed'])
                        scores = self.ext_linkage_score(self.ref_reconstruct(state, validation_query), validation_gallery)
                        row = dict(attack=family, pair_budget=budget, alpha=alpha, hidden=hidden, validation_linkage_rate=scores['linkage_rate'])
                        row['fit_and_validation_seconds']=time.perf_counter()-started
                        print(f"    finished in {row['fit_and_validation_seconds']:.1f}s; validation linkage={row['validation_linkage_rate']:.4f}",flush=True)
                        calibration.append(row)
                        candidates.append((row, state))
                chosen, state = sorted(candidates, key=lambda item: (-item[0]['validation_linkage_rate'], item[0]['alpha'], item[0]['hidden'] or 0))[0]
                control = self.ref_fit_reconstructor(bundle['raw']['fit'][idx], bundle['raw']['fit'][idx], chosen['alpha'], chosen['hidden'], bundle['seed'])
                control_rate = self.ext_linkage_score(self.ref_reconstruct(control, validation_gallery), validation_gallery)['linkage_rate']
                for r in self.ref_attack_scores(bundle, vectors, 'test', state):
                    records.append(dict(attack=family, pair_budget=budget, status='ok', alpha=chosen['alpha'], hidden=chosen['hidden'], validation_linkage_rate=chosen['validation_linkage_rate'], raw_control_validation_linkage=control_rate, raw_control_passed=control_rate >= self.ref.raw_control_min_linkage, mlp_residual_active=state['mlp'] is not None, **r))
        return (pd.DataFrame(records), pd.DataFrame(calibration))

    def run_refined(self,run_attacks=False,run_population=False,resume=True):
        """Resume completed size/seed stages; cache fitted sanitizer weights, not raw encoders."""
        if not self.ref.seeds:raise ValueError('Specify at least one seed')
        inner,validation=self.ext_partition(self.parts['train'],self.ext.validation_fraction,self.ext.validation_seed)
        taxonomy=self.ref_taxonomy([self.parts['train'][i] for i in inner])
        run_id=self.digest(dict(artifact=self.artifact_hash,code=self.code_hash,config=asdict(self.cfg),
                                extended=asdict(self.ext),refined=asdict(self.ref),taxonomy=taxonomy))
        _json_write(self.output_dir/f'manifest_{run_id}.json',dict(artifact=str(self.artifact['manifest_path']),
                    artifact_sha256=self.artifact_hash,code_sha256=self.code_hash,config=asdict(self.cfg),
                    extended=asdict(self.ext),refined=asdict(self.ref),taxonomy=taxonomy,
                    note='Follow-up evaluation; frozen raw representations, validation-only selection, fixed target taxonomy'))
        summaries=[]
        for seed in self.ref.seeds:
            seen_sizes=set()
            for size in self.ref.training_patient_sizes:
                fit_idx=self.ext_nested_indices(self.parts['train'],inner,size,self.ext.validation_seed)
                actual=len({self.parts['train'][i]['patient_id'] for i in fit_idx})
                if size is not None and actual<size:
                    print('Skipping unavailable size:',size,'available:',actual,flush=True);continue
                if actual in seen_sizes:continue
                seen_sizes.add(actual)
                tag=f'{run_id}_{seed}_{actual}'
                summary_path=self.output_dir/f'summary_{tag}.json'
                existing=json.loads(summary_path.read_text()) if resume and summary_path.exists() else None
                if existing:
                    valid_conditions=[r['condition'] for r in existing if r['status']=='ok']
                    required=[self.output_dir/f'clinical_{tag}_{c}.csv' for c in valid_conditions]
                    if run_population:required += [self.output_dir/f'population_{tag}_{c}.csv' for c in valid_conditions]
                    if run_attacks:required += [self.output_dir/f'attacks_{tag}_{c}.csv' for c in valid_conditions]
                    if all(p.exists() for p in required):
                        print('Reusing completed evaluation:',seed,actual,flush=True);summaries.extend(existing);continue
                print('Evaluating:',seed,'training entities:',actual,flush=True)
                stage_start=time.perf_counter()
                bundle=self.ref_fit_bundle(fit_idx,validation,seed,taxonomy)
                selection_path=self.output_dir/f'selection_{tag}.csv';winner_path=self.output_dir/f'winner_{tag}.json'
                if resume and selection_path.exists() and winner_path.exists():
                    winner=json.loads(winner_path.read_text())['winner']
                    print('Reusing validation selection:',seed,actual,flush=True)
                else:
                    selection,winner=self.ext_select(bundle)
                    self._write_table(selection,selection_path);_json_write(winner_path,dict(winner=winner))
                metadata=dict(seed=seed,requested_patients='all' if size is None else size,training_patients=actual,
                              training_rows=len(fit_idx),sanitizer_seconds=bundle['sanitizer_seconds'],
                              sanitizer_cache_hit=bundle.get('sanitizer_cache_hit',False),
                              utility_mode=self.cfg.utility_mode,label_source=self.cfg.label_source)
                scores=[];conditions=[('raw',bundle['raw']),('gaussian_only',self.ext_transform(dict(bundle,adv=bundle['raw']),sigma=self.cfg.gaussian_sigma,alpha=0)),('adversarial_only',bundle['adv'])]
                _,reference=self.ext_utility(bundle,bundle['raw'],'validation')
                if winner is None:scores.append(dict(metadata,condition='selected_full_framework',status='no_eligible_validation_configuration'))
                else:conditions.append(('selected_full_framework',self.ext_transform(bundle,**winner)))
                for condition,vectors in conditions:
                    condition_start=time.perf_counter()
                    _,valid=self.ext_utility(bundle,vectors,'validation')
                    _,metrics=self.ext_utility(bundle,vectors,'test')
                    row=dict(metadata,condition=condition,status='ok',utility_eligible=valid['roc_auc']>=max(self.ext.minimum_utility_auc,reference['roc_auc']-self.ext.utility_auc_tolerance) and valid['balanced_accuracy']>=max(self.ext.minimum_utility_balanced_accuracy,reference['balanced_accuracy']-self.ext.utility_balanced_accuracy_tolerance),**metrics)
                    if condition=='selected_full_framework':row.update(winner)
                    scores.append(row)
                    clinical_path=self.output_dir/f'clinical_{tag}_{condition}.csv'
                    if not (resume and clinical_path.exists()):self._write_table(self.ref_clinical_baseline(bundle,vectors),clinical_path)
                    population_path=self.output_dir/f'population_{tag}_{condition}.csv'
                    if run_population and not (resume and population_path.exists()):self._write_table(self.ext_population(bundle,vectors),population_path)
                    attack_path=self.output_dir/f'attacks_{tag}_{condition}.csv'
                    if run_attacks and not (resume and attack_path.exists()):
                        attacks,calibration=self.ref_calibrated_attacks(bundle,vectors)
                        self._write_table(calibration,self.output_dir/f'attack_calibration_{tag}_{condition}.csv')
                        self._write_table(attacks,attack_path)
                    row['condition_evaluation_seconds']=time.perf_counter()-condition_start
                for row in scores: row['size_seed_evaluation_seconds']=time.perf_counter()-stage_start
                _json_write(summary_path,scores);summaries.extend(scores)
                del conditions,bundle
                self._write_table(pd.DataFrame(summaries),self.output_dir/f'summary_{run_id}.csv')
        result=pd.DataFrame(summaries)
        self._write_table(result,self.output_dir/f'summary_{run_id}.csv')
        return result

    @staticmethod
    def _write_table(table,path):
        path=Path(path);temporary=path.with_suffix(path.suffix+'.tmp')
        table.to_csv(temporary,index=False);temporary.replace(path)
