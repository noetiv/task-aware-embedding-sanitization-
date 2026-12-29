"""Numerical checks of notebook evaluation helpers; no transformer/GPU required.
Run: python -m unittest discover -s tests -p 'test_v3_recommendation_evaluation.py'
"""
import ast
import json
import unittest
import tempfile
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = json.loads((ROOT/'notebooks/recommendation_healthlens.ipynb').read_text())
CFG = SimpleNamespace(seed=42, recommendation_privacy_sample_n=100, recommendation_linkage_sample_n=80)
NS = dict(np=np, pd=pd, CFG=CFG, clone=clone, Ridge=Ridge, NearestNeighbors=NearestNeighbors,
          accuracy_score=accuracy_score, balanced_accuracy_score=balanced_accuracy_score, roc_auc_score=roc_auc_score,
          ATTACKER_MODELS={'logreg':LogisticRegression(max_iter=500),
                           'rf':RandomForestClassifier(n_estimators=10, random_state=42),
                           'knn':KNeighborsClassifier(n_neighbors=5)})
for cell in NOTEBOOK['cells']:
    if cell['cell_type']!='code':continue
    tree=ast.parse(''.join(cell['source']))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {'recommendation_patient_sample','recommendation_attackers','recommendation_linkage','recommendation_membership_indices','recommendation_membership_loss_auc'}:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'notebook_helper','exec'),NS)


def frame(prefix, users=100):
    return pd.DataFrame([dict(group_id=f'{prefix}{i//3}', record_id=f'{prefix}row{i}',label=(i//3)%2,
                              demo_group=str((i//3)%3),profile_group=str((i//3)%4)) for i in range(users*3)])


class RecommendationEvaluationTests(unittest.TestCase):
    def test_chunked_loader_matches_uniform_priority_sample(self):
        source=next(''.join(c['source']) for c in NOTEBOOK['cells'] if 'def load_movielens_fused_dataset' in ''.join(c['source']))
        function=next(node for node in ast.parse(source).body if isinstance(node,ast.FunctionDef) and node.name=='load_movielens_fused_dataset')
        with tempfile.TemporaryDirectory() as directory:
            data=pd.DataFrame({'userId':np.arange(100010), 'text_record_fused':['x'+str(i) for i in range(100010)],
                               'liked':np.arange(100010)%2, 'sex':['female']*100010})
            data.to_csv(Path(directory)/'analysis_fused.csv',index=False)
            cfg=SimpleNamespace(seed=42,movielens_base_dir=directory,movielens_analysis_csv='analysis_fused.csv',
                movielens_user_profiles_csv='absent.csv',recommendation_sample_n=100,
                recommendation_user_id_column='userId',recommendation_text_column='text_record_fused',
                recommendation_target_column='liked',recommendation_source_sensitive_attributes=('sex',),
                recommendation_sensitive_attributes=('sex',),recommendation_sensitive_attribute='sex')
            context=dict(pd=pd,np=np,Path=Path,CFG=cfg,Tuple=Tuple,
                         add_recommendation_grouped_sensitive_targets=lambda frame:frame)
            exec(compile(ast.Module(body=[function],type_ignores=[]),'loader','exec'),context)
            sampled,_=context['load_movielens_fused_dataset']()
            expected=np.argsort(np.random.default_rng(42).random(len(data)))[:100]
            self.assertEqual(set(sampled['group_id']),set(map(str,expected)))
            again,_=context['load_movielens_fused_dataset']()
            self.assertEqual(sampled['group_id'].tolist(),again['group_id'].tolist())

    def test_split_real_code_disjoint_and_complete(self):
        import textwrap
        source=next(''.join(c['source']) for c in NOTEBOOK['cells'] if 'rec_users = recommendation_df' in ''.join(c['source']))
        block=source[source.index('    # Corrected:'):source.index('\nelse:\n    REC_GENRES')]
        context=dict(np=np,CFG=SimpleNamespace(seed=42,recommendation_sensitive_attribute='demo_group_merged'),recommendation_df=frame('u'))
        exec(textwrap.dedent(block),context)
        parts=[context[k] for k in ['recommendation_train','recommendation_test','recommendation_nonmember']]
        self.assertEqual([len(p) for p in parts],[180,60,60])
        for key in ['record_id','group_id']:
            sets=[set(p[key]) for p in parts]
            self.assertFalse(any(sets[a]&sets[b] for a,b in [(0,1),(0,2),(1,2)]))
        for raw,keep in context['recommendation_group_maps'].items():
            train_counts=parts[0].drop_duplicates('group_id')[raw].value_counts()
            self.assertTrue(all(train_counts[k]>=100 for k in keep))

    def test_user_sampling_and_class_matched_membership(self):
        train,nonmember=frame('t'),frame('n',80)
        sample=NS['recommendation_patient_sample'](train,60,60)
        self.assertEqual(len(sample),len(set(train.iloc[sample]['group_id'])))
        np.testing.assert_array_equal(sample,NS['recommendation_patient_sample'](train,60,60))
        a,b=NS['recommendation_membership_indices'](train,nonmember)
        self.assertEqual(train.iloc[a]['label'].value_counts().to_dict(),nonmember.iloc[b]['label'].value_counts().to_dict())
        class ConstantModel:
            classes_=np.array([0,1])
            def predict_proba(self,z):return np.full((len(z),2),.5)
        result=NS['recommendation_membership_loss_auc'](ConstantModel(),np.zeros((len(train),2)),train['label'].to_numpy(),np.zeros((len(nonmember),2)),nonmember['label'].to_numpy(),a,b)
        self.assertEqual(result['membership_loss_auc'],.5)

    def test_alignment_recovers_known_coordinate_rotation(self):
        rng=np.random.default_rng(42)
        train=rng.normal(size=(500,8));train/=np.linalg.norm(train,axis=1,keepdims=True)
        test=rng.normal(size=(160,8));test/=np.linalg.norm(test,axis=1,keepdims=True)
        rotation=np.linalg.qr(rng.normal(size=(8,8)))[0]
        metrics=NS['recommendation_linkage'](train,train@rotation,test,test@rotation,np.arange(500),np.arange(100))
        self.assertGreater(metrics['ridge_aligned_linkage_rate'],.99)
        self.assertLess(metrics['unaligned_linkage_rate'],.2)
        self.assertEqual(metrics['linkage_random_baseline'],.01)

    def test_attacker_baseline_uses_train_majority_on_test(self):
        train=np.zeros((100,4));test=np.zeros((100,4))
        train_labels=np.array([0]*80+[1]*20);test_labels=np.array([0]*30+[1]*70)
        result=NS['recommendation_attackers'](train,train_labels,test,test_labels,np.arange(100),np.arange(100))
        self.assertEqual(result['majority_baseline'],.3)
        self.assertEqual(result['test_majority_prevalence'],.7)
        for name in NS['ATTACKER_MODELS']:
            self.assertAlmostEqual(result[f'attacker_{name}_lift'],result[f'attacker_{name}_acc']-.3)


if __name__=='__main__':unittest.main()
