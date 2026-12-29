"""Portable artifact identity/integrity and resumable session orchestration checks."""
import ast
import csv
import hashlib
import json
import random
import tempfile
import time
import unittest
from collections import Counter
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from embedding_privacy.artifacts import export_bundle,load_bundle,make_portable,file_hash,_json_write
from embedding_privacy.clinical_adapter import iter_feature_items

ROOT=Path(__file__).resolve().parents[1]


def isolated_session_class():
    # Load session/config declarations only: tests exercise numerical helpers and
    # resume orchestration, not PyTorch training (which requires the user's kernel).
    engine_path=ROOT/'src/embedding_privacy/engine.py'
    ns=dict(__file__=str(engine_path),dataclass=dataclass,asdict=asdict,fields=fields,
            Path=Path,np=np,pd=pd,Counter=Counter,hashlib=hashlib,json=json,random=random,time=time,
            file_hash=file_hash,_json_write=_json_write, normalize=normalize, StandardScaler=StandardScaler,
            PCA=PCA,Ridge=Ridge,MLPRegressor=MLPRegressor)
    for node in ast.parse(engine_path.read_text()).body:
        if isinstance(node,ast.ClassDef) and node.name in {'PipelineConfig','ExtendedConfig','RefinedConfig','EvaluationSession'}:
            exec(compile(ast.Module(body=[node],type_ignores=[]),'session_declaration','exec'),ns)
    return ns


class EmbeddingArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.splits={}
        for split in ['train','test','nonmember']:
            size=40 if split=='train' else 10
            rows=[dict(record_id=f'{split}-r{i}',entity_id=f'{split}-p{i}',label=i%2,
                       sensitive_raw='a' if i%2 else 'b',gender='male' if i%2 else 'female') for i in range(size)]
            path=self.root/f'{split}.npy';np.save(path,np.eye(size,4,dtype=np.float32))
            self.splits[split]=dict(rows=rows,embeddings=path)
        self.config=dict(representation='clinicalbert',sensitive_target='gender',rare_train_patients=1,utility_mode='label_retention')
    def tearDown(self):self.temp.cleanup()

    def export(self):return export_bundle(self.root/'bundle','toy',self.config,self.splits)

    def test_load_and_portable_copy_preserve_order(self):
        manifest=self.export();loaded=load_bundle(manifest)
        self.assertIsInstance(loaded['raw']['train'],np.memmap)
        self.assertEqual(loaded['parts']['train'][3]['image_path'],'train-r3')
        portable=make_portable(manifest,self.root/'portable')
        copied=load_bundle(portable)
        np.testing.assert_array_equal(copied['raw']['train'],loaded['raw']['train'])
        self.assertTrue((portable.parent/'train_embeddings.npy').exists())

    def test_corrupt_or_reordered_metadata_rejected(self):
        manifest=self.export();path=manifest.parent/'train_metadata.csv'
        lines=path.read_text().splitlines();lines[1],lines[2]=lines[2],lines[1]
        path.write_text('\n'.join(lines)+'\n')
        with self.assertRaisesRegex(ValueError,'checksum'):load_bundle(manifest)
        with self.assertRaisesRegex(ValueError,'Ordered identities'):load_bundle(manifest,verify_hashes=False)

    def test_overlapping_entities_rejected(self):
        self.splits['test']['rows'][0]['entity_id']='train-p0'
        with self.assertRaisesRegex(ValueError,'Overlapping'):self.export()

    def test_streaming_legacy_feature_parser(self):
        path=self.root/'features.json'
        values={f'path{i}':[float(i)]*500 for i in range(1000)}
        path.write_text(json.dumps(values))
        self.assertEqual(dict(iter_feature_items(path)),values)
        path.write_text('{"x": [1,2')
        with self.assertRaisesRegex(ValueError,'Truncated'):list(iter_feature_items(path))

    def test_reusable_session_numerical_helpers(self):
        ns=isolated_session_class();artifact=load_bundle(self.export())
        session=ns['EvaluationSession'](artifact,self.root/'numeric',device='cpu')
        probabilities=session.ref_label_probabilities(np.array([0,0,1,1]),np.array([0,0,1,1]),[0,1],2)
        np.testing.assert_allclose(probabilities,[[.75,.25],[.25,.75]])
        rng=np.random.default_rng(42)
        train=normalize(rng.normal(size=(100,8)));test=normalize(rng.normal(size=(30,8)))
        model=session.ref_fit_reconstructor(train,train,.0001)
        predicted=session.ref_reconstruct(model,test)
        result=session.ext_linkage_score(predicted,test)
        self.assertEqual(result['linkage_rate'],1.)
        self.assertAlmostEqual(result['conditional_random_baseline'],1/30)

    def test_session_resumes_completed_stages_without_fitting(self):
        ns=isolated_session_class();artifact=load_bundle(self.export())
        session=ns['EvaluationSession'](artifact,self.root/'results',
                 extended=ns['ExtendedConfig'](),refined=ns['RefinedConfig'](seeds=(42,),training_patient_sizes=(10,)),device='cpu')
        calls=[]
        def fit(*args):calls.append('fit');return dict(raw={},adv={},sanitizer_seconds=1)
        session.ref_fit_bundle=fit
        session.ext_select=lambda bundle:(pd.DataFrame([dict(eligible=True)]),dict(sigma=.01,alpha=.1))
        session.ext_transform=lambda bundle,**kw:{}
        session.ext_utility=lambda *args:(None,dict(roc_auc=1.,balanced_accuracy=1.,f1_macro=1.,evaluation_patients=10))
        session.ref_clinical_baseline=lambda *args:pd.DataFrame([dict(attacker='clinical_label_only',accuracy=.5)])
        first=session.run_refined();second=session.run_refined()
        self.assertEqual(calls,['fit'])
        pd.testing.assert_frame_equal(first,second)


if __name__=='__main__':unittest.main()
