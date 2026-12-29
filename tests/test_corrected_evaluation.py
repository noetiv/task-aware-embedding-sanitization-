"""Regression checks for corrected evaluation without GPU/encoder execution."""
import csv
import hashlib
import json
import warnings
import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from test_embedding_artifacts import isolated_session_class
from embedding_privacy.reporting import joint_report

ROOT=Path(__file__).resolve().parents[1]

class CorrectedEvaluationTests(unittest.TestCase):
    def test_threshold_recovers_ranking_without_test_labels(self):
        cls=isolated_session_class()['EvaluationSession']
        y=np.array([0,0,1,1]); p=np.array([.1,.2,.3,.4])
        threshold=cls.validation_threshold(y,p)
        self.assertEqual(balanced_accuracy_score(y,p>=threshold),1.)
        self.assertEqual(balanced_accuracy_score(y,p>=.5),.5)

    def test_collinear_ridge_is_finite_without_singular_warnings(self):
        ns=isolated_session_class(); session=object.__new__(ns['EvaluationSession'])
        session.ref=ns['RefinedConfig']()
        rng=np.random.default_rng(4)
        source=rng.normal(size=(20,5));source=np.tile(source,(1,20)).astype(np.float32)
        with warnings.catch_warnings(record=True) as caught:
            state=session.ref_fit_reconstructor(source,source,.0001)
            predicted=session.ref_reconstruct(state,source)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertFalse(any('singular' in str(w.message).lower() or 'ill-conditioned' in str(w.message).lower() for w in caught))
        self.assertEqual(state['ridge'].solver,'svd')



if __name__=='__main__':unittest.main()
