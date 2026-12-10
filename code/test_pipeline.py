"""Data-integrity and train/test-boundary checks for the forecasting pipeline."""
import unittest
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from train_models import preprocessing, transform, make_model

ROOT = Path(__file__).resolve().parents[1]


class PipelineChecks(unittest.TestCase):
    def test_disjoint_storm_and_event_splits(self):
        tables = {name:pd.read_csv(ROOT/f'data/processed/{name}_metadata.csv')
                  for name in ['train','validation','refit','test']}
        for a,b in [('train','validation'),('train','test'),('validation','test'),('refit','test')]:
            for key in ['storm_id','event_id']:
                self.assertFalse(set(tables[a][key]) & set(tables[b][key]))
        self.assertTrue(tables['train'].year.le(2016).all())
        self.assertTrue(tables['test'].year.isin([2019,2020]).all())
        self.assertFalse(tables['test'].event_id.duplicated().any())
        self.assertEqual(len(tables['test']),1348)

    def test_no_outcome_in_predictors(self):
        names=json.loads((ROOT/'config/features.json').read_text())
        self.assertEqual(len(names),121)
        self.assertFalse(set(names)&{'dvs24','year','name','time','storm_id'})

    def test_preprocessing_uses_training_only(self):
        x=np.array([[1.,np.nan],[3.,5.],[5.,7.]],dtype=np.float32)
        spec,_,_=preprocessing(x,'raw')
        before={k:v.copy() for k,v in spec.items()}
        transformed=transform(np.array([[1000.,np.nan]]),spec)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(transformed[0,1],0)
        np.testing.assert_allclose(spec['mean'],[3.,6.])
        for key in spec:np.testing.assert_array_equal(before[key],spec[key])

    def test_distance_sentinel_is_missing_not_negative_distance(self):
        with np.load(ROOT/'data/processed/splits.npz') as d:
            i=list(d['features']).index('DTL_t24')
            self.assertEqual(np.isnan(d['X_test'][:,i]).sum(),2)
            self.assertFalse((d['X_test'][:,i]==-999).any())

    def test_neural_model_has_finite_gradients(self):
        model=make_model(121,8)
        pred=model(torch.zeros(4,121))
        self.assertEqual(tuple(pred.shape),(4,1))
        (pred-torch.ones(4,1)).abs().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))


if __name__=='__main__':
    unittest.main()
