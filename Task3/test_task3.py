"""Numerical/model-contract checks; run with python3 Task3/test_task3.py."""
from pathlib import Path
import unittest
import json
import hashlib
import numpy as np
import pandas as pd
from scipy.special import hyp1f1
from model_task3 import probability_summary,conversion_posterior

ROOT=Path(__file__).resolve().parent


class Task3Checks(unittest.TestCase):
    def test_zero_events_do_not_force_zero_probability(self):
        c=pd.DataFrame({'n_storms':[38],'n_target_storms':[0]},index=[2025])
        self.assertEqual(conversion_posterior(c),(0.5,38.5,38,0))
        d={'rates':np.full(65536,.7),'u_q':(np.arange(65536)+.5)/65536}
        summary,_,_=probability_summary(d,c)
        # Independent closed form for the beta Laplace transform.
        exact=1-hyp1f1(.5,39,-.7)
        self.assertAlmostEqual(summary['mean_probability_pct']/100,exact,places=6)
        self.assertGreater(exact,0)

    def test_zero_storm_rate_has_zero_event_probability(self):
        c=pd.DataFrame({'n_storms':[38],'n_target_storms':[0]},index=[2025])
        d={'rates':np.zeros(32),'u_q':np.linspace(.01,.99,32)}
        summary,p,_=probability_summary(d,c)
        self.assertEqual(summary['mean_probability_pct'],0)
        self.assertTrue((p==0).all())

    def test_current_observations_are_not_imputed_values(self):
        x=pd.read_csv(ROOT/'data/current_weather_observed.csv',index_col='year')
        self.assertEqual(x.loc[2026].notna().sum(),4)
        self.assertTrue(x.filter(regex='shear|rh600|slp').isna().all().all())
        self.assertEqual(float(x.loc[2026,'nino34_c']),2.09)

    def test_expanding_validation_and_target_counts(self):
        p=pd.read_csv(ROOT/'outputs/rolling_origin_predictions.csv')
        self.assertTrue((p.train_end<p.year).all())
        self.assertEqual(p.year.nunique(),24)
        c=pd.read_csv(ROOT/'data/annual_event_counts.csv',index_col='year')
        self.assertEqual(c.loc[1966:2025,'n_storms'].sum(),38)
        self.assertEqual(c.n_target_storms.sum(),0)
        self.assertEqual(len(c),175)

    def test_manifest_and_numerical_precision(self):
        manifest=json.loads((ROOT/'data/source_manifest.json').read_text())
        for s in manifest['sources']:
            if s['file']:
                self.assertEqual(hashlib.sha256((ROOT/s['file']).read_bytes()).hexdigest(),s['sha256'])
        result=json.loads((ROOT/'outputs/baseline_forecast.json').read_text())
        self.assertLess(result['numerical_repeat_difference_percentage_points'],.005)
        self.assertTrue(0<result['mean_probability_pct']<100)


if __name__=='__main__':
    unittest.main()
