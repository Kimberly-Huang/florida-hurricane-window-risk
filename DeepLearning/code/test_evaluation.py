"""Checks for cluster resampling and paired error comparisons."""
import unittest
import numpy as np
import pandas as pd
from evaluate import bootstrap_mae


class BootstrapChecks(unittest.TestCase):
    def test_paired_difference_preserves_identical_forecasts(self):
        d = pd.DataFrame(dict(storm_id=['a','a','b','c'], dvs24=[0,2,4,8],
                              first=[1,1,3,7], second=[1,1,3,7]))
        boot = bootstrap_mae(d, ['first', 'second'], 100, 9)
        np.testing.assert_array_equal(boot[:,0], boot[:,1])
        np.testing.assert_array_equal(boot[:,0], np.ones(100))

    def test_whole_groups_have_case_weighted_errors(self):
        d = pd.DataFrame(dict(storm_id=['a','a','b'], dvs24=[0,0,0], forecast=[1,1,10]))
        boot = bootstrap_mae(d, ['forecast'], 100, 9).ravel()
        self.assertEqual(set(boot), {1., 4., 10.})
        np.testing.assert_array_equal(boot, bootstrap_mae(d, ['forecast'], 100, 9).ravel())


if __name__ == '__main__':
    unittest.main()
