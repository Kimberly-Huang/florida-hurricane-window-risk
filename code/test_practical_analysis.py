"""Meaningful checks for the validation-only review rule and workload counts."""
import unittest
import numpy as np
from practical_analysis import choose_threshold, screening


class ScreeningChecks(unittest.TestCase):
    def test_highest_threshold_meeting_recall(self):
        y=np.array([35,40,10,0]); pred=np.array([10,20,30,0])
        self.assertEqual(choose_threshold(y,pred,.8),10.)
        self.assertEqual(choose_threshold(y,pred,.5),20.)
        row=screening(y,pred,10.)
        self.assertEqual((row['true_positives'],row['false_positives'],row['false_negatives']),(2,1,0))
        self.assertEqual(row['review_fraction'],.75)

    def test_missing_positives_cannot_select_threshold(self):
        with self.assertRaises(ValueError):
            choose_threshold([0,10],[5,10])

    def test_event_and_review_boundaries_include_equality(self):
        row=screening([30,29.9],[10,9.9],10)
        self.assertEqual(row['ri_cases'],1)
        self.assertEqual(row['reviews'],1)
        self.assertEqual(row['recall'],1.)


if __name__=='__main__':
    unittest.main()
