import unittest
import numpy as np

from annotated_clicks import auc_pair, frame_levels, paired_frames


class Matching(unittest.TestCase):
    def test_matching_handles_collisions_and_guard(self):
        levels = np.array([0, -10, -9, -30, -30, -11, -9.2, -50])
        self.assertEqual(paired_frames(levels, [0,1,1,2,7], {0,1,2,7}), [(1,6),(2,5)])

    def test_edges_ties(self):
        x = np.ones((221,1),dtype=float)
        levels = frame_levels(x,1000,.1)
        self.assertEqual(len(levels),2)
        self.assertTrue(np.allclose(levels,0))
        self.assertEqual(auc_pair(np.array([1.,0.,-1.])),.5)
