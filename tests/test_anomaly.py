import unittest
import numpy as np
from src.anomaly import percentile
class TestAnomaly(unittest.TestCase):
    def test_percentile(self):
        np.testing.assert_allclose(percentile([1,2,2,3],[0,2,4]),[0,.5,1])
    def test_monotonic(self):
        self.assertTrue(np.all(np.diff(percentile([1,2,3],[0,1,2,3,4]))>=0))
