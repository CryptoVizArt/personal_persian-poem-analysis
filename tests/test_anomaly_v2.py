import unittest
import numpy as np
from src.anomaly_v2 import prepare,fit_vectors,percentile,adjust,split
class AnomalyV2Test(unittest.TestCase):
    def test_length_adjustment(self):
        l=np.arange(10,40);y=np.log1p(l)[:,None]*np.array([[2.,3.]])
        a,b=adjust(y,y,l,l)
        self.assertLess(np.ptp(a[:,0]),np.ptp(y[:,0]))
        self.assertTrue(np.allclose(a,b))
    def test_percentile_ties(self):
        a=percentile(np.array([[1.],[1.],[1.]]),np.array([[1.]]))
        self.assertAlmostEqual(a[0,0],.5)
    def test_group_split(self):
        rows=[dict(family=i//2,competing_source_family=i//2==3) for i in range(100)]
        for tr,ci,te in split(rows,42):
            self.assertFalse({rows[i]["family"] for i in tr+ci}&{rows[i]["family"] for i in te})
            self.assertFalse(any(rows[i]["competing_source_family"] for i in tr+ci))
            self.assertFalse(set(tr)&set(ci))
    def test_vectors(self):
        data=[prepare(["از جهان و زمان","به جهان و زمان"],"full") for _ in range(3)]
        x=fit_vectors(data)(data)
        self.assertTrue(np.allclose(np.asarray(x.multiply(x).sum(axis=1)).ravel(),1))
