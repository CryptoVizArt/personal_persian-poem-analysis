import unittest
import numpy as np
from src.seven_poet_attribution import matrices
class SevenPoetTest(unittest.TestCase):
    def test_fold_local_blocks(self):
        rows=[{"a":{"x":1}},{"a":{"x":2}},{"a":{"heldout":1}}]
        x,z=matrices(rows,[0,1],[2],("a",))
        self.assertEqual(x.shape,(2,1))
        self.assertEqual(z.nnz,0)
        self.assertTrue(np.allclose(x.toarray(),1))
