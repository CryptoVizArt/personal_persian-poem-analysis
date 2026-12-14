import unittest
from src.explain_anomaly import variants
class TestVariants(unittest.TestCase):
    def test_deletions(self):
        x=list(variants(["از دل","به جان"]))
        self.assertEqual(len(x),7)
        self.assertEqual(x[1],("hemistich",0,None,["به جان"]))
        self.assertEqual(x[2],("word",0,0,["دل","به جان"]))
