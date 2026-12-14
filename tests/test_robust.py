import unittest
from src.robust import families, feature_map
class TestRobust(unittest.TestCase):
    def test_shared_line(self):
        rows=[{"lines":["abc","def","ghi","jkl"]},{"lines":["abc","mno","pqr","stu"]},{"lines":["xxx","yyy","zzz","www"]}]
        g=families(rows)
        self.assertEqual(g[0],g[1])
        self.assertNotEqual(g[0],g[2])
    def test_proxy(self):
        d=feature_map({"lines":["از تو","به من","در ما","با او"],"metre":None},"prosody_proxy")
        self.assertEqual(d["metre:missing"],1)
