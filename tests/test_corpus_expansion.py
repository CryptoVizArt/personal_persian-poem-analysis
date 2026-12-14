import unittest
from src.corpus_expansion import compare
class ExpansionTest(unittest.TestCase):
    def test_competing_attribution(self):
        a=dict(source="khayyam",id="1",url="a",lines=["الف","ب","ج","د"],historical="asil")
        b=dict(source="other",id="2",url="b",lines=list(reversed(a["lines"])),historical=None)
        r=compare([a],[b])
        self.assertEqual(len(r),1)
        self.assertTrue(r[0]["exact"])
        self.assertEqual(r[0]["review_status"],"unreviewed_competing_attribution")
