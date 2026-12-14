import unittest
from src.acquire import normalize, records

class TestCorpus(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("كِتاب، يار"), "کتاب یار")
    def test_record(self):
        p={"Id":1,"CatId":2,"FullUrl":"/test/sh1","Verses":[{"Position":"Right","VOrder":1,"Text":"کتاب دوست","CoupletIndex":0},{"Position":"Left","VOrder":2,"Text":"روز نو","CoupletIndex":0},{"Position":"Prose","VOrder":3,"Text":"skip"}]}
        rows=list(records(p,"test","a"*40))
        self.assertEqual(len(rows),2)
        self.assertEqual(rows[0]["tokens"][1]["id"],"ganjoor:1:1:2")
        self.assertEqual(rows[0]["attribution_status"],"unreviewed")

if __name__=="__main__":
    unittest.main()
