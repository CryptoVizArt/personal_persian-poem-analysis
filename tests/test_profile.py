import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from src.profile import profile

class TestProfile(unittest.TestCase):
    def test_counts_and_boundaries(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for i,(pos,line) in enumerate([("Right","a b"),("Left","c d"),("Right","a b"),("Left","c d")],1):
                rows.append(dict(poem_id="p",verse_order=i,position=pos,text_normalized=line,tokens=[{"text":w} for w in line.split()]))
            for name in ["a","b"]:
                (root/(name+".jsonl")).write_text("\n".join(json.dumps(r) for r in rows))
            r=profile(root,root/"out")
            self.assertEqual(r["corpora"]["a"]["tokens"],8)
            self.assertEqual(r["corpora"]["a"]["distinct_tokens"],4)
            self.assertEqual(r["corpora"]["a"]["four_line_paired_candidates"],1)
            self.assertNotIn("b c",dict(r["corpora"]["a"]["top_bigrams"]))
            self.assertEqual(len(r["cross_collection_exact_record_matches"]),1)
            self.assertEqual(r["pairwise_vocabulary"]["a__b"]["jaccard"],1)
