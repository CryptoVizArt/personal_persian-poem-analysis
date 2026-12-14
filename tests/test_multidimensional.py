import unittest
from src.multidimensional import blocks,BLOCKS,vector
class TestBlocks(unittest.TestCase):
    def test_blocks(self):
        b=blocks({"lines":["از دل","به جان","در دل","و جان"],"metre":"test"})
        self.assertEqual(set(b),set(BLOCKS))
        self.assertEqual(b["metre_metadata"],{"metre:test":1.0})
        self.assertTrue(all(k.startswith("grammar_proxy:") for k in vector(b,("grammar_proxy",))))
        self.assertAlmostEqual(sum(b["character"].values()),1.0)
