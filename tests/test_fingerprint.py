import unittest
from src.fingerprint import features

class TestFingerprint(unittest.TestCase):
    def test_function_word_frequency(self):
        f=features(["از تو","به من","از ما","در او"],"function")
        self.assertAlmostEqual(f["fw:از"],.25)
        self.assertNotIn("shape:tokens",f)
    def test_char_boundaries(self):
        f=features(["اب","جد","هو","من"],"combined")
        self.assertNotIn("char2:بج",f)
        self.assertEqual(f["shape:tokens"],4)
