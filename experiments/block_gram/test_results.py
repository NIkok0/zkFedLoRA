import csv
import unittest
from analyze import ROOT, validate, summarize


class Results(unittest.TestCase):
    def test_archive(self):
        with (ROOT/'archive.csv').open() as f:
            got=list(csv.DictReader(f))
        with (ROOT.parent/'adaptive_crossover'/'archive.csv').open() as f:
            expected=list(csv.DictReader(f))
        self.assertEqual(len(got),16)
        for row in expected:
            row['mode']='block-gram:8'
        self.assertEqual(got, expected)

    def test_trials(self):
        with (ROOT/'trials.csv').open() as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(list(summarize(rows))),8)
        for field in ('seed','mode','sse','domain','proof_bytes','peak_kib','constraints'):
            with self.assertRaises(ValueError):
                validate([{**rows[0],field:'0'},*rows[1:]])
        with self.assertRaises(ValueError):
            validate(rows[:-1])
