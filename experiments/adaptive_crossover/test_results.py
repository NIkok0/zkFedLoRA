import csv
import unittest

from analyze import ROOT, check, FIELDS, archive_check
from timing import summarize


class TestResults(unittest.TestCase):
    def test_grid(self):
        with (ROOT/'pairs.csv').open() as f:
            rows = [r[:len(FIELDS)] for r in list(csv.reader(f))[1:]]
        pairs, cross = check(rows)
        self.assertEqual((len(pairs), len(cross)), (69, 18))
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                check(bad)
        rows[0][6] = 'unknown'
        with self.assertRaises(ValueError):
            check(rows)

    def test_timing(self):
        with (ROOT/'timing.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(summarize(rows)), 4)
        rows[0]['sse'] = '0'
        with self.assertRaises(ValueError):
            summarize(rows)

    def test_archive(self):
        archive_check()
