import unittest
from analyze import read, summarize


class ScalingChecks(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(len(summarize(read([]))), 17)

    def test_mismatch(self):
        for kind, key in [('FULL', 'statement'), ('AGG', 'sse'), ('MATRIX', 'commit_us'),
                          ('MASK', 'elements'), ('FULL', 'bytes'), ('CROSS', 'dense')]:
            with self.subTest(kind=kind, key=key):
                data = read([])
                data[kind][0][key] = 'changed' if key == 'statement' else 1
                with self.assertRaises(ValueError):
                    summarize(data)

    def test_missing(self):
        for kind in read([]):
            data = read([])
            data[kind].pop()
            with self.assertRaises(ValueError):
                summarize(data)
