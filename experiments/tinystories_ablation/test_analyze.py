import csv
import unittest

from analyze import HERE, analyze, read, validate


class AblationTest(unittest.TestCase):
    def test_tables(self):
        summary, paired = analyze(read(HERE/"trials.csv"))
        for name, rows in (("summary", summary), ("paired", paired)):
            with (HERE/(name+".csv")).open() as f:
                self.assertEqual(list(csv.DictReader(f)), [{k:str(v) for k,v in r.items()} for r in rows])

    def test_bad_records(self):
        for key, value in (("statement_sha256", "ff"*32), ("client", 13), ("step", 1),
                           ("position", 3), ("bundle_bytes", 0), ("prove_us", 1), ("mode", "fold")):
            with self.subTest(key=key):
                rows = read(HERE/"trials.csv")
                rows[0][key] = value
                self.assertRaises(ValueError, validate, rows)
        self.assertRaises(ValueError, validate, read(HERE/"trials.csv")[:-1])


if __name__ == "__main__":
    unittest.main()
