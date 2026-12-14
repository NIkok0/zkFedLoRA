import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import collect


class AccountingTest(unittest.TestCase):
    def test_records(self):
        rounds, totals = collect.collect(collect.HERE)
        self.assertEqual(len(rounds), 8)
        self.assertEqual(sum(r["transcript"] for r in rounds), totals[-1]["compact"])

    def test_mutations(self):
        records = {name: collect.read(collect.HERE/name) for name in
                   ("zk.csv", "steps.csv", "payloads.csv", "controls.csv")}
        original = collect.read
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def load(path):
                return records[path.name] if path.parent == folder else original(path)
            with patch.object(collect, "read", load):
                for name, index, key, bad in [
                    ("zk.csv", 6, "heldout_nll", "0"),
                    ("steps.csv", 97, "proof_bytes", "1"),
                    ("payloads.csv", 8, "parent", "stale"),
                    ("payloads.csv", 5, "initial", "stale"),
                    ("payloads.csv", 3, "transcript", "1"),
                    ("controls.csv", 1, "rejected", "0"),
                ]:
                    with self.subTest(key=key):
                        row = records[name][index]
                        prev, row[key] = row[key], bad
                        with self.assertRaises(ValueError):
                            collect.collect(folder)
                        row[key] = prev


if __name__ == "__main__":
    unittest.main()
