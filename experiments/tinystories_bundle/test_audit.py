import struct
import unittest

from audit import HERE, paired, parse, project, read, summarize


class Audit(unittest.TestCase):
    def test_frame(self):
        for rank, matrix, rel, lengths in [
            (4, 17644, 10692, [772, 772, 708, 708, 516, 516, 772, 708, 708, 772]),
            (5, 18860, 11524, [772]*4 + [580]*2 + [772]*4),
            (8, 18860, 11524, [772]*4 + [580]*2 + [772]*4),
        ]:
            b = bytearray(16844 + matrix + 164)
            b[:4] = b"ZTL4"
            struct.pack_into(">II", b, 16836, matrix, 164)
            b[16844:16848] = b"ZMG1"
            offset = 16844 + rel
            for length in lengths:
                b[offset:offset+4] = b"ZHO1"
                offset += length
            self.assertEqual(sum(parse(b, rank).values()), len(b))
            for bad in (b[:-1], b+b"x", b[:5]):
                self.assertRaises(ValueError, parse, bad, rank)
            for j in (0, 16839, 16843, 16844, 16844+rel, offset-772):
                bad = b.copy()
                bad[j] ^= 1
                self.assertRaises(ValueError, parse, bad, rank)

    def test_accounting(self):
        rows = read(HERE / "components.csv")
        self.assertEqual(len(rows), 32)
        for c, p in zip(rows, read(HERE.parent / "tinystories_protocol_cost/payloads.csv"), strict=True):
            self.assertEqual([c[k] for k in ("mode", "round", "layer", "rank")],
                             [p[k] for k in ("mode", "round", "layer", "r")])
            self.assertEqual(int(c["count"]), 8)
            self.assertEqual(sum(map(int, list(c.values())[5:])), int(p["bundles"]))

    def test_trials(self):
        self.assertEqual(len(read(HERE / "trials.csv")), 54)
        medians = summarize()
        for file, rows in (("paired.csv", paired()), ("medians.csv", medians), ("projection.csv", project(medians))):
            self.assertEqual(read(HERE / file), [{k: str(v) for k, v in r.items()} for r in rows])


if __name__ == "__main__":
    unittest.main()
