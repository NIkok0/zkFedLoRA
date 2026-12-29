"""Synthetic fixtures only. No model, training, prover or persistent output."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import baseline as b
from factor_tables import outcome, report


def adapter(left, right, rank=8):
    return b.adapter_from_json({"a": [right]+[0]*(64*rank-1), "b": [left]+[0]*(64*rank-1)}, rank=rank)


def measured(xs, rank=8):
    metric = (1 << 48, np.zeros((8, 64), dtype=np.int64))
    return b.score(xs, rank, sum(map(b.integer, xs)), metric)


class FactorTests(unittest.TestCase):
    def test_opposite_factors(self):
        q = 1 << 16
        mean, z = measured([adapter(q, q), adapter(-q, -q)]*2)
        self.assertEqual(b.integer(mean)[0, 0], 0)
        self.assertEqual((z["p"], z["a"], outcome([z])), (1., 1., "both_exceeded"))
        self.assertEqual(z["pre_round"]["p"], 1.)

    def test_q16_ties_and_active_rank(self):
        for value, rounded in [(1, 1), (-1, 0)]:
            candidate, z = measured([adapter(65536, value, 9), adapter(65536, 0, 9)]*2, 9)
            self.assertEqual(candidate.a.rows[0][0], rounded)
            self.assertEqual(candidate.b.shape, (64, 9))
            self.assertEqual(z["pre_round"]["p"], 0)
            self.assertEqual(z["p"], 2**-17)
        with self.assertRaises(ValueError):
            measured([adapter(1, 2), adapter(1, 2, 9)])

    def test_signed_covariance_and_nonspherical_metric(self):
        xs = [adapter(i*151, -i*31) for i in range(11)]
        x = np.zeros((8, 64), dtype=np.int64)
        x[0, 0] = 1 << 24
        _, z = b.score(xs, 8, sum(map(b.integer, xs)), (0, x))
        expected = 151*31*10 / 2**32  # variance of 0..10
        self.assertEqual(z["pre_round"]["p"], expected)
        self.assertEqual(z["a"], 8*expected)

    def test_split_violations(self):
        def layer(p, a):
            return dict(pass_p=p, pass_a=a)
        self.assertEqual(outcome([layer(True, True)]), "passed")
        self.assertEqual(outcome([layer(True, False)]), "a_exceeded")
        self.assertEqual(outcome([layer(False, True)]), "p_exceeded")
        self.assertEqual(outcome([layer(True, False), layer(False, True)]), "both_exceeded")

    def test_failed_mean_still_evaluated_and_never_advances_state(self):
        q = 65536
        updates = [adapter(q, q), adapter(-q, -q)]*2
        clients = dict.fromkeys(b.LAYERS, updates)
        state = dict.fromkeys(b.LAYERS, updates[0])
        metric = (1 << 48, np.zeros((8, 64), np.int64))
        exact = np.zeros((64, 64))
        exact[0, 0] = 1
        options = b.candidates(exact, sum(map(b.integer, updates)), 4, metric, 8)
        original = {arm: dict(layers=dict.fromkeys(b.LAYERS, options[key][1]))
                    for arm, key in zip(b.ARMS, ("param", "act", "dual", "dual"))}
        old = dict(round=1, n=4, binding=b.sha({k: list(map(b.factors, updates)) for k in b.LAYERS}),
                   metrics=dict.fromkeys(b.LAYERS, b.sha([metric[0], metric[1].tolist()])),
                   results=original, exact_nll=3.)
        fake = SimpleNamespace(IDS=range(4), joint_terminals=lambda *a, **kw: clients,
                               product=lambda a: b.integer(a).astype(float) / 2**32,
                               hidden=lambda m, p, w, t: w["out_proj"][0, 0],
                               reference=lambda *a: (None, None, 3.),
                               effects=lambda m, change, ref: (change**2, change))
        layer = SimpleNamespace(input=SimpleNamespace(flatten=lambda *a: SimpleNamespace(numpy=lambda: None)))
        with patch.object(b, "resize"), patch.object(b, "sketch", return_value=metric):
            args = (fake, None, dict.fromkeys(b.LAYERS, layer), None, state, None, None, None)
            pending, row = b.replay_round(*args, old)
            self.assertEqual((row["kl"], row["delta"]), (1., -1.))
            self.assertEqual(outcome(row["layers"].values()), "both_exceeded")
            self.assertEqual(pending["out_proj"], options["dual"][0])
            with self.assertRaises(AssertionError):
                b.replay_round(*args, dict(old, binding="changed"))

    def test_resume_and_report(self):
        # Build a fictitious output tree in a temporary directory only.
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            records = []
            for src in b.sources():
                ranks = dict.fromkeys(b.LAYERS, 8)
                rows = []
                for old in src["rows"]:
                    layers = {k: measured([adapter(1, 1, r)]*old["n"], r)[1] for k, r in ranks.items()}
                    rows.append(dict(round=old["round"], n=old["n"], binding=old["binding"],
                                     metrics=old["metrics"], ranks=ranks, layers=layers, kl=0.,
                                     delta=0., nll=old["exact_nll"]))
                    b.checkpoint(out, src, rows)
                    self.assertEqual(b.checkpoint(out, src), rows)
                    ranks = {k: old["results"]["adaptive"]["layers"][k]["rank"] for k in b.LAYERS}
                records.append((src, rows))
            with self.assertRaises(ValueError):
                report(out, records[:-1]+[(src, rows[:1])])
            self.assertFalse((out/"rounds.csv").exists())
            report(out, records)
            def read(name):
                with (out/(name+".csv")).open() as f:
                    return list(csv.DictReader(f))
            self.assertEqual([len(read(k)) for k in ("layers", "rounds", "seeds", "paired")],
                             [480, 240, 60, 48])
            self.assertEqual([int(r["passed"]) for r in read("summary")[1:]], [42, 43, 47, 48])
            nine = [r for r in read("layers") if r["arm"] == "factor" and r["rank_in"] == "9"]
            self.assertEqual([(r["seed"], r["round"], r["layer"], r["rank_out"]) for r in nine],
                             [("33209", "2", "v_proj", "9")])
            path = out / f"factor-{src['seed']}.json"
            raw = json.loads(path.read_text())
            raw["rows"][0]["kl"] = .5
            path.write_text(json.dumps(raw))
            with self.assertRaises(AssertionError):
                b.checkpoint(out, src)


if __name__ == "__main__":
    unittest.main()
