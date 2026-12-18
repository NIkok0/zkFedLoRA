"""Offline checks for the shared runner, without training or Go compilation."""
import subprocess
import tempfile
import unittest
from pathlib import Path

RUNNER = Path(__file__).resolve().parents[1] / "run.sh"


class RunnerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args):
        return subprocess.run(["bash", RUNNER, *args], cwd=self.root,
                              capture_output=True, text=True)

    def test_profiles(self):
        profiles = self.cli("list").stdout.splitlines()
        self.assertEqual(len(set(profiles)), 15)
        for profile in profiles:
            self.assertTrue((RUNNER.parent / "curve_chain" / f"{profile}_summary.py").is_file())
        self.assertEqual(self.cli("run", "../range", ".", "out").returncode, 2)
        self.assertFalse((self.root / "out").exists())

    def test_no_overwrite(self):
        self.assertNotEqual(self.cli("run", "range", ".", ".").returncode, 0)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_wrong_pin_stops_before_build(self):
        (self.root / "key3.vk").touch()
        for case in ("2222", "2444", "4444", "222224444444"):
            for index in range(3):
                for ext in ("proof", "bin"):
                    (self.root / f"{case}_{index}.{ext}").touch()
        result = self.cli("verify", "range", ".", "0" * 64)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("header/key mismatch", result.stderr)

    def test_solver_has_no_outer_proof(self):
        self.assertEqual(self.cli("verify", "recursion", ".", "0" * 64).returncode, 2)

    def test_groups_partition_profiles(self):
        groups = [self.cli("list", group).stdout.splitlines()
                  for group in ("core", "history", "diagnostic")]
        self.assertCountEqual(sum(groups, []), self.cli("list").stdout.splitlines())
        self.assertIn("msm", groups[0])
        self.assertEqual(groups[2], ["recursion"])
        self.assertEqual(self.cli("list", "unknown").returncode, 2)

    def test_metrics_reject_ambiguous_inputs(self):
        for args in [("range", ".", "range", "."), ("msm", ".", "route"), ("../range", ".")]:
            result = self.cli("metrics", *args)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")

    def test_diagnostics_do_not_claim_timings(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from report import metrics

        stream = StringIO()
        with redirect_stdout(stream):
            metrics([("recursion", {"shapes": {0: {"constraints": 40, "fft": 64}}, "reuse": {}})])
        self.assertEqual(stream.getvalue().splitlines()[1], "recursion,shapes-0,40,64,,,,")
