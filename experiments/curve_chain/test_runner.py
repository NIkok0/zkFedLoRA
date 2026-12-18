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
