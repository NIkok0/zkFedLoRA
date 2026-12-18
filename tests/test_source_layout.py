"""Protect the original module names and keep archived runs optional."""
import ast
from importlib.util import find_spec
from pathlib import Path
import unittest

import zkfedlora


class SourceLayoutTests(unittest.TestCase):
    def test_unique_public_modules(self):
        root = Path(zkfedlora.__file__).parent
        for source in root.glob("*/*.py"):
            with self.subTest(source=source):
                spec = find_spec("zkfedlora." + source.stem)
                self.assertIsNotNone(spec)
                self.assertEqual(Path(spec.origin), source)

    def test_active_modules_do_not_import_archived_experiments(self):
        root = Path(zkfedlora.__file__).parent
        archive = {p.stem for p in (root / "archive").glob("*.py")}
        for directory in map(Path, zkfedlora.__path__):
            if directory.name == "archive":
                continue
            for source in directory.glob("*.py"):
                for node in ast.walk(ast.parse(source.read_text())):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        self.assertNotIn(node.module.split(".")[-1], archive, source)
