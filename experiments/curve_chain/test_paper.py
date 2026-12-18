"""Negative controls for the paper entry point, without training or key setup."""
import tempfile
import unittest
from pathlib import Path

from paper import check_model, restore


class PaperTests(unittest.TestCase):
    def test_digest_checked_before_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / 'tampered.zip'
            archive.write_bytes(b'damaged')
            output = Path(tmp) / 'out'
            with self.assertRaisesRegex(ValueError, 'archive digest mismatch'):
                restore(archive, '0' * 64, output)
            self.assertFalse(output.exists())

    def test_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / 'tiny-stories-1m'
            model.mkdir()
            (model / 'pytorch_model.bin').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, 'input mismatch'):
                check_model(Path(tmp))
