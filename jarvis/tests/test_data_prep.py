from pathlib import Path
import tempfile
import unittest

from training.prepare_data import prepare
from brain.tokenizer import BPETokenizer


class DataPrepTests(unittest.TestCase):
    def test_reuses_tokenizer_when_new_training_material_is_added(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "raw", root / "processed"
            source.mkdir()
            (source / "sample.txt").write_text("A small readable sample about a green tree. " * 10, encoding="utf-8")
            prepare(source, output, vocab_size=300, val_fraction=0.1)
            first = BPETokenizer.load(output / "tokenizer.json")
            (source / "sample.txt").write_text("A second sample about a blue river. " * 10, encoding="utf-8")
            prepare(source, output, vocab_size=400, val_fraction=0.1)
            second = BPETokenizer.load(output / "tokenizer.json")
            self.assertEqual(first.vocab_size, second.vocab_size)
            self.assertTrue((output / "train.bin").exists())
            self.assertTrue((output / "val.bin").exists())
            fixed = (output / "fixed_val.bin").read_bytes()
            (source / "sample.txt").write_text("A third sample about a yellow bird. " * 10, encoding="utf-8")
            prepare(source, output, vocab_size=400, val_fraction=0.1)
            self.assertEqual((output / "fixed_val.bin").read_bytes(), fixed)


if __name__ == "__main__":
    unittest.main()
