from pathlib import Path
import tempfile
import unittest

from brain.tokenizer import BPETokenizer


class TokenizerTests(unittest.TestCase):
    def test_train_round_trip_and_special_tokens(self) -> None:
        text = "hello hello <|assistant|> KAIN"
        tokenizer = BPETokenizer.train(text, 280)
        encoded = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(encoded), text)
        self.assertIn(tokenizer.special_to_id["<|assistant|>"], encoded)

    def test_save_and_load(self) -> None:
        tokenizer = BPETokenizer.train("tiny test tiny", 270)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tokenizer.save(path)
            loaded = BPETokenizer.load(path)
            self.assertEqual(loaded.decode(loaded.encode("tiny test")), "tiny test")


if __name__ == "__main__":
    unittest.main()
