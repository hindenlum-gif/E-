import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai369.tokenizer import ByteTokenizer, pretokenize, train_bpe  # noqa: E402

CORPUS = [
    "Hello world. Hello 369AI world! The quick brown fox jumps over the lazy dog.",
    "369AI runs in the browser. 369AI is small. Small models are useful models.",
    "What is 137 * 29? <tool_call>{\"expression\": \"137*29\"}</tool_call>",
] * 30


class TestPretokenize(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(pretokenize("Hello world, 369AI!"),
                         ["Hello", " world", ",", " 369", "AI", "!"])

    def test_digits_chunked_by_three(self):
        self.assertEqual(pretokenize("1234567"), ["123", "456", "7"])

    def test_whitespace_runs_kept(self):
        parts = pretokenize("a  b\tc\n")
        self.assertEqual("".join(parts), "a  b\tc\n")


class TestByteTokenizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = train_bpe(CORPUS, vocab_size=512, min_pair_count=2)

    def test_roundtrip(self):
        for text in [
            "Hello world!",
            "नमस्ते दुनिया! यह एक परीक्षा है।",
            "Emoji 😀 and code: def f(x): return x + 1",
            "<|system|>\nYou are 369AI.<|endoftext|>\n<|user|>\nHi<|endoftext|>\n<|assistant|>\n",
            "",
            "   trailing spaces   ",
        ]:
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_special_ids_stable(self):
        ids = self.tok.encode("<|endoftext|>")
        self.assertEqual(ids, [256])
        self.assertEqual(self.tok.encode("<|user|>"), [258])
        self.assertEqual(self.tok.eos_token_id, 256)
        self.assertEqual(self.tok.pad_token_id, 264)

    def test_ids_in_vocab(self):
        for text in CORPUS[:3]:
            for i in self.tok.encode(text):
                self.assertTrue(0 <= i < self.tok.vocab_size)

    def test_save_load_roundtrip(self, tmp_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "tokenizer.json"
            self.tok.save(path)
            loaded = ByteTokenizer.load(path)
            self.assertEqual(loaded.vocab_size, self.tok.vocab_size)
            self.assertEqual(loaded.merges, self.tok.merges)
            text = "Hello 369AI world!"
            self.assertEqual(loaded.encode(text), self.tok.encode(text))

    def test_fresh_tokenizer_is_byte_level(self):
        tok = ByteTokenizer.fresh()
        self.assertEqual(tok.vocab_size, 256 + 9)
        self.assertEqual(tok.decode(tok.encode("héllo")), "héllo")


if __name__ == "__main__":
    unittest.main()
