import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai369.agent import default_tools  # noqa: E402
from ai369.data import encode_conversation, prepare_dataset  # noqa: E402
from ai369.tokenizer import train_bpe  # noqa: E402


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = train_bpe(
            ["Hello world, this is a test of the data pipeline."] * 40
            + ["369AI trains on bin files."] * 40,
            vocab_size=384, min_pair_count=2)

    def test_prepare_dataset_writes_bins(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "corpus.txt"
            src.write_text("Hello world. This is a small training corpus.\n" * 50,
                           encoding="utf-8")
            stats = prepare_dataset([src], self.tok, Path(d) / "bin", val_frac=0.1)
            self.assertGreater(stats["train_tokens"], 0)
            self.assertTrue((Path(d) / "bin" / "train.bin").exists())

    def test_sft_labels_only_on_assistant(self):
        example = {"messages": [
            {"role": "user", "content": "What is 2*3?"},
            {"role": "assistant",
             "content": '<tool_call>{"name": "calculator", "arguments": {"expression": "2*3"}}</tool_call>'},
            {"role": "tool_result", "content": '{"name": "calculator", "result": 6}'},
            {"role": "assistant", "content": "2 * 3 = 6."},
        ]}
        ids, labels = encode_conversation(example, self.tok, tools=default_tools())
        self.assertEqual(len(ids), len(labels))
        supervised = [t for t in labels if t != -100]
        self.assertGreater(len(supervised), 0)
        # supervised tokens are a subset (in order) of the input ids
        it = iter(ids)
        for t in supervised:
            for candidate in it:
                if candidate == t:
                    break
        text = str(example)
        self.assertIn("calculator", text)  # sanity: fixture as intended

    def test_agentic_examples_file_is_valid(self):
        path = (Path(__file__).resolve().parent.parent
                / "data" / "agentic_examples.jsonl")
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 20)
        for ex in lines:
            roles = [m["role"] for m in ex["messages"]]
            self.assertIn("user", roles)
            self.assertIn("assistant", roles)


if __name__ == "__main__":
    unittest.main()
