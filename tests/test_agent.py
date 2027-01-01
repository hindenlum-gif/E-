import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai369.agent import (  # noqa: E402
    AgentLoop, format_messages, format_tool_call, parse_tool_call,
    safe_calculator,
)


class TestCalculator(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(safe_calculator("137*29"), 3973)
        self.assertEqual(safe_calculator("2 + 3 * (4 - 1)"), 11)
        self.assertEqual(safe_calculator("sqrt(144)"), 12)
        self.assertEqual(safe_calculator("-5 // 2"), -3)
        self.assertEqual(safe_calculator("10 % 3"), 1)

    def test_rejects_code(self):
        for bad in ["__import__('os')", "x + 1", "().__class__", "[1,2][0]",
                    "open('/etc/passwd')", "1; 2"]:
            with self.assertRaises(Exception, msg=bad):
                safe_calculator(bad)


class TestParseToolCall(unittest.TestCase):
    def test_parses(self):
        text = 'blah <tool_call>{"name": "calculator", "arguments": {"expression": "2*3"}}</tool_call> tail'
        self.assertEqual(parse_tool_call(text), ("calculator", {"expression": "2*3"}))

    def test_no_call(self):
        self.assertIsNone(parse_tool_call("just an answer, no tools"))
        self.assertIsNone(parse_tool_call("<tool_call>not json</tool_call>"))
        self.assertIsNone(parse_tool_call(""))

    def test_format_roundtrip(self):
        s = format_tool_call("calculator", {"expression": "9*9"})
        self.assertEqual(parse_tool_call(s), ("calculator", {"expression": "9*9"}))


class TestFormatMessages(unittest.TestCase):
    def test_generation_prompt_ends_at_assistant_marker(self):
        # Regression test: a trailing "\n" after <|assistant|> is an unseen
        # BPE boundary (newline merges with the reply's first word in
        # training data) and makes the model emit a new user turn.
        prompt = format_messages(
            [{"role": "user", "content": "Hello?"}], add_generation_prompt=True)
        self.assertTrue(prompt.endswith("<|assistant|>"))
        self.assertIn("<|user|>\nHello?<|endoftext|>\n", prompt)


class TestAgentLoop(unittest.TestCase):
    def test_tool_then_answer(self):
        scripted = iter([
            format_tool_call("calculator", {"expression": "137*29"}),
            "137 * 29 = 3973.",
        ])
        seen_prompts = []

        def fake_generate(prompt, max_new_tokens):
            seen_prompts.append(prompt)
            return next(scripted)

        result = AgentLoop(fake_generate).run("What is 137 * 29?")
        self.assertEqual(result.final_text, "137 * 29 = 3973.")
        self.assertEqual(len(result.tool_calls), 1)
        self.assertEqual(result.tool_calls[0]["result"], 3973)
        self.assertIn("<|tool_result|>", seen_prompts[1])
        self.assertIn("3973", seen_prompts[1])

    def test_unknown_tool_becomes_error_result_not_crash(self):
        scripted = iter([
            format_tool_call("no_such_tool", {}),
            "Sorry, I cannot use that tool.",
        ])
        result = AgentLoop(lambda p, m: next(scripted)).run("hi")
        self.assertIn("error", result.tool_calls[0]["result"])
        self.assertEqual(result.final_text, "Sorry, I cannot use that tool.")

    def test_direct_answer_no_tools(self):
        result = AgentLoop(lambda p, m: "Paris.").run("Capital of France?")
        self.assertEqual(result.final_text, "Paris.")
        self.assertEqual(result.tool_calls, [])


if __name__ == "__main__":
    unittest.main()
