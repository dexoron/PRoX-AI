import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import chat
from tools import calc, wiki


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        for expression, expected in (
            ("(12 + 8) * 3", 60), ("2**10", 1024), ("-3 + +5", 2),
            ("7 / 2", 3.5), ("7 // 2", 3), ("7 % 2", 1),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(calc.calculate(expression)["value"], expected)

    def test_invalid_expressions(self):
        for expression in (
            "1/0", "True", "open('test')", "2**101", "1e101", "1e309",
            "(-1)**0.5", "1+" * 151, "-" * 34 + "1", " ",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(RuntimeError):
                    calc.calculate(expression)


class FakeTokenizer:
    def decode(self, tokens):
        return "".join(tokens)


class FakeModel:
    cfg = SimpleNamespace(max_seq_len=8192)

    def __init__(self, replies):
        self.replies = iter(replies)

    def stream(self, *args, **kwargs):
        yield from next(self.replies)


def args(max_calls=2):
    return SimpleNamespace(
        max_tool_calls=max_calls, max_new_tokens=128, temperature=0.15,
        top_k=50, top_p=0.9, repetition_penalty=1.12,
        lang="en", wiki_sentences=6, wiki_max_chars=1800,
    )


class ChatToolTests(unittest.TestCase):
    device = SimpleNamespace(type="cpu")

    def test_manual_calc(self):
        history = []
        output = io.StringIO()
        with redirect_stdout(output):
            chat._manual_calc("2+3", history)
            chat._manual_calc("1/0", history)
        self.assertIn("2+3 = 5", output.getvalue())
        self.assertIn("Calculation failed:", output.getvalue())
        self.assertEqual(history[1]["content"], "2+3 = 5")

    def test_stream_hides_tool_tags(self):
        for name, call, query in (
            ("calc", "<calc>2+3</calc>", "2+3"),
            ("wiki", "<wiki>Earth</wiki>", "Earth"),
        ):
            with self.subTest(name=name), redirect_stdout(io.StringIO()) as output:
                reply, found = chat.stream_reply(
                    FakeModel([call + " ignored"]), FakeTokenizer(), [], args(),
                    (), self.device, prefix="AI: ", enabled_tools=("wiki", "calc"),
                )
                self.assertEqual(found, (name, query))
                self.assertEqual(reply, call)
                self.assertEqual(output.getvalue(), "")

    def test_disabled_calculator_does_not_execute(self):
        with redirect_stdout(io.StringIO()):
            _, found = chat.stream_reply(
                FakeModel(["<calc>2+3</calc>"]), FakeTokenizer(), [], args(),
                (), self.device, enabled_tools=("wiki",),
            )
        self.assertIsNone(found)

    def test_mixed_turn_preserves_results_and_limits_calls(self):
        history = []
        model = FakeModel(["<wiki>Earth</wiki>", "<calc>2+3</calc>", "The result is 5."])
        article = {"title": "Earth", "url": "https://example.com", "result": wiki.format_wiki_result("Earth", "A planet.")}
        prompts = []

        def capture_prompt(tok, messages, budget):
            prompts.append([m.copy() for m in messages])
            return []

        with patch.object(chat, "build_prompt", side_effect=capture_prompt), \
             patch.object(wiki, "search_wikipedia", return_value=article) as search, \
             redirect_stdout(io.StringIO()):
            reply = chat.run_turn(
                model, FakeTokenizer(), history, args(), self.device, "PRoX-AI",
                chat._system_prompt("PRoX-AI", True, True), "Question",
                use_wiki=True, use_calc=True,
            )
        search.assert_called_once()
        self.assertEqual(reply, "The result is 5.")
        self.assertIn({"role": "user", "content": article["result"]}, prompts[-1])
        self.assertIn({"role": "user", "content": calc.format_calc_result("2+3", 5)}, prompts[-1])

    def test_limit_prevents_second_execution(self):
        model = FakeModel(["<calc>2+3</calc>", "<calc>3+4</calc>"])
        with patch.object(chat, "build_prompt", return_value=[]), \
             patch.object(calc, "calculate", wraps=calc.calculate) as calculate, \
             redirect_stdout(io.StringIO()):
            chat.run_turn(model, FakeTokenizer(), [], args(1), self.device, "PRoX-AI",
                          None, "Question", use_calc=True)
        calculate.assert_called_once_with("2+3")

    def test_calc_error_is_returned_to_model(self):
        history = []
        with patch.object(chat, "build_prompt", return_value=[]), redirect_stdout(io.StringIO()):
            chat.run_turn(FakeModel(["<calc>1/0</calc>", "Cannot divide by zero."]),
                          FakeTokenizer(), history, args(), self.device, "PRoX-AI",
                          None, "Question", use_calc=True)
        self.assertIn("Calculation failed:", history[2]["content"])
        self.assertTrue(history[2]["content"].startswith(calc.CALC_RESULT_OPEN))

    def test_system_prompt_and_history(self):
        prompt = chat._system_prompt("PRoX-AI", True, True)
        self.assertIn("<wiki>", prompt)
        self.assertIn("<calc>", prompt)
        self.assertEqual(chat._system_prompt("PRoX-AI", True, False), wiki.wiki_system("PRoX-AI"))
        history = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "<calc>1+2</calc>"},
            {"role": "user", "content": calc.format_calc_result("1+2", 3)},
            {"role": "assistant", "content": "3"},
        ]
        self.assertEqual(chat._strip_old_tool_results(history), [history[0], history[-1]])


if __name__ == "__main__":
    unittest.main()
