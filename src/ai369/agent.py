"""Agentic scaffolding for 369AI.

A 10M-parameter model will not magically be an autonomous agent --
but it *can* be trained to follow a strict, machine-parseable tool
protocol, and then a small host program (this file) does the loop:
generate -> parse tool call -> execute tool -> feed result back ->
generate ...  That division of labour is how tiny models become
useful agents: the model learns *format, selection and planning*;
deterministic tools do the arithmetic, lookups and file work.

Chat / tool format (one event per line block, ``<|endoftext|>``
terminated)::

    <|system|>
    You are 369AI, a small helpful assistant. ... tools offered ...
    <|endoftext|>
    <|user|>
    What is 137 * 29?
    <|endoftext|>
    <|assistant|>
    <tool_call>{"name": "calculator", "arguments": {"expression": "137*29"}}</tool_call>
    <|endoftext|>
    <|tool_result|>
    {"name": "calculator", "result": 3973}
    <|endoftext|>
    <|assistant|>
    137 * 29 = 3973.
    <|endoftext|>

``<tool_call>`` / ``</tool_call>`` are ordinary text (the model
generates the spelling); the role markers are special tokens.
Training examples in ``data/agentic_examples.jsonl`` teach exactly
this format; SFT code in ``scripts/train_sft.py`` trains on them
with loss only on assistant turns.
"""
from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

SYSTEM_PROMPT = (
    "You are 369AI, a small helpful assistant. "
    "Answer concisely and correctly. "
    "When a tool would help, emit exactly one tool call as "
    '<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call> '
    "and nothing else in that turn. "
    "Use tool results you are given; do not invent their contents."
)

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON-schema-ish: {"type": "object", "properties": {...}, "required": [...]}
    func: Callable[..., object]

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description,
                "parameters": self.parameters}

    def run(self, arguments: dict):
        return self.func(**(arguments or {}))


# -- safe calculator (AST walker, never eval) -------------------------------
_ALLOWED_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
                ast.USub, ast.UAdd)
_ALLOWED_FUNCS = {"sqrt": math.sqrt, "abs": abs, "min": min, "max": max, "round": round}


def _eval_node(node):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_OPS):
        left, right = _eval_node(node.left), _eval_node(node.right)
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
               ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
               ast.Pow: lambda a, b: a ** b, ast.USub: lambda a, b: -a, ast.UAdd: lambda a, b: +a}
        return ops[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return _eval_node(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
            and node.func.id in _ALLOWED_FUNCS and not node.keywords:
        return _ALLOWED_FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    raise ValueError("unsupported expression")


def safe_calculator(expression: str):
    """Evaluate an arithmetic expression without ``eval``.

    Supports + - * / // % **, parentheses, decimals, unary signs and
    sqrt/abs/min/max/round.  Names, attribute access, indexing and
    everything else are rejected.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if len(expression) > 500:
        raise ValueError("expression too long")
    tree = ast.parse(expression, mode="eval")
    result = _eval_node(tree)
    if isinstance(result, float) and result.is_integer() and abs(result) < 1e15:
        result = int(result)
    return result


def default_tools() -> dict[str, Tool]:
    """The starter toolbelt shipped with 369AI."""
    tools = [
        Tool(
            "calculator",
            "Evaluate an arithmetic expression. Use this for any calculation.",
            {"type": "object",
             "properties": {"expression": {"type": "string"}},
             "required": ["expression"]},
            safe_calculator,
        ),
        Tool(
            "current_datetime",
            "Return the current UTC date and time in ISO 8601 format.",
            {"type": "object", "properties": {}, "required": []},
            lambda: datetime.now(timezone.utc).isoformat(),
        ),
        Tool(
            "word_count",
            "Count words, characters and lines in a piece of text.",
            {"type": "object",
             "properties": {"text": {"type": "string"}},
             "required": ["text"]},
            lambda text: {"words": len(text.split()), "characters": len(text),
                          "lines": text.count("\n") + (1 if text else 0)},
        ),
    ]
    return {t.name: t for t in tools}


def render_system_prompt(tools: dict[str, Tool] | None = None) -> str:
    if not tools:
        return SYSTEM_PROMPT
    lines = [SYSTEM_PROMPT, "", "Available tools (JSON):"]
    for tool in tools.values():
        lines.append(json.dumps(tool.spec()))
    return "\n".join(lines)


def format_messages(messages: list[dict], tools: dict[str, Tool] | None = None,
                    add_generation_prompt: bool = False) -> str:
    """Render a message list into the training/chat text format.

    Each message is ``{"role": ..., "content": ...}`` with role in
    ``system|user|assistant|tool_result``.  An assistant message whose
    content is a tool call should already contain the ``<tool_call>``
    markup (see ``format_tool_call``).
    """
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        if role == "system":
            content = msg.get("content") or render_system_prompt(tools)
            parts.append(f"<|system|>\n{content}<|endoftext|>\n")
        elif role in ("user", "assistant", "tool_result"):
            parts.append(f"<|{role}|>\n{msg['content']}<|endoftext|>\n")
        else:
            raise ValueError(f"unknown role {role!r}")
    if add_generation_prompt:
        # NOTE: no trailing newline here.  In training data the newline
        # after <|assistant|> merges with the first word of the reply
        # into a single BPE pre-token, so a prompt ending in a bare
        # "\n" token is an unseen token boundary and generation
        # degrades (the model may emit a new <|user|> turn instead of
        # answering).  Ending at the marker matches training exactly;
        # the model itself generates that first "\n<word>" token.
        parts.append("<|assistant|>")
    return "".join(parts)


def format_tool_call(name: str, arguments: dict) -> str:
    return "<tool_call>" + json.dumps(
        {"name": name, "arguments": arguments}, ensure_ascii=False) + "</tool_call>"


def format_tool_result(name: str, result) -> dict:
    return {"role": "tool_result",
            "content": json.dumps({"name": name, "result": result}, ensure_ascii=False)}


def parse_tool_call(text: str):
    """Return (name, arguments) if *text* contains a tool call, else None."""
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return None
    try:
        payload = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict) or "name" not in payload:
        return None
    args = payload.get("arguments", {})
    if not isinstance(args, dict):
        args = {"value": args}
    return str(payload["name"]), args


@dataclass
class AgentResult:
    final_text: str
    messages: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    stopped_reason: str = "final_answer"  # or max_steps / error


class AgentLoop:
    """Host-side loop around any text-generation callable.

    ``generate_fn(prompt_text, max_new_tokens) -> str`` must return the
    model's continuation (without the prompt).  Keeping the loop
    model-agnostic means the same code drives the PyTorch CLI, tests
    (with a scripted fake), or a future HTTP backend.
    """

    def __init__(self, generate_fn: Callable[[str, int], str],
                 tools: dict[str, Tool] | None = None,
                 max_steps: int = 6, max_new_tokens: int = 512,
                 include_system: bool = True):
        self.generate_fn = generate_fn
        self.tools = tools if tools is not None else default_tools()
        self.max_steps = max_steps
        self.max_new_tokens = max_new_tokens
        # Some checkpoints (e.g. the basics release) are trained on
        # system-less chat format; include_system=False matches them.
        self.include_system = include_system

    def run(self, user_text: str, system: str | None = None) -> AgentResult:
        messages: list[dict] = []
        if self.include_system:
            messages.append(
                {"role": "system", "content": system or render_system_prompt(self.tools)})
        messages.append({"role": "user", "content": user_text})
        result = AgentResult(final_text="", messages=messages)
        for _step in range(self.max_steps + 1):
            prompt = format_messages(messages, add_generation_prompt=True,
                                     tools=self.tools)
            continuation = self.generate_fn(prompt, self.max_new_tokens) or ""
            # stop at the first end-of-text, whatever the backend returns
            continuation = continuation.split("<|endoftext|>")[0]
            parsed = parse_tool_call(continuation)
            if parsed is None:
                result.final_text = continuation.strip()
                result.messages.append({"role": "assistant", "content": continuation.strip()})
                return result
            name, arguments = parsed
            tool = self.tools.get(name)
            if tool is None:
                outcome = {"error": f"unknown tool {name!r}"}
            else:
                try:
                    outcome = tool.run(arguments)
                except Exception as exc:  # tools must never crash the loop
                    outcome = {"error": f"{type(exc).__name__}: {exc}"}
            result.tool_calls.append({"name": name, "arguments": arguments, "result": outcome})
            result.messages.append({"role": "assistant",
                                    "content": format_tool_call(name, arguments)})
            result.messages.append(format_tool_result(name, outcome))
        result.stopped_reason = "max_steps"
        result.final_text = ""
        return result
