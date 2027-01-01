# 369AI chat & agent format

369AI uses special tokens as role markers and plain text tags for
tool calls. One turn is one block terminated by `<|endoftext|>`.

## Roles (special tokens)

| Token | Meaning |
|---|---|
| `<|system|>` | System instructions (chat template puts rendered tool specs here) |
| `<|user|>` | Human/user message |
| `<|assistant|>` | Model turn — **the only role that receives SFT loss** |
| `<|tool_result|>` | Host-executed tool output fed back to the model |
| `<|tool_call|>`, `<|think|>`, `<|/think|>`, `<|pad|>` | Reserved specials |
| `<|endoftext|>` | End of turn / document separator (also EOS stop) |

## Tool calls (ordinary text)

When the model wants a tool, its assistant turn is exactly:

```
<tool_call>{"name": "calculator", "arguments": {"expression": "137*29"}}</tool_call>
```

The host (`ai369.agent.AgentLoop`, or the web playground's agent mode):

1. parses the JSON inside `<tool_call>…</tool_call>`,
2. executes the named tool with `arguments` (failures become
   `{"error": "…"}` results instead of crashes),
3. appends `<|tool_result|>\n{"name": …, "result": …}<|endoftext|>`,
4. regenerates an assistant turn, up to `max_steps` tool rounds.

A final assistant turn contains plain answer text (no `<tool_call>`),
which ends the loop. Optional `<think>…</think>` reasoning text may
precede a tool call or final answer; the parser ignores everything
outside `<tool_call>` tags.

## Full example

```
<|system|>
You are 369AI, a small helpful assistant. … Available tools (JSON): …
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
```

This exact rendering is produced by `ai369.agent.format_messages()`
and consumed by `data.encode_conversation()` for SFT.

## SFT data

`data/agentic_examples.jsonl` — one JSON object per line:

```json
{"messages": [
  {"role": "user", "content": "What is 2*3?"},
  {"role": "assistant", "content": "<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"2*3\"}}</tool_call>"},
  {"role": "tool_result", "content": "{\"name\": \"calculator\", \"result\": 6}"},
  {"role": "assistant", "content": "2 * 3 = 6."}
]}
```

Write your own in the same shape for your tools. Keep tool-call JSON
canonical (single line, `name` then `arguments`) so the model learns
one predictable spelling.

## Starter tools (`ai369.agent.default_tools`)

| Tool | Arguments | Returns |
|---|---|---|
| `calculator` | `{"expression": str}` | number (safe AST evaluator; no `eval`) |
| `current_datetime` | `{}` | ISO-8601 UTC string |
| `word_count` | `{"text": str}` | `{words, characters, lines}` |

Adding a tool = add a `Tool` with a JSON-schema-ish `parameters`
dict; its spec is rendered into the system prompt automatically.

## Safety

Model-generated tool arguments are untrusted input. The bundled
calculator cannot execute code, but tools with filesystem/network
effects need your own sandboxing, allow-lists and confirmation steps.
