#!/usr/bin/env python3
"""Run the 369AI agent loop against a checkpoint.

The model proposes tool calls; this host program executes them with
the starter toolbelt (safe calculator, UTC clock, word counter) and
feeds results back until the model gives a final answer.

Examples:
  python scripts/agent_cli.py --checkpoint checkpoints/sft/last.pt \
      --task "What is 137 * 29 + 14?"
  python scripts/agent_cli.py --checkpoint checkpoints/sft/last.pt   # REPL
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402

from ai369.agent import AgentLoop  # noqa: E402
from ai369.config import ModelConfig  # noqa: E402
from ai369.model import Model369AI  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--task", default=None, help="single task; omit for REPL mode")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.1,
                    help="low by default: tool calls must be exact JSON")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--with-system-prompt", action="store_true",
                    help="include the long system/tool-spec prompt "
                         "(only for checkpoints SFT-trained with system messages; "
                         "the basics release is trained system-less, which is the default)")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu")
    tok = ByteTokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = Model369AI(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    eos = tok.eos_token_id

    def generate_fn(prompt: str, max_new_tokens: int) -> str:
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens, temperature=args.temperature,
                             top_k=None, top_p=1.0, eos_token_id=eos, seed=369)
        return tok.decode(out[0, ids.shape[1]:].tolist())

    loop = AgentLoop(generate_fn, max_steps=args.max_steps,
                     max_new_tokens=args.max_new_tokens,
                     include_system=args.with_system_prompt)

    def run_task(task: str):
        result = loop.run(task)
        for call in result.tool_calls:
            print(f"[tool] {call['name']}({call['arguments']}) -> {call['result']}")
        print(f"\nassistant> {result.final_text or '(no final answer within step limit)'}")
        if result.stopped_reason == "max_steps":
            print("[stopped: max_steps reached]", file=sys.stderr)
        return result

    if args.task:
        run_task(args.task)
    else:
        print("369AI agent -- type a task, Ctrl+C to exit. Tools: calculator, "
              "current_datetime, word_count", file=sys.stderr)
        try:
            while True:
                task = input("\ntask> ").strip()
                if task:
                    run_task(task)
        except (KeyboardInterrupt, EOFError):
            pass


if __name__ == "__main__":
    main()
