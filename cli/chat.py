"""
Interactive chat REPL for Qwen3.5.

Loads the model once, then loops accepting prompts at the terminal until you
exit (Ctrl-D / Ctrl-C / `/quit`).

Usage:
    python -m reasoning_model.cli.chat /root/qwen3.5-0.8b
    python -m reasoning_model.cli.chat /root/qwen3.5-0.8b --temperature 0.7

REPL slash-commands:
    /quit         exit
    /reset        clear chat history (start a new conversation)
    /system <s>   replace the system prompt
    /max <n>      change max_new_tokens
    /temp <f>     change temperature (0 = greedy)
    /show         print current settings + history length
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from tokenizers import Tokenizer

from reasoning_model.engine import load_pretrained
from reasoning_model.engine import generate, format_chatml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir", help="Checkpoint directory (config.json + safetensors + tokenizer.json)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7,
                   help="0 = greedy. >0 = sampling with top_p=0.9.")
    p.add_argument("--system", default="You are a helpful assistant.")
    p.add_argument("--no-stream", action="store_true")
    args = p.parse_args()

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    print(f"Loading {args.model_dir} ({args.dtype} on {args.device})...", file=sys.stderr)
    model = load_pretrained(args.model_dir, dtype=dtype, device=args.device)
    tok = Tokenizer.from_file(str(Path(args.model_dir) / "tokenizer.json"))
    eos = tok.token_to_id("<|im_end|>")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Loaded {type(model).__name__} ({n_params/1e9:.2f}B params) — type /quit to exit.\n",
          file=sys.stderr)

    state = {
        "system": args.system,
        "max_new": args.max_new,
        "temperature": args.temperature,
        "history": [],   # list[{"role", "content"}]
    }

    def show():
        print(f"  system     = {state['system']!r}", file=sys.stderr)
        print(f"  max_new    = {state['max_new']}", file=sys.stderr)
        print(f"  temperature= {state['temperature']}", file=sys.stderr)
        print(f"  history    = {len(state['history'])} messages", file=sys.stderr)

    while True:
        try:
            user = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user.startswith("/"):
            cmd, _, arg = user.partition(" ")
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/reset":
                state["history"].clear(); print("(history cleared)", file=sys.stderr); continue
            if cmd == "/system":
                state["system"] = arg or state["system"]; show(); continue
            if cmd == "/max":
                state["max_new"] = int(arg); show(); continue
            if cmd == "/temp":
                state["temperature"] = float(arg); show(); continue
            if cmd == "/show":
                show(); continue
            print(f"unknown command: {cmd}", file=sys.stderr); continue

        state["history"].append({"role": "user", "content": user})
        messages = [{"role": "system", "content": state["system"]}, *state["history"]]
        prompt_ids = tok.encode(format_chatml(messages)).ids
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=args.device)

        do_sample = state["temperature"] > 0

        if args.no_stream:
            with torch.no_grad():
                out = generate(
                    model, input_ids,
                    max_new_tokens=state["max_new"],
                    do_sample=do_sample,
                    temperature=max(state["temperature"], 1e-5),
                    top_p=0.9 if do_sample else 1.0,
                    eos_token_id=eos,
                )
            new_ids = out[0, input_ids.size(1):].tolist()
            text = tok.decode(new_ids)
            print(text)
        else:
            collected: list[int] = []
            def on_token(tid: int):
                collected.append(tid)
                # decode incrementally — re-decode the full collected buffer to handle multi-byte tokens
                print(tok.decode([tid]), end="", flush=True)
            with torch.no_grad():
                generate(
                    model, input_ids,
                    max_new_tokens=state["max_new"],
                    do_sample=do_sample,
                    temperature=max(state["temperature"], 1e-5),
                    top_p=0.9 if do_sample else 1.0,
                    eos_token_id=eos,
                    on_token=on_token,
                )
            text = tok.decode(collected)
            print()  # newline after stream

        state["history"].append({"role": "assistant", "content": text})


if __name__ == "__main__":
    main()
