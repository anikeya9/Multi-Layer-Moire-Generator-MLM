"""Evaluate the help assistant (``mlm ask``) with a real local model.

Usage (Ollama running: ``ollama serve``; model pulled: ``ollama pull qwen2.5:3b``)::

    python dev/evaluate_assistant.py --model qwen2.5:3b            # GPU if Ollama has one
    python dev/evaluate_assistant.py --model qwen2.5:3b --cpu      # force the CPU (num_gpu = 0)

For each question of ``tests/data/assistant_eval.yaml``: are the expected facts in the answer,
does it cite a section, are its ``mlm`` commands valid, and how long did it take. Writes the
answers to ``--out`` (YAML) for reading.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import yaml

from MLM import assistant


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default=assistant.DEFAULT_MODEL)
    parser.add_argument("--host", default=assistant.DEFAULT_HOST)
    parser.add_argument("--cpu", action="store_true", help="run the model on the CPU only")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    items = yaml.safe_load(Path("tests/data/assistant_eval.yaml").read_text())[:args.limit]
    options = {"temperature": 0.1, "num_ctx": 8192}
    if args.cpu:
        options["num_gpu"] = 0
    results = []
    for number, item in enumerate(items, start=1):
        sections = assistant.retrieve(item["q"])
        started = time.perf_counter()
        text = assistant._chat(assistant.prompt(item["q"], sections), args.model, args.host, 600, options)
        seconds = time.perf_counter() - started
        lower = text.lower()
        facts = [fact.lower() in lower for fact in item["facts"]]
        commands = assistant.commands_in(text)
        invalid = [c for c in commands if assistant.check_command(c)]
        results.append({"q": item["q"], "answer": text, "facts_found": all(facts), "cites": "sources:" in lower,
                        "commands": len(commands), "invalid_commands": invalid, "seconds": round(seconds, 2)})
        print(f"[{number:2d}/{len(items)}] {'OK ' if all(facts) else 'MISS'} {seconds:5.1f} s  {item['q']}", flush=True)
    n = len(results)
    print(f"\nmodel {args.model} ({'CPU' if args.cpu else 'default device'}): "
          f"facts in {sum(r['facts_found'] for r in results)}/{n} answers, "
          f"cites sources in {sum(r['cites'] for r in results)}/{n}, "
          f"{sum(len(r['invalid_commands']) for r in results)} invalid of "
          f"{sum(r['commands'] for r in results)} commands, "
          f"median {statistics.median(r['seconds'] for r in results):.1f} s, "
          f"max {max(r['seconds'] for r in results):.1f} s per answer")
    if args.out:
        args.out.write_text(yaml.safe_dump(results, sort_keys=False, allow_unicode=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
