"""CLI: python -m docflow {ask,extract,eval,sample}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .evals import run_all, to_markdown
from .graph import build_graph
from .synth import make_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="docflow", description="Multi-agent document workflow demo")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask a policy question")
    a.add_argument("question")
    e = sub.add_parser("extract", help="extract + validate an invoice text file")
    e.add_argument("path")
    ev = sub.add_parser("eval", help="run the evaluation harness")
    ev.add_argument("-n", type=int, default=200, help="number of synthetic invoices")
    ev.add_argument("--json", action="store_true")
    s = sub.add_parser("sample", help="print a synthetic invoice (add --defective for a flawed one)")
    s.add_argument("--defective", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "ask":
        out = build_graph().invoke({"input": args.question})
        print(json.dumps({k: out[k] for k in ("status", "answer", "sources", "score")}, indent=2))
    elif args.cmd == "extract":
        text = Path(args.path).read_text(encoding="utf-8")
        out = build_graph().invoke({"input": text})
        print(json.dumps({k: out[k] for k in ("status", "issues", "extraction")}, indent=2))
    elif args.cmd == "eval":
        r = run_all(n=args.n)
        print(json.dumps(r, indent=2) if args.json else to_markdown(r))
    elif args.cmd == "sample":
        data = make_dataset(n=40, defect_rate=0.5)
        pick = next(i for i in data if bool(i.defect) == args.defective)
        sys.stdout.write(pick.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
