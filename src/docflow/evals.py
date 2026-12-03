"""Evaluation harness: measures the pipeline instead of eyeballing demos.

Metrics
  extraction   field-level accuracy on defect-free and defective invoices
  validation   precision / recall of the validator against injected defects
  retrieval    hit@1 / hit@3 of the correct policy file
  answering    fact-in-answer rate for in-scope questions
  refusal      correct-refusal rate on out-of-scope questions
"""
from __future__ import annotations

import json
from pathlib import Path

from .graph import DEFAULT_POLICIES, build_graph
from .retrieval import Retriever
from .synth import make_dataset

QA_PATH = Path(__file__).resolve().parent / "data" / "qa.json"
FIELDS = ["invoice_number", "vendor", "date", "currency", "subtotal", "tax", "total", "line_items"]
DEFECT_ISSUES = {
    "total_mismatch": "total_mismatch",
    "missing_vendor": "missing_vendor",
    "invalid_date": "invalid_or_missing_date",
}


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 0.0


def eval_invoices(app, n: int = 200, seed: int = 7) -> dict:
    data = make_dataset(n=n, seed=seed)
    correct = total = 0
    tp = fp = fn = 0
    per_template: dict[str, list[int]] = {"A": [0, 0], "B": [0, 0]}
    for inv in data:
        out = app.invoke({"input": inv.text})
        ex = out["extraction"]
        for f in FIELDS:
            # a field the document no longer contains cannot be "correct"; score it only if present
            if inv.defect == "missing_vendor" and f == "vendor":
                continue
            if inv.defect == "invalid_date" and f == "date":
                continue
            if inv.defect == "total_mismatch" and f == "total":
                continue  # the printed total is deliberately wrong; the validator is scored on it instead
            total += 1
            ok = str(ex.get(f)) == str(inv.truth[f])
            correct += ok
            per_template[inv.template][0] += ok
            per_template[inv.template][1] += 1
        flagged = bool(out["issues"])
        if inv.defect:
            expected = DEFECT_ISSUES[inv.defect]
            if expected in out["issues"]:
                tp += 1
            else:
                fn += 1
        elif flagged:
            fp += 1
    return {
        "invoices": n,
        "defective": sum(1 for i in data if i.defect),
        "field_accuracy": _ratio(correct, total),
        "field_accuracy_by_template": {k: _ratio(*v) for k, v in per_template.items()},
        "validator_precision": _ratio(tp, tp + fp),
        "validator_recall": _ratio(tp, tp + fn),
        "false_alarms": fp,
        "missed_defects": fn,
    }


def eval_qa(app, policies_dir=DEFAULT_POLICIES) -> dict:
    qa = json.loads(QA_PATH.read_text(encoding="utf-8"))
    retriever = Retriever.from_dir(policies_dir)
    hit1 = hit3 = fact = 0
    misses = []
    for item in qa["in_scope"]:
        hits = retriever.search(item["q"], k=3)
        srcs = [h.chunk.source for h in hits]
        hit1 += srcs[0] == item["source"]
        hit3 += item["source"] in srcs
        out = app.invoke({"input": item["q"]})
        if item["fact"].lower() in out["answer"].lower():
            fact += 1
        else:
            misses.append(item["q"])
    refused = sum(app.invoke({"input": q})["status"] == "refused" for q in qa["out_of_scope"])
    n, m = len(qa["in_scope"]), len(qa["out_of_scope"])
    return {
        "questions": n,
        "retrieval_hit@1": _ratio(hit1, n),
        "retrieval_hit@3": _ratio(hit3, n),
        "answer_contains_fact": _ratio(fact, n),
        "correct_refusals": _ratio(refused, m),
        "failed_questions": misses,
    }


def run_all(n: int = 200) -> dict:
    app = build_graph()
    return {"invoices": eval_invoices(app, n=n), "qa": eval_qa(app)}


def to_markdown(r: dict) -> str:
    i, q = r["invoices"], r["qa"]
    rows = [
        ("Invoice field accuracy", i["field_accuracy"]),
        ("  template A / B", f'{i["field_accuracy_by_template"]["A"]} / {i["field_accuracy_by_template"]["B"]}'),
        ("Defect detection recall", i["validator_recall"]),
        ("Defect detection precision", i["validator_precision"]),
        ("Retrieval hit@1", q["retrieval_hit@1"]),
        ("Retrieval hit@3", q["retrieval_hit@3"]),
        ("Answer contains expected fact", q["answer_contains_fact"]),
        ("Out-of-scope correctly refused", q["correct_refusals"]),
    ]
    lines = ["| Metric | Score |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)
