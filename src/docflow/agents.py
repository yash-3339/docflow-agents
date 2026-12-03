"""The four agents: router, extractor, answerer, validator.

Each is a plain function over the shared state so it can be unit-tested
without LangGraph.
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any, TypedDict

from .llm import LLM
from .retrieval import Retriever, coverage

ANSWER_THRESHOLD = 0.25  # below this similarity, the answerer refuses rather than guess
MIN_COVERAGE = 0.34      # ...and so does it when the best passage covers too few query words
REQUIRED = ("invoice_number", "vendor", "date", "total")


class State(TypedDict, total=False):
    input: str
    kind: str            # "invoice" | "question"
    extraction: dict[str, Any]
    answer: str
    sources: list[str]
    score: float
    issues: list[str]
    status: str          # "ok" | "needs_review" | "refused"


# --- router -----------------------------------------------------------------
def route(state: State) -> State:
    text = state["input"]
    is_invoice = bool(re.match(r"\s*INVOICE\b", text)) or "Subtotal:" in text
    return {"kind": "invoice" if is_invoice else "question"}


# --- extractor --------------------------------------------------------------
def _find(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, flags=re.M)
    return m.group(1).strip() if m else None


def _parse_date(raw: str | None) -> str | None:
    if not raw:
        return None
    for fmt in ("%Y-%m-%d", "%d %b %Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def _amount(raw: str | None) -> str | None:
    if raw is None:
        return None
    try:
        return f"{Decimal(raw.replace(',', '')):.2f}"
    except InvalidOperation:
        return None


def extract_rules(text: str) -> dict[str, Any]:
    raw_date = _find(r"^(?:Date|Issued):\s*(.+)$", text)
    currency = _find(r"^Currency:\s*([A-Z]{3})", text) or _find(r"^Amount due:\s*([A-Z]{3})", text)
    total = _find(r"^Total:\s*([\d,.]+)", text) or _find(r"^Amount due:\s*[A-Z]{3}\s*([\d,.]+)", text)
    return {
        "invoice_number": _find(r"^Invoice (?:No|#):\s*(\S+)", text),
        "vendor": _find(r"^(?:Vendor|Billed by):\s*(.+)$", text),
        "date": _parse_date(raw_date),
        "date_raw": raw_date,
        "currency": currency,
        "subtotal": _amount(_find(r"^Subtotal:\s*([\d,.]+)", text)),
        "tax": _amount(_find(r"^(?:Tax|VAT):\s*([\d,.]+)", text)),
        "total": _amount(total),
        "line_items": len(re.findall(r"^\s+- .+ = [\d,.]+$", text, flags=re.M)),
    }


def make_extractor(llm: LLM | None = None):
    def extract(state: State) -> State:
        fields = extract_rules(state["input"])
        if llm is not None:
            try:
                reply = llm.complete(
                    "Extract invoice fields as JSON with keys invoice_number, vendor, date (ISO), "
                    "currency, subtotal, tax, total, line_items. Use null for anything absent. "
                    "Return JSON only.",
                    state["input"],
                )
                parsed = json.loads(reply[reply.index("{"): reply.rindex("}") + 1])
                fields.update({k: parsed[k] for k in fields if k in parsed and k != "date_raw"})
            except Exception:  # noqa: BLE001 - any LLM/parse failure falls back to the rules
                pass
        return {"extraction": fields}

    return extract


# --- answerer ---------------------------------------------------------------
def make_answerer(retriever: Retriever, llm: LLM | None = None, k: int = 3):
    def answer(state: State) -> State:
        hits = retriever.search(state["input"], k=k)
        top = hits[0]
        if top.score < ANSWER_THRESHOLD or coverage(state["input"], top.chunk.text) < MIN_COVERAGE:
            return {"answer": "I can't find this in the policy documents.", "sources": [],
                    "score": top.score, "status": "refused"}
        sources = [f"{h.chunk.source}#{h.chunk.index}" for h in hits if h.score >= ANSWER_THRESHOLD]
        if llm is not None:
            context = "\n\n".join(h.chunk.text for h in hits if h.score >= ANSWER_THRESHOLD)
            text = llm.complete(
                "Answer using ONLY the context. If it does not contain the answer, say you cannot "
                "find it. Be brief.", f"Context:\n{context}\n\nQuestion: {state['input']}")
        else:
            text = top.chunk.text
        return {"answer": text, "sources": sources, "score": top.score, "status": "ok"}

    return answer


# --- validator --------------------------------------------------------------
def validate(state: State) -> State:
    if state.get("kind") != "invoice":
        return {"issues": [], "status": state.get("status", "ok")}
    f = state["extraction"]
    issues = [f"missing_{k}" for k in REQUIRED if k != "date" and not f.get(k)]
    if not f.get("date"):
        issues.append("invalid_or_missing_date")
    try:
        sub, tax, tot = (Decimal(f[k]) for k in ("subtotal", "tax", "total"))
        if sub + tax != tot:
            issues.append("total_mismatch")
    except (TypeError, InvalidOperation):
        issues.append("amounts_unreadable")
    return {"issues": issues, "status": "needs_review" if issues else "ok"}
