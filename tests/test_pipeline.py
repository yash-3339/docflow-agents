import pytest

from docflow.agents import extract_rules, route, validate
from docflow.evals import eval_invoices, eval_qa
from docflow.graph import build_graph
from docflow.retrieval import Retriever
from docflow.graph import DEFAULT_POLICIES
from docflow.synth import make_dataset


@pytest.fixture(scope="module")
def app():
    return build_graph(llm=None)


def test_router_splits_invoices_from_questions():
    assert route({"input": "INVOICE\nInvoice No: X"})["kind"] == "invoice"
    assert route({"input": "How many days do I have?"})["kind"] == "question"


def test_clean_invoice_extracts_and_passes(app):
    inv = next(i for i in make_dataset(n=50, seed=1) if i.defect is None)
    out = app.invoke({"input": inv.text})
    assert out["status"] == "ok" and out["issues"] == []
    for k in ("invoice_number", "vendor", "date", "total", "currency"):
        assert out["extraction"][k] == inv.truth[k]


@pytest.mark.parametrize("defect,issue", [
    ("total_mismatch", "total_mismatch"),
    ("missing_vendor", "missing_vendor"),
    ("invalid_date", "invalid_or_missing_date"),
])
def test_each_defect_is_caught(app, defect, issue):
    inv = next(i for i in make_dataset(n=200, seed=3, defect_rate=1.0) if i.defect == defect)
    out = app.invoke({"input": inv.text})
    assert out["status"] == "needs_review" and issue in out["issues"]


def test_unreadable_amounts_flagged():
    assert "amounts_unreadable" in validate({"kind": "invoice", "extraction": {
        "invoice_number": "A", "vendor": "V", "date": "2024-01-01", "total": "1.00",
        "subtotal": None, "tax": None}})["issues"]


def test_out_of_scope_question_is_refused(app):
    out = app.invoke({"input": "What is the capital of Australia?"})
    assert out["status"] == "refused" and out["sources"] == []


def test_in_scope_question_is_grounded(app):
    out = app.invoke({"input": "How many days do I have to submit an expense report?"})
    assert out["status"] == "ok" and "30 days" in out["answer"]
    assert out["sources"][0].startswith("expenses.md")


def test_retriever_ranks_correct_file_first():
    r = Retriever.from_dir(DEFAULT_POLICIES)
    assert r.search("hotel nightly cap in high-cost cities")[0].chunk.source == "travel.md"


def test_extractor_handles_both_templates():
    a, b = (next(i for i in make_dataset(n=80, seed=5) if i.template == t and not i.defect) for t in "AB")
    assert extract_rules(a.text)["total"] == a.truth["total"]
    assert extract_rules(b.text)["total"] == b.truth["total"]


def test_eval_quality_floor(app):
    """Regression gate: these floors fail CI if a change makes the system worse."""
    inv = eval_invoices(app, n=150)
    qa = eval_qa(app)
    assert inv["field_accuracy"] >= 0.97
    assert inv["validator_recall"] >= 0.95 and inv["validator_precision"] >= 0.95
    assert qa["retrieval_hit@3"] >= 0.9
    assert qa["answer_contains_fact"] >= 0.8
    assert qa["correct_refusals"] >= 0.8
