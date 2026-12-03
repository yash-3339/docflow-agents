# docflow-agents

A small **multi-agent document workflow** built on [LangGraph](https://github.com/langchain-ai/langgraph), with an **evaluation harness** that measures it instead of eyeballing demos.

It routes incoming text to the right agent, extracts and validates structured data from invoices, answers policy questions with grounded retrieval (and refuses when it can't), and ships with regression-gated metrics.

Everything runs **offline** with no API key. All data is synthetic and generated from a seeded RNG, so there is no real vendor, person or document anywhere in the repo.

```mermaid
flowchart LR
    IN[input text] --> R{router}
    R -- invoice --> E[extractor]
    R -- question --> A[answerer<br/>TF-IDF retrieval]
    E --> V[validator]
    A --> V
    V --> OUT[status: ok / needs_review / refused]
```

| Agent | What it does |
|---|---|
| **router** | Decides whether the input is an invoice or a question |
| **extractor** | Pulls invoice number, vendor, date, currency, subtotal, tax, total and line-item count. Handles two layouts and two date formats |
| **answerer** | Retrieves policy passages (TF-IDF + a query-coverage guard). Answers with source citations, or **refuses** when evidence is weak |
| **validator** | Flags missing fields, unparseable dates and `subtotal + tax != total` for human review |

## Quickstart

```bash
pip install -e ".[dev]"

python -m docflow ask "How many days do I have to submit an expense report?"
python -m docflow ask "What is the capital of Australia?"      # refuses
python -m docflow sample --defective > bad_invoice.txt
python -m docflow extract bad_invoice.txt                       # needs_review + reason
python -m docflow eval                                          # full evaluation
pytest                                                          # includes quality gates
```

## Evaluation

`python -m docflow eval` generates 200 synthetic invoices (~⅓ with an injected defect: wrong total, missing vendor, impossible date) and 19 policy questions (14 answerable, 5 out of scope).

| Metric | Score |
|---|---|
| Invoice field accuracy | 1.0 |
| Defect detection recall | 1.0 |
| Defect detection precision | 1.0 |
| Retrieval hit@1 / hit@3 | 1.0 / 1.0 |
| Answer contains expected fact | 1.0 |
| Out-of-scope correctly refused | 1.0 |

**Read these numbers with care.** The data generator and the extractor were written together, and the question set is small. Perfect scores here mean the pipeline is internally consistent, **not** that it would generalise to real documents. The harness is valuable as a **regression gate**: `tests/test_pipeline.py::test_eval_quality_floor` fails the build if any metric drops below its floor.

While building this, the harness caught two real problems, which are a fair picture of why it exists:

- A question about programming languages was being answered from a vendor paragraph because both contained the word "first". A pure similarity threshold could not separate it from legitimate low-scoring questions (the gap was 0.02), so I added a second guard on query-word coverage plus light stemming, then fixed a stemming gap ("approves" vs "approval") that the same harness exposed.
- My own scorer was counting correct extractions of a deliberately wrong printed total as errors. That was a bug in the evaluation, not the system.

## Using an LLM

Offline mode uses regex extraction and returns the best matching passage verbatim. To let Claude do extraction and answer synthesis instead:

```bash
pip install -e ".[llm]"
export DOCFLOW_LLM=anthropic ANTHROPIC_API_KEY=...     # optional: DOCFLOW_MODEL=<model id>
```

The LLM path is a thin adapter (`src/docflow/llm.py`). It falls back to the rule-based extractor if the model's output isn't valid JSON. **It is not exercised by the tests or CI**, and I have not benchmarked it. Run `docflow eval` with it enabled before trusting it.

## Limitations

- Extraction is regex-based and only knows the two synthetic invoice layouts.
- Retrieval is lexical (TF-IDF); it has no semantic matching, so paraphrased questions can miss.
- The refusal guards are tuned on 5 out-of-scope questions. Treat the thresholds as a starting point.
- No OCR, PDFs or tables; input is plain text.

## Layout

```
src/docflow/              agents.py  graph.py  retrieval.py  synth.py  evals.py  llm.py
src/docflow/data/policies fictional policy documents used for retrieval
src/docflow/data/qa.json  evaluation questions with expected source and fact
tests/                    unit tests + metric floors
```

## License

MIT
