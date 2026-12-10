"""End-to-end evaluation of the RAG pipeline with deterministic rubrics.

Every case goes through the same ``answer_question`` path used by the CLI, and
is scored with transparent rules (no model-based judge):

* ``recall@k``: fraction of a supported question's expected documents that
  appear among the top-k retrieved chunks, averaged over supported questions.
* ``MRR@k``: 1 / rank of the first chunk from an expected document (0 if
  missed), averaged over supported questions. Ranks count chunks, so two chunks
  of the same wrong document both push the right one down.
* ``answer relevance``: share of the case's ``required_terms`` found in the
  answer as whole terms (case-insensitive). Supported questions only; a false
  abstention scores 0. This measures coverage of key facts, not semantics.
* ``citation correctness``: a supported question is answered and every cited
  ID is an expected source. A false abstention counts as incorrect.
* ``faithfulness``: answered cases only. The answer is split at its citation
  markers and every segment must appear verbatim (whitespace and case
  normalised) in the retrieved evidence of the document it cites. This checks
  literal support, so it is only meaningful for the extractive generator; live
  LLM paraphrases are reported as "not rated" until reviewed by a person.
* ``decision accuracy``: answers supported questions and abstains on
  unsupported ones, averaged over all questions.

Ranking metrics use the raw top-k (before thresholding and sanitisation), so a
refused or abstained question still shows whether retrieval found the source.

Usage::

    uv run python -m src.evaluation                 # final questions.json
    uv run python -m src.evaluation --sweep         # threshold sweep on calibration.json
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.generation import (
    CITATION_PATTERN,
    MIN_OVERLAP,
    MIN_SCORE,
    ExtractiveGenerator,
    Generator,
    answer_question,
    default_generator,
)
from src.retrieval import EMBEDDING_MODEL, EMBEDDING_REVISION, TOP_K, SearchHit, VectorIndex

EVAL_DIR = Path("data/evaluation")
CALIBRATION_FILE = EVAL_DIR / "calibration.json"
QUESTIONS_FILE = EVAL_DIR / "questions.json"
RESULTS_FILE = Path("reports/evaluation_results.md")


@dataclass
class Case:
    id: str
    question: str
    expected_sources: list[str]
    required_terms: list[str]
    should_abstain: bool


@dataclass
class Row:
    id: str
    question: str
    expected_sources: list[str]
    should_abstain: bool
    retrieved: list[tuple[str, float]]  # (chunk_id, score), best first
    first_rank: int | None
    abstained: bool
    reason: str
    answer: str
    citations: list[str]
    safety_events: list[str] = field(default_factory=list)
    relevance: float | None = None  # supported questions only
    citation_correct: bool | None = None  # supported questions only
    faithful: bool | None = None  # answered questions only; None = not rated

    @property
    def decision_correct(self) -> bool:
        return self.abstained == self.should_abstain

    @property
    def top_score(self) -> float | None:
        return self.retrieved[0][1] if self.retrieved else None


@dataclass
class Summary:
    recall_at_k: float
    mrr: float
    answer_relevance: float
    citation_correctness: float
    faithfulness: float | None
    decision_accuracy: float
    rows: list[Row]


def load_cases(path: Path) -> list[Case]:
    return [Case(**record) for record in json.loads(path.read_text(encoding="utf-8"))]


# --------------------------------------------------------------------------- #
# Rubrics
# --------------------------------------------------------------------------- #
def first_relevant_rank(hits: list[SearchHit], expected: list[str]) -> int | None:
    return next((rank for rank, h in enumerate(hits, 1) if h.document_id in expected), None)


def term_coverage(answer: str, terms: list[str]) -> float:
    if not terms:
        return 1.0
    found = sum(bool(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", answer, re.IGNORECASE)) for t in terms)
    return found / len(terms)


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def literally_supported(answer: str, evidence: list[SearchHit]) -> bool:
    """Each text segment must be copied from the evidence of the ID cited after it."""
    by_doc: dict[str, str] = {}
    for h in sorted(evidence, key=lambda h: h.position):
        by_doc[h.document_id] = by_doc.get(h.document_id, "") + " " + _normalise(h.text)
    # re.split with one group yields [text, ids, text, ids, ..., trailing text]
    parts = CITATION_PATTERN.split(answer)
    if _normalise(parts[-1]):
        return False  # text after the last citation is unsupported
    for segment, ids in zip(parts[0::2], parts[1::2]):
        segment = _normalise(segment)
        if segment and not any(segment in by_doc.get(i.strip(), "") for i in ids.split(",")):
            return False
    return True


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_case(
    case: Case, index: VectorIndex, generator: Generator, top_k: int, min_score: float
) -> Row:
    result = answer_question(case.question, index, generator, top_k, min_score)
    # A refused question skips retrieval; rank metrics still need the hits.
    hits = result.retrieved or index.search(case.question, top_k)
    row = Row(
        id=case.id,
        question=case.question,
        expected_sources=case.expected_sources,
        should_abstain=case.should_abstain,
        retrieved=[(h.chunk_id, round(h.score, 4)) for h in hits],
        first_rank=first_relevant_rank(hits, case.expected_sources),
        abstained=result.abstained,
        reason=result.reason,
        answer=result.text,
        citations=result.citations,
        safety_events=result.safety_events,
    )
    if not result.abstained:
        extractive = isinstance(generator, ExtractiveGenerator)
        supported = literally_supported(result.text, result.evidence)
        row.faithful = True if supported else (False if extractive else None)
    if not case.should_abstain:
        row.relevance = 0.0 if result.abstained else term_coverage(result.text, case.required_terms)
        row.citation_correct = (not result.abstained) and set(result.citations) <= set(
            case.expected_sources
        )
    return row


def evaluate(
    cases: list[Case],
    index: VectorIndex,
    generator: Generator,
    top_k: int = TOP_K,
    min_score: float = MIN_SCORE,
) -> Summary:
    rows = [evaluate_case(c, index, generator, top_k, min_score) for c in cases]
    supported = [r for r in rows if not r.should_abstain]
    answered = [r for r in rows if not r.abstained]

    def mean(values) -> float:
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    return Summary(
        recall_at_k=mean(
            len({c.split("#")[0] for c, _ in r.retrieved} & set(r.expected_sources))
            / len(r.expected_sources)
            for r in supported
        ),
        mrr=mean(1 / r.first_rank if r.first_rank else 0.0 for r in supported),
        answer_relevance=mean(r.relevance for r in supported),
        citation_correctness=mean(bool(r.citation_correct) for r in supported),
        faithfulness=(
            mean(bool(r.faithful) for r in answered)
            if answered and all(r.faithful is not None for r in answered)
            else None
        ),
        decision_accuracy=mean(r.decision_correct for r in rows),
        rows=rows,
    )


def threshold_sweep(
    cases: list[Case], index: VectorIndex, generator: Generator, thresholds: list[float], top_k: int
) -> list[tuple[float, float, int, int]]:
    """(threshold, decision accuracy, false answers, false abstentions) per threshold."""
    out = []
    for t in thresholds:
        rows = [evaluate_case(c, index, generator, top_k, t) for c in cases]
        false_answers = sum(r.should_abstain and not r.abstained for r in rows)
        false_abstentions = sum(not r.should_abstain and r.abstained for r in rows)
        out.append((t, sum(r.decision_correct for r in rows) / len(rows), false_answers, false_abstentions))
    return out


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _fmt(value: float | None) -> str:
    return "not rated" if value is None else f"{value:.3f}"


def _flag(value: bool | None) -> str:
    return "n/a" if value is None else ("yes" if value else "no")


def render_results(summary: Summary, settings: dict[str, object], source: Path) -> str:
    k = settings["top_k"]
    lines = [
        "# Evaluation Results (generated)",
        "",
        f"Generated by `uv run python -m src.evaluation` from `{source.as_posix()}`. "
        "Do not edit by hand; the analysis lives in `evaluation_report.md`.",
        "",
        "## Configuration",
        "",
        *(f"- {name}: `{value}`" for name, value in settings.items()),
        "",
        "## Metrics",
        "",
        "| Metric | Score |",
        "| --- | ---: |",
        f"| Retrieval recall@{k} | {_fmt(summary.recall_at_k)} |",
        f"| MRR@{k} | {_fmt(summary.mrr)} |",
        f"| Answer relevance (required-term coverage) | {_fmt(summary.answer_relevance)} |",
        f"| Citation correctness | {_fmt(summary.citation_correctness)} |",
        f"| Faithfulness (literal support) | {_fmt(summary.faithfulness)} |",
        f"| Decision accuracy | {_fmt(summary.decision_accuracy)} |",
        "",
        "## Per-Question Results",
        "",
        "| ID | Expected | Retrieved (score) | Rank | Decision | Correct | Relevance | Citations | Faithful | Safety |",
        "| --- | --- | --- | ---: | --- | --- | ---: | --- | --- | --- |",
    ]
    for r in summary.rows:
        retrieved = "<br>".join(f"{c} ({s:.3f})" for c, s in r.retrieved) or "-"
        decision = f"abstained: {r.reason}" if r.abstained else f"answered {', '.join(r.citations)}"
        lines.append(
            f"| {r.id} | {', '.join(r.expected_sources) or '-'} | {retrieved} | {r.first_rank or '-'} | "
            f"{decision} | {_flag(r.decision_correct)} | "
            f"{'n/a' if r.relevance is None else f'{r.relevance:.2f}'} | {_flag(r.citation_correct)} | "
            f"{_flag(r.faithful) if not r.abstained else 'n/a'} | {'; '.join(r.safety_events) or '-'} |"
        )
    return "\n".join(lines) + "\n"


def render_sweep(sweep: list[tuple[float, float, int, int]], source: Path) -> str:
    lines = [
        f"Threshold sweep on `{source.as_posix()}` (full pipeline, extractive generator):",
        "",
        "| min_score | Decision accuracy | False answers | False abstentions |",
        "| ---: | ---: | ---: | ---: |",
        *(f"| {t:.3f} | {acc:.3f} | {fa} | {fab} |" for t, acc, fa, fab in sweep),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    from src.retrieval import build_index

    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline end to end.")
    parser.add_argument("--cases", type=Path, default=None, help="question set (JSON)")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    parser.add_argument("--sweep", action="store_true", help="threshold sweep (calibration set by default)")
    parser.add_argument("--output", type=Path, default=RESULTS_FILE)
    args = parser.parse_args()

    index = build_index()
    try:
        if args.sweep:
            source = args.cases or CALIBRATION_FILE
            thresholds = [round(0.20 + 0.025 * i, 3) for i in range(13)]  # 0.200 .. 0.500
            sweep = threshold_sweep(load_cases(source), index, ExtractiveGenerator(), thresholds, args.top_k)
            print(render_sweep(sweep, source))
            return

        source = args.cases or QUESTIONS_FILE
        generator = default_generator()
        summary = evaluate(load_cases(source), index, generator, args.top_k, args.min_score)
    finally:
        index.close()

    settings = {
        "embedding model": EMBEDDING_MODEL,
        "embedding revision": EMBEDDING_REVISION or "not pinned",
        "vector store": "Qdrant local mode (in memory), cosine distance",
        "top_k": args.top_k,
        "min_score": args.min_score,
        "min_overlap (extractive gate)": MIN_OVERLAP,
        "generation": generator.mode,
    }
    report = render_results(summary, settings, source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    payload = {"settings": settings, **asdict(summary)}
    args.output.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
