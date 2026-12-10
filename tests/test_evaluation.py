import json

import pytest

from src.evaluation import (
    Case,
    evaluate,
    first_relevant_rank,
    literally_supported,
    load_cases,
    render_results,
    term_coverage,
    threshold_sweep,
)
from src.generation import ExtractiveGenerator
from src.retrieval import SearchHit, VectorIndex
from tests.conftest import KeywordEmbedder, make_chunk


def hit(doc_id: str, body: str, score: float = 0.9, position: int = 0) -> SearchHit:
    title = doc_id.title()
    return SearchHit(f"{doc_id}#{position}", doc_id, title, position, f"{title}\n\n{body}", score)


# ---- rubrics --------------------------------------------------------------- #
def test_first_relevant_rank_counts_chunks():
    hits = [hit("a", "x"), hit("b", "y", position=0), hit("b", "z", position=1)]
    assert first_relevant_rank(hits, ["b"]) == 2
    assert first_relevant_rank(hits, ["c"]) is None


def test_term_coverage_matches_whole_terms_case_insensitively():
    answer = "Send the Invoice Number and payment references."
    assert term_coverage(answer, ["invoice number", "payment references"]) == 1.0
    assert term_coverage(answer, ["invoice number", "exponential backoff"]) == 0.5
    assert term_coverage("refunded", ["refund"]) == 0.0  # no partial-word credit
    assert term_coverage("anything", []) == 1.0


def test_copied_segments_are_literally_supported():
    evidence = [hit("billing-refunds", "Refunds take three business days. Include the invoice number.")]
    assert literally_supported("Refunds take three business days. [billing-refunds]", evidence)
    assert literally_supported(
        "refunds  take three business days.\n[billing-refunds] Include the invoice number. [billing-refunds]",
        evidence,
    )


def test_paraphrase_wrong_source_and_uncited_tail_are_not_supported():
    evidence = [hit("billing-refunds", "Refunds take three business days."), hit("account-mfa", "Use the app.")]
    assert not literally_supported("Refunds are quick. [billing-refunds]", evidence)
    assert not literally_supported("Refunds take three business days. [account-mfa]", evidence)
    assert not literally_supported("Refunds take three business days. [billing-refunds] Also free.", evidence)


def test_grouped_citation_is_supported_by_any_cited_document():
    evidence = [hit("a", "Alpha fact."), hit("b", "Beta fact.")]
    assert literally_supported("Beta fact. [a, b]", evidence)


# ---- end to end on a tiny real index --------------------------------------- #
@pytest.fixture
def index():
    idx = VectorIndex(KeywordEmbedder(["password", "reset", "link", "expire", "refund", "days", "menu"]))
    idx.rebuild(
        [
            make_chunk("account-password", "Password reset links expire after 20 minutes."),
            make_chunk("billing-refunds", "Refund requests take three business days."),
        ]
    )
    yield idx
    idx.close()


CASES = [
    Case("q1", "When does a password reset link expire?", ["account-password"], ["20 minutes"], False),
    Case("q2", "How many days does a refund take?", ["billing-refunds"], ["three business days"], False),
    Case("q3", "What is on the cafeteria menu?", [], [], True),
]


def test_evaluate_scores_a_perfect_run(index):
    summary = evaluate(CASES, index, ExtractiveGenerator(), top_k=2, min_score=0.3)
    assert summary.recall_at_k == 1.0
    assert summary.mrr == 1.0
    assert summary.answer_relevance == 1.0
    assert summary.citation_correctness == 1.0
    assert summary.faithfulness == 1.0
    assert summary.decision_accuracy == 1.0
    assert [r.abstained for r in summary.rows] == [False, False, True]


def test_false_abstention_scores_zero_but_keeps_ranking_metrics(index):
    summary = evaluate(CASES[:1], index, ExtractiveGenerator(), top_k=2, min_score=1.01)
    [row] = summary.rows
    assert row.abstained and row.first_rank == 1
    assert summary.recall_at_k == 1.0  # retrieval still found the source
    assert summary.answer_relevance == 0.0
    assert summary.citation_correctness == 0.0
    assert summary.decision_accuracy == 0.0
    assert summary.faithfulness is None  # nothing was answered


def test_paraphrasing_generator_is_not_rated_for_faithfulness(index):
    class Paraphraser:
        mode = "fake-llm"

        def generate(self, question, hits):
            return f"It is fine. [{hits[0].document_id}]"

    summary = evaluate(CASES[:1], index, Paraphraser(), top_k=2, min_score=0.3)
    assert summary.rows[0].faithful is None
    assert summary.faithfulness is None


def test_threshold_sweep_reports_errors_per_threshold(index):
    sweep = threshold_sweep(CASES, index, ExtractiveGenerator(), [0.3, 1.01], top_k=2)
    assert sweep[0] == (0.3, 1.0, 0, 0)
    assert sweep[1][2:] == (0, 2)  # too strict: both supported questions abstain


def test_render_and_load_round_trip(index, tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([vars(c) for c in CASES]), encoding="utf-8")
    cases = load_cases(path)
    assert cases == CASES
    summary = evaluate(cases, index, ExtractiveGenerator(), top_k=2, min_score=0.3)
    report = render_results(summary, {"top_k": 2}, path)
    assert "| Retrieval recall@2 | 1.000 |" in report
    assert "| q3 |" in report and "abstained" in report
