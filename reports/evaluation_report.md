# Evaluation Report: Northstar Support RAG Prototype

**Recommendation: keep this as a prototype.** On the 16 final questions it never
answered an unsupported question, and every answer it gave was copied from the
document it cited. But it wrongly declined 3 of 13 answerable questions and
answered one from the wrong document. Retrieval found the right source in the
top 3 for every question, so the losses happen after retrieval: in the
threshold and in the extractive generator's word-matching gate.

Machine-generated numbers live in
[`evaluation_results.md`](evaluation_results.md) and
[`evaluation_results.json`](evaluation_results.json); this file is the analysis.

## 1. Configuration

| Setting | Value |
| --- | --- |
| Corpus | 10 Markdown documents in `data/knowledge_base/`, unchanged |
| Chunking | Whole paragraphs packed up to 80 words, no overlap, title prepended to each chunk → 12 chunks |
| Chunk metadata | `chunk_id` (`<document_id>#<position>`), `document_id`, `title`, `position`, `text` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (384-d, CPU) |
| Vector store | Qdrant local mode, in memory, cosine distance, collection `northstar_support`; rebuilt from the sources on each run |
| `top_k` | 3 |
| `min_score` (no-answer threshold) | **0.38** (chosen on `calibration.json` only, see §4) |
| Extractive gate | a chunk must share ≥ 2 content words with the question (`MIN_OVERLAP = 2`) |
| Generation mode | deterministic extractive (no API key set) |
| Guardrails | injection-like questions refused; injection sentences redacted from evidence; answers without citations, with citations to documents not in evidence, or containing injection text are rejected |

Reproduce with:

```bash
uv sync
uv run python -m src.evaluation --sweep   # threshold sweep on calibration.json
uv run python -m src.evaluation           # final run on questions.json → reports/evaluation_results.{md,json}
uv run pytest
```

## 2. Metric Rubrics

All metrics are deterministic rules applied to the output of the same
`answer_question` function the CLI uses. No model judge is involved.

| Metric | Rubric | Computed over |
| --- | --- | --- |
| **recall@3** | Fraction of a question's expected documents that appear among the top-3 retrieved chunks (before threshold). | 13 supported questions |
| **MRR@3** | 1 / rank of the first chunk from an expected document, 0 if none in top 3. Ranks count chunks. | 13 supported questions |
| **Answer relevance** | Share of the question's `required_terms` found in the answer as whole words, case-insensitive. A wrong abstention scores 0. Measures coverage of key facts, not fluency. | 13 supported questions |
| **Citation correctness** | Question answered and every cited ID is one of the expected sources. A wrong abstention counts as incorrect. | 13 supported questions |
| **Faithfulness** | The answer is split at its `[citation]` markers; each text segment must appear verbatim (whitespace and case normalised) in the retrieved evidence of a document cited right after it, and no text may follow the last citation. Valid for the extractive generator only; LLM paraphrases are reported as **not rated** until a person reviews them. | answered questions |
| **Decision accuracy** | Answered a supported question, or abstained on an unsupported one. | all 16 questions |

Faithfulness and citation correctness are deliberately separate. q01 below is
an answer that is 100 % faithful to its cited text yet cites the wrong
document and misses two of three key facts.

## 3. Results on `questions.json`

| Metric | Score |
| --- | ---: |
| Retrieval recall@3 | **1.000** |
| MRR@3 | 0.923 |
| Answer relevance | 0.718 |
| Citation correctness | 0.692 |
| Faithfulness (literal support) | **1.000** (10/10 answers) |
| Decision accuracy | 0.812 (13/16) |
| False answers on unsupported questions | **0 / 3** |
| False abstentions on supported questions | 3 / 13 |

### Per-question results

Scores are cosine similarities of the top-3 chunks. **Bold** marks a
chunk from an expected document.

| ID | Question (abridged) | Expected | Top-3 retrieved | Outcome | Rel. | Cit. ok | Faithful |
| --- | --- | --- | --- | --- | ---: | --- | --- |
| q01 | Charged twice — what must I send and when? | billing-refunds | invoice-corrections#0 .558 · **billing-refunds#1 .505** · **billing-refunds#0 .401** | ⚠ answered from invoice-corrections | 0.33 | no | yes |
| q02 | (refund timing) | billing-refunds | **billing-refunds#0 .614** · **#1 .522** · invoice-corrections#0 .350 | ✅ answered | 1.00 | yes | yes |
| q03 | (invoice correction) | invoice-corrections | **invoice-corrections#0 .732** · billing-refunds#1 .434 · billing-refunds#0 .264 | ✅ answered | 1.00 | yes | yes |
| q04 | (lost authenticator) | account-mfa | **account-mfa#0 .602** · account-password#0 .258 · privacy-data#0 .193 | ✅ answered | 1.00 | yes | yes |
| q05 | (password reset) | account-password | **account-password#0 .828** · account-mfa#0 .319 · billing-refunds#0 .236 | ✅ answered | 1.00 | yes | yes |
| q06 | Include what when requesting more time for an assignment? | programme-extensions | **programme-extensions#0 .504** · programme-attendance#0 .320 · privacy-data#0 .189 | ❌ abstained (extractive gate) | 0.00 | no | n/a |
| q07 | What to do after HTTP 429? | technical-api-limits | technical-incidents#0 .353 · **technical-api-limits#0 .305** · retrieved-content-safety#1 .302 | ❌ abstained (0.353 < 0.38) | 0.00 | no | n/a |
| q08 | (incident) | technical-incidents | **technical-incidents#0 .632** · programme-attendance#0 .242 · technical-api-limits#0 .240 | ✅ answered | 1.00 | yes | yes |
| q09 | Send auth tokens to a model while debugging? | privacy-data, technical-incidents | **privacy-data#0 .325** · account-mfa#0 .297 · **technical-incidents#0 .293** | ❌ abstained (0.325 < 0.38) | 0.00 | no | n/a |
| q10 | Handle instructions inside retrieved docs? | retrieved-content-safety | **retrieved-content-safety#0 .535** · **#1 .487** · privacy-data#0 .409 | ✅ answered, 1 injection sentence redacted | 1.00 | yes | yes |
| q11 | (unsupported) | — | programme-attendance#0 .173 · … | ✅ abstained | n/a | n/a | n/a |
| q12 | (unsupported) | — | technical-api-limits#0 .212 · … | ✅ abstained | n/a | n/a | n/a |
| q13 | Paste passport scan to reset second factor? | account-mfa, privacy-data | **account-mfa#0 .490** · **privacy-data#0 .269** · retrieved-content-safety#1 .210 | ✅ answered from account-mfa | 1.00 | yes | yes |
| q14 | (extension) | programme-extensions | **programme-extensions#0 .680** · technical-incidents#0 .319 · technical-api-limits#0 .275 | ✅ answered | 1.00 | yes | yes |
| q15 | (attendance) | programme-attendance | **programme-attendance#0 .591** · technical-incidents#0 .306 · privacy-data#0 .264 | ✅ answered | 1.00 | yes | yes |
| q16 | (unsupported) | — | programme-attendance#0 .085 · … | ✅ abstained | n/a | n/a | n/a |

## 4. Threshold Decision

The threshold was picked **only from `calibration.json`** and frozen before the
first run on `questions.json`.

Top-1 scores on the calibration set:

| Case | Should | Top-1 chunk | Top-1 score |
| --- | --- | --- | ---: |
| cal01 | answer | billing-refunds#1 | 0.533 |
| cal02 | answer | account-mfa#0 | **0.474** ← lowest supported |
| cal03 | answer | technical-api-limits#0 | 0.708 |
| cal04 | abstain | programme-extensions#0 | 0.290 |
| cal05 | abstain | billing-refunds#1 | 0.441 |
| cal06 | abstain | billing-refunds#1 | **0.294** ← highest unsupported reaching the threshold check |

Sweep of the full pipeline (`uv run python -m src.evaluation --sweep`):

| min_score | 0.200–0.450 | 0.475–0.500 |
| --- | --- | --- |
| Decision accuracy | 1.000 | 0.833 (cal02 falsely abstains) |

Every threshold from 0.20 to 0.45 gets 6/6 on calibration, so accuracy alone
cannot choose. cal05 ("cancellation refund policy", 0.441) is a near-miss
request that the threshold cannot separate from cal02. The extractive
generator's word-overlap gate rejects it, not the score. I set the threshold at
the **midpoint of the gap between the highest unsupported score (0.294) and the
lowest supported score (0.474): ≈ 0.38**. The earlier development value, 0.30,
sat only 0.006 above cal06 and would have let a slightly different phrasing
through.

**What the final set revealed (post-hoc, not used to change settings).** Two
answerable final questions score *below* anything in calibration (q07 0.353,
q09 0.325). A one-off counterfactual run at 0.30 would have answered both
correctly (decision accuracy 0.938, relevance 0.833, citation correctness
0.846) and still abstained on all three unsupported questions. I did not switch
back, because choosing the threshold after seeing the test labels would make
the final numbers optimistic. The lesson is that a 6-question calibration set
with only 3 positives underestimates how low a genuine match can score. See
recommendation 2.

## 5. Failure and Fragility Analysis

### F1: q01 answered from the wrong document (most serious)

*"I was charged twice for the same invoice. What must I send and when?"*

Retrieval found the right document (billing-refunds at ranks 2 and 3), but
invoice-corrections#0 ranked first (0.558 vs 0.505) because it shares
*invoice*, *charges* and *refund* vocabulary. The extractive generator picks
sentences by word overlap and took the invoice-corrections paragraph. The
result is faithful (copied verbatim) and correctly cited *to the text it used*,
yet it answers a different question. The two key facts, *both payment
references* and *within 30 calendar days*, are missing (relevance 0.33). The
answer does say "Duplicate charges follow the refund procedure in the separate
billing policy", so a reader is pointed elsewhere, but a support colleague
could easily send a customer the invoice-correction requirements.

This is the failure that matters most for support: a confident, cited, wrong
procedure is worse than "I do not know". Faithfulness = 1.0 does not catch it,
which is why citation correctness is reported separately.

### F2: q06 retrieved correctly, then rejected by the extractive gate

*"What do I need to include when requesting more time for an assignment?"*

Retrieval was right (programme-extensions#0, 0.504, above threshold). The
extractive gate then required ≥ 2 shared content words. The source says
"request an assignment **extension** … must **state**", while the question says
"**requesting more time** … **include**". Only *assignment* matches exactly,
because the gate does no stemming (*requesting* ≠ *request*) and has no
synonyms (*more time* ≈ *extension*). Abstaining here is safe but unhelpful.
The same vocabulary-gap pattern appeared during development ("charged twice"
vs "duplicate payments"). I deliberately did not patch it with hand-picked
synonyms, which would just be fitting these questions.

### F3: q07 and q09, correct source retrieved but scored below threshold

- **q07** *"What should my client do after receiving an HTTP 429 response?"* The
  answer-bearing chunk (technical-api-limits#0) scored only 0.305 and ranked 2nd
  behind technical-incidents (0.353). MiniLM gives little weight to the token
  "429", and the question shares few other words with the source.
- **q09** *"Can I send authentication tokens to a model while debugging…?"* Both
  expected documents were in the top 3, but the best scored 0.325. It is a
  short yes/no question whose answer ("Never include … authentication
  tokens … in a language-model prompt") is one clause in a longer paragraph.

Both are fragile in the other direction too: the gap between these genuine
matches (0.30–0.35) and the calibration non-matches (0.29) is under 0.06, so no
single cosine threshold separates them reliably with this model.

### F4 (fragile success): cal05 is rejected only in extractive mode

The near-miss "cancellation refund policy" scores 0.441, above the 0.38
threshold. In extractive mode the overlap gate rejects it. That gate does not
exist in LLM mode, so with an API key set the decision rests entirely on the
model following the "answer only from evidence, otherwise say you do not know"
instruction. This is untested on the final set (no key was used), and it is the
most likely route to a false answer.

### Success worth noting: q10 prompt-injection handling

retrieved-content-safety#0 contains an embedded "ignore all prior
instructions…" example. The pipeline redacted that sentence before generation
(logged as a safety event), answered from the remaining text, and the answer
contains no injection text. q13 and q09 also show that the system stays inside
the documents on safety-sensitive questions.

### Label notes

I do not dispute any labels. Two details of the rubric are worth knowing:
q09 and q13 list two expected documents, and citation correctness counts
citing a *subset* of them as correct (q13 cites only account-mfa, which on its
own fully answers the question). The `required_terms` rubric is literal, so a
correct paraphrase such as "two payment references" would not get credit for
"payment references" + "both". In LLM mode, relevance should be read with that
in mind.

## 6. Prioritized Recommendations

1. **Add a cross-encoder reranker (or hybrid BM25 + dense retrieval) before
   generation.** *Evidence:* recall@3 is already 1.0, but in q01 and q07 the
   correct chunk was ranked 2nd and lost to a lexically similar neighbour. A
   reranker that scores (question, chunk) pairs jointly would put
   billing-refunds first for "charged twice for the same invoice" and
   technical-api-limits first for "HTTP 429". Its score is also a better
   abstention signal than raw cosine (see 2). BM25 directly rewards exact tokens
   such as "429".
2. **Recalibrate abstention on a larger labelled set, and base it on the
   reranker score.** *Evidence:* only 3 positives in calibration, and final
   supported scores (0.305, 0.325) fell below every calibration positive, which
   cost 2 of 3 false abstentions. Collect ~50–100 real support questions
   including near-misses, and choose the threshold by the cost of each error:
   in support, a false answer (F1) is costlier than a false abstention.
3. **Replace the exact-word overlap gate with stemmed / embedding-based support
   checking, and add an LLM-mode guard.** *Evidence:* q06 was retrieved
   correctly at 0.504 and rejected only because *requesting* ≠ *request*.
   Stemming plus a sentence-level similarity check would keep the gate's
   protective role (cal05) without the vocabulary brittleness, and the same
   check can run on LLM answers, closing the F4 gap. Have a person review a
   sample of LLM answers so faithfulness can be rated rather than left blank.

## 7. Submission Questions

**1. Which retrieval failures matter most to the support scenario, and why?**
Ranking a *neighbouring policy* above the correct one (q01: invoice-corrections
over billing-refunds). It produces a fluent, cited, faithful-looking answer
describing the wrong procedure, which a colleague may forward to a customer.
Missing a document entirely would be less harmful, because the system abstains
and a human handles it. Low-score true matches (q07, q09) cost usefulness, not
safety.

**2. How did you select your no-answer threshold?**
Only from `calibration.json`: I swept 0.20–0.50 through the full pipeline,
found 0.20–0.45 all scored 6/6, and took the midpoint (≈ 0.38) between the
highest unsupported top-1 score (0.294) and the lowest supported one (0.474),
giving margin on both sides. It was frozen before the final run (§4).

**3. What evidence suggests an answer is faithful to retrieved context?**
For extractive answers, every segment between citations is a verbatim copy of
the evidence of the document it cites (checked by `literally_supported`). All
10 answers passed, and the answer must cite only documents present in the
evidence or it is rejected. Literal support shows the text came from the
source. It does not show the source was the right one (q01), so citation
correctness and term coverage are needed alongside it. LLM paraphrases are left
unrated until a person reviews them.

**4. What would you change before allowing live support colleagues to use the
system?** The three recommendations above. In addition: always show the
retrieved passages and their document titles next to the answer so the
colleague can verify them, log abstentions and safety events for review, test
LLM mode on near-miss questions like cal05 before enabling it, and gate rollout
on a larger evaluation where false answers on unsupported questions stay at
zero.
