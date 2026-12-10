# RAG Pipeline Project

Use this repository as a **template** for your RAG pipeline project. You will build an assistant for the fictional Northstar learning platform support team: search the supplied operational knowledge base, produce cited answers only when evidence supports them, and document where retrieval or generation still fails. Create pull requests in your own copy even if you are working alone, and use them to track your progress.

This assignment follows the earlier lessons on retrieval-augmented generation (RAG), vector similarity search, and retrieval evaluation. Unlike the lesson repository, this project asks you to make and justify system decisions in a complete application.

## Learning Objectives

By the end of this repository, you should be able to:

- Build an end-to-end RAG system that retrieves relevant context and generates accurate, cited answers.
- Evaluate retrieval with `recall@k` and generation quality with answer relevance and faithfulness checks.
- Produce an evaluation report documenting retrieval failures, threshold decisions, and evidence-based improvement recommendations.

## Learning Path

```mermaid
flowchart TD
    A["Knowledge<br>base"] --> B["Chunk and<br>preserve metadata"]
    B --> C["Embed and<br>index"]
    D["Support question"] --> E["Retrieve<br>evidence"]
    C --> E
    E --> F{"Accepted safe<br>evidence?"}
    F -->|Yes| G["Generate<br>cited answer"]
    F -->|No| J["Abstain"]
    G --> H["Validate citations<br>and safety"]
    H --> I["Evaluation<br>report"]
    J --> I
```

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | The assignment tasks, suggested workflow, repository layout, and acceptance checklist. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**data/knowledge_base/**](data/knowledge_base/) | Source documents that your pipeline must index. |
| [**data/evaluation/**](data/evaluation/) | Separate calibration and final evaluation questions. |
| [**solution/**](solution/README.md) | A separate, runnable reference implementation. |
| [**.env.example**](.env.example) | Default configuration and optional provider API key placeholders. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file. |

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-rag-pipeline-project`.

### 1. Create the Repository from the Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The project and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Leave provider API keys empty to use the deterministic extractive baseline. For live generation, Groq is primary and Mistral is the alternative; select `LLM_PROVIDER` and set its matching key in `.env`. The optional OpenRouter adapter defaults to `google/gemma-4-26b-a4b-it:free`, with `openrouter/free` as a server-side backup configured by `OPENROUTER_FALLBACK_MODEL`. The backup may use different compatible models. Free accounts currently share [50 requests/day across free models](https://openrouter.ai/pricing). For optional direct [Gemma access](https://ai.google.dev/gemma/docs/core/gemma_on_gemini_api) through Google AI Studio, independent of OpenRouter, set `LLM_PROVIDER=google`, `GOOGLE_API_KEY` and `GOOGLE_MODEL=gemma-4-26b-a4b-it`. Google free [rate limits](https://ai.google.dev/gemini-api/docs/rate-limits) vary by project and model; use only non-sensitive exercise data on the free tier. Other models may incur usage costs. Set `LLM_PROVIDER=openai`, `OPENAI_API_KEY` and `OPENAI_MODEL=gpt-6-luna` for direct [OpenAI access](https://developers.openai.com/api/docs/models/gpt-6-luna). API usage is paid. `OPENAI_REASONING_EFFORT` defaults to `low`; the generator omits `temperature` unless effort is set to `none`, which not every OpenAI model supports.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

If you create a notebook to explore the data, select the Python environment created by `uv sync` as the kernel.

## Running This Project

After `uv sync` and creating `.env` (steps 4–5 above), run every command from the project root. The first run downloads the pinned MiniLM model; later runs reuse the Hugging Face cache. With no API key in `.env`, generation uses the deterministic extractive mode.

| Step | Command | What it does |
|---|---|---|
| Ingest | `uv run python -m src.ingestion` | Loads `data/knowledge_base/`, prints the chunk count and a sample chunk with its metadata. |
| Index | `uv run python -m src.retrieval` | Rebuilds the Qdrant index from the sources and saves it to `storage/qdrant`. |
| Search | `uv run python -m src.retrieval "How do I reset my password?" --top-k 3` | Rebuilds the index, then shows the top-k chunks and their scores. |
| Answer | `uv run python -m src.generation "How do I reset my password?"` | Full pipeline: retrieve, apply the threshold, generate a cited answer or abstain. |
| Calibrate | `uv run python -m src.evaluation --sweep` | Threshold sweep on `calibration.json`. |
| Evaluate | `uv run python -m src.evaluation` | Runs every case in `questions.json` and writes `reports/evaluation_results.md` and `.json`. |
| Test | `uv run pytest` | Runs the test suite (`uv run pytest -m "not slow"` skips the test that loads the real model). |

Settings (`TOP_K`, `MIN_SCORE`, model, provider keys) come from `.env`; see [.env.example](.env.example). The chosen settings, metrics and failure analysis are in [reports/evaluation_report.md](reports/evaluation_report.md).

## Design Decisions

### Chunking ([src/ingestion.py](src/ingestion.py))

- **Paragraph boundaries are never split.** Each source is one `# Title` line followed by plain paragraphs, and every paragraph states one self-contained policy rule. Whole paragraphs are packed greedily into a chunk until the next one would exceed the word limit; a single over-long paragraph becomes its own chunk.
- **Chunk size: 80 words.** Paragraphs in this corpus are 24–43 words, so 80 words holds about two of them. Eight of the ten documents become one chunk and two (`billing-refunds`, `retrieved-content-safety`) become two, for 12 chunks in total. A smaller limit would cut related rules apart (for example, what to send vs. how long the review takes); a larger one would merge unrelated rules and dilute the embedding.
- **No overlap.** Chunks end at paragraph boundaries and no fact in the corpus spans two paragraphs, so overlap would only duplicate text. It would also let one document fill more of the top-3 slots. `billing-refunds` already takes two of them in q01 of the evaluation.
- **Headings.** The `# Title` line is removed from the body, stored as metadata, and prepended to every chunk's text, so a second chunk still carries its topic when it is embedded.
- **Metadata kept per chunk:** `chunk_id` (`<document_id>#<position>`), `document_id` (the file name, used for `[citations]`), `title`, `position` (0-based order in the document) and `text`. All of them are stored in the Qdrant payload.

### Embeddings and vector store ([src/retrieval.py](src/retrieval.py))

- **Model:** `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, 384 dimensions, on CPU. Override it with `EMBEDDING_MODEL` / `EMBEDDING_REVISION` in `.env`.
- **Store:** a Qdrant local-mode collection `northstar_support` with cosine distance and one point per chunk. Commands use an in-memory collection by default, rebuilt from `data/knowledge_base/` each time, so results always match the sources. `uv run python -m src.retrieval` persists it on disk at `storage/qdrant` (`--storage` changes the path), which is git-ignored. No Docker or account is needed.

### Abstention and guardrails ([src/generation.py](src/generation.py))

- **Threshold:** the pipeline abstains unless a top-3 chunk scores at least `MIN_SCORE = 0.38`, chosen on `calibration.json` only (see section 4 of the report). The extractive generator also requires at least 2 shared content words between the question and a chunk.
- **Citations:** answers must cite `[document_id]`. An answer with no citation, or with a citation to a document that is not in the retrieved evidence, is rejected and replaced by the fallback text.
- **Prompt injection:** retrieved text is treated as data. Sentences that look like instructions (for example "ignore all prior instructions…") are redacted from the evidence before generation and logged as a safety event. Questions containing such text are refused, and any answer that contains it is rejected.
- **Generation mode:** with no API key, a deterministic extractive generator copies cited sentences. With a key in `.env`, the provider set by `LLM_PROVIDER` is used (see [.env.example](.env.example)).

### Example: a supported answer and an abstention

```text
$ uv run python -m src.generation "How do I reset my password?"
Retrieved:
  0.558  account-password#0           accepted
  0.346  account-mfa#0                below threshold
  0.136  invoice-corrections#0        below threshold

ANSWER (answered from accepted evidence):
A user who cannot remember a password can request a password-reset link from the sign-in page.
Each reset link expires after 20 minutes and can be used only once. ... [account-password]

$ uv run python -m src.generation "Is there a discounted subscription rate for students?"
Retrieved:
  0.294  billing-refunds#1            below threshold
  0.252  technical-api-limits#0       below threshold
  0.204  account-password#0           below threshold

ABSTAINED (best score 0.294 below threshold 0.38):
I do not know from the approved knowledge base.
```

## Reference Solution

This repository includes a complete local reference implementation in [solution/](solution/).
Use it to compare implementation choices and expected outputs. It is one way to solve the project, not the required structure for yours.

See [solution/README.md](solution/README.md) for how to run it and how its files fit together.

The reference uses Sentence Transformers and Qdrant local mode. The first semantic run downloads MiniLM; later runs can reuse its Hugging Face cache. The model revision is pinned and runs on CPU. Qdrant local mode needs neither Docker nor an account.

## References & Further Reading

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) - Lewis et al., 2020
- [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://arxiv.org/abs/1908.10084) - Reimers and Gurevych, 2019
- [OWASP LLM Prompt Injection Prevention Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)
- [Sentence Transformers Semantic Search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html)
- [Qdrant Local Quickstart](https://qdrant.tech/documentation/quickstart/)
- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) and [TruLens RAG triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/) for extending evaluation beyond the supplied baseline.
