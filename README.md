<div align="center">

# Northstar Hybrid Support Assistant

**A local-first RAG + PEFT LoRA assistant that retrieves current policy evidence, shapes concise cited replies with a locally trained adapter, abstains when evidence falls short, and benchmarks every decision with a calibrated LLM-as-a-Judge.**

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/packaging-uv-DE5FE9)
![PEFT LoRA](https://img.shields.io/badge/fine--tuning-PEFT%20LoRA-FF6F00)
![Qdrant](https://img.shields.io/badge/vector--db-Qdrant-DC244C)
![Tests](https://img.shields.io/badge/tests-32%20passing-2EA44F)
![Coverage](https://img.shields.io/badge/coverage-82%25-2EA44F)
![Judge Kappa](https://img.shields.io/badge/judge%20%CE%BA-1.00-0969DA)
![License](https://img.shields.io/badge/license-MIT-blue)

</div>

---

## Why this project

Putting changing business policies inside model weights causes stale, confident hallucinations. Prompting a tiny 135M local model with long style rules often drops citations or rambles. Northstar Hybrid Support Assistant separates those two jobs and tests whether the added adapter actually earns its keep:

- **Facts live in retrieval; behavior lives in LoRA.** Policy changes only require re-indexing Markdown files—zero retraining. A 3.7 MB local LoRA adapter (`0.68%` of `SmolLM2-135M-Instruct` weights) shapes tone, concision, and `[source-id]` citation discipline.
- **Leakage-audited before training.** Exact and cosine-similarity screening (`all-MiniLM-L6-v2`) plus human review of the `0.65–0.80` gray zone excludes 3 train-to-eval leaks in memory while leaving `data/` read-only.
- **Abstain by default, validate every citation.** A cross-encoder reranker and two-layer evidence gate (`min_score` + content-term coverage) block unsupported queries before generation. Only gate-supporting chunks enter the prompt, and any draft with a missing or unretrieved `[source-id]` citation is rejected.
- **Runs offline with no API key.** Retrieval, local CPU LoRA training, deterministic greedy decoding, and code-based graders all run locally with pinned Hugging Face revisions.
- **Calibrated, anti-bias LLM-as-a-Judge.** An independent 27B judge (`SovereignEG/Qwen3.8-27B-FP8`) runs pointwise rubrics plus **dual-pass position-swapped pairwise A/B judging** (`0%–7.1%` position-bias rate) and is calibrated against the deterministic pass/fail oracle (`TPR=1.0`, `TNR=1.0`, `Cohen's κ=1.00`).
- **Honest evaluation.** The report ([`reports/evaluation_report.md`](reports/evaluation_report.md)) is generated strictly from saved runs in `reports/benchmark_results.json`, never typed by hand.

---

## How it works

```mermaid
flowchart TD
    KB["Policy KB (6 Markdown docs)"] --> CH["Recursive Chunker + Provenance"]
    CH --> IDX["Qdrant Local + BM25 Index"]
    SFT["SFT Examples (leakage-audited)"] --> LORA["Local PEFT LoRA<br>SmolLM2-135M, -100 loss mask"]
    Q["Question"] --> INJ{"Injection in question?"}
    INJ -->|yes| AB["Abstain"]
    INJ -->|no| RET["Hybrid retrieval<br>dense + BM25, RRF fusion"]
    RET --> RR["Cross-encoder rerank"]
    RR --> SCR["Safety screen<br>on retrieved passages"]
    SCR --> GATE{"Evidence gate<br>score and coverage"}
    GATE -->|fails| AB
    GATE -->|passes| FILT["Keep gate-supporting chunks only"]
    FILT --> GEN["Generate (greedy decoding)<br>Baseline RAG or Hybrid RAG + LoRA"]
    LORA -.-> GEN
    GEN --> CIT{"[source-id] citations valid?"}
    CIT -->|no| REJ["Reject -> Abstain"]
    CIT -->|yes| OUT["Cited answer"]
```

| Stage | What it does | Why |
|---|---|---|
| Data & leakage audit | Validates 3-layer contracts; excludes exact + semantic + gray-zone train/eval leaks in memory | Prevents inflated held-out scores from paraphrase memorization |
| Hybrid retrieval | Dense MiniLM vectors (Qdrant) + Okapi BM25 fused via Reciprocal Rank Fusion (`k=60`) | Dense finds paraphrases, BM25 finds exact policy terms (`24`, `30`, `45`); RRF needs no score calibration |
| Cross-encoder rerank | Jointly scores `(question, passage)` pairs with `ms-marco-MiniLM-L-6-v2` | Sharper relevance than cosine alone; blocked near-miss `eval-shipping-compensation` (`-5.06`) where dense cosine (`0.57`) failed |
| Safety screen & gate | Quarantines live prompt injections; requires `min_score >= 0.30` and `min_coverage >= 0.25` | Untrusted text never reaches the model; unsupported questions abstain before generation |
| Context-precision filter | Passes only chunks that cleared `min_score` into the prompt | Eliminated `wrong_source_citation` errors (`4 -> 0`) and cut latency by 44% on the 135M SLM |
| Local PEFT LoRA | Freezes 99.3% of `SmolLM2-135M-Instruct`; trains `r=8, alpha=16` on `q/k/v/o_proj` with `-100` prompt masking | Updates only assistant answer tokens; saves a 3.7 MB adapter separately from the base model |
| Citation validator | Rejects empty drafts, uncited drafts, or citations not in the shown evidence | Fabricated or missing sources never reach customers |

---

## Quick start

Requires [uv](https://docs.astral.sh/uv/getting-started/installation/) `0.13.5` or newer. Python `3.13.17` is selected from [`.python-version`](.python-version).

```powershell
uv sync --locked
cp .env.example .env

# 1. Validate data contracts & check semantic train/eval leakage
uv run python -m src.cli audit

# 2. Train the local PEFT LoRA adapter on CPU (~2-3 min, saves to artifacts/)
uv run python -m src.cli train

# 3. Ask one question in either mode (baseline_rag | hybrid_rag_lora)
uv run python -m src.cli ask "What is the usual standard shipping time?" --mode hybrid_rag_lora

# 4. Run the deterministic 3-arm benchmark (no API key required)
uv run python -m src.cli evaluate

# 5. Optional: run the calibrated LLM-as-a-Judge on the saved benchmark JSON
uv run python -m src.cli judge
```

The first run downloads the pinned Hugging Face checkpoints (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`, `SmolLM2-135M-Instruct`); everything on the deterministic path then works offline. To enable the optional `judge` step, set `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env` (never committed).

---

## System arms

| Arm | Retrieval & Gate | Generator | Role |
|---|---|---|---|
| **Base-Only** | None (closed-book) | `SmolLM2-135M-Instruct` | Exposes what retrieval alone contributes |
| **Baseline RAG** | Hybrid + Rerank + Gate + Context filter | `SmolLM2-135M-Instruct` | Control baseline on the exact same evidence and prompt |
| **Hybrid RAG + LoRA** | Identical to Baseline RAG | `SmolLM2-135M-Instruct` + 3.7 MB LoRA adapter | Treatment arm—the adapter is the single controlled variable |

---

## Results

### Final 3-arm benchmark (Run #3 — 14 held-out cases: 10 supported, 4 unsupported)

Numbers come directly from `reports/benchmark_results.json` and [`reports/evaluation_report.md`](reports/evaluation_report.md). Isolated retrieval scored **`Recall@1 = 1.00`**, **`Recall@3 = 1.00`**, and **`MRR = 1.00`** across all 10 supported cases.

| Metric | Base-Only (No RAG) | Baseline RAG | Hybrid RAG + LoRA | Delta (Hybrid − Base) |
|---|---:|---:|---:|---:|
| Decision accuracy | 71.4% | 28.6% | **42.9%** | **+14.3pp** |
| False-answer rate *(lower is better)* | 100.0% | **0.0%** | **0.0%** | +0.0pp |
| False-abstain rate *(lower is better)* | 0.0% | 100.0% | **80.0%** | **-20.0pp** |
| Asymmetric cost (`3*FA + FR`, lower is better) | 12 | 10 | **8** | **-2** |
| Required-term coverage (supported) | 5.0% | 0.0% | **10.0%** | **+10.0pp** |
| Forbidden-claim rate *(lower is better)* | 0.0% | 0.0% | **0.0%** | +0.0pp |
| Citation faithfulness (supported) | 0.0% | 0.0% | **20.0%** | **+20.0pp** |
| Style compliance (`0.0` on rejected) | 45.2% | 28.6% | **42.9%** | **+14.3pp** |
| Rejection rate *(lower is better)* | 0.0% | 71.4% | **21.4%** | **-50.0pp** |
| Mean latency (ms) | 3034.2 | 2520.3 | **1732.0** | **-788.3** |

### Iterative `Analyze → Measure → Improve` progression (Run #1 → Run #2 → Run #3)

| Metric (Hybrid RAG + LoRA & Judge) | Run #1 *(13 ex, 3-chunk ctx)* | Run #2 *(13 ex, clean ctx + rubric fix)* | Run #3 *(18 ex, +5 near-miss abstentions)* | What drove the change |
|---|---:|---:|---:|---|
| `wrong_source_citation` errors | 4 | **0** | **0** | Filtering prompt context to gate-supporting chunks only |
| False-answer rate *(safety)* | 0.0% | 25.0% | **0.0%** | Adding 5 leak-free near-miss abstentions fixed `eval-bank-chargeback` |
| False-abstain rate *(helpfulness)* | 50.0% | **50.0%** | 80.0% | 33% abstention ratio over-calibrated refusal (Safety vs Helpfulness frontier) |
| Citation faithfulness (supported) | 10.0% | **50.0%** | 20.0% | Peak helpfulness in Run #2; Run #3 traded recall for 0% false answers |
| Rejection rate | 42.9% | 35.7% | **21.4%** | Cleanest format compliance in Run #3 |
| Mean latency (ms) | 3785.4 | 2138.1 | **1732.0** | Faster than Baseline RAG (`2520.3 ms`) |
| `Qwen3.8` judge agreement | 75.0% | 96.4% | **100.0%** | Explicit abstention-scoring rule in pointwise rubric |
| `Qwen3.8` judge **TPR / TNR** | 0.286 / 0.905 | 0.875 / 1.000 | **1.000 / 1.000** | Stopped judge from penalizing valid abstentions on `relevance` |
| `Qwen3.8` judge **Cohen's κ** | 0.222 | 0.909 | **1.000** | Calibrated to deterministic pass/fail oracle |
| Pairwise position-bias rate | 0.0% | 0.0% | **7.1%** *(1/14 caught)* | Dual-pass A/B swap caught 1 order flip cleanly (`< 15%` health bar) |

**Read these with care.** The held-out set has 14 cases (each case shifts a percentage by ~7pp), and the training set has 13–18 examples. Lower training loss (`1.27 → 0.25`) is never treated as proof of held-out utility. The **REVISE** verdict is grounded strictly in held-out behavior: Hybrid RAG + LoRA consistently lowers asymmetric cost (`10 → 8`) and rejection rate (`71.4% → 21.4%`), while Runs #2 and #3 empirically expose the safety-vs-helpfulness trade-off of abstention ratio on a 135M model.

The full per-case comparison, failure analyses, and answers to all five project decision questions are in [`reports/evaluation_report.md`](reports/evaluation_report.md). The complete evaluation methodology behind this harness is documented in [`docs/sota-evals-mastery-guide.md`](docs/sota-evals-mastery-guide.md).

---

## Engineering decisions

| Decision | Choice | Reason |
|---|---|---|
| Leakage control | Cosine threshold `0.80` + audited manual exclusions (`train-shipping-01`, `train-subscription-02`, `train-style-03`) | No single cosine threshold separated `train-shipping-02` (`0.74`, safe) from `train-subscription-02` (`0.71`, leak); combining automation + gray-zone review kept `data/` read-only |
| Loss masking | Mask all prompt tokens to `-100` (`tokenize_sft_example`) and reject truncation before model load | PyTorch `CrossEntropyLoss` ignores `-100`, focusing LoRA updates strictly on assistant replies |
| Context precision | Pass only `gate.supporting_ids` (`score >= min_score`) into the SLM prompt | Passing negative-scoring distractors polluted the 135M context and caused 4 wrong-source citations |
| Decoding parity | Greedy decoding (`do_sample=False`) across all arms | Eliminates sampling variance so Baseline vs Hybrid differences come purely from the LoRA adapter |
| Decoupled judging | Save deterministic `benchmark_results.json` before calling `src.cli judge` | Live API issues never discard local CPU benchmark results; judge prompts can be calibrated without re-running inference |
| Judge anti-bias | Independent 27B judge (`Qwen3.8-27B-FP8`), CoT-before-score JSON, dual-pass A/B swap, TPR/TNR/κ calibration | Eliminates self-preference bias, detects position bias directly, and caught a real abstention-rubric bug (`κ: 0.222 -> 1.000`) |

---

## Quality

```powershell
uv run pytest --cov=src
```

- **32 fast offline tests**, **81.85% branch coverage** on `src/` (using deterministic fakes—no model download, no network, no API key).
- [CI](.github/workflows/ci.yml) runs `uv sync --locked` and `uv run pytest --cov=src` on every push and pull request.
- All Hugging Face base, embedding, and reranker checkpoints are pinned to exact commit revisions in [`src/config.py`](src/config.py).

---

## Repository layout

| Path | Purpose |
|---|---|
| `src/` | One module per responsibility: `config`, `models`, `exceptions`, `ingestion`, `data_audit`, `chunking`, `embeddings`, `lexical`, `vectorstore`, `reranking`, `retrieval`, `safety`, `gating`, `validation`, `prompts`, `training`, `generation`, `pipeline`, `evaluation`, `judge`, `report`, `cli` |
| `tests/` | 32 fast offline unit tests covering data contracts, leakage filtering, chunking, retrieval, safety, gating, `-100` loss masking, citations, judge position-swap & κ calibration, and report generation |
| `data/` | Read-only policy KB (6 docs), SFT examples (16), and held-out evaluation cases (14) |
| `data_augmented/` | Separate, leakage-audited (`max sim = 0.50`) near-miss abstention SFT examples used in Run #3 |
| `reports/` | Saved benchmark artifacts (`benchmark_results.json`) and generated [`evaluation_report.md`](reports/evaluation_report.md) |
| `docs/` | [`sota-evals-mastery-guide.md`](docs/sota-evals-mastery-guide.md) — complete AI & RAG Evals handbook |
| `artifacts/` | Git-ignored local PEFT LoRA adapter (`adapter_model.safetensors` + `training_manifest.json`) |
| `Project description.md` & `project-description.md` | Original bootcamp template README and project specification |
| `solution/` | Template reference solution; deliberately ignored by this project |

---

## Known limitations

- **Small evaluation fixture:** 14 held-out cases demonstrate pipeline behavior and error-analysis methodology, not production reliability.
- **135M SLM sensitivity:** `SmolLM2-135M-Instruct` is sensitive to the SFT abstention ratio—`7.7%` under-refused `eval-bank-chargeback`, while `33.3%` over-refused 5 supported questions. Finding the sweet spot (~15–20%) on a larger (100+ example) SFT set is the highest-value next experiment.
- **Scope:** Built for the fictional Northstar policy corpus; local CPU LoRA training and inference are designed for laptop reproducibility, not high-throughput serving.
