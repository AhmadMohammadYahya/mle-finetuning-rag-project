# State-of-the-Art AI & RAG Evals — Complete Mastery Guide

> A practical, end-to-end engineering handbook for mastering **LLM, RAG, and Fine-Tuning Evaluations (Evals)** as practiced by top AI teams (synthesizing Hamel Husain & Shreya Shankar's *Analyze → Measure → Improve* framework, Anthropic's *Code / Model / Human Grader* taxonomy, the *RAG Triad*, and calibrated *LLM-as-a-Judge* methodology). Every step includes plain-language intuition, worked examples, and direct references to our **Northstar Hybrid Support Assistant** project.

---

## The Big Picture: The SOTA Evals Lifecycle

```mermaid
flowchart TD
    A["Step 1: Data Contracts & Leakage Audit"] --> B["Step 2: Error Analysis (Open & Axial Coding)"]
    B --> C["Step 3: Layered RAG Evals (Retriever vs Gate vs Generator)"]
    C --> D["Step 4: Three-Tier Graders (Code -> Model -> Human)"]
    D --> E["Step 5: Anti-Bias LLM-as-a-Judge (Position Swap & Rubrics)"]
    E --> F["Step 6: Judge Calibration (TPR, TNR, Cohen's Kappa)"]
    F --> G["Step 7: Controlled A/B Decision (Keep / Revise / Reject)"]
    G --> H["Step 8: CI Regression Gates + Production Flywheel"]
    H -->|"New failure traces"| B
```

---

## Step 0: The Core Eval Mindset (`Analyze → Measure → Improve`)

Most beginners do Evals backwards: they download a generic benchmark (ROUGE, BLEU, or a random 1–10 prompt) *before* looking at their system's real outputs.

Senior AI Engineers follow **`Analyze → Measure → Improve`**:
1. **Analyze first:** Read real inputs, retrieved chunks, and outputs to see *how* the system actually fails.
2. **Measure specifically:** Build targeted graders for those exact failure modes (never generic vanity metrics).
3. **Improve & re-verify:** Change one thing (retriever, gate, prompt, or LoRA adapter), re-run the exact same eval suite, and verify the fix didn't break something else.

> **Golden Rule:** Lower training loss (e.g., `1.62 → 0.41`) only proves the optimizer worked on training data. It **never** proves held-out quality improved.

---

## Step 1: Data Contracts, Golden Datasets & Leakage Prevention

Before running any model, your **three data layers** must be strictly separated and validated:
1. **Knowledge Base (KB):** Approved source-of-truth documents.
2. **Training / Dev Set:** Examples used to tune prompts, thresholds, or LoRA weights.
3. **Held-Out Evaluation (Golden) Set:** Unseen cases used *only* to measure final performance.

### What Makes a Great Golden Eval Dataset?
A real eval set must include **four slices**, not just easy happy-path questions:
- **In-domain supported cases:** Standard policy questions with clear expected sources and required facts.
- **Out-of-domain unsupported cases:** Clearly off-topic questions (*"Where is next week's cafeteria menu?"*) — tests basic abstention.
- **Near-miss unsupported traps:** Questions sharing heavy vocabulary with real policies, where the specific claim is *not* supported (*"How many days will my external bank take to resolve a chargeback for a duplicate payment?"*). These expose weak gates and hallucinating models!
- **Adversarial / injection cases:** Prompt-injection attempts in user queries or retrieved text.

### Catching Train/Eval Leakage (Why One Threshold Is Never Enough)
Exact string matching (`train_q == eval_q`) misses paraphrases. Using an embedding model (`all-MiniLM-L6-v2`) to compute cosine similarity between every `(train_question, eval_question)` pair catches semantic leaks — **but no single threshold is perfect**.

**Real example from our Northstar project (`src/data_audit.py`):**

| Train ID ↔ Eval ID | Cosine Sim | Real Verdict | Why |
|---|---:|---|---|
| `train-shipping-01` ↔ `eval-standard-shipping` | `0.8710` | **Leak (auto-excluded ≥ 0.80)** | Exact same question reworded |
| `train-shipping-02` ↔ `eval-standard-shipping` | `0.7446` | **Safe (KEEP)** | *Express* shipping ≠ *standard* shipping |
| `train-subscription-02` ↔ `eval-annual-refund` | `0.7080` | **Leak (manual exclusion)** | Exact same 45-day annual refund scenario; wrapper *"Draft the reply."* diluted cosine below `0.7446` |
| `train-style-03` ↔ `eval-standard-shipping` | `0.6748` | **Leak (manual exclusion)** | Prompt literally embeds the exact exam answer (*"three to five business days"*) |

**SOTA Playbook:**
1. Auto-exclude high-similarity matches (`≥ 0.80`).
2. Human-inspect the **gray zone (`0.65–0.80`)**.
3. Maintain an explicit, versioned `manual_exclusions` list in code — leaving raw `data/` untouched on disk.

---

## Step 2: Error Analysis — Open Coding & Axial Coding

Championed by **Hamel Husain & Shreya Shankar**, Error Analysis is the single highest-leverage skill in AI Evals.

### Phase A: Open Coding (Human-Driven, Qualitative)
- Pull 30–50 traces (or all 14 cases on a small benchmark).
- Read each trace end-to-end: **Query → Retrieved Chunks → Gate Verdict → Raw Draft → Final Answer**.
- Write raw, unconstrained "journalist notes" on what went wrong.
- **Focus on the FIRST upstream failure:** If the retriever pulled the wrong document, don't blame the generator for hallucinating — tag the upstream retrieval miss!
- *Do NOT outsource initial open coding to an LLM* — LLMs smooth over domain-specific subtleties.

### Phase B: Axial Coding (Structured Failure Taxonomy)
Group your raw open-coding notes into a clean, mutually exclusive **Failure-Mode Taxonomy** so every failure can be counted and prioritized:

| Failure Mode Tag | Layer | Meaning |
|---|---|---|
| `retrieval_miss` | Retriever | Expected policy document never appeared in top-$k$. |
| `false_abstain_gate` | Evidence Gate | Supported question wrongly blocked by score/coverage threshold. |
| `false_answer_near_miss` | Gate + Generator | Unsupported near-miss slipped past gate AND generator invented an answer. |
| `rejected_no_citation` | Generator | Draft answered the question but forgot `[source-id]`. |
| `rejected_fabricated_citation` | Generator | Draft cited a source ID not present in retrieved chunks. |
| `missing_required_fact` | Generator | Valid citation, but omitted a mandatory number/rule (e.g., `"24 hours"`). |
| `forbidden_claim` | Generator | Directly contradicted approved policy. |
| `style_non_compliant` | Generator | Verbose (>60 words) or hedging (*"perhaps"*, *"might"*). |
| `pass` | — | Fully accurate, grounded, cited, and concise. |

Once you have counts per tag (implemented in `src/evaluation.py`), you know **exactly** where to spend your next engineering hour.

---

## Step 3: Layered / Decomposed RAG Evaluation

A RAG pipeline couples **Retriever → Gate → Generator**. If you only measure end-to-end answer accuracy, you can't tell *which* layer broke. Always evaluate them **separately**.

### Layer 1: Isolated Retrieval Metrics (No LLM Involved!)
1. **Recall@k:** Share of expected source documents found in the top-$k$ retrieved chunks.
   $$\text{Recall@}k = \frac{|\text{Retrieved}_k \cap \text{Expected}|}{|\text{Expected}|}$$
2. **HitRate@k:** `1` if *at least one* expected document appears in top-$k$, else `0`.
3. **MRR (Mean Reciprocal Rank):** Rewards putting the right document at Rank #1 instead of Rank #3.
   $$\text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i}$$
   - Rank #1 → `1.00`, Rank #2 → `0.50`, Rank #3 → `0.33`, Missed → `0.00`.
4. **NDCG@k (Normalized Discounted Cumulative Gain):** Like MRR, but handles multiple relevant documents with graded relevance (e.g., 0, 1, 2).

### Layer 2: The RAG Triad (Reference-Free Production Metrics)
Popularized by Ragas and TruLens, the **RAG Triad** evaluates three relationships without requiring human-written gold answers:
1. **Context Precision (Query ↔ Retrieved Chunks):** What fraction of retrieved chunks are actually relevant? (Low precision causes "lost-in-the-middle" distraction and wasted tokens.)
2. **Faithfulness / Groundedness (Retrieved Chunks ↔ Answer):**
   - Step 1: Break the generated answer into **atomic claims** (e.g., Claim 1: *"Refunds take 3 business days."*, Claim 2: *"Your bank processes chargebacks in 3 days."*).
   - Step 2: Check each claim strictly against the retrieved chunks (Claim 1 = Supported ✅, Claim 2 = Unsupported ❌).
   - Step 3: $\text{Faithfulness} = \frac{\text{Supported Claims}}{\text{Total Claims}} = \frac{1}{2} = 0.50$.
3. **Answer Relevance (Query ↔ Answer):** Does the answer directly address what the user actually asked, without evading or rambling?

---

## Step 4: The Three Grader Tiers (Anthropic's Grader Taxonomy)

Every evaluation check is a **grader** that maps a trace to a score. Production systems combine all three tiers:

| Grader Tier | Examples | Strengths | Weaknesses | When to Use |
|---|---|---|---|---|
| **1. Code-Based (Deterministic)** | Word-boundary fact checks, forbidden-term checks, `[doc_id]` citation validation, JSON schema, unit tests, latency p95, `3×FA + FR` cost | Instant, free, 100% reproducible, zero drift | Cannot judge nuanced paraphrases or tone deeply | **Always your foundation!** Run on every commit / CI. |
| **2. Model-Based (LLM-as-a-Judge)** | Faithfulness claim verification, pointwise rubric scoring, pairwise A/B comparison | Scales to thousands of free-form replies; captures semantic nuance | Costs tokens/latency; suffers from position, verbosity, and self-preference bias | For semantic faithfulness, relevance, style, and A/B comparisons — **only after calibration!** |
| **3. Human Graders** | Domain experts labeling 50–100 traces | True ground truth | Slow, expensive, doesn't scale to CI | For initial Open Coding (Step 2) and **calibrating** Tier 2 judges (Step 6). |

### Key Code-Grader Traps to Avoid (Implemented in Our Project!)
- **Naive substring bug:** Checking `"not" in answer` falsely matches `"another"`. Always use **word-boundary regex** (`(?<![a-z0-9])not(?![a-z0-9])`).
- **Rejection-template inflation:** If a model forgets its citation and your safety pipeline replaces its draft with `"The approved material is insufficient. Escalate for manual review."`, never award style compliance points for that fallback template — score rejected drafts **`0.0`**!
- **Symmetric accuracy illusion:** In customer support, a **False Answer** (confidently inventing a refund policy) is far worse than a **False Abstain** (escalating to a human). Track them separately and optimize an **asymmetric cost** such as `3 × False Answers + 1 × False Abstains`.

---

## Step 5: Mastering LLM-as-a-Judge — Rubrics, Biases & Exact Mitigations

### 1. Designing High-Signal Judge Prompts
- **Prefer Binary (`Pass / Fail`) or Anchored Low-Point Scales (`1 / 3 / 5`):** Unanchored 1–10 scales produce noisy, arbitrary numbers (what is a 7 vs an 8?). Anchor every level with concrete behavioral criteria.
- **CoT-Before-Score (Order Matters!):** In your JSON schema, put `"reasoning"` **BEFORE** `"score"` or `"winner"`. Because LLMs generate left-to-right, writing the reasoning first conditions the final score on actual evidence.
- **Give an Escape Hatch:** Allow `"tie"` or `"insufficient_info"` so the judge isn't forced to hallucinate a preference.
- **Strip `<think>` Tags & Validate with Pydantic:** Reasoning models often emit `<think>...</think>` blocks before JSON. Strip them cleanly and validate every field with strict Pydantic schemas (`src/judge.py`).

### 2. The Three Famous Judge Biases & How to Defeat Them

| Bias | What Happens | SOTA Mitigation |
|---|---|---|
| **Self-Preference (Egocentric) Bias** | A model scores outputs from its own family higher than equally good outputs from another model. | **Judge Independence:** Use a completely different, stronger model family as judge (e.g., 27B `Qwen3.8-FP8` judging 135M `SmolLM2`). |
| **Verbosity Bias** | Judges mistake longer, polite-sounding answers for better answers. | Explicitly instruct *"Ignore length unless verbosity hurts clarity"* + track concision with a separate code grader. |
| **Position Bias** | In pairwise A/B comparisons, judges disproportionately prefer whichever answer is shown **first ("Response A")**. | **Dual-Pass Position Swap** (judge `(A=Base, B=Hybrid)` AND `(A=Hybrid, B=Base)`). |

### 3. Exact Playbook: What to Do When `position_bias_detected = True`!

Suppose on Case `eval-pause`:
- **Pass 1** (`A = Baseline`, `B = Hybrid`) → Judge picks **`A`** (Baseline).
- **Pass 2** (`A = Hybrid`, `B = Baseline`) → Judge picks **`A`** (Hybrid!).

Our code catches this red-handed (`position_bias_detected = True`, `final_winner = "tie_position_bias"`). **Here is the exact 4-step engineering response:**

1. **At the Single-Case Level (Scoring):**
   - **Never award a win** to either system. Record `tie_position_bias` so position bias can never artificially inflate your win rate.
2. **Diagnose *Why* It Flipped (Inspect the Two Reasonings!):**
   - **Cause A — Benign Tie (Answers are genuinely equal):** Both answers are nearly identical (e.g., both abstained cleanly or gave the exact same correct sentence). When two candidates are indistinguishable, any judge flips randomly based on order. **Action:** Treat as a true tie — no bug!
   - **Cause B — Underspecified Rubric:** One answer is more concise while the other is slightly more detailed, and your prompt didn't state which priority wins! **Action:** Add an explicit **tie-breaking hierarchy** to the judge system prompt (e.g., *1. Factual Accuracy & Grounding > 2. Valid `[doc_id]` Citation > 3. Required Policy Details > 4. Concision*).
   - **Cause C — Weak or Biased Judge Model:** One answer is clearly wrong/hallucinated and the judge *still* flipped based on order. **Action:** Upgrade the judge model, switch from pairwise to **pointwise binary assertions** (one Yes/No check per failure mode), or use **PoLL (Panel of LLM Evaluators)** — a jury of 2–3 diverse models taking a majority vote!
3. **Track `position_bias_rate` as a Judge Health KPI:**
   - $\text{Position Bias Rate} = \frac{\text{Cases where Pass 1} \neq \text{Pass 2}}{\text{Total Cases}}$
   - **Healthy judge:** `< 10–15%` (mostly benign ties on identical outputs).
   - **Uncalibrated judge:** `> 20%` on distinct answers → **stop trusting the pairwise win rate** and fix the rubric or judge before making a ship decision!

---

## Step 6: Judge Calibration ("Who Watches the Watchman?")

Never deploy an LLM judge to CI or report its numbers to stakeholders without **measuring how well it agrees with ground truth**.

Treat your LLM judge like a **binary classifier** evaluated against human-labeled (or deterministic oracle) `Pass / Fail` labels:

```text
                  Human / Oracle Says:
                  PASS (Positive)   FAIL (Negative)
Judge Says:
  PASS              TP (True Pos)     FP (False Pos — judge missed a bug!)
  FAIL              FN (False Neg)    TN (True Neg — judge caught the bug!)
```

### The Four Calibration Metrics (Implemented in `src/judge.py`)
1. **Raw Agreement:** $p_o = \frac{TP + TN}{N}$ *(Warning: misleading when 90% of answers pass — a dumb judge that always says PASS gets 90% agreement!)*
2. **TPR (True Positive Rate / Sensitivity):** $\text{TPR} = \frac{TP}{TP + FN}$ — when an answer is truly good, how often does the judge pass it?
3. **TNR (True Negative Rate / Specificity):** $\text{TNR} = \frac{TN}{TN + FP}$ — when an answer is truly bad, how often does the judge catch it? *(Critical for safety!)*
4. **Cohen's $\kappa$ (Kappa):** Agreement **corrected for random chance**:
   $$\kappa = \frac{p_o - p_e}{1 - p_e}$$
   - `< 0.40`: Poor / unreliable judge — rewrite rubric or change model.
   - `0.40 – 0.60`: Moderate — usable for directional exploration only.
   - `0.60 – 0.80`: Substantial agreement — solid for engineering iteration.
   - `> 0.80`: Near-human alignment — safe for automated CI gating!

### Bonus SOTA Formula: Rogan-Gladen Bias Correction
If your calibrated judge has known `TPR` and `TNR` (say `TPR = 0.90`, `TNR = 0.85`) and reports a raw pass rate $\hat{p}$ on 1,000 production traces, you can estimate the **true unbiased pass rate** $\theta$:
$$\hat{\theta} = \frac{\hat{p} + \text{TNR} - 1}{\text{TPR} + \text{TNR} - 1}$$
*(Used by senior Evals teams to compute confidence intervals on large unlabeled production traffic!)*

---

## Step 7: Controlled Experimentation & Statistical Honesty

When comparing **Baseline RAG** vs **Hybrid RAG + LoRA**:
1. **Hold everything constant except the adapter:** Same retriever, same chunks, same evidence gate, same prompt template, same citation validator, **greedy decoding (`do_sample=False`)**.
2. **Paired evaluation on identical cases:** Always inspect the **per-case diff** (which specific cases improved, which regressed, which tied?).
3. **Small-sample honesty:** On 14–16 cases, one single case moves a percentage by `~7%` (`1/14`). Never claim *"production ready"* from 14 cases — state the sample size clearly next to every table and identify the highest-leverage next experiment.
4. **Ship / Revise / Reject Decision Criteria:**
   - **KEEP:** Meaningful gain on held-out faithfulness/style/decision accuracy with **zero regression** on safety/content accuracy, justifying adapter maintenance cost.
   - **REVISE:** Mixed or small-sample gains with clear fixable failure modes (e.g., adding near-miss abstention examples to SFT data).
   - **REJECT:** No held-out improvement over Baseline RAG — don't ship complexity just because training loss went down!

---

## Step 8: CI/CD Regression Evals & The Production Data Flywheel

In real production AI systems, Evals don't stop at launch:
1. **PR / Commit Gate (Fast & Free):** Run all **Code-Based Graders** + unit tests with fakes on every pull request (`pytest`, `ruff`, `ty`). Blocks regressions in seconds.
2. **Release / Nightly Gate (Model-Based):** Run the full **Golden Eval Set + Calibrated LLM-as-a-Judge** before deploying a new prompt, retriever, or LoRA adapter.
3. **Online Production Monitoring (Reference-Free):** Run cheap async **RAG Triad** checks (Faithfulness, Context Precision) + latency p95 + abstention-rate drift alerts on sampled live traffic.
4. **The Data Flywheel:** Every real user thumbs-down or flagged hallucination in production gets human-reviewed → added to the **Golden Eval Set** (so that bug can never regress!) and/or used to improve the KB or SFT dataset.

---

## Step 9: 10-Point Senior AI Evals Interview Checklist

Use this checklist before any ML/AI Engineer interview or project review:

- [ ] **Looked at the data first?** Checked schemas, source provenance, and both exact & semantic train/eval leakage (including gray-zone human review).
- [ ] **Did Open & Axial Coding?** Built an application-specific Failure-Mode Taxonomy from real traces before inventing metrics.
- [ ] **Evaluated layers separately?** Isolated Retrieval (`Recall@k`, `MRR`) from Evidence Gate (`3×FA + FR`) and Generation (`Faithfulness`, `Style`).
- [ ] **Used deterministic code graders first?** Word-boundary fact checks, citation-in-retrieved-context, forbidden claims, rejection-safe style scoring.
- [ ] **Controlled the experiment?** Identical retriever/prompt/gate/greedy decoding across compared arms.
- [ ] **Eliminated judge biases?** Independent stronger judge family, CoT-before-score, anchored rubrics, and **Dual-Pass Position Swap** for pairwise A/B.
- [ ] **Handled `position_bias_detected` properly?** Recorded `tie_position_bias`, diagnosed benign tie vs vague rubric vs weak judge, monitored `position_bias_rate < 15%`.
- [ ] **Calibrated the LLM judge?** Measured `Agreement`, `TPR`, `TNR`, and `Cohen's κ` against human/oracle labels.
- [ ] **Resisted training-loss hype?** Based the Keep / Revise / Reject verdict strictly on held-out behavior and latency/maintenance trade-offs.
- [ ] **Closed the flywheel?** Documented the single highest-value next experiment to reduce uncertainty.
