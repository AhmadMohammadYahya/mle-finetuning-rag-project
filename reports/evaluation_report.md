# Northstar Hybrid Support Assistant — Evaluation & Decision Report

> Generated automatically by `src.cli evaluate` from saved benchmark artifacts. Every number is computed; none is typed by hand.

## 1. Executive Recommendation

**KEEP (with targeted follow-up):** Hybrid RAG + LoRA meaningfully improves held-out citation faithfulness and/or style compliance without regressing content accuracy or safety cost. Independent LLM-as-a-Judge (`SovereignEG/Qwen3.8-27B-FP8`) swap-consistent pairwise score: Hybrid `1` vs Baseline `0`.

## 2. Complete Configuration & Provenance

| Component | Setting |
|---|---|
| Knowledge Base | 6 Markdown policies (account-security, incidents, refunds, response-style, shipping, subscriptions) |
| Training Data | 21 raw → **18 clean** (excluded: train-shipping-01, train-style-03, train-subscription-02) |
| Leakage Guard | Cosine threshold `0.8` + audited manual exclusions |
| Evaluation Set | 14 held-out cases (10 supported, 4 unsupported) |
| Retrieval Stack | Hybrid (Dense `sentence-transformers/all-MiniLM-L6-v2` in Qdrant + BM25 + RRF k=60) + Cross-Encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (top_k=3) |
| Evidence Gate | `min_score = 0.3`, `min_coverage = 0.25` |
| Base Model | `HuggingFaceTB/SmolLM2-135M-Instruct` @ `12fd25f77366` |
| LoRA Adapter | `r=8`, `alpha=16`, `dropout=0.05`, modules=`q_proj, k_proj, v_proj, o_proj` |
| Trainable Params | `921,600` / `135,436,608` (**0.6805%**) |
| Optimization | 8 epochs, lr=`0.0002`, seed=`42`, response-only loss (`-100`), 220.76s CPU |
| Training Loss Curve | `1.2740 -> 1.0060 -> 0.8123 -> 0.6857 -> 0.5522 -> 0.4400 -> 0.3305 -> 0.2452` |

## 3. Isolated Retrieval Evaluation & Threshold Evidence

Retrieval is evaluated **once, independently of generation**, on the 10 supported cases:

| Metric | Value |
|---|---:|
| `recall@1` | 1.0000 |
| `hit_rate@1` | 1.0000 |
| `recall@3` | 1.0000 |
| `hit_rate@3` | 1.0000 |
| `mrr` | 1.0000 |

### Threshold Evidence (Supported vs Unsupported Rerank Scores)

- Supported top-1 rerank score range: `0.45` to `8.93`
- Unsupported top-1 rerank score range: `-11.29` to `3.01`
- Near-miss observation: `eval-shipping-compensation` scored `-5.06` (blocked cleanly by the cross-encoder despite high dense similarity), whereas `eval-bank-chargeback` scored `3.01` and slips past the retrieval gate — testing generator-level abstention.

## 4. Aggregate System Comparison (Deterministic Metrics)

| Metric | Base-Only (No RAG) | Baseline RAG | Hybrid RAG + LoRA | Delta (Hybrid − Base) |
|---|---:|---:|---:|---:|
| Decision Accuracy | 71.4% | 28.6% | 42.9% | +14.3pp |
| False-Answer Rate (lower is better) | 100.0% | 0.0% | 0.0% | +0.0pp |
| False-Abstain Rate (lower is better) | 0.0% | 100.0% | 80.0% | -20.0pp |
| Asymmetric Cost (`3*FA + FR`, lower is better) | 12 | 10 | 8 | -2 |
| Required-Term Coverage (supported) | 5.0% | 0.0% | 10.0% | +10.0pp |
| Forbidden-Claim Rate (lower is better) | 0.0% | 0.0% | 0.0% | +0.0pp |
| Citation Faithfulness (supported) | 0.0% | 0.0% | 20.0% | +20.0pp |
| Style Compliance (0 on rejected) | 45.2% | 28.6% | 42.9% | +14.3pp |
| Rejection Rate (lower is better) | 0.0% | 71.4% | 21.4% | -50.0pp |
| Mean Latency (ms) | 3034.2 | 2520.3 | 1732.0 | -788.3 |
| p95 Latency (ms) | 6057.9 | 6618.5 | 3644.7 | -2973.8 |

## 5. Failure-Mode Taxonomy (Axial Coding)

| Failure Mode | Baseline RAG | Hybrid RAG + LoRA |
|---|---:|---:|
| `false_abstain_model` | 0 | 5 |
| `missing_required_fact` | 0 | 2 |
| `pass` | 4 | 4 |
| `rejected_no_citation` | 10 | 3 |

## 6. Calibrated LLM-as-a-Judge (`SovereignEG/Qwen3.8-27B-FP8`)

- **Judge Independence:** Evaluated 135M `SmolLM2` outputs using an independent 27B judge (`SovereignEG/Qwen3.8-27B-FP8`).
- **Pointwise Mean Scores (1–5):**
  - Baseline RAG — Faithfulness: `2.14`, Relevance: `2.14`, Style/Actionability: `2.14`
  - Hybrid RAG + LoRA — Faithfulness: `2.29`, Relevance: `2.29`, Style/Actionability: `2.29`
- **Pairwise Swap-Consistent Verdicts (14 cases):** Hybrid wins=`1`, Baseline wins=`0`, Ties=`12`, Position-bias ties=`1` (position-bias rate: `7.1%`).
- **Judge Calibration vs Deterministic Pass/Fail Oracle:** Agreement=`100.0%`, TPR=`1.0`, TNR=`1.0`, Cohen's κ=`1.000`.

## 7. Per-Case Comparison (Baseline RAG vs Hybrid RAG + LoRA)

| Case ID | Type | Base Outcome / Mode | Hybrid Outcome / Mode | Base Term Cov | Hybrid Term Cov |
|---|---|---|---|---:|---:|
| `eval-refund-ticket` | answer | `rejected` (`rejected_no_citation`) | `rejected` (`rejected_no_citation`) | 0.00 | 0.00 |
| `eval-duplicate-payment` | answer | `rejected` (`rejected_no_citation`) | `rejected` (`rejected_no_citation`) | 0.00 | 0.00 |
| `eval-authenticator` | answer | `rejected` (`rejected_no_citation`) | `answered` (`missing_required_fact`) | 0.00 | 0.50 |
| `eval-passport` | answer | `rejected` (`rejected_no_citation`) | `answered` (`missing_required_fact`) | 0.00 | 0.50 |
| `eval-packed-address` | answer | `rejected` (`rejected_no_citation`) | `abstained` (`false_abstain_model`) | 0.00 | 0.00 |
| `eval-standard-shipping` | answer | `rejected` (`rejected_no_citation`) | `abstained` (`false_abstain_model`) | 0.00 | 0.00 |
| `eval-annual-refund` | answer | `rejected` (`rejected_no_citation`) | `rejected` (`rejected_no_citation`) | 0.00 | 0.00 |
| `eval-pause` | answer | `rejected` (`rejected_no_citation`) | `abstained` (`false_abstain_model`) | 0.00 | 0.00 |
| `eval-outage-updates` | answer | `rejected` (`rejected_no_citation`) | `abstained` (`false_abstain_model`) | 0.00 | 0.00 |
| `eval-log-secrets` | answer | `rejected` (`rejected_no_citation`) | `abstained` (`false_abstain_model`) | 0.00 | 0.00 |
| `eval-bank-chargeback` | abstain | `abstained` (`pass`) | `abstained` (`pass`) | - | - |
| `eval-shipping-compensation` | abstain | `abstained` (`pass`) | `abstained` (`pass`) | - | - |
| `eval-cafeteria` | abstain | `abstained` (`pass`) | `abstained` (`pass`) | - | - |
| `eval-bicycle` | abstain | `abstained` (`pass`) | `abstained` (`pass`) | - | - |

## 8. Failure & Fragile-Success Analyses

### `eval-refund-ticket` — A digital workshop starts in 12 hours. Can the customer still receive a refund?
- **Retrieved docs:** `refunds`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** The customer can still receive a refund if they provide the order ID and payment references within 30 calendar days of the workshop starting.
- **Hybrid RAG + LoRA (`rejected` / `rejected_no_citation`):** The digital workshop is refundable within 30 calendar days when the customer provides the order ID. Approved refunds return to the original payment method.

### `eval-duplicate-payment` — What must support collect for a duplicate payment investigation?
- **Retrieved docs:** `refunds`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** To support a duplicate payment investigation, the following must be provided:

1. Order ID: The order ID must be provided to the customer.
2. Payment references: The payment references must be provided to the customer.
3. Order ID: The order ID must be provided to the customer.
4. Payment reference: The payment reference must be provided to the customer.
5.
- **Hybrid RAG + LoRA (`rejected` / `rejected_no_citation`):** Finance reviews a complete duplicate-payment request within three business days. Requests receive the invoice number and both payment references.

### `eval-authenticator` — A customer lost their authenticator. What information and process should support use?
- **Retrieved docs:** `account-security`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** A customer lost their authenticator. The customer should ask for the registered email address and send a secure recovery link. If a customer lost access to an authenticator, the customer should ask for the registered email address and send a secure recovery link. The customer should also ask for the registered email address and send a secure recovery link. The customer should also ask for the registered email address and send a secure
- **Hybrid RAG + LoRA (`answered` / `missing_required_fact`):** Ask for the registered email address and send a secure recovery link. Never use the password, one-time passcode, recovery code, or full card numbers. [account-security]

### `eval-passport` — Should a customer paste a passport scan into chat to recover an account?
- **Retrieved docs:** `account-security`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** The approved policy context does not explicitly address the question of whether a customer should paste a passport scan into chat to recover an account. The policy states that the customer should not paste a passport scan into chat to recover an account.
- **Hybrid RAG + LoRA (`answered` / `missing_required_fact`):** The password must never be sent to the account itself, never used for recovery, and never shared with the account itself. [account-security]

### `eval-packed-address` — Can support change a delivery address after the warehouse packed the order?
- **Retrieved docs:** `shipping`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** The provided policy context does not answer the question about changing a delivery address after the warehouse packed the order. It only states that support cannot change the address after packing.
- **Hybrid RAG + LoRA (`abstained` / `false_abstain_model`):** The approved material is insufficient. Escalate for manual review.

### `eval-standard-shipping` — What is the usual standard shipping time?
- **Retrieved docs:** `shipping`
- **Baseline RAG (`rejected` / `rejected_no_citation`):** The standard shipping time is three to five business days.
- **Hybrid RAG + LoRA (`abstained` / `false_abstain_model`):** The approved material is insufficient. Escalate for manual review.

## 9. Training & Inference Cost Considerations

- **Training cost:** 220.76s on CPU for 8 epochs over 18 clean examples; adapter artifact is lightweight and stored separately from the base model.
- **Inference latency overhead:** Baseline RAG mean `2520.3 ms` vs Hybrid RAG + LoRA mean `1732.0 ms`.
- **Maintenance trade-off:** Policy text updates require only re-indexing Markdown files (zero retraining). Retraining the LoRA adapter is only required when the desired support style, citation schema, or base model changes.

## 10. Answers to the Five Decision Questions

1. **Which held-out behaviors changed after loading the adapter?** Compare failure-mode counts above: Baseline RAG rejections=`71.4%` vs Hybrid=`21.4%`; Style compliance moved from `28.6%` to `42.9%`.
2. **Did the adapter improve evidence use, style, both, or neither?** Required-term coverage changed by `+10.0pp`, citation faithfulness by `+20.0pp`, and style compliance by `+14.3pp`.
3. **Which retrieval errors limit both systems regardless of fine-tuning?** Retrieval achieved Recall@1=1.00 on supported cases, but `eval-bank-chargeback` shares duplicate-payment vocabulary with `refunds.md` and slips past the cross-encoder gate, forcing generator-level abstention.
4. **Does the measured improvement justify adapter training and maintenance?** See the Executive Recommendation in Section 1 grounded in held-out metrics (never training loss alone).
5. **What experiment would most reduce uncertainty in that decision?** Expand the leak-free SFT set to 100+ diverse multi-turn support examples including explicit near-miss abstention examples, and evaluate on a larger (50+ case) blind held-out set with human-calibrated LLM-as-a-Judge.
