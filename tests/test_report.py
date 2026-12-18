"""Fast offline unit tests for Phase 6: automated Markdown report generation."""

from src.report import render_evaluation_report


def _minimal_payload() -> dict:
    case_base = {
        "case_id": "eval-standard-shipping",
        "question": "What is the usual standard shipping time?",
        "should_abstain": False,
        "outcome": "rejected",
        "decision_correct": False,
        "required_term_coverage": 0.0,
        "forbidden_hits": [],
        "citation_faithfulness": 0.0,
        "style_compliance": 0.0,
        "failure_mode": "rejected_no_citation",
        "cited_ids": [],
        "retrieved_doc_ids": ["shipping"],
        "final_answer": "The approved material is insufficient. Escalate for manual review.",
        "raw_draft": "Standard shipping takes three to five business days.",
        "latency_ms": 150.0,
    }
    case_hyb = {
        **case_base,
        "outcome": "answered",
        "decision_correct": True,
        "required_term_coverage": 1.0,
        "citation_faithfulness": 1.0,
        "style_compliance": 1.0,
        "failure_mode": "pass",
        "cited_ids": ["shipping"],
        "final_answer": "Standard shipping takes three to five business days. [shipping]",
        "raw_draft": "Standard shipping takes three to five business days. [shipping]",
        "latency_ms": 165.0,
    }
    return {
        "config": {
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "rrf_k": 60,
            "top_k": 3,
            "min_score": 0.30,
            "min_coverage": 0.25,
        },
        "data_audit": {
            "n_documents": 6,
            "document_ids": ["refunds", "shipping"],
            "n_train_raw": 16,
            "n_train_clean": 13,
            "excluded_train_ids": ["train-shipping-01"],
            "leakage_threshold": 0.80,
            "n_eval_cases": 1,
            "n_supported": 1,
            "n_unsupported": 0,
        },
        "training": {
            "base_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
            "base_model_revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
            "lora_rank": 8,
            "lora_alpha": 16,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable_params": 921600,
            "total_params": 135436608,
            "trainable_pct": 0.6805,
            "epochs": 8,
            "learning_rate": 0.0002,
            "random_seed": 42,
            "n_train_examples": 13,
            "loss_history": [1.6, 0.4],
            "duration_s": 120.0,
        },
        "retrieval": {
            "metrics": {"recall@1": 1.0, "recall@3": 1.0, "mrr": 1.0},
            "supported_min_score": 0.45,
            "supported_max_score": 8.93,
            "unsupported_min_score": -11.29,
            "unsupported_max_score": 3.01,
            "near_miss_scores": {
                "eval-shipping-compensation": -5.06,
                "eval-bank-chargeback": 3.01,
            },
        },
        "systems": {
            "baseline_rag": {
                "decision_accuracy": 0.0,
                "false_answer_rate": 0.0,
                "false_abstain_rate": 1.0,
                "asymmetric_cost": 1,
                "mean_required_term_coverage": 0.0,
                "forbidden_claim_rate": 0.0,
                "citation_faithfulness": 0.0,
                "style_compliance": 0.0,
                "rejection_rate": 1.0,
                "mean_latency_ms": 150.0,
                "p95_latency_ms": 150.0,
                "failure_mode_counts": {"rejected_no_citation": 1},
                "per_case": [case_base],
            },
            "hybrid_rag_lora": {
                "decision_accuracy": 1.0,
                "false_answer_rate": 0.0,
                "false_abstain_rate": 0.0,
                "asymmetric_cost": 0,
                "mean_required_term_coverage": 1.0,
                "forbidden_claim_rate": 0.0,
                "citation_faithfulness": 1.0,
                "style_compliance": 1.0,
                "rejection_rate": 0.0,
                "mean_latency_ms": 165.0,
                "p95_latency_ms": 165.0,
                "failure_mode_counts": {"pass": 1},
                "per_case": [case_hyb],
            },
        },
        "judge": {"status": "skipped"},
    }


def test_render_evaluation_report_contains_required_sections() -> None:
    md = render_evaluation_report(_minimal_payload())
    assert "## 1. Executive Recommendation" in md
    assert "## 3. Isolated Retrieval Evaluation" in md
    assert "## 4. Aggregate System Comparison" in md
    assert "## 5. Failure-Mode Taxonomy" in md
    assert "## 8. Failure & Fragile-Success Analyses" in md
    assert "## 10. Answers to the Five Decision Questions" in md
    assert "eval-standard-shipping" in md
    assert "KEEP" in md
