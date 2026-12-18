"""CLI entrypoint for the Northstar Hybrid Support Assistant.

Commands:
  audit     - Validate all 3 data layers and report semantic train/eval leakage.
  train     - Run real local PEFT LoRA fine-tuning on clean training examples.
  ask       - Query either `baseline_rag` or `hybrid_rag_lora` on one question.
  evaluate  - Benchmark Baseline RAG vs Hybrid RAG + LoRA (+ optional live LLM-as-a-Judge)
              and generate `reports/evaluation_report.md`.
"""

import json
from pathlib import Path
from typing import Any

import click

from src.chunking import chunk_documents, summarize_chunks
from src.config import Settings, load_settings
from src.data_audit import audit_data_layers
from src.embeddings import SentenceTransformerEmbedder
from src.evaluation import evaluate_system
from src.gating import decide
from src.generation import LocalCausalLMGenerator
from src.judge import (
    OpenAICompatibleJudgeClient,
    compute_judge_calibration,
    judge_pairwise_with_swap,
    judge_pointwise,
)
from src.lexical import BM25Index
from src.pipeline import SupportAssistantPipeline
from src.prompts import format_evidence_context
from src.report import render_evaluation_report
from src.reranking import CrossEncoderReranker
from src.retrieval import Retriever, compute_retrieval_metrics
from src.safety import screen_candidates
from src.training import train_lora_adapter
from src.vectorstore import open_vector_store


def _build_retriever(settings: Settings, embedder: SentenceTransformerEmbedder, documents: list[Any]):
    chunks = chunk_documents(documents, settings.chunking)
    store = open_vector_store(
        settings.vector_storage_path,
        embedder,
        include_title=settings.retrieval.include_title,
    )
    store.rebuild(chunks)
    bm25 = BM25Index(chunks, include_title=settings.retrieval.include_title)
    reranker = CrossEncoderReranker(settings.reranker_model, settings.reranker_revision)
    retriever = Retriever(settings.retrieval, store, bm25, reranker)
    return retriever, store, chunks


@click.group()
def cli() -> None:
    """Northstar Hybrid Support Assistant (RAG + LoRA + SOTA Evals)."""


def _extra_training_files(settings: Settings) -> tuple[Path, ...]:
    aug = settings.project_root / "data_augmented" / "near_miss_abstentions.jsonl"
    return (aug,) if aug.is_file() else ()


@cli.command()
def audit() -> None:
    """Validate all three data layers and print the leakage audit."""
    settings = load_settings(Path.cwd())
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    docs, clean_train, cases, report = audit_data_layers(
        settings.knowledge_base_dir,
        settings.training_file,
        settings.evaluation_file,
        embedder=embedder,
        leakage_threshold=settings.leakage_threshold,
        exclude_near_duplicates=settings.exclude_near_duplicates,
        manual_exclusions=settings.manual_exclusions,
        extra_training_files=_extra_training_files(settings),
    )
    chunks = chunk_documents(docs, settings.chunking)
    summary = summarize_chunks(docs, chunks)
    click.echo(f"Documents: {report.n_documents} -> {', '.join(report.document_ids)}")
    click.echo(f"Chunks: {summary.n_chunks} (min={summary.min_chars}, mean={summary.mean_chars}, max={summary.max_chars})")
    click.echo(f"Train: {report.n_train_raw} raw -> {report.n_train_clean} clean")
    click.echo(f"Excluded train IDs: {', '.join(report.excluded_train_ids) or 'none'}")
    click.echo(f"Eval cases: {report.n_eval_cases} ({report.n_supported} supported, {report.n_unsupported} unsupported)")


@cli.command()
def train() -> None:
    """Train the local PEFT LoRA adapter on clean, leak-free training examples."""
    settings = load_settings(Path.cwd())
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    _, clean_train, _, report = audit_data_layers(
        settings.knowledge_base_dir,
        settings.training_file,
        settings.evaluation_file,
        embedder=embedder,
        leakage_threshold=settings.leakage_threshold,
        exclude_near_duplicates=settings.exclude_near_duplicates,
        manual_exclusions=settings.manual_exclusions,
        extra_training_files=_extra_training_files(settings),
    )
    summary = train_lora_adapter(settings, clean_train, audit_report=report)
    click.echo(f"Saved adapter to: {summary.adapter_path}")
    click.echo(f"Trainable: {summary.trainable_params:,} / {summary.total_params:,} ({summary.trainable_pct:.4f}%)")
    click.echo(f"Loss history: {list(summary.loss_history)}")
    click.echo(f"Duration: {summary.duration_s}s")


@cli.command()
@click.argument("question")
@click.option("--mode", type=click.Choice(["baseline_rag", "hybrid_rag_lora"]), default="hybrid_rag_lora")
def ask(question: str, mode: str) -> None:
    """Ask a single support question using either Baseline RAG or Hybrid RAG + LoRA."""
    settings = load_settings(Path.cwd())
    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    docs, _, _, _ = audit_data_layers(
        settings.knowledge_base_dir,
        settings.training_file,
        settings.evaluation_file,
        embedder=None,
    )
    retriever, store, _ = _build_retriever(settings, embedder, docs)
    try:
        adapter_path = settings.adapter_path if mode == "hybrid_rag_lora" else None
        gen = LocalCausalLMGenerator(settings.base_model, settings.base_model_revision, adapter_path)
        pipe = SupportAssistantPipeline(mode, gen, retriever, settings.gate, settings.lora.max_new_tokens)  # type: ignore[arg-type]
        rec = pipe.answer(question)
        click.echo(f"Mode: {rec.system_name} | Outcome: {rec.outcome} | Latency: {rec.latency_ms} ms")
        click.echo(f"Retrieved: {', '.join(rec.retrieved_doc_ids) or 'none'} | Cited: {', '.join(rec.cited_ids) or 'none'}")
        click.echo(f"Answer: {rec.final_answer}")
    finally:
        store.close()


def _run_judge_on_payload(settings: Settings, payload: dict[str, Any]) -> dict[str, Any]:
    """Run pointwise + position-swapped pairwise Qwen3.8 judging on a saved benchmark payload."""
    if not settings.judge.is_configured:
        return {"status": "skipped"}

    client = OpenAICompatibleJudgeClient(settings.judge)
    base_cases = payload["systems"]["baseline_rag"]["per_case"]
    hyb_map = {r["case_id"]: r for r in payload["systems"]["hybrid_rag_lora"]["per_case"]}
    ctx_map = payload.get("context_by_case", {})

    base_pw = []
    hyb_pw = []
    pairwise = []
    ref_pass: list[bool] = []
    jdg_pass: list[bool] = []

    for idx, bc in enumerate(base_cases, start=1):
        cid = bc["case_id"]
        hc = hyb_map[cid]
        ctx = ctx_map.get(cid, "")
        click.echo(f"  [Judge {idx}/{len(base_cases)}] {cid}...", err=False)

        bp = judge_pointwise(client, bc["question"], ctx, bc["final_answer"], bc["should_abstain"])
        hp = judge_pointwise(client, hc["question"], ctx, hc["final_answer"], hc["should_abstain"])
        pw = judge_pairwise_with_swap(
            client, cid, bc["question"], ctx, bc["final_answer"], hc["final_answer"], bc["should_abstain"]
        )

        base_pw.append(bp.model_dump(mode="json"))
        hyb_pw.append(hp.model_dump(mode="json"))
        pairwise.append(pw.model_dump(mode="json"))

        ref_pass.append(bc["failure_mode"] == "pass")
        jdg_pass.append(bp.faithfulness >= 4 and bp.relevance >= 4)
        ref_pass.append(hc["failure_mode"] == "pass")
        jdg_pass.append(hp.faithfulness >= 4 and hp.relevance >= 4)

    def _means(items: list[dict[str, Any]]) -> dict[str, float]:
        n = len(items)
        return {
            k: round(sum(x[k] for x in items) / n, 2)
            for k in ("faithfulness", "relevance", "style_actionability")
        }

    pw_counts: dict[str, int] = {}
    for p in pairwise:
        w = p["final_winner"]
        pw_counts[w] = pw_counts.get(w, 0) + 1
    bias_rate = round(sum(1 for p in pairwise if p["position_bias_detected"]) / len(pairwise), 4)
    cal = compute_judge_calibration(ref_pass, jdg_pass)

    return {
        "status": "live",
        "model": settings.judge.model,
        "baseline_means": _means(base_pw),
        "hybrid_means": _means(hyb_pw),
        "pairwise_counts": pw_counts,
        "position_bias_rate": bias_rate,
        "calibration": cal.model_dump(mode="json"),
        "pairwise_cases": pairwise,
    }


@cli.command()
@click.option("--with-judge/--no-judge", default=False, help="Run optional live LLM-as-a-Judge.")
@click.option("--include-base-only/--no-base-only", default=True, help="Also benchmark base model without RAG.")
def evaluate(with_judge: bool, include_base_only: bool) -> None:
    """Run the full held-out benchmark and write `reports/evaluation_report.md`."""
    settings = load_settings(Path.cwd())
    manifest_path = settings.adapter_path / "training_manifest.json"
    if not manifest_path.is_file():
        raise click.ClickException(f"No trained adapter found at {settings.adapter_path}. Run `train` first.")
    training_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    embedder = SentenceTransformerEmbedder(settings.embedding_model, settings.embedding_revision)
    docs, _, cases, audit_report = audit_data_layers(
        settings.knowledge_base_dir,
        settings.training_file,
        settings.evaluation_file,
        embedder=embedder,
        leakage_threshold=settings.leakage_threshold,
        exclude_near_duplicates=settings.exclude_near_duplicates,
        manual_exclusions=settings.manual_exclusions,
        extra_training_files=_extra_training_files(settings),
    )

    retriever, store, _ = _build_retriever(settings, embedder, docs)
    try:
        # 1. Isolated retrieval evaluation
        retrieved_by_case = {}
        context_by_case = {}
        sup_scores: list[float] = []
        unsup_scores: list[float] = []
        near_miss_scores: dict[str, float] = {}

        for case in cases:
            cands = retriever.retrieve(case.question)
            retrieved_by_case[case.id] = cands
            safety = screen_candidates(cands)
            gate_dec = decide(case.question, safety.evidence, settings.gate)
            sup_ids = set(gate_dec.supporting_ids)
            sup_ev = [e for e in safety.evidence if e.candidate.chunk.chunk_id in sup_ids]
            context_by_case[case.id] = format_evidence_context(sup_ev) if gate_dec.answerable else ""
            top_score = cands[0].score if cands else -99.0
            if case.should_abstain:
                unsup_scores.append(top_score)
                if case.id in {"eval-bank-chargeback", "eval-shipping-compensation"}:
                    near_miss_scores[case.id] = round(top_score, 2)
            else:
                sup_scores.append(top_score)

        retrieval_metrics = compute_retrieval_metrics(cases, retrieved_by_case, ks=(1, 3))

        # 2. Baseline RAG (and optional Base-Only)
        base_gen = LocalCausalLMGenerator(settings.base_model, settings.base_model_revision, None)
        systems_out: dict[str, Any] = {}

        if include_base_only:
            click.echo("Running arm 1/3: base_only (no RAG)...")
            bo_pipe = SupportAssistantPipeline("base_only", base_gen, None, settings.gate, settings.lora.max_new_tokens)
            bo_recs = {c.id: bo_pipe.answer(c.question) for c in cases}
            systems_out["base_only"] = evaluate_system("base_only", cases, bo_recs).model_dump(mode="json")

        click.echo("Running arm 2/3: baseline_rag...")
        rag_base_pipe = SupportAssistantPipeline("baseline_rag", base_gen, retriever, settings.gate, settings.lora.max_new_tokens)
        base_recs = {c.id: rag_base_pipe.answer(c.question) for c in cases}
        base_summary = evaluate_system("baseline_rag", cases, base_recs)
        systems_out["baseline_rag"] = base_summary.model_dump(mode="json")

        # 3. Hybrid RAG + LoRA (exact same retriever, gate, prompt, citation validator)
        click.echo("Running arm 3/3: hybrid_rag_lora...")
        lora_gen = LocalCausalLMGenerator(settings.base_model, settings.base_model_revision, settings.adapter_path)
        hybrid_pipe = SupportAssistantPipeline("hybrid_rag_lora", lora_gen, retriever, settings.gate, settings.lora.max_new_tokens)
        hybrid_recs = {c.id: hybrid_pipe.answer(c.question) for c in cases}
        hybrid_summary = evaluate_system("hybrid_rag_lora", cases, hybrid_recs)
        systems_out["hybrid_rag_lora"] = hybrid_summary.model_dump(mode="json")

        payload: dict[str, Any] = {
            "config": {
                "embedding_model": settings.embedding_model,
                "reranker_model": settings.reranker_model,
                "rrf_k": settings.retrieval.rrf_k,
                "top_k": settings.retrieval.top_k,
                "min_score": settings.gate.min_score,
                "min_coverage": settings.gate.min_coverage,
            },
            "data_audit": audit_report.model_dump(mode="json"),
            "training": training_manifest,
            "retrieval": {
                "metrics": retrieval_metrics,
                "supported_min_score": min(sup_scores),
                "supported_max_score": max(sup_scores),
                "unsupported_min_score": min(unsup_scores),
                "unsupported_max_score": max(unsup_scores),
                "near_miss_scores": near_miss_scores,
            },
            "context_by_case": context_by_case,
            "systems": systems_out,
            "judge": {"status": "skipped"},
        }

        # Save deterministic results FIRST so they are never lost if a live judge call fails.
        reports_dir = settings.project_root / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "benchmark_results.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "evaluation_report.md").write_text(
            render_evaluation_report(payload), encoding="utf-8"
        )
        click.echo("Saved deterministic benchmark to reports/benchmark_results.json")

        if with_judge:
            payload["judge"] = _run_judge_on_payload(settings, payload)
            (reports_dir / "benchmark_results.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
            (reports_dir / "evaluation_report.md").write_text(
                render_evaluation_report(payload), encoding="utf-8"
            )
            click.echo("Updated report with calibrated LLM-as-a-Judge results.")
    finally:
        store.close()


@cli.command()
def judge() -> None:
    """Run calibrated LLM-as-a-Judge on the already-saved `reports/benchmark_results.json`."""
    settings = load_settings(Path.cwd())
    results_path = settings.project_root / "reports" / "benchmark_results.json"
    if not results_path.is_file():
        raise click.ClickException("Run `evaluate` first to produce reports/benchmark_results.json.")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    payload["judge"] = _run_judge_on_payload(settings, payload)
    results_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (settings.project_root / "reports" / "evaluation_report.md").write_text(
        render_evaluation_report(payload), encoding="utf-8"
    )
    click.echo("Updated reports/benchmark_results.json and reports/evaluation_report.md with judge results.")


if __name__ == "__main__":
    cli()
