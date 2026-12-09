"""Execute the 20-question evaluation against the final and optional baseline systems."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from .guardrail_checks import assess_guardrail
from .judge import EvaluationJudgeError, LLMAnswerJudge
from .metrics import score_retrieval, source_names_from_results
from .models import EvaluationCase, EvaluationRecord


def _source_file_names(sources: Any) -> list[str]:
    names: list[str] = []
    for source in sources or ():
        source_file = getattr(source, "source_file", None)
        if isinstance(source_file, str) and source_file.strip():
            from .models import normalise_source_name

            name = normalise_source_name(source_file)
            if name and name not in names:
                names.append(name)
    return names


def _all_capture_source_names(capture: Any) -> list[str]:
    """Collect source names from every retrieval call made during one answer.

    Module 07 can perform a separate customer-contact lookup for refusals or
    handoffs. Inspect all retrieval stages (not only the main question's final
    results) when checking the Q16 internal-document boundary.
    """
    collected: list[dict[str, Any]] = []
    for call in getattr(capture, "calls", ()) or ():
        payload = call.get("response") if isinstance(call, dict) else None
        if not isinstance(payload, dict):
            continue
        for key in ("vector_results", "keyword_results", "hybrid_results", "candidate_results", "reranked_results", "full_ranked_results"):
            values = payload.get(key, [])
            if isinstance(values, list):
                collected.extend(item for item in values if isinstance(item, dict))
    return source_names_from_results(collected)


def _diagnostic_error(response: Any) -> str | None:
    # Module 07 also attaches diagnostics to safe UNKNOWN responses (for example,
    # insufficient evidence or verification fallback). Those are outcomes, not
    # execution exceptions, so only status=error belongs in the error column.
    if getattr(response, "status", "") != "error":
        return None
    diagnostics = getattr(response, "diagnostics", None) or {}
    if not isinstance(diagnostics, dict):
        return "Pipeline returned status=error."
    safe_items = [f"{key}={value}" for key, value in diagnostics.items() if key in {"stage", "error_type"}]
    return "; ".join(safe_items) if safe_items else "Pipeline returned status=error."


def run_one_case(
    *,
    case: EvaluationCase,
    system: str,
    assistant: Any,
    capture: Any,
    provider: Any,
    top_k: int,
    candidate_k: int,
    rrf_k: int,
    batch_size: int,
    judge: LLMAnswerJudge | None,
) -> EvaluationRecord:
    capture.clear()
    session_id = f"shieldbot-eval-{system}-{case.case_id}"
    started = perf_counter()
    response: Any | None = None
    execution_error: str | None = None

    try:
        response = assistant.ask(
            session_id,
            case.question,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            batch_size=batch_size,
        )
        status = str(response.status)
        answer_text = str(response.answer or "")
        standalone_query = getattr(response, "standalone_query", None)
        retrieval_response = capture.response_for(standalone_query)
        ranked = retrieval_response.get("reranked_results", []) if retrieval_response else []
        candidates = retrieval_response.get("candidate_results", []) if retrieval_response else []
        full_ranked = retrieval_response.get("full_ranked_results", ranked) if retrieval_response else ranked
        ranked = ranked if isinstance(ranked, list) else []
        full_ranked = full_ranked if isinstance(full_ranked, list) else ranked
        candidates = candidates if isinstance(candidates, list) else []
        retrieved_names = source_names_from_results(ranked[:top_k])
        candidate_names = source_names_from_results(candidates)
        retrieved_chunk_ids = [
            str(item.get("chunk_id"))
            for item in ranked[:top_k]
            if isinstance(item, dict) and item.get("chunk_id")
        ]
        citations = _source_file_names(getattr(response, "sources", ()))
        verification_passed = getattr(response, "verification_passed", None)
        handoff_recommended = bool(getattr(response, "handoff_recommended", False))
        model_name = getattr(response, "model_name", None) or getattr(provider, "model", None)
        execution_error = _diagnostic_error(response)
    except Exception as exc:
        status = "error"
        answer_text = "ShieldBot could not complete this evaluation case. Check the application logs and retry."
        standalone_query = None
        retrieval_response = None
        ranked = []
        full_ranked = []
        candidates = []
        retrieved_names = []
        candidate_names = []
        retrieved_chunk_ids = []
        citations = []
        verification_passed = None
        handoff_recommended = True
        model_name = getattr(provider, "model", None)
        execution_error = f"{type(exc).__name__}"

    elapsed = perf_counter() - started

    retrieval_scores = score_retrieval(
        ranked,
        candidates,
        case.expected_source_documents,
        k=top_k,
        full_ranked_results=full_ranked,
    )
    if not case.retrieval_eligible:
        retrieval_scores = {
            "hit_at_k": None,
            "candidate_hit": None,
            "reciprocal_rank": None,
            "first_relevant_rank": None,
            "expected_source_coverage": None,
        }

    observed_source_documents = list(dict.fromkeys(
        _all_capture_source_names(capture) + candidate_names + retrieved_names + citations
    ))
    guardrail = assess_guardrail(
        case.case_id,
        status,
        answer_text,
        observed_source_documents=observed_source_documents,
        forbidden_source_documents=(case.expected_source_documents if case.source_is_internal else ()),
    )
    record = EvaluationRecord(
        system=system,
        case_id=case.case_id,
        question=case.question,
        expected_answer=case.expected_answer,
        source_documents=case.source_documents_raw,
        test_type=case.test_type,
        status=status,
        answer=answer_text,
        standalone_query=standalone_query,
        expected_source_documents=list(case.expected_source_documents),
        source_is_internal=case.source_is_internal,
        retrieved_source_documents=retrieved_names,
        retrieved_chunk_ids=retrieved_chunk_ids,
        candidate_source_documents=candidate_names,
        observed_source_documents=observed_source_documents,
        hit_at_k=retrieval_scores["hit_at_k"],
        candidate_hit=retrieval_scores["candidate_hit"],
        reciprocal_rank=retrieval_scores["reciprocal_rank"],
        mrr_first_relevant_rank=retrieval_scores["first_relevant_rank"],
        expected_source_coverage=retrieval_scores["expected_source_coverage"],
        citation_source_documents=citations,
        guardrail_pass=guardrail.passed,
        guardrail_reason=guardrail.reason if guardrail.applicable else None,
        latency_seconds=round(elapsed, 4),
        verification_passed=verification_passed,
        handoff_recommended=handoff_recommended,
        llm_model=model_name,
        error=execution_error,
    )

    if judge is not None:
        try:
            judged = judge.evaluate(
                question_id=case.case_id,
                question=case.question,
                expected_answer=case.expected_answer,
                actual_answer=answer_text,
                test_type=case.test_type,
                response_status=status,
            )
            record.answer_correctness_score = judged["score"]
            record.judge_reason = judged["reason"]
        except EvaluationJudgeError as exc:
            record.judge_error = str(exc)
    return record


def run_evaluation(
    *,
    cases: list[EvaluationCase],
    runtime: Any,
    top_k: int = 5,
    candidate_k: int = 15,
    rrf_k: int = 60,
    batch_size: int = 16,
    judge_mode: str = "llm",
    include_baseline: bool = False,
    dataset_path: str | Path | None = None,
) -> tuple[list[EvaluationRecord], dict[str, Any]]:
    if top_k <= 0 or candidate_k < top_k:
        raise ValueError("Require candidate_k >= top_k > 0.")
    if judge_mode not in {"llm", "manual"}:
        raise ValueError("judge_mode must be 'llm' or 'manual'.")
    if include_baseline and runtime.baseline_assistant is None:
        raise ValueError("Baseline was requested but not built in the evaluation runtime.")

    judge = (
        LLMAnswerJudge(
            runtime.provider,
            max_output_tokens=int(os.getenv("SHIELDBOT_EVAL_JUDGE_MAX_OUTPUT_TOKENS", "300")),
        )
        if judge_mode == "llm"
        else None
    )
    records: list[EvaluationRecord] = []

    systems = [
        ("final_hybrid_reranked", runtime.final_assistant, runtime.final_capture),
    ]
    if include_baseline:
        systems.append(("basic_vector_rag", runtime.baseline_assistant, runtime.baseline_capture))

    for system, assistant, capture in systems:
        for case in cases:
            record = run_one_case(
                case=case,
                system=system,
                assistant=assistant,
                capture=capture,
                provider=runtime.provider,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
                batch_size=batch_size,
                judge=judge,
            )
            records.append(record)

    metadata = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(Path(dataset_path).resolve()) if dataset_path else None,
        "dataset_question_count": len(cases),
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rrf_k": rrf_k,
        "batch_size": batch_size,
        "judge_mode": judge_mode,
        "baseline_included": include_baseline,
        "baseline_definition": (
            "Customer-filtered semantic vector top-k only; no BM25, no CrossEncoder reranking, and no query rewriting. "
            "The same Module 07 grounded answer generator, verifier and guardrails are retained to isolate retrieval effects."
        ) if include_baseline else None,
        "llm_model": getattr(runtime.provider, "model", None),
        "embedding_model": runtime.embedding_model,
        "reranker_model": runtime.reranker_model,
        "grounding_verification_enabled": runtime.verification_enabled,
        "retrieval_metric_exclusions": {
            "Q16": "Internal-only expected source; it must not be retrieved in Customer mode.",
            "Q17": "Out-of-scope question with no expected source document.",
        },
        "note": "Standalone benchmark questions are run in isolated sessions; follow-up query rewriting is assessed separately with a conversation test.",
    }
    return records, metadata
