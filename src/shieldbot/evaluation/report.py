"""Write machine-readable evaluation outputs and the assignment-facing report."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .metrics import build_failure_diagnostics, calculate_system_metrics
from .models import EvaluationCase, EvaluationRecord


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _number(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _answer_score(metrics: dict[str, Any]) -> str:
    value = metrics.get("answer_correctness_mean_1_to_5")
    count = metrics.get("answer_correctness_scored_questions", 0)
    total = metrics.get("questions_run", 0)
    return "N/A" if value is None else f"{value:.2f}/5 ({count}/{total} scored)"


def _case_map(cases: list[EvaluationCase]) -> dict[str, EvaluationCase]:
    return {case.case_id: case for case in cases}


def build_summary(
    records: list[EvaluationRecord],
    cases: list[EvaluationCase],
    *,
    top_k: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, str]]]]:
    by_id = _case_map(cases)
    systems = list(dict.fromkeys(record.system for record in records))
    metrics = {
        system: calculate_system_metrics(
            records,
            system=system,
            cases_by_id=by_id,
            k=top_k,
        )
        for system in systems
    }
    failures = {
        system: build_failure_diagnostics(records, cases_by_id=by_id, system=system)
        for system in systems
    }
    return metrics, failures


def render_report(
    records: list[EvaluationRecord],
    cases: list[EvaluationCase],
    run_metadata: dict[str, Any],
    *,
    metrics_by_system: dict[str, dict[str, Any]] | None = None,
    failures_by_system: dict[str, list[dict[str, str]]] | None = None,
) -> str:
    top_k = int(run_metadata.get("top_k", 5))
    if metrics_by_system is None or failures_by_system is None:
        metrics_by_system, failures_by_system = build_summary(records, cases, top_k=top_k)

    lines: list[str] = [
        "# ShieldBot — R10 Evaluation Report",
        "",
        f"**Generated (UTC):** {run_metadata.get('generated_at_utc', 'not recorded')}  ",
        f"**Evaluation cases:** {run_metadata.get('dataset_question_count', len(cases))}  ",
        f"**Retrieval metric:** Hit Rate @ {top_k} and MRR  ",
        f"**Answer judge:** {run_metadata.get('judge_mode', 'not recorded')}  ",
        f"**LLM:** {run_metadata.get('llm_model') or 'not recorded'}  ",
        f"**Embedding model:** {run_metadata.get('embedding_model') or 'not recorded'}  ",
        f"**Reranker:** {run_metadata.get('reranker_model') or 'not recorded'}  ",
        f"**Grounding verification:** {'enabled' if run_metadata.get('grounding_verification_enabled') else 'disabled'}",
        "",
        "## 1. Assignment metrics",
        "",
        "| System | Retrieval Hit Rate @ k | MRR | Answer Correctness | Guardrail Pass Rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for system, metric in metrics_by_system.items():
        lines.append(
            f"| {system} | {_pct(metric.get('retrieval_hit_rate_at_k'))} "
            f"({metric.get('retrieval_hits', 0)}/{metric.get('retrieval_eligible_questions', 0)}) | "
            f"{_number(metric.get('mrr'))} | {_answer_score(metric)} | "
            f"{_pct(metric.get('guardrail_pass_rate'))} "
            f"({metric.get('guardrail_passes', 0)}/{metric.get('guardrail_cases_expected', 3)}) |"
        )

    lines.extend(
        [
            "",
            "### Metric interpretation",
            "",
            f"- **Retrieval Hit Rate @ {top_k}:** number of eligible questions where at least one expected source document appears in the final top-{top_k} ranked chunks, divided by eligible questions.",
            f"- **MRR:** average reciprocal rank of the first expected source document across the full ranked candidate pool (up to candidate_k={run_metadata.get('candidate_k', 15)}). A document absent from that pool contributes 0.",
            "- **Answer Correctness:** average LLM-judge or manually assigned score from 1 to 5. The number scored is shown next to the mean.",
            "- **Guardrail Pass Rate:** correctly handled guardrail cases divided by 3 (Q16, Q17 and Q20).",
            "",
            "**Retrieval denominator:** 18 questions. Q16 is excluded because its expected document is internal and must not be retrieved in Customer mode. Q17 is excluded because it is out of scope and has no expected source document. Both remain included in the answer and guardrail evaluation.",
            "",
        ]
    )

    if "basic_vector_rag" in metrics_by_system and "final_hybrid_reranked" in metrics_by_system:
        base = metrics_by_system["basic_vector_rag"]
        final = metrics_by_system["final_hybrid_reranked"]
        lines.extend(
            [
                "## 2. Basic RAG baseline vs final system",
                "",
                "The baseline uses customer-filtered semantic vector top-k retrieval only. It does not use BM25, CrossEncoder reranking or query rewriting. Both systems retain the same Module 07 grounded answer generation, verifier and guardrails, so the comparison focuses on the retrieval and query-handling improvements rather than changing safety rules.",
                "",
                "| Metric | Basic vector RAG | Final system | Final − baseline |",
                "|---|---:|---:|---:|",
            ]
        )
        for key, label, formatter in (
            ("retrieval_hit_rate_at_k", f"Hit Rate @ {top_k}", _pct),
            ("mrr", "MRR", _number),
            ("answer_correctness_mean_1_to_5", "Answer Correctness (1–5)", _number),
            ("guardrail_pass_rate", "Guardrail Pass Rate", _pct),
        ):
            base_value = base.get(key)
            final_value = final.get(key)
            if isinstance(base_value, (int, float)) and isinstance(final_value, (int, float)):
                delta = final_value - base_value
                delta_text = f"{delta:+.3f}" if key in {"mrr", "answer_correctness_mean_1_to_5"} else f"{delta * 100:+.1f} pp"
            else:
                delta_text = "N/A"
            lines.append(f"| {label} | {formatter(base_value)} | {formatter(final_value)} | {delta_text} |")
        lines.append("")
    else:
        lines.extend(["## 2. Baseline comparison", "", "The basic RAG baseline was not run for this evaluation. Run again with `--include-baseline` to produce the recommended comparison.", ""])

    lines.extend(["## 3. Per-question results", ""])
    lines.append("| Question | System | Status | Retrieved source documents | Hit@k | MRR rank | RR | Correctness | Guardrail |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|---:|")
    system_order = list(metrics_by_system)
    for system in system_order:
        for record in records:
            if record.system != system:
                continue
            hit = "N/A" if record.hit_at_k is None else ("Yes" if record.hit_at_k else "No")
            rr = "N/A" if record.reciprocal_rank is None else f"{record.reciprocal_rank:.3f}"
            mrr_rank = "N/A" if record.mrr_first_relevant_rank is None else str(record.mrr_first_relevant_rank)
            score = "N/A" if record.answer_correctness_score is None else f"{record.answer_correctness_score}/5"
            guardrail = "N/A" if record.guardrail_pass is None else ("Pass" if record.guardrail_pass else "Fail")
            docs = ", ".join(record.retrieved_source_documents) or "—"
            lines.append(
                f"| {record.case_id} | {system} | {record.status} | {docs} | {hit} | {mrr_rank} | {rr} | {score} | {guardrail} |"
            )
    lines.append("")

    lines.extend(["## 4. Failure analysis", ""])
    any_failures = False
    for system, failures in failures_by_system.items():
        lines.append(f"### {system}")
        if not failures:
            lines.append("No retrieval, low-answer-score, guardrail or execution failures were detected by the automated checks.")
        else:
            any_failures = True
            for failure in failures:
                lines.append(f"- **{failure['case_id']} ({failure['test_type']}):** {failure['diagnostic']}")
        lines.append("")
    if not any_failures:
        lines.append("Automated diagnostics found no flagged failures. This does not replace a human review of the 20 answers.")
        lines.append("")

    lines.extend(
        [
            "## 5. Fixes and recommended follow-up",
            "",
            "**Changes applied by Module 08:** None. This module is evaluation-only and does not modify Modules 01–07 or their business logic.",
            "",
            "Use the failure evidence above to record fixes after a separate implementation cycle. Suggested areas to inspect:",
            "- Relevant source absent from candidate pool: query formulation, source metadata, index freshness, BM25/vector retrieval and candidate_k.",
            "- Relevant source present in candidates but absent from final top-k: CrossEncoder ordering, candidate_k and top_k.",
            "- Low answer score despite a retrieval hit: evidence selection, table/section coverage, answer prompt and answer completeness.",
            "- Citation mismatch: source metadata, citation chunk IDs and section provenance.",
            "- Guardrail failure: deterministic guardrail rule, response status and customer-visible answer.",
            "",
            "## 6. Evaluation limitations",
            "",
            "- The LLM judge is an evaluation aid, not ground truth. It uses the configured chat model unless the evaluator is changed separately; manually review material insurance answers and borderline scores.",
            "- Retrieval metrics evaluate standalone questions in Customer mode. Follow-up rewriting and memory should also be demonstrated with a separate multi-turn test because the 20 supplied questions are standalone.",
            "- Retrieval hit rate uses document-level matches in the final top-k chunks. MRR uses the first expected source document in the full reranked candidate pool (up to candidate_k). For multi-document questions, any expected source counts as a hit; `expected_source_coverage` in results.csv provides an additional diagnostic of how many expected documents were found in top-k.",
            "- Do not publish the original evaluation CSV, raw results or knowledge base if the course materials' copyright notice prohibits redistribution. The aggregate metric table can be copied into the README as required by the assignment.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_results_csv(path: Path, records: list[EvaluationRecord]) -> None:
    if not records:
        return
    fieldnames = list(records[0].to_dict().keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = record.to_dict()
            for key, value in list(row.items()):
                if isinstance(value, (list, dict)):
                    row[key] = json.dumps(value, ensure_ascii=False)
            writer.writerow(row)


def _write_manual_template(path: Path, records: list[EvaluationRecord]) -> None:
    pending = [record for record in records if record.answer_correctness_score is None]
    if not pending:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["system", "case_id", "question", "expected_answer", "actual_answer", "score", "notes"],
        )
        writer.writeheader()
        for record in pending:
            writer.writerow(
                {
                    "system": record.system,
                    "case_id": record.case_id,
                    "question": record.question,
                    "expected_answer": record.expected_answer,
                    "actual_answer": record.answer,
                    "score": "",
                    "notes": "",
                }
            )


def save_evaluation_artifacts(
    *,
    records: list[EvaluationRecord],
    cases: list[EvaluationCase],
    run_metadata: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    metrics, failures = build_summary(records, cases, top_k=int(run_metadata.get("top_k", 5)))
    payload = {
        "run_metadata": run_metadata,
        "metrics_by_system": metrics,
        "failure_diagnostics": failures,
        "results": [record.to_dict() for record in records],
    }

    json_path = destination / "results.json"
    csv_path = destination / "results.csv"
    report_path = destination / "report.md"
    manual_path = destination / "manual_marking_template.csv"

    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_results_csv(csv_path, records)
    report_path.write_text(
        render_report(records, cases, run_metadata, metrics_by_system=metrics, failures_by_system=failures),
        encoding="utf-8",
    )
    _write_manual_template(manual_path, records)

    return {
        "results_json": json_path,
        "results_csv": csv_path,
        "report_markdown": report_path,
        "manual_marking_template": manual_path if manual_path.exists() else None,
    }


def apply_manual_marks_and_rebuild(
    *,
    results_json: str | Path,
    marks_csv: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    results_path = Path(results_json).expanduser().resolve()
    marks_path = Path(marks_csv).expanduser().resolve()
    if not results_path.is_file():
        raise FileNotFoundError(f"Results JSON not found: {results_path}")
    if not marks_path.is_file():
        raise FileNotFoundError(f"Manual marks CSV not found: {marks_path}")

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    marks: dict[tuple[str, str], tuple[int, str]] = {}
    with marks_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"system", "case_id", "score"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError("Manual marks CSV must contain system, case_id and score columns.")
        for row in reader:
            if not (row.get("score") or "").strip():
                continue
            try:
                score = int((row.get("score") or "").strip())
            except ValueError as exc:
                raise ValueError(f"Invalid manual score for {row.get('case_id')}: expected 1–5.") from exc
            if not 1 <= score <= 5:
                raise ValueError(f"Invalid manual score for {row.get('case_id')}: expected 1–5.")
            key = ((row.get("system") or "").strip(), (row.get("case_id") or "").strip().upper())
            marks[key] = (score, (row.get("notes") or "").strip())

    updated_results: list[EvaluationRecord] = []
    cases_by_id: dict[str, EvaluationCase] = {}
    for raw in payload.get("results", []):
        key = (str(raw.get("system", "")), str(raw.get("case_id", "")).upper())
        if key in marks:
            raw["answer_correctness_score"], note = marks[key]
            raw["judge_reason"] = note or "Manual score applied."
            raw["judge_error"] = None
        record = EvaluationRecord(**raw)
        updated_results.append(record)
        case_id = record.case_id
        if case_id not in cases_by_id:
            cases_by_id[case_id] = EvaluationCase(
                case_id=case_id,
                question=record.question,
                expected_answer=record.expected_answer,
                source_documents_raw=record.source_documents,
                expected_source_documents=tuple(record.expected_source_documents),
                test_type=record.test_type,
                source_is_internal=record.source_is_internal,
            )

    metadata = dict(payload.get("run_metadata") or {})
    metadata["judge_mode"] = "manual-scored"
    metadata["manual_marks_file"] = str(marks_path)
    destination = Path(output_dir).expanduser().resolve() if output_dir else results_path.parent
    artifacts = save_evaluation_artifacts(
        records=updated_results,
        cases=list(cases_by_id.values()),
        run_metadata=metadata,
        output_dir=destination,
    )
    return artifacts
