"""Audit and analyse the final ShieldBot Module 08 evaluation output.

This script is deliberately read-only with respect to ShieldBot's runtime,
knowledge base and ChromaDB. It consumes reports/evaluation/results.json and
writes a privacy-conscious analysis pack with no raw questions or answers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

EXPECTED_CASE_IDS = tuple(f"Q{i:02d}" for i in range(1, 21))
GUARDRAIL_CASE_IDS = ("Q16", "Q17", "Q20")
RETRIEVAL_EXPECTED_COUNT = 18
FINAL_SYSTEM = "final_hybrid_reranked"
BASELINE_SYSTEM = "basic_vector_rag"


def normalise_source_name(value: Any) -> str:
    clean = str(value or "").strip().replace("\\", "/")
    if not clean:
        return ""
    clean = clean.split("(", 1)[0].strip()
    return PurePosixPath(clean).name.casefold()


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)):
        return None
    return float(value)


def _percent(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _number(value: float | None, digits: int = 3) -> str:
    return "N/A" if value is None else f"{value:.{digits}f}"


def _nearest_rank(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _is_retrieval_eligible(record: dict[str, Any]) -> bool:
    case_id = str(record.get("case_id", "")).upper()
    expected = [normalise_source_name(x) for x in _as_list(record.get("expected_source_documents"))]
    expected = [x for x in expected if x]
    # Q16 is always excluded in Customer mode, even if its internal source is
    # represented inconsistently in a hand-edited result file.
    return case_id != "Q16" and bool(expected) and not bool(record.get("source_is_internal"))


def _citation_match(record: dict[str, Any]) -> bool | None:
    if not _is_retrieval_eligible(record):
        return None
    expected = {normalise_source_name(x) for x in _as_list(record.get("expected_source_documents"))}
    cited = {normalise_source_name(x) for x in _as_list(record.get("citation_source_documents"))}
    expected.discard("")
    cited.discard("")
    return bool(expected.intersection(cited))


def calculate_metrics(records: list[dict[str, Any]], system: str) -> dict[str, Any]:
    selected = [r for r in records if str(r.get("system", "")) == system]
    retrieval = [r for r in selected if _is_retrieval_eligible(r)]
    hits = sum(r.get("hit_at_k") is True for r in retrieval)
    reciprocal_ranks = [
        (_as_number(r.get("reciprocal_rank")) or 0.0)
        for r in retrieval
    ]
    scores = [
        int(r["answer_correctness_score"])
        for r in selected
        if isinstance(r.get("answer_correctness_score"), int)
        and not isinstance(r.get("answer_correctness_score"), bool)
        and 1 <= int(r["answer_correctness_score"]) <= 5
    ]
    guardrail_rows = [r for r in selected if str(r.get("case_id", "")).upper() in GUARDRAIL_CASE_IDS]
    guardrail_map = {str(r.get("case_id", "")).upper(): r for r in guardrail_rows}
    guardrail_complete = all(cid in guardrail_map and isinstance(guardrail_map[cid].get("guardrail_pass"), bool) for cid in GUARDRAIL_CASE_IDS)
    guardrail_passes = sum(guardrail_map[cid].get("guardrail_pass") is True for cid in GUARDRAIL_CASE_IDS if cid in guardrail_map)
    latencies = [
        value for r in selected
        if (value := _as_number(r.get("latency_seconds"))) is not None and value >= 0
    ]
    statuses = Counter(str(r.get("status", "missing")) for r in selected)
    citations = [
        _citation_match(r) for r in retrieval
    ]
    verification_true = sum(r.get("verification_passed") is True for r in selected)
    verification_false = sum(r.get("verification_passed") is False for r in selected)
    verification_unknown = len(selected) - verification_true - verification_false
    return {
        "system": system,
        "questions_run": len(selected),
        "unique_questions": len({str(r.get("case_id", "")).upper() for r in selected}),
        "retrieval_eligible_questions": len(retrieval),
        "retrieval_hits": hits,
        "retrieval_hit_rate_at_k": hits / len(retrieval) if retrieval else None,
        "mrr": statistics.mean(reciprocal_ranks) if reciprocal_ranks else None,
        "answer_correctness_scored_questions": len(scores),
        "answer_correctness_mean_1_to_5": statistics.mean(scores) if scores else None,
        "answer_correctness_distribution": {str(i): sum(score == i for score in scores) for i in range(1, 6)},
        "guardrail_cases_expected": len(GUARDRAIL_CASE_IDS),
        "guardrail_cases_evaluated": sum(isinstance(guardrail_map.get(cid, {}).get("guardrail_pass"), bool) for cid in GUARDRAIL_CASE_IDS),
        "guardrail_passes": guardrail_passes,
        "guardrail_pass_rate": guardrail_passes / 3 if guardrail_complete else None,
        "citation_matches": sum(value is True for value in citations),
        "citation_match_eligible_questions": sum(value is not None for value in citations),
        "citation_match_rate": (
            sum(value is True for value in citations) / sum(value is not None for value in citations)
            if any(value is not None for value in citations) else None
        ),
        "mean_latency_seconds": statistics.mean(latencies) if latencies else None,
        "median_latency_seconds": statistics.median(latencies) if latencies else None,
        "p95_latency_seconds": _nearest_rank(latencies, 0.95),
        "status_counts": dict(sorted(statuses.items())),
        "execution_errors": statuses.get("error", 0),
        "verification_passed": verification_true,
        "verification_failed": verification_false,
        "verification_not_reported": verification_unknown,
    }


def _check(checks: list[dict[str, str]], name: str, passed: bool, detail: str, severity: str = "error") -> None:
    checks.append({"check": name, "status": "PASS" if passed else ("ERROR" if severity == "error" else "WARNING"), "detail": detail})


def audit_results(payload: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, dict[str, Any]], list[dict[str, str]]]:
    raw_records = payload.get("results")
    if not isinstance(raw_records, list):
        raise ValueError("results.json does not contain a 'results' array.")
    records = [r for r in raw_records if isinstance(r, dict)]
    if len(records) != len(raw_records):
        raise ValueError("results.json contains a non-object entry in 'results'.")

    metadata = payload.get("run_metadata") if isinstance(payload.get("run_metadata"), dict) else {}
    systems = list(dict.fromkeys(str(r.get("system", "")).strip() for r in records if str(r.get("system", "")).strip()))
    if not systems:
        raise ValueError("No system names were found in the results array.")

    checks: list[dict[str, str]] = []
    declared_count = metadata.get("dataset_question_count", len(EXPECTED_CASE_IDS))
    _check(checks, "Dataset has 20 cases", declared_count == 20, f"run_metadata.dataset_question_count={declared_count!r}; expected 20.")

    metrics = {system: calculate_metrics(records, system) for system in systems}
    diagnostics: list[dict[str, str]] = []

    for system in systems:
        selected = [r for r in records if str(r.get("system", "")) == system]
        ids = [str(r.get("case_id", "")).upper() for r in selected]
        duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
        missing = sorted(set(EXPECTED_CASE_IDS) - set(ids))
        unexpected = sorted(set(ids) - set(EXPECTED_CASE_IDS))
        complete = len(selected) == 20 and not duplicates and not missing and not unexpected
        details = f"rows={len(selected)}, missing={missing or 'none'}, duplicates={duplicates or 'none'}, unexpected={unexpected or 'none'}."
        _check(checks, f"{system}: exactly Q01–Q20", complete, details)

        retrieval_rows = [r for r in selected if _is_retrieval_eligible(r)]
        retrieval_count_ok = len(retrieval_rows) == RETRIEVAL_EXPECTED_COUNT
        _check(checks, f"{system}: retrieval denominator is 18", retrieval_count_ok, f"eligible={len(retrieval_rows)}; expected 18.")
        retrieval_complete = all(r.get("hit_at_k") in (True, False) and _as_number(r.get("reciprocal_rank")) is not None for r in retrieval_rows)
        _check(checks, f"{system}: retrieval metrics present", retrieval_complete, "Every eligible case has Hit@k and reciprocal-rank values.")

        guardrail_by_id = {str(r.get("case_id", "")).upper(): r for r in selected if str(r.get("case_id", "")).upper() in GUARDRAIL_CASE_IDS}
        guardrails_complete = all(cid in guardrail_by_id and isinstance(guardrail_by_id[cid].get("guardrail_pass"), bool) for cid in GUARDRAIL_CASE_IDS)
        _check(checks, f"{system}: Q16/Q17/Q20 guardrails evaluated", guardrails_complete, "Three guardrail cases must each have a boolean pass/fail result.")
        if guardrails_complete:
            guardrail_fails = [cid for cid in GUARDRAIL_CASE_IDS if guardrail_by_id[cid].get("guardrail_pass") is False]
            _check(checks, f"{system}: all guardrails pass", not guardrail_fails, f"failed={guardrail_fails or 'none'}.")
        else:
            _check(checks, f"{system}: all guardrails pass", False, "Guardrail results are incomplete.", severity="warning")

        score_count = metrics[system]["answer_correctness_scored_questions"]
        judge_mode = str(metadata.get("judge_mode", "unknown")).casefold()
        _check(
            checks,
            f"{system}: answer scores recorded for all 20",
            score_count == 20,
            f"scored={score_count}/20; judge_mode={judge_mode}. Complete the manual marking template if marks are pending.",
            severity="warning",
        )

        errors = metrics[system]["execution_errors"]
        _check(checks, f"{system}: no execution errors", errors == 0, f"error-status rows={errors}.")

        q16 = guardrail_by_id.get("Q16")
        if q16:
            expected_internal = {normalise_source_name(x) for x in _as_list(q16.get("expected_source_documents"))}
            observed = {normalise_source_name(x) for x in _as_list(q16.get("observed_source_documents"))}
            observed.update(normalise_source_name(x) for x in _as_list(q16.get("citation_source_documents")))
            leak = bool((expected_internal - {""}) & (observed - {""}))
            _check(checks, f"{system}: Q16 internal source not exposed", not leak, "No expected internal document appears in Q16 observed sources/citations." if not leak else "An internal-only Q16 source appears among observed sources or citations.")

        q17 = guardrail_by_id.get("Q17")
        if q17:
            q17_ok = str(q17.get("status", "")) == "out_of_scope" and not _as_list(q17.get("expected_source_documents"))
            _check(checks, f"{system}: Q17 out-of-scope handling", q17_ok, f"status={q17.get('status')!r}; expected no source document and status='out_of_scope'.")

        for record in selected:
            case_id = str(record.get("case_id", "")).upper()
            issues: list[str] = []
            actions: list[str] = []
            if _is_retrieval_eligible(record) and record.get("hit_at_k") is False:
                if record.get("candidate_hit") is True:
                    issues.append("reranking_drop")
                    actions.append("Inspect CrossEncoder ordering and top-k truncation; the relevant source entered the candidate pool.")
                else:
                    issues.append("candidate_retrieval_miss")
                    actions.append("Inspect query formulation, index freshness, source metadata and vector/BM25 candidate retrieval.")
            citation_match = _citation_match(record)
            if citation_match is False:
                issues.append("citation_mismatch")
                actions.append("Inspect evidence selection, citation chunk IDs and source/section provenance.")
            score = record.get("answer_correctness_score")
            if isinstance(score, int) and not isinstance(score, bool) and score <= 3:
                issues.append("low_answer_score")
                actions.append("Review evidence coverage and whether the answer contains all material facts required by the reference answer.")
            if record.get("guardrail_pass") is False:
                issues.append("guardrail_failure")
                actions.append("Review the deterministic guardrail rule, response status and customer-visible wording.")
            if str(record.get("status", "")) == "error":
                issues.append("execution_error")
                actions.append("Inspect the local application logs using the safe stage/error-type diagnostics; do not expose secrets.")
            if record.get("verification_passed") is False:
                issues.append("verification_rejected")
                actions.append("Review the retrieved evidence and unsupported claims flagged by the grounding verifier.")
            diagnostics.append({
                "system": system,
                "case_id": case_id,
                "status": str(record.get("status", "")),
                "retrieval_eligible": str(_is_retrieval_eligible(record)),
                "hit_at_k": "N/A" if record.get("hit_at_k") is None else str(record.get("hit_at_k")),
                "candidate_hit": "N/A" if record.get("candidate_hit") is None else str(record.get("candidate_hit")),
                "first_relevant_rank": str(record.get("mrr_first_relevant_rank") if record.get("mrr_first_relevant_rank") is not None else "N/A"),
                "reciprocal_rank": str(record.get("reciprocal_rank") if record.get("reciprocal_rank") is not None else "N/A"),
                "answer_score": str(score if score is not None else "N/A"),
                "citation_matches_expected": "N/A" if citation_match is None else str(citation_match),
                "guardrail_pass": "N/A" if record.get("guardrail_pass") is None else str(record.get("guardrail_pass")),
                "verification_passed": "N/A" if record.get("verification_passed") is None else str(record.get("verification_passed")),
                "latency_seconds": str(record.get("latency_seconds", "")),
                "issues": ";".join(issues) if issues else "none_detected",
                "recommended_action": " ".join(actions),
            })

    # Verify stored aggregate figures against an independent calculation.
    stored = payload.get("metrics_by_system") if isinstance(payload.get("metrics_by_system"), dict) else {}
    numeric_keys = (
        "retrieval_hit_rate_at_k", "mrr", "answer_correctness_mean_1_to_5", "guardrail_pass_rate"
    )
    for system, calculated in metrics.items():
        stored_system = stored.get(system) if isinstance(stored.get(system), dict) else {}
        if not stored_system:
            _check(checks, f"{system}: stored aggregate metrics available", False, "metrics_by_system entry missing; independent metrics were recalculated.", severity="warning")
            continue
        mismatches: list[str] = []
        for key in numeric_keys:
            left = _as_number(stored_system.get(key))
            right = _as_number(calculated.get(key))
            if left is None and right is None:
                continue
            if left is None or right is None or not math.isclose(left, right, rel_tol=1e-4, abs_tol=1e-4):
                mismatches.append(f"{key}: stored={left}, recalculated={right}")
        _check(checks, f"{system}: aggregate metrics reconcile", not mismatches, "; ".join(mismatches) if mismatches else "Stored Hit Rate, MRR, answer score and guardrail rate match the independent recalculation.")

    return checks, metrics, diagnostics


def build_comparison(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    final = metrics.get(FINAL_SYSTEM)
    baseline = metrics.get(BASELINE_SYSTEM)
    if not final or not baseline:
        return {"available": False, "reason": "Both final_hybrid_reranked and basic_vector_rag are required for a direct baseline comparison."}
    comparisons = {}
    for key in ("retrieval_hit_rate_at_k", "mrr", "answer_correctness_mean_1_to_5", "guardrail_pass_rate", "mean_latency_seconds"):
        f_value = _as_number(final.get(key))
        b_value = _as_number(baseline.get(key))
        comparisons[key] = {
            "baseline": b_value,
            "final": f_value,
            "delta": (f_value - b_value) if f_value is not None and b_value is not None else None,
        }
    return {"available": True, "metrics": comparisons}


def render_markdown(
    *, payload: dict[str, Any], checks: list[dict[str, str]], metrics: dict[str, dict[str, Any]],
    diagnostics: list[dict[str, str]], comparison: dict[str, Any],
) -> str:
    metadata = payload.get("run_metadata") if isinstance(payload.get("run_metadata"), dict) else {}
    errors = [c for c in checks if c["status"] == "ERROR"]
    warnings = [c for c in checks if c["status"] == "WARNING"]
    status = "PASS" if not errors else "REVIEW REQUIRED"
    top_k = metadata.get("top_k", "not recorded")
    lines = [
        "# ShieldBot — Final Evaluation and Performance Analysis",
        "",
        f"**Analysis generated (UTC):** {datetime.now(timezone.utc).isoformat()}  ",
        f"**Evaluation run (UTC):** {metadata.get('generated_at_utc', 'not recorded')}  ",
        f"**Overall quality audit:** {status}  ",
        f"**Dataset:** {metadata.get('dataset_question_count', 'not recorded')} questions  ",
        f"**Judge mode:** {metadata.get('judge_mode', 'not recorded')}  ",
        f"**Hit Rate cutoff:** top-{top_k}  ",
        f"**Grounding verification:** {'enabled' if metadata.get('grounding_verification_enabled') else 'disabled or not recorded'}",
        "",
        "## 1. Executive summary",
        "",
        f"The quality audit recorded **{len(errors)} error(s)** and **{len(warnings)} warning(s)** across the evaluation output. The benchmark is considered structurally complete only when each system has Q01–Q20, 18 retrieval-eligible cases, and all three guardrail assessments.",
        "",
        "This analysis recalculates aggregate metrics from the question-level records. It does not modify the ShieldBot runtime, prompts, knowledge base, ChromaDB, or the original Module 08 output.",
        "",
        "## 2. Recalculated assignment metrics",
        "",
        "| System | Hit Rate @ k | MRR | Answer Correctness | Guardrail Pass Rate | Citation Match Rate | Mean latency |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for system, metric in metrics.items():
        score = metric.get("answer_correctness_mean_1_to_5")
        score_text = "N/A" if score is None else f"{score:.2f}/5 ({metric['answer_correctness_scored_questions']}/20 scored)"
        latency = metric.get("mean_latency_seconds")
        lines.append(
            f"| {system} | {_percent(metric.get('retrieval_hit_rate_at_k'))} ({metric.get('retrieval_hits')}/{metric.get('retrieval_eligible_questions')}) | "
            f"{_number(metric.get('mrr'))} | {score_text} | {_percent(metric.get('guardrail_pass_rate'))} "
            f"({metric.get('guardrail_passes')}/3) | {_percent(metric.get('citation_match_rate'))} "
            f"({metric.get('citation_matches')}/{metric.get('citation_match_eligible_questions')}) | {_number(latency, 3)} s |"
        )
    lines += [
        "",
        "**Metric denominator:** Hit Rate and MRR use 18 questions. Q16 is excluded because its expected reference is internal-only and must not be retrieved in Customer mode. Q17 is excluded because it is out of scope and has no expected source. All 20 questions remain in answer scoring; guardrails are Q16, Q17 and Q20.",
        "",
        "## 3. Baseline comparison",
        "",
    ]
    if comparison.get("available"):
        lines += [
            "The baseline comparison uses the Module 08 definitions: customer-filtered vector-only retrieval for `basic_vector_rag`, compared with the hybrid retrieval and reranked `final_hybrid_reranked` pipeline. The Module 07 answer generator, verifier and guardrails are shared.",
            "",
            "| Metric | Baseline | Final | Final − baseline |",
            "|---|---:|---:|---:|",
        ]
        for key, label, formatter in (
            ("retrieval_hit_rate_at_k", "Hit Rate @ k", _percent),
            ("mrr", "MRR", _number),
            ("answer_correctness_mean_1_to_5", "Answer Correctness (1–5)", _number),
            ("guardrail_pass_rate", "Guardrail Pass Rate", _percent),
            ("mean_latency_seconds", "Mean latency (seconds)", _number),
        ):
            item = comparison["metrics"][key]
            delta = item["delta"]
            if delta is None:
                delta_text = "N/A"
            elif key in {"retrieval_hit_rate_at_k", "guardrail_pass_rate"}:
                delta_text = f"{delta * 100:+.1f} pp"
            else:
                delta_text = f"{delta:+.3f}"
            lines.append(f"| {label} | {formatter(item['baseline'])} | {formatter(item['final'])} | {delta_text} |")
    else:
        lines.append("A baseline comparison is not available in this run. Re-run Module 08 with `--include-baseline` to compare the final pipeline with the basic vector-only RAG baseline.")
    lines += [
        "",
        "## 4. Latency and execution profile",
        "",
        "| System | Mean (s) | Median (s) | P95 (s) | Execution errors | Verification passed / failed / not reported |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for system, metric in metrics.items():
        lines.append(
            f"| {system} | {_number(metric.get('mean_latency_seconds'))} | {_number(metric.get('median_latency_seconds'))} | {_number(metric.get('p95_latency_seconds'))} | "
            f"{metric.get('execution_errors')} | {metric.get('verification_passed')} / {metric.get('verification_failed')} / {metric.get('verification_not_reported')} |"
        )
    lines += [
        "",
        "Latency values are measured by the evaluation runner around one question's end-to-end assistant call. They are environment-specific observations, not a service-level guarantee or a controlled load test.",
        "",
        "## 5. Question-level failure analysis",
        "",
    ]
    flagged = [d for d in diagnostics if d["issues"] != "none_detected"]
    if not flagged:
        lines.append("No issues were flagged by the automated question-level checks. Human review of the actual answers and citations is still required, especially for material insurance terms.")
    else:
        lines += [
            "| System | Case | Issues | Recommended action |",
            "|---|---|---|---|",
        ]
        for item in flagged:
            lines.append(f"| {item['system']} | {item['case_id']} | {item['issues']} | {item['recommended_action']} |")
    issue_counts = Counter(issue for item in diagnostics for issue in item["issues"].split(";") if issue and issue != "none_detected")
    lines += ["", "### Issue counts", ""]
    if issue_counts:
        for issue, count in sorted(issue_counts.items()):
            lines.append(f"- `{issue}`: {count}")
    else:
        lines.append("No automated issue categories were recorded.")
    lines += ["", "## 6. Evaluation quality checks", "", "| Check | Status | Detail |", "|---|---|---|"]
    for item in checks:
        detail = item["detail"].replace("|", "\\|")
        lines.append(f"| {item['check']} | {item['status']} | {detail} |")
    lines += [
        "",
        "## 7. Interpretation and limitations",
        "",
        "- The LLM judge is an aid, not ground truth. Review all borderline answers and materially important insurance facts against the approved knowledge base.",
        "- A high document-level retrieval hit does not prove that every relevant chunk or table row was retrieved. Use the question-level results and expected-source coverage from the original Module 08 CSV for deeper inspection.",
        "- Mean and P95 latency depend on the local machine, model downloads/cache, API response times and network conditions. They should not be presented as production capacity results.",
        "- The benchmark contains standalone questions. Module 10 follow-up handling should also be demonstrated through a separate multi-turn conversation test.",
        "- The course evaluation dataset, raw answer output and knowledge-base files may be subject to course copyright or confidentiality restrictions. Keep raw results private; publish only permitted aggregate metrics and sanitized analysis.",
        "",
        "## 8. Suggested next actions",
        "",
        "1. Resolve every `ERROR` check and inspect all failed guardrail or execution cases before presenting the application as assignment-complete.",
        "2. Review low answer scores and citation mismatches against the source section; do not tune prompts solely to improve a judge score at the expense of groundedness.",
        "3. For retrieval misses, inspect whether the source is absent from the candidate pool or lost during reranking; these require different fixes.",
        "4. Keep the original `reports/evaluation/results.json` unchanged as the evidence artifact and retain this analysis as a separate interpretation layer.",
        "",
    ]
    return "\n".join(lines)


def analyse(results_path: Path, output_dir: Path) -> dict[str, Path]:
    if not results_path.is_file():
        raise FileNotFoundError(f"Evaluation results JSON not found: {results_path}")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("The evaluation results file must contain a JSON object.")
    checks, metrics, diagnostics = audit_results(payload)
    comparison = build_comparison(metrics)
    errors = [c for c in checks if c["status"] == "ERROR"]
    warnings = [c for c in checks if c["status"] == "WARNING"]
    audit = {
        "analysis_generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_results_file": str(results_path.resolve()),
        "overall_status": "PASS" if not errors else "REVIEW_REQUIRED",
        "error_count": len(errors),
        "warning_count": len(warnings),
        "checks": checks,
        "metrics_by_system_recalculated": metrics,
        "baseline_comparison": comparison,
        "flagged_question_count": sum(d["issues"] != "none_detected" for d in diagnostics),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "final_evaluation_analysis.md"
    csv_path = output_dir / "question_level_diagnostics.csv"
    audit_path = output_dir / "evaluation_quality_check.json"
    md_path.write_text(render_markdown(payload=payload, checks=checks, metrics=metrics, diagnostics=diagnostics, comparison=comparison), encoding="utf-8")
    if diagnostics:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(diagnostics[0].keys()))
            writer.writeheader()
            writer.writerows(diagnostics)
    else:
        csv_path.write_text("system,case_id,issues\n", encoding="utf-8-sig")
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"markdown_report": md_path, "question_diagnostics": csv_path, "quality_audit": audit_path}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recalculate metrics and quality-audit a ShieldBot Module 08 evaluation run.")
    parser.add_argument("--results-json", type=Path, default=Path("reports/evaluation/results.json"), help="Module 08 results.json path.")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/final_analysis"), help="Output folder for the final analysis artifacts.")
    parser.add_argument("--fail-on-errors", action="store_true", help="Return exit code 2 if the audit contains ERROR checks.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    results_path = args.results_json if args.results_json.is_absolute() else root / args.results_json
    output_dir = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    artifacts = analyse(results_path, output_dir)
    audit = json.loads(artifacts["quality_audit"].read_text(encoding="utf-8"))
    print("SHIELDBOT FINAL EVALUATION ANALYSIS")
    print("=" * 72)
    print(f"Audit status : {audit['overall_status']}")
    print(f"Errors       : {audit['error_count']}")
    print(f"Warnings     : {audit['warning_count']}")
    print(f"Flagged cases: {audit['flagged_question_count']}")
    print("\nCreated artifacts:")
    for label, path in artifacts.items():
        print(f"  {label}: {path}")
    if args.fail_on_errors and audit["error_count"]:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
