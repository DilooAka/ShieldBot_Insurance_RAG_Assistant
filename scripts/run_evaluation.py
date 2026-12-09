"""Run ShieldBot's complete R10 evaluation benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.evaluation.dataset import load_evaluation_cases  # noqa: E402
from shieldbot.evaluation.report import save_evaluation_artifacts  # noqa: E402
from shieldbot.evaluation.runtime import build_evaluation_runtime  # noqa: E402
from shieldbot.evaluation.runner import run_evaluation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate ShieldBot against all 20 assignment questions."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("data/evaluation/shieldbot_evaluation_set.csv"),
        help="Path to the supplied shieldbot_evaluation_set.csv.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--chunks-path", type=Path, default=Path("storage/ingestion/document_chunks.jsonl"))
    parser.add_argument("--database-path", type=Path, default=Path("storage/chroma_db"))
    parser.add_argument("--collection", default="shieldbot_knowledge")
    parser.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--reranker-device", default="cpu")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=15)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--include-baseline",
        action="store_true",
        help="Also run the basic vector-only RAG baseline for comparison (additional model calls).",
    )
    parser.add_argument(
        "--judge-mode",
        choices=("llm", "manual"),
        default="llm",
        help="Use the configured LLM as a 1–5 answer judge, or create a manual marking template.",
    )
    parser.add_argument(
        "--skip-grounding-verification",
        action="store_true",
        help="Disable the Module 07 verifier for an experiment. Not recommended for the main evaluation.",
    )
    return parser.parse_args()


def _print_summary(metrics: dict[str, dict[str, object]]) -> None:
    print("\nSHIELDBOT R10 EVALUATION SUMMARY")
    print("=" * 88)
    print(f"{'System':<26} {'Hit Rate @k':>14} {'MRR':>10} {'Answer (1–5)':>15} {'Guardrail':>12}")
    print("-" * 88)
    for system, item in metrics.items():
        hit = item.get("retrieval_hit_rate_at_k")
        mrr = item.get("mrr")
        answer = item.get("answer_correctness_mean_1_to_5")
        guardrail = item.get("guardrail_pass_rate")
        hit_text = "N/A" if hit is None else f"{float(hit) * 100:.1f}%"
        mrr_text = "N/A" if mrr is None else f"{float(mrr):.3f}"
        answer_text = "N/A" if answer is None else f"{float(answer):.2f}"
        guardrail_text = "N/A" if guardrail is None else f"{float(guardrail) * 100:.1f}%"
        print(f"{system:<26} {hit_text:>14} {mrr_text:>10} {answer_text:>15} {guardrail_text:>12}")
    print("=" * 88)


def main() -> int:
    args = parse_args()
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("Require candidate-k >= top-k > 0.")
    if args.rrf_k < 0 or args.batch_size <= 0:
        raise ValueError("rrf-k must be >= 0 and batch-size must be > 0.")

    dataset_path = args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    chunks_path = args.chunks_path if args.chunks_path.is_absolute() else PROJECT_ROOT / args.chunks_path
    database_path = args.database_path if args.database_path.is_absolute() else PROJECT_ROOT / args.database_path

    cases = load_evaluation_cases(dataset_path, require_all_twenty=True)
    print(f"Loaded {len(cases)} evaluation questions from {dataset_path}")
    print("Retrieval-eligible questions: 18 (Q16 internal-only and Q17 out-of-scope are excluded)")
    print("Loading ShieldBot Modules 03–07...")

    runtime = build_evaluation_runtime(
        project_root=PROJECT_ROOT,
        chunks_path=chunks_path,
        database_path=database_path,
        collection=args.collection,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        reranker_device=args.reranker_device,
        batch_size=args.batch_size,
        include_baseline=args.include_baseline,
        skip_grounding_verification=args.skip_grounding_verification,
    )

    print("Running answer evaluation. This makes live calls to the configured LLM.")
    if args.judge_mode == "llm":
        print("LLM-as-a-judge is enabled; one additional judge request is made for each result.")
    if args.include_baseline:
        print("Basic vector RAG baseline enabled; this increases answer-generation and judge calls.")

    records, metadata = run_evaluation(
        cases=cases,
        runtime=runtime,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
        batch_size=args.batch_size,
        judge_mode=args.judge_mode,
        include_baseline=args.include_baseline,
        dataset_path=dataset_path,
    )
    artifacts = save_evaluation_artifacts(
        records=records,
        cases=cases,
        run_metadata=metadata,
        output_dir=output_dir,
    )

    from shieldbot.evaluation.report import build_summary

    metrics, _ = build_summary(records, cases, top_k=args.top_k)
    _print_summary(metrics)
    print("\nEvaluation outputs:")
    for label, path in artifacts.items():
        if path:
            print(f"  {label}: {path}")
    if any(record.judge_error for record in records):
        print("\nWARNING: One or more judge calls failed. Review judge_error in results.csv; a manual marking template was created.")
    print("\nModule 08 is evaluation-only; it has not changed Modules 01–07.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
