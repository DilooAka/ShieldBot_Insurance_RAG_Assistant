"""Start the ShieldBot Gradio customer interface."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.ui.bootstrap import build_customer_runtime  # noqa: E402
from shieldbot.ui.feedback import FeedbackLogger  # noqa: E402
from shieldbot.ui.deployment_security import resolve_launch_auth  # noqa: E402
from shieldbot.ui.gradio_app import SHIELDBOT_CSS, build_gradio_app, build_gradio_theme  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch ShieldBot's verified, customer-facing Gradio chat interface."
    )
    parser.add_argument("--host", default=os.getenv("SHIELDBOT_UI_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("SHIELDBOT_UI_PORT", "7860")))
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a temporary public Gradio share link (requires UI auth credentials in .env).",
    )
    parser.add_argument("--chunks-path", default="storage/ingestion/document_chunks.jsonl")
    parser.add_argument("--database-path", default="storage/chroma_db")
    parser.add_argument("--collection", default=os.getenv("SHIELDBOT_CHROMA_COLLECTION", "shieldbot_knowledge"))
    parser.add_argument("--embedding-model", default=os.getenv("SHIELDBOT_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"))
    parser.add_argument("--reranker-model", default=os.getenv("SHIELDBOT_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    parser.add_argument("--device", default=os.getenv("SHIELDBOT_EMBEDDING_DEVICE", "cpu"))
    parser.add_argument("--reranker-device", default=os.getenv("SHIELDBOT_RERANKER_DEVICE", "cpu"))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("SHIELDBOT_RERANKER_BATCH_SIZE", "16")))
    parser.add_argument("--top-k", type=int, default=int(os.getenv("SHIELDBOT_UI_TOP_K", "5")))
    parser.add_argument("--candidate-k", type=int, default=int(os.getenv("SHIELDBOT_UI_CANDIDATE_K", "15")))
    parser.add_argument("--rrf-k", type=int, default=int(os.getenv("SHIELDBOT_UI_RRF_K", "60")))
    return parser.parse_args()


def main() -> int:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError("python-dotenv is required. Run: uv add python-dotenv") from exc
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    args = parse_args()
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be between 1 and 65535.")
    if args.top_k <= 0 or args.candidate_k < args.top_k:
        raise ValueError("Require candidate-k >= top-k > 0.")
    if args.rrf_k < 0:
        raise ValueError("rrf-k cannot be negative.")
    # Validate exposure before loading large models or opening the API provider.
    launch_auth = resolve_launch_auth(args.host, args.share)
    queue_max_size = int(os.getenv("SHIELDBOT_UI_QUEUE_MAX_SIZE", "50"))
    state_session_capacity = int(os.getenv("SHIELDBOT_UI_STATE_SESSION_CAPACITY", "1000"))
    if queue_max_size <= 0 or state_session_capacity <= 0:
        raise ValueError("UI queue size and state session capacity must be positive integers.")

    print("ShieldBot — Customer Chat Interface")
    print("=" * 56)
    print("Loading the configured LLM provider, local embeddings, ChromaDB and CrossEncoder...")
    runtime = build_customer_runtime(
        project_root=PROJECT_ROOT,
        chunks_path=args.chunks_path,
        database_path=args.database_path,
        collection=args.collection,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
        device=args.device,
        reranker_device=args.reranker_device,
        batch_size=args.batch_size,
    )

    feedback_enabled = os.getenv("SHIELDBOT_FEEDBACK_ENABLED", "true").strip().casefold() not in {
        "0", "false", "no", "off"
    }
    feedback_path = Path(os.getenv("SHIELDBOT_FEEDBACK_LOG_PATH", "storage/feedback/feedback.jsonl"))
    if not feedback_path.is_absolute():
        feedback_path = PROJECT_ROOT / feedback_path
    feedback_max_bytes = int(os.getenv("SHIELDBOT_FEEDBACK_MAX_BYTES", str(5 * 1024 * 1024)))
    feedback_backup_count = int(os.getenv("SHIELDBOT_FEEDBACK_BACKUP_COUNT", "3"))
    feedback_logger = FeedbackLogger(
        feedback_path,
        enabled=feedback_enabled,
        max_bytes=feedback_max_bytes,
        backup_count=feedback_backup_count,
    )

    max_question_chars = int(os.getenv("SHIELDBOT_UI_MAX_QUESTION_CHARS", "2000"))
    max_history_messages = int(os.getenv("SHIELDBOT_UI_MAX_HISTORY_MESSAGES", "40"))
    app = build_gradio_app(
        runtime.assistant,
        feedback_logger,
        max_question_chars=max_question_chars,
        max_history_messages=max_history_messages,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        rrf_k=args.rrf_k,
    )
    app.queue(default_concurrency_limit=1, max_size=queue_max_size)
    print(f"Model: {runtime.provider_model}")
    print(f"Embedding model: {runtime.embedding_model}")
    print(f"Reranker: {runtime.reranker_model}")
    print(f"Ingestion chunks loaded: {runtime.chunk_count:,}")
    print("Customer mode: enforced; internal documents are not available in this interface.")
    print(f"Grounding verification: {'enabled' if runtime.verification_enabled else 'disabled'}")
    print(f"Feedback logging: {'enabled' if feedback_enabled else 'disabled'}")
    print(f"UI authentication: {'enabled' if launch_auth else 'disabled (loopback-only)'}")
    print(f"Queue capacity: {queue_max_size} | State session capacity: {state_session_capacity}")
    print(f"Starting Gradio on http://{args.host}:{args.port}")
    print("Temporary public sharing is " + ("enabled" if args.share else "disabled") + ".")

    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        auth=launch_auth,
        auth_message="Sign in to access the ShieldBot customer assistant.",
        state_session_capacity=state_session_capacity,
        show_error=False,
        quiet=False,
        theme=build_gradio_theme(),
        css=SHIELDBOT_CSS,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
