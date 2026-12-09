"""Make one small, real OpenAI API call to verify Module 06 configuration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.llm import OpenAICompatibleChatProvider


def main() -> int:
    provider = OpenAICompatibleChatProvider.from_environment()
    response = provider.complete_json(
        system_prompt=(
            "You are a query rewriting component. Do not answer the question. "
            "Return the required JSON object. The question is standalone, so keep it unchanged."
        ),
        user_prompt=json.dumps(
            {
                "conversation_history": [],
                "latest_customer_question": "What is the waiting period for Health Shield Plus Gold?",
            }
        ),
    )
    parsed = json.loads(response)

    if parsed.get("needs_clarification") is not False:
        raise RuntimeError("The API responded, but the smoke-test output was unexpected.")
    if not isinstance(parsed.get("standalone_query"), str):
        raise RuntimeError("The API response did not contain a valid standalone_query.")

    print("OpenAI API connection: OK")
    print("Configured model:", provider.model)
    print("Reasoning effort:", provider.reasoning_effort)
    print("Returned JSON:", json.dumps(parsed, ensure_ascii=False))
    print("No API key was printed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"OpenAI connection check failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
