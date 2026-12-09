"""Apply manual 1–5 marks to an existing run without calling the application again."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from shieldbot.evaluation.report import apply_manual_marks_and_rebuild  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild ShieldBot evaluation results from manual answer marks.")
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--marks-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_path = args.results_json if args.results_json.is_absolute() else PROJECT_ROOT / args.results_json
    marks_path = args.marks_csv if args.marks_csv.is_absolute() else PROJECT_ROOT / args.marks_csv
    output_dir = args.output_dir
    if output_dir is not None and not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    artifacts = apply_manual_marks_and_rebuild(
        results_json=results_path,
        marks_csv=marks_path,
        output_dir=output_dir,
    )
    print("Manual marks applied. No ShieldBot or LLM requests were made.")
    for label, path in artifacts.items():
        if path:
            print(f"  {label}: {path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, OSError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
