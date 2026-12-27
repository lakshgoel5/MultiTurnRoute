#!/usr/bin/env python3
"""Print average judge score (1-10) and quality (0-1) per model for one or more judgements.

Usage:
    python3 scripts/judge_scores.py <path1> [path2 ...]

Each argument can be:
  - a relative judged .jsonl file (rows with "models": {model: {judge_score, judge_quality}})
  - a folder containing per-model .jsonl files (e.g. Qwen3-0.6B.jsonl, ...)
  - a single per-model judged .jsonl file
  - an AR judged.jsonl file (joined with sibling log.jsonl)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

MODEL_ORDER = [
    "Qwen3-0.6B",
    "Qwen3-8B",
    "Qwen3-14B",
    "Qwen3-32B",
    "Qwen3-Next-80B-A3B-Instruct",
]


def order_models(models) -> list[str]:
    known = [m for m in MODEL_ORDER if m in models]
    rest = sorted(m for m in models if m not in MODEL_ORDER)
    return known + rest


def add_score(stats: dict, model: str, score, quality) -> None:
    if score is None and quality is None:
        return
    s = float(score) if score is not None else float(quality) * 9.0 + 1.0
    q = float(quality) if quality is not None else (float(score) - 1.0) / 9.0
    stats[model][0] += s
    stats[model][1] += q
    stats[model][2] += 1


def read_jsonl_into(path: Path, stats: dict, ar_models: dict | None = None) -> None:
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if isinstance(r.get("models"), dict):
                for m, info in r["models"].items():
                    if isinstance(info, dict):
                        add_score(stats, m, info.get("judge_score"), info.get("judge_quality"))
            elif "model" in r:
                add_score(stats, r["model"], r.get("judge_score"), r.get("judge_quality"))
            elif ar_models is not None and "chat_id" in r and "turn" in r:
                m = ar_models.get((r["chat_id"], int(r["turn"])))
                if m:
                    add_score(stats, m, r.get("judge_score"), r.get("judge_quality"))


def load_ar_model_map(judged_path: Path) -> dict | None:
    log_path = judged_path.parent / "log.jsonl"
    if not log_path.exists():
        return None
    mapping = {}
    with open(log_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                mapping[(r["chat_id"], int(r["turn"]))] = r["model"]
    return mapping


def print_scores(arg: str) -> None:
    p = Path(arg)
    if not p.exists():
        print(f"[error] not found: {p}", file=sys.stderr)
        return

    stats = defaultdict(lambda: [0.0, 0.0, 0])
    if p.is_dir():
        files = sorted(p.glob("*.jsonl"))
        if not files:
            print(f"[error] no .jsonl files in {p}", file=sys.stderr)
            return
        for fp in files:
            read_jsonl_into(fp, stats)
    else:
        ar_map = load_ar_model_map(p) if p.name == "judged.jsonl" else None
        read_jsonl_into(p, stats, ar_map)

    if not stats:
        print(f"[error] no judge scores found in {p}", file=sys.stderr)
        return

    models = order_models(stats.keys())
    name_w = max(len("model"), max(len(m) for m in models))

    print(f"\n=== {arg} ===")
    header = f"{'model':<{name_w}}  {'avg_score':>9}"
    print(header)
    print("-" * len(header))
    for m in models:
        s_sum, _, n = stats[m]
        print(f"{m:<{name_w}}  {s_sum / n:9.3f}")


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/judge_scores.py <judged_file_or_folder> [...]", file=sys.stderr)
        sys.exit(1)
    for arg in sys.argv[1:]:
        print_scores(arg)


if __name__ == "__main__":
    main()
