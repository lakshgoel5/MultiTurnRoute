#!/usr/bin/env python3
"""Print per-lambda model usage (%) for one or more AR evaluation runs.

Usage:
    python3 scripts/model_usage.py <path1> [path2 ...]

Each argument can be a judged.jsonl, a log.jsonl, or a run folder containing them.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def short_name(model: str) -> str:
    if model == "Qwen3-Next-80B-A3B-Instruct":
        return "80B"
    if model.startswith("Qwen3-"):
        return model[len("Qwen3-"):]
    return model


def resolve_files(arg: str) -> tuple[Path, Path | None, Path | None]:
    p = Path(arg)
    if p.is_dir():
        run_dir = p
        log_path = run_dir / "log.jsonl"
        judged_path = run_dir / "judged.jsonl" if (run_dir / "judged.jsonl").exists() else None
    elif p.name == "judged.jsonl":
        run_dir = p.parent
        judged_path = p
        log_path = run_dir / "log.jsonl"
    else:
        run_dir = p.parent
        log_path = p
        judged_path = None
    meta_path = run_dir / "meta.json" if (run_dir / "meta.json").exists() else None
    return log_path, judged_path, meta_path


def print_usage(arg: str) -> None:
    log_path, judged_path, meta_path = resolve_files(arg)
    if not log_path.exists():
        print(f"[error] missing log file: {log_path}", file=sys.stderr)
        return

    judged_keys = None
    if judged_path is not None and judged_path.exists():
        judged_keys = set()
        with open(judged_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    judged_keys.add((r["chat_id"], int(r["turn"])))

    by_lam: dict[float, Counter] = defaultdict(Counter)
    seen_models: list[str] = []
    with open(log_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if judged_keys is not None and (r["chat_id"], int(r["turn"])) not in judged_keys:
                continue
            m = r["model"]
            by_lam[float(r["lam"])][m] += 1
            if m not in seen_models:
                seen_models.append(m)

    if meta_path is not None:
        meta = json.loads(meta_path.read_text())
        models = meta.get("models") or seen_models
        title = f"{log_path.parent.name} ({meta.get('router', '?')})"
    else:
        models = sorted(seen_models)
        title = str(arg)

    cols = [short_name(m) for m in models]
    col_w = [max(6, len(c) + 1) for c in cols]

    print(f"\n=== {title} ===")
    header = f"{'lam':>6}  {'turns':>5}  " + "  ".join(f"{c:>{w}}" for c, w in zip(cols, col_w))
    print(header)
    print("-" * len(header))
    for lam in sorted(by_lam):
        counts = by_lam[lam]
        tot = sum(counts.values())
        vals = [f"{counts[m] / tot * 100:5.1f}%" for m in models]
        print(f"{lam:6.2f}  {tot:5d}  " + "  ".join(f"{v:>{w}}" for v, w in zip(vals, col_w)))


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/model_usage.py <judged.jsonl|log.jsonl|run_dir> [...]", file=sys.stderr)
        sys.exit(1)
    for arg in sys.argv[1:]:
        print_usage(arg)


if __name__ == "__main__":
    main()
