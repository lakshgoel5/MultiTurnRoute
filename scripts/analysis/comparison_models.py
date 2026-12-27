#!/usr/bin/env python3
"""Print AUDC, QNC, QNC_hull, and peak_quality from score.json for one or more AR run folders.

Usage:
    python3 scripts/ar_scores.py <run_dir_or_score.json> [...]
"""
import json
import sys
from pathlib import Path


def fmt(val) -> str:
    return "-" if val is None else f"{float(val):.4f}"


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 scripts/ar_scores.py <run_dir_or_score.json> [...]", file=sys.stderr)
        sys.exit(1)

    rows = []
    for arg in sys.argv[1:]:
        p = Path(arg)
        sp = p / "score.json" if p.is_dir() else p
        if not sp.exists():
            print(f"[skip] missing {sp}", file=sys.stderr)
            continue
        d = json.loads(sp.read_text())
        name = sp.parent.name if sp.name == "score.json" else sp.name
        rows.append((
            name,
            fmt(d.get("AUDC")),
            fmt(d.get("QNC")),
            fmt(d.get("QNC_hull")),
            fmt(d.get("peak_quality")),
        ))

    if not rows:
        sys.exit(1)

    w = max(len("run"), max(len(r[0]) for r in rows))
    header = f"{'run':<{w}}  {'AUDC':>8}  {'QNC':>8}  {'QNC_hull':>8}  {'peak':>8}"
    print(header)
    print("-" * len(header))
    for name, audc, qnc, qnc_h, peak in rows:
        print(f"{name:<{w}}  {audc:>8}  {qnc:>8}  {qnc_h:>8}  {peak:>8}")


if __name__ == "__main__":
    main()
