#!/usr/bin/env python3
"""Judge an auto-regressive log.jsonl using judge settings from scripts/data_gen/config.yaml (1-10 scale).

Writes <log_dir>/judged.jsonl in the schema expected by `multiturnserve arena score`.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

# Reuse the exact prompt, history truncation (1,000 chars), HTTP helper, and parser from judge_responses.py
sys.path.insert(0, str(Path(__file__).resolve().parent / "data_gen"))
from scripts.data_gen.judge_static_pointwise import JUDGE_SYSTEM_PROMPT, format_history, parse_judge_output, post_judge  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Judge auto-regressive log.jsonl using config.yaml judge settings.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    p.add_argument("--log", required=True, help="Run folder containing log.jsonl (e.g. runs/ar/cor_wc100)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent judge API threads")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    jcfg = cfg["judge"]
    log_dir = Path(args.log)
    log_path = log_dir / "log.jsonl"
    out_path = log_dir / "judged.jsonl"

    if not log_path.exists():
        sys.exit(f"Missing {log_path}")

    # Group logged turns by chat_id so every reply is judged in its own routed conversation history
    by_chat: dict[str, list[dict]] = {}
    with open(log_path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_chat.setdefault(r["chat_id"], []).append(r)

    done: set[tuple[str, int]] = set()
    if out_path.exists():
        with open(out_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("judge_score") is not None:
                        done.add((r["chat_id"], int(r["turn"])))

    tasks = []
    for chat_id, rs in by_chat.items():
        rs.sort(key=lambda x: int(x["turn"]))
        for i, r in enumerate(rs):
            key = (chat_id, int(r["turn"]))
            if key in done:
                continue
            history = [{"user": prev["query"], "assistant": prev["text"]} for prev in rs[:i]]
            tasks.append((chat_id, int(r["turn"]), history, r["query"], r["text"]))

    print(
        f"[judge] {log_dir} | judge={jcfg['model_id']} | pending={len(tasks)} (already_done={len(done)})",
        flush=True,
    )
    if not tasks:
        return

    max_hist = int(jcfg.get("max_history_chars", 1000))
    lock = threading.Lock()
    scored = 0
    failed = 0

    def run_one(task: tuple) -> dict:
        chat_id, turn, history, query, reply = task
        user_msg = (
            f"### Conversation History\n{format_history(history, max_hist)}\n\n"
            f"### Current User Query\n{query}\n\n"
            f"### Assistant Reply to Rate\n{reply}"
        )
        raw = None
        last_err = None
        for attempt in range(1, 4):
            try:
                raw = post_judge(
                    base_url=jcfg["base_url"],
                    model_id=jcfg["model_id"],
                    messages=[
                        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    api_key_env=jcfg.get("api_key_env"),
                    temperature=float(jcfg.get("temperature", 0.0)),
                    max_tokens=int(jcfg.get("max_tokens", 4096)),
                    timeout=float(jcfg.get("timeout", 600)),
                    disable_thinking=bool(jcfg.get("disable_thinking", False)),
                    reasoning_effort=jcfg.get("reasoning_effort"),
                )
                break
            except Exception as e:
                last_err = e
                if attempt < 3:
                    time.sleep(min(2 ** attempt, 10))
        if raw is None:
            raise last_err
        score, reasoning, repaired = parse_judge_output(raw)
        return {
            "chat_id": chat_id,
            "turn": turn,
            "judge_score": score,
            "judge_quality": None if score is None else (score - 1) / 9.0,
            "judge_model": jcfg["model_id"],
            "reasoning": reasoning,
            "judge_repaired": repaired,
        }

    with open(out_path, "a") as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_one, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), start=1):
            try:
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                if rec["judge_score"] is not None:
                    scored += 1
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                print(f"[judge] error: {e}", file=sys.stderr, flush=True)
            if idx % 25 == 0 or idx == len(tasks):
                print(f"[judge] {idx}/{len(tasks)} done (scored={scored}, failed={failed})", flush=True)


if __name__ == "__main__":
    main()
