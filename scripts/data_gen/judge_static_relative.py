#!/usr/bin/env python3
"""Side-by-side relative 1-10 judging of all candidate responses in a single prompt.

For each turn:
  1. Loads all candidate responses from --responses-dir.
  2. Deterministically shuffles candidates into anonymized labels A..E (seeded by turn_id)
     to eliminate position bias.
  3. Sends truncated history + current query + all 5 responses in one prompt using the
     `judge:` configuration in scripts/data_gen/config.yaml.
  4. Parses strict JSON with a comparative summary + per-response 1-10 scores & justifications,
     maps A..E back to real model names, and writes one JSON line per turn to --out.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "data_gen"))
from scripts.data_gen.judge_static_pointwise import THINK_RE, format_history, post_judge  # noqa: E402

LABELS = ["A", "B", "C", "D", "E", "F", "G", "H"]

RELATIVE_SYSTEM_PROMPT = (
    "You are an expert evaluator comparing 5 anonymized assistant replies (Response A through Response E) "
    "to the same user query in a multi-turn conversation.\n\n"
    "Compare all 5 responses side-by-side on:\n"
    "1. Accuracy & truthfulness (factual errors, math/code correctness, hallucinations).\n"
    "2. Instruction following & multi-turn consistency (explicit constraints, formatting, prior context).\n"
    "3. Completeness, depth, and clarity (penalize truncation, fluff, repetition, or missed parts).\n\n"
    "Assign each response an integer score from 1 (completely wrong, unhelpful, or off-topic) "
    "to 10 (excellent, accurate, and thorough).\n"
    "IMPORTANT — Relative calibration:\n"
    "- Evaluate responses BOTH on absolute quality AND relative to one another.\n"
    "- If one response is noticeably more accurate, thorough, or follows constraints better than another, "
    "give it a clearly higher score rather than grouping them both at 9 or 10.\n"
    "- Reserve 10 for genuinely standout replies with no real flaws; only assign identical scores when two "
    "responses are truly equal in quality.\n\n"
    "Respond ONLY with a valid JSON object matching this exact schema:\n"
    "{\n"
    '  "comparison_summary": "<2-3 concise sentences highlighting the key quality differences across A-E>",\n'
    '  "scores": {\n'
    '    "A": {"score": <integer 1-10>, "reasoning": "<1-2 concise sentences explaining score relative to others>"},\n'
    '    "B": {"score": <integer 1-10>, "reasoning": "<1-2 concise sentences>"},\n'
    '    "C": {"score": <integer 1-10>, "reasoning": "<1-2 concise sentences>"},\n'
    '    "D": {"score": <integer 1-10>, "reasoning": "<1-2 concise sentences>"},\n'
    '    "E": {"score": <integer 1-10>, "reasoning": "<1-2 concise sentences>"}\n'
    "  }\n"
    "}"
)


def parse_relative_output(raw_text: str, active_labels: list[str]) -> tuple[str, dict[str, dict]] | None:
    cleaned = THINK_RE.sub("", raw_text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    obj = None
    try:
        obj = json.loads(cleaned)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    if isinstance(obj, dict) and isinstance(obj.get("scores"), dict):
        scores_obj = obj["scores"]
        parsed: dict[str, dict] = {}
        ok = True
        for lab in active_labels:
            entry = scores_obj.get(lab)
            if isinstance(entry, dict):
                val = entry.get("score")
                reason = str(entry.get("reasoning") or "").strip()
            elif isinstance(entry, (int, float)):
                val = entry
                reason = ""
            else:
                ok = False
                break
            try:
                score = int(round(float(val)))
            except Exception:
                ok = False
                break
            if not (1 <= score <= 10):
                ok = False
                break
            parsed[lab] = {"score": score, "reasoning": reason}
        if ok:
            summary = str(obj.get("comparison_summary") or "").strip()
            return summary, parsed

    # Fallback when an unescaped quote in comparison_summary/reasoning broke json.loads():
    # require explicit "A": { "score": N (1-10) for ALL active labels inside the scores section.
    scores_pos = cleaned.find('"scores"')
    search_region = cleaned[scores_pos:] if scores_pos != -1 else cleaned
    fallback: dict[str, dict] = {}
    for lab in active_labels:
        m = re.search(rf'"{re.escape(lab)}"\s*:\s*\{{\s*"score"\s*:\s*(10|[1-9])\b', search_region)
        if not m:
            return None
        fallback[lab] = {"score": int(m.group(1)), "reasoning": ""}
    sm = re.search(r'"comparison_summary"\s*:\s*"(.*?)"\s*,\s*"scores"', cleaned, re.DOTALL)
    summary = sm.group(1).strip() if sm else ""
    return summary, fallback


def load_done_tids(out_path: Path, expected_models: list[str]) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with open(out_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            sc = r.get("models") or {}
            if all(m in sc and sc[m].get("judge_score") is not None for m in expected_models):
                done.add(r["turn_id"])
    return done


def export_per_model(rel_jsonl: Path, out_dir: Path, models: list[str]) -> None:
    """Convert combined relative-judge JSONL into per-model <model>.jsonl files for build_dataset.py."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Deduplicate by turn_id (keep latest valid record)
    by_model: dict[str, dict[str, dict]] = {m: {} for m in models}
    with open(rel_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r["turn_id"]
            jmodel = r.get("judge_model", "")
            for m, entry in (r.get("models") or {}).items():
                if m in by_model and entry.get("judge_score") is not None:
                    s = int(entry["judge_score"])
                    by_model[m][tid] = {
                        "turn_id": tid,
                        "conversation_id": r["conversation_id"],
                        "turn": int(r["turn"]),
                        "model": m,
                        "judge_model": jmodel,
                        "judge_score": s,
                        "judge_expected_score": float(s),
                        "judge_quality": float(entry["judge_quality"]),
                        "judge_repaired": False,
                        "judge_reasoning": entry.get("judge_reasoning", ""),
                    }
    for m in models:
        out_file = out_dir / f"{m}.jsonl"
        with open(out_file, "w") as f:
            for rec in by_model[m].values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[relative-judge] exported {len(by_model[m]):,} turns -> {out_file}", flush=True)


def build_relative_json_schema(active_labels: list[str]) -> dict:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "relative_scores",
            "schema": {
                "type": "object",
                "properties": {
                    "comparison_summary": {"type": "string"},
                    "scores": {
                        "type": "object",
                        "properties": {
                            lab: {
                                "type": "object",
                                "properties": {
                                    "score": {"type": "integer", "minimum": 1, "maximum": 10},
                                    "reasoning": {"type": "string"},
                                },
                                "required": ["score", "reasoning"],
                            }
                            for lab in active_labels
                        },
                        "required": active_labels,
                    },
                },
                "required": ["comparison_summary", "scores"],
            },
        },
    }


def clip_middle(text: str, max_chars: int) -> str:
    """Keep head (70%) + tail (30%) so both opening context and ending/truncation stay visible."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.70)
    tail = max(0, max_chars - head)
    return text[:head] + "\n...[truncated for judge context limit]...\n" + (text[-tail:] if tail else "")


def format_recent_history(history: list, max_msg_chars: int, max_total_chars: int) -> str:
    """Keep the most recent turns within max_total_chars so 40-turn histories don't blow context."""
    if not history:
        return "(none — this is turn 1)"
    kept: list[str] = []
    used = 0
    for idx in range(len(history), 0, -1):
        pair = history[idx - 1]
        u = pair["user"][:max_msg_chars]
        a = pair["assistant"][:max_msg_chars]
        entry = f"[Turn {idx}] User: {u}\n[Turn {idx}] Assistant: {a}"
        if kept and used + len(entry) + 2 > max_total_chars:
            break
        if len(entry) > max_total_chars:
            entry = clip_middle(entry, max_total_chars)
        kept.append(entry)
        used += len(entry) + 2
    kept.reverse()
    if len(kept) < len(history):
        omitted = len(history) - len(kept)
        return f"(earlier {omitted} turn(s) omitted for length)\n\n" + "\n\n".join(kept)
    return "\n\n".join(kept)


def build_user_prompt(turn: dict, active_labels: list[str], label_to_model: dict[str, str],
                      responses: dict[str, dict[str, str]], max_hist_msg: int,
                      max_prompt_chars: int) -> str:
    tid = turn["turn_id"]
    # Allocate budget cleanly: history <= 18%, query <= 22%, remaining >= 60% split evenly across models
    max_hist_total = max(1500, int(max_prompt_chars * 0.18))
    max_query = max(2000, int(max_prompt_chars * 0.22))

    hist_str = format_recent_history(turn.get("history") or [], max_hist_msg, max_hist_total)
    query_str = clip_middle(turn["query"], max_query)

    rem = max(len(active_labels) * 1000, max_prompt_chars - len(hist_str) - len(query_str))
    raw_resps = {lab: responses[label_to_model[lab]][tid] for lab in active_labels}
    if sum(len(v) for v in raw_resps.values()) > rem:
        per_resp = max(1000, rem // len(active_labels))
        raw_resps = {lab: clip_middle(v, per_resp) for lab, v in raw_resps.items()}

    blocks = [f"### Response {lab}\n{raw_resps[lab]}" for lab in active_labels]
    return (
        f"### Conversation History\n{hist_str}\n\n"
        f"### Current User Query\n{query_str}\n\n"
        + "\n\n".join(blocks)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Side-by-side relative 1-10 judging across all 5 candidate models.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    p.add_argument("--turns", default="data_gen/all_turns.jsonl")
    p.add_argument("--responses-dir", default="data_gen/full/responses")
    p.add_argument("--out", default="data_gen/full/judged_qwen4_relative.jsonl")
    p.add_argument("--split", choices=["train", "test"], default=None, help="Optional split filter (train or test)")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="Optional cap on number of turns (for smoke testing)")
    p.add_argument("--reasoning-effort", default=None, help="Override judge reasoning_effort (e.g. off, low, high, xhigh)")
    p.add_argument("--temperature", type=float, default=None, help="Override judge temperature")
    p.add_argument("--max-tokens", type=int, default=None, help="Override judge max_tokens")
    p.add_argument("--max-prompt-chars", type=int, default=36000,
                   help="Max total user prompt chars so input+output fits inside 16384-tok context")
    p.add_argument("--no-json-schema", action="store_true", help="Disable structured json_schema output constraint")
    p.add_argument("--export-judged-dir", default=None,
                   help="Optional dir to also export per-model <model>.jsonl files for build_dataset.py")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    models = list(cfg["models"].keys())
    jcfg = dict(cfg["judge"])
    if args.reasoning_effort is not None:
        jcfg["reasoning_effort"] = args.reasoning_effort
    if args.temperature is not None:
        jcfg["temperature"] = args.temperature
    if args.max_tokens is not None:
        jcfg["max_tokens"] = args.max_tokens

    turns = [json.loads(line) for line in open(args.turns) if line.strip()]
    if args.split:
        turns = [t for t in turns if t.get("split") == args.split]
    if args.limit > 0:
        turns = turns[: args.limit]
    tids = {t["turn_id"] for t in turns}

    # Load only the needed responses
    resp_dir = Path(args.responses_dir)
    responses: dict[str, dict[str, str]] = {m: {} for m in models}
    for m in models:
        with open(resp_dir / f"{m}.jsonl") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r["turn_id"] in tids:
                    responses[m][r["turn_id"]] = r.get("text", "")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_tids(out_path, models)
    todo = [
        t for t in turns
        if t["turn_id"] not in done and all(t["turn_id"] in responses[m] for m in models)
    ]

    active_labels = LABELS[: len(models)]
    max_hist = int(jcfg.get("max_history_chars", 1000))
    # Give enough room for thinking + 5 short justifications in JSON
    max_tokens = max(int(jcfg.get("max_tokens", 2048)), 3072)
    is_local_vllm = not any(
        h in jcfg["base_url"] for h in ("router.huggingface.co", "openrouter.ai", "googleapis.com", "openai.com")
    )
    use_schema = (not args.no_json_schema) and bool(jcfg.get("use_json_schema", is_local_vllm))
    resp_fmt = build_relative_json_schema(active_labels) if use_schema else None
    temp = float(jcfg.get("temperature", 0.0))
    top_p = float(jcfg.get("top_p", 0.95)) if temp > 0 else None

    print(
        f"[relative-judge] judge={jcfg['model_id']} @ {jcfg['base_url']} | "
        f"effort={jcfg.get('reasoning_effort', 'default')} temp={temp} max_tok={max_tokens} schema={use_schema} | "
        f"split={args.split or 'all'} | models={len(models)} | "
        f"total={len(turns):,} done={len(done):,} todo={len(todo):,} workers={args.workers}",
        flush=True,
    )
    if not todo:
        if args.export_judged_dir:
            export_per_model(out_path, Path(args.export_judged_dir), models)
        return

    lock = threading.Lock()
    ok, failed = 0, 0
    t0 = time.time()
    log_every = 100 if len(todo) > 1000 else 20

    def process_turn(turn: dict) -> dict:
        tid = turn["turn_id"]
        # Deterministic shuffle per turn_id to remove position bias
        seed_int = int(hashlib.md5(tid.encode("utf-8")).hexdigest()[:8], 16)
        shuffled = list(models)
        random.Random(seed_int).shuffle(shuffled)
        label_to_model = dict(zip(active_labels, shuffled))

        parsed = None
        last_raw = ""
        budget = int(args.max_prompt_chars)
        for attempt in range(3):
            user_prompt = build_user_prompt(
                turn, active_labels, label_to_model, responses, max_hist, budget
            )
            try:
                last_raw = post_judge(
                    base_url=jcfg["base_url"],
                    model_id=jcfg["model_id"],
                    messages=[
                        {"role": "system", "content": RELATIVE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    api_key_env=jcfg.get("api_key_env"),
                    temperature=temp,
                    max_tokens=max_tokens,
                    timeout=float(jcfg.get("timeout", 180)),
                    disable_thinking=bool(jcfg.get("disable_thinking", True)),
                    reasoning_effort=jcfg.get("reasoning_effort"),
                    top_p=top_p,
                    response_format=resp_fmt,
                    session_id=turn.get("conversation_id"),
                )
            except RuntimeError as e:
                if "maximum context length" in str(e) and attempt < 2:
                    budget = max(8000, int(budget * 0.55))
                    continue
                raise
            parsed = parse_relative_output(last_raw, active_labels)
            if parsed is not None:
                break
            # If output was truncated/empty (likely near context ceiling), shrink prompt once
            if attempt == 0 and len(user_prompt) > 20000:
                budget = max(14000, int(budget * 0.65))

        if parsed is None:
            raise RuntimeError(f"Failed to parse 5-model JSON: {last_raw[:300]}")

        summary, by_label = parsed
        by_model = {}
        for lab, m in label_to_model.items():
            s = by_label[lab]["score"]
            by_model[m] = {
                "label": lab,
                "judge_score": s,
                "judge_quality": round((s - 1) / 9.0, 6),
                "judge_reasoning": by_label[lab]["reasoning"],
            }

        return {
            "turn_id": tid,
            "conversation_id": turn["conversation_id"],
            "turn": int(turn["turn"]),
            "judge_model": jcfg["model_id"],
            "label_map": label_to_model,
            "comparison_summary": summary,
            "models": by_model,
        }

    with open(out_path, "a") as f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(process_turn, t): t["turn_id"] for t in todo}
        for fut in as_completed(futures):
            tid = futures[fut]
            try:
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
                    if ok % log_every == 0 or ok == len(todo):
                        dt = max(time.time() - t0, 1e-6)
                        rate = ok / dt
                        eta_m = (len(todo) - ok - failed) / max(rate, 1e-6) / 60.0
                        print(
                            f"[relative-judge] progress: {ok:,}/{len(todo):,} "
                            f"(failed={failed}, {rate:.2f} turns/s, ETA={eta_m:.1f}m)",
                            flush=True,
                        )
            except Exception as e:
                with lock:
                    failed += 1
                    print(f"[relative-judge] ERROR on {tid}: {e}", flush=True)

    print(f"[relative-judge] finished -> {out_path} (ok={ok:,}, failed={failed})", flush=True)
    if args.export_judged_dir:
        export_per_model(out_path, Path(args.export_judged_dir), models)


if __name__ == "__main__":
    main()
