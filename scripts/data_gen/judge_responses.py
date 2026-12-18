#!/usr/bin/env python3
"""Score candidate responses independently on a 1-10 scale with a local vLLM judge (Paper Appendix B)."""
import argparse
import json
import os
import re
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

# Strip Qwen3 reasoning blocks before parsing JSON/score
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Independent 1-10 rubric returning structured JSON with score first (Paper Appendix B)
JUDGE_SYSTEM_PROMPT = (
    "You are a strict, calibrated evaluator rating a single assistant reply in a multi-turn conversation "
    "(covering open-ended chat, coding, technical QA, writing, and roleplay).\n\n"
    "Judge the reply against the full conversation history and current user query on:\n"
    "1. Accuracy & truthfulness: check for factual errors, wrong math/code, or fabricated citations, APIs, or links.\n"
    "2. Multi-turn consistency & instruction following: verify it respects prior turns, tone/roleplay continuity, "
    "and explicit constraints (e.g., format, length, 'no preamble', or rules set in earlier turns). If the user switches to a new standalone topic or simple greeting, judge only against the current query — do NOT penalize it for not referencing unrelated earlier turns.\n"
    "3. Completeness & depth: check whether all parts of the query are substantively answered, not just skimmed.\n"
    "4. Execution quality: penalize mid-sentence truncation, repetition loops, fluff, or unnecessary refusals.\n\n"
    "Do NOT reward confident tone, length, or clean formatting when the substance is flawed, generic, or incomplete. "
    "Use the full 1-10 scale:\n"
    "- 1-2: Wrong, incoherent, off-topic, severe repetition loop, or completely ignores the request/context.\n"
    "- 3-4: Major factual/code errors, fabricated details, heavy truncation, or misses key constraints/prior context.\n"
    "- 5-6: Partially helpful or surface-level; noticeable omissions, weak depth, minor fabrications, or ignores formatting rules.\n"
    "- 7: Solid, accurate, and useful, with minor gaps, slight verbosity/preamble issues, or room for clearer/deeper coverage.\n"
    "- 8: Strong, accurate, complete, and well-aligned with the conversation; only trivial nitpicks.\n"
    "- 9: Excellent — thorough, precise, directly follows every instruction and prior-turn detail with no real flaws.\n"
    "- 10: Exceptional and flawless; reserve 10 only for genuinely standout replies where nothing meaningful could be improved.\n\n"
    "First identify concrete flaws or omissions, then assign the score. "
    "Respond ONLY with a valid JSON object of the form:\n"
    '{"reasoning": "<2-4 concise sentences: briefly evaluate accuracy, completeness, and any real flaws, then strengths>", "score": <integer 1-10>}'
)


def post_judge(base_url: str, model_id: str, messages: list, api_key_env: str | None,
               temperature: float, max_tokens: int, timeout: float, disable_thinking: bool) -> str:
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    headers = {"Content-Type": "application/json"}
    key = os.environ.get(api_key_env) if api_key_env else None
    if key:
        headers["Authorization"] = f"Bearer {key}"

    url = base_url.rstrip("/") + "/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
            return (data["choices"][0]["message"].get("content") or "").strip()
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:400]
        raise RuntimeError(f"{url} HTTP {e.code}: {body}") from None


def format_history(history: list, max_chars: int) -> str:
    # Paper Appendix B: truncate each prior message to 1,000 characters
    if not history:
        return "(none — this is turn 1)"
    lines = []
    for i, pair in enumerate(history, start=1):
        u = pair["user"][:max_chars]
        a = pair["assistant"][:max_chars]
        lines.append(f"[Turn {i}] User: {u}\n[Turn {i}] Assistant: {a}")
    return "\n\n".join(lines)


def parse_judge_output(raw_text: str) -> tuple[int | None, str, bool]:
    # Returns (score_1_to_10, reasoning, repaired_flag)
    cleaned = THINK_RE.sub("", raw_text or "").strip()
    # Strip markdown code fences if the judge wrapped the JSON
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    # 1. Try direct JSON parse
    try:
        obj = json.loads(cleaned)
        score = int(round(float(obj["score"])))
        if 1 <= score <= 10:
            return score, str(obj.get("reasoning") or "").strip(), False
    except Exception:
        pass

    # 2. Fallback: extract first JSON object substring
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            score = int(round(float(obj["score"])))
            if 1 <= score <= 10:
                return score, str(obj.get("reasoning") or "").strip(), True
        except Exception:
            pass

    # 3. Fallback: explicit "score": N (safe even if reasoning was cut off; never grabs random digits)
    m = re.search(r'"score"\s*:\s*(10|[1-9])\b', cleaned)
    if m:
        return int(m.group(1)), cleaned[:300], True
    return None, cleaned[:300], True


def load_done_ids(path: Path) -> set:
    # Only skip turns that already have a valid score so nulls are retried automatically
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                if rec.get("judge_score") is not None:
                    done.add(rec["turn_id"])
    return done


def judge_model_responses(model_name: str, turns_by_id: dict, resp_file: Path, out_file: Path,
                          judge_cfg: dict, workers: int) -> None:
    if not resp_file.exists():
        print(f"[{model_name}] skipping — no responses file at {resp_file}", flush=True)
        return

    out_file.parent.mkdir(parents=True, exist_ok=True)
    responses = [json.loads(line) for line in open(resp_file) if line.strip()]
    done = load_done_ids(out_file)
    todo = [r for r in responses if r["turn_id"] not in done and r["turn_id"] in turns_by_id]

    model_id = judge_cfg["model_id"]
    base_url = judge_cfg["base_url"]
    max_hist = int(judge_cfg.get("max_history_chars", 1000))
    print(f"[judge:{model_name}] judge={model_id} url={base_url} | total={len(responses)} done={len(done)} todo={len(todo)}",
          flush=True)
    if not todo:
        return

    lock = threading.Lock()
    ok, failed = 0, 0

    def process_one(resp: dict) -> dict:
        turn = turns_by_id[resp["turn_id"]]
        user_prompt = (
            f"Conversation history:\n{format_history(turn['history'], max_hist)}\n\n"
            f"Current User Query:\n{turn['query']}\n\n"
            f"Assistant Reply to Rate:\n{resp['text']}"
        )
        raw = post_judge(
            base_url=base_url,
            model_id=model_id,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            api_key_env=judge_cfg.get("api_key_env"),
            temperature=judge_cfg.get("temperature", 0.0),
            max_tokens=judge_cfg.get("max_tokens", 512),
            timeout=judge_cfg.get("timeout", 180),
            disable_thinking=judge_cfg.get("disable_thinking", True),
        )
        score, reasoning, repaired = parse_judge_output(raw)
        # Normalize 1-10 score to [0, 1] for MultiTurnRoute training (judge_quality)
        quality = None if score is None else round((score - 1) / 9.0, 6)
        return {
            "turn_id": resp["turn_id"],
            "model": model_name,
            "judge_model": model_id,
            "judge_score": score,
            "judge_expected_score": float(score) if score is not None else None,
            "judge_quality": quality,
            "judge_repaired": repaired,
            "judge_reasoning": reasoning,
        }

    with open(out_file, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_one, r): r["turn_id"] for r in todo}
        for fut in as_completed(futures):
            tid = futures[fut]
            try:
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
                    if ok % 25 == 0 or ok == len(todo):
                        print(f"[judge:{model_name}] progress: {ok}/{len(todo)} (failed={failed})", flush=True)
            except Exception as e:
                with lock:
                    failed += 1
                    print(f"[judge:{model_name}] ERROR on {tid}: {e}", flush=True)

    print(f"[judge:{model_name}] finished -> {out_file} (ok={ok}, failed={failed})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Score candidate responses with local vLLM judge.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    p.add_argument("--turns", default="data_gen/raw_turns.jsonl")
    p.add_argument("--responses-dir", default="data_gen/responses")
    p.add_argument("--out-dir", default="data_gen/judged")
    p.add_argument("--models", nargs="*", help="subset of models to judge (default: all in config)")
    p.add_argument("--judge-url", help="override judge vLLM base URL")
    p.add_argument("--judge-model", help="override judge vLLM model ID")
    p.add_argument("--workers", type=int, default=8, help="concurrent judge requests")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    judge_cfg = dict(cfg.get("judge", {}))
    if args.judge_url:
        judge_cfg["base_url"] = args.judge_url
    if args.judge_model:
        judge_cfg["model_id"] = args.judge_model

    turns = [json.loads(line) for line in open(args.turns) if line.strip()]
    turns_by_id = {t["turn_id"]: t for t in turns}

    models = args.models or list(cfg["models"].keys())
    resp_dir, out_dir = Path(args.responses_dir), Path(args.out_dir)
    for m in models:
        judge_model_responses(m, turns_by_id, resp_dir / f"{m}.jsonl", out_dir / f"{m}.jsonl",
                              judge_cfg, args.workers)


if __name__ == "__main__":
    main()
