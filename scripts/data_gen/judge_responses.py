#!/usr/bin/env python3
"""Score candidate responses independently on a 1-10 scale with a local vLLM judge (Paper Appendix B)."""
import argparse
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

# Strip Qwen3 reasoning blocks before parsing JSON/score
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Independent 1-10 rubric returning structured JSON with score first (Paper Appendix B)
JUDGE_SYSTEM_PROMPT = (
    "You are an expert evaluator rating a single assistant reply in a multi-turn conversation. "
    "Evaluate helpfulness, correctness, completeness, clarity, and consistency with the prior conversation. "
    "Assign an integer score from 1 (completely wrong, unhelpful, or off-topic) to 10 (excellent, accurate, and thorough). "
    "Respond ONLY with a valid JSON object of the form: "
    '{"score": <integer 1-10>, "reasoning": "<brief 1-3 sentence justification>"}.'
)

def post_judge(base_url: str, model_id: str, messages: list, api_key_env: str | None,
               temperature: float, max_tokens: int, timeout: float, disable_thinking: bool = True,
               reasoning_effort: str | None = None, top_p: float | None = None,
               response_format: dict | None = None, session_id: str | None = None,
               retries: int = 4) -> str:
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None and temperature > 0:
        payload["top_p"] = top_p
    if response_format is not None:
        payload["response_format"] = response_format

    is_cloud_openai = any(h in base_url for h in ("googleapis.com", "openai.com", "anthropic.com"))
    is_router = "router.huggingface.co" in base_url or "openrouter.ai" in base_url
    if reasoning_effort is not None:
        if is_cloud_openai:
            # OpenAI / Gemini OpenAI-compatible APIs use top-level reasoning_effort
            payload["reasoning_effort"] = reasoning_effort
        elif is_router:
            if reasoning_effort in ("off", "none"):
                payload["reasoning"] = {"enabled": False}
            else:
                payload["reasoning"] = {"enabled": True, "effort": reasoning_effort}
        else:
            # Local vLLM (e.g. Qwen4) controls reasoning_effort via chat_template_kwargs
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    elif disable_thinking:
        if is_router:
            payload["reasoning"] = {"enabled": False}
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif is_router:
        payload["reasoning"] = {"enabled": True}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": True}

    headers = {"Content-Type": "application/json"}
    if session_id and not is_cloud_openai and not is_router:
        headers["X-Session-Id"] = session_id
    key = os.environ.get(api_key_env) if api_key_env else None
    if key:
        headers["Authorization"] = f"Bearer {key}"

    url = base_url.rstrip("/") + "/chat/completions"
    body_bytes = json.dumps(payload).encode()
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
                return (data["choices"][0]["message"].get("content") or "").strip()
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:400]
            last_err = RuntimeError(f"{url} HTTP {e.code}: {body}")
            if e.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(min(2 ** attempt, 16))
                continue
            raise last_err from None
        except Exception as e:
            last_err = e
            if attempt < retries:
                time.sleep(min(2 ** attempt, 16))
                continue
            raise
    raise last_err  # pragma: no cover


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
            reasoning_effort=judge_cfg.get("reasoning_effort"),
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
