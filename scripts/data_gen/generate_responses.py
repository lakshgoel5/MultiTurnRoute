#!/usr/bin/env python3
"""Generate candidate model responses on shared dialogue context via local vLLM (Paper Eq. 10)."""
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

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def post_chat(base_url: str, model_id: str, messages: list, api_key_env: str | None,
              temperature: float, max_tokens: int, timeout: float, disable_thinking: bool) -> dict:
    # OpenAI-compatible POST /v1/chat/completions call to local vLLM server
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
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")[:400]
        raise RuntimeError(f"{url} HTTP {e.code}: {body}") from None


def build_messages(turn: dict) -> list:
    # Paper Eq. 10: shared context uses original dataset answers for all prior turns
    msgs = []
    for pair in turn["history"]:
        msgs.append({"role": "user", "content": pair["user"]})
        msgs.append({"role": "assistant", "content": pair["assistant"]})
    msgs.append({"role": "user", "content": turn["query"]})
    return msgs


def load_done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            if line.strip():
                done.add(json.loads(line)["turn_id"])
    return done


def run_model(model_name: str, model_id: str, base_url: str, turns: list, out_file: Path, gen_cfg: dict, workers: int) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_file)
    todo = [t for t in turns if t["turn_id"] not in done]
    print(f"[{model_name}] Starting ({model_id} at {base_url}): {len(todo)} todo, {len(done)} already done",
          flush=True)
    if not todo:
        return

    lock = threading.Lock()
    ok, failed = 0, 0

    def process_one(turn: dict) -> dict:
        msgs = build_messages(turn)
        r = post_chat(
            base_url=base_url,
            model_id=model_id,
            messages=msgs,
            api_key_env=gen_cfg.get("api_key_env"),
            temperature=gen_cfg.get("temperature", 0.0),
            max_tokens=gen_cfg.get("max_tokens", 1024),
            timeout=gen_cfg.get("timeout", 180),
            disable_thinking=gen_cfg.get("disable_thinking", True),
        )
        choice = r["choices"][0]
        text = THINK_RE.sub("", (choice["message"].get("content") or "")).strip()
        usage = r.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        return {
            "turn_id": turn["turn_id"],
            "model": model_name,
            "text": text,
            "n_prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "n_output_tokens": int(usage.get("completion_tokens") or 0),
            "n_cached_tokens": int(details.get("cached_tokens") or 0),
            "finish": choice.get("finish_reason") or "stop",
        }

    # Append each result immediately so interrupted runs can resume cleanly
    with open(out_file, "a") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(process_one, t): t["turn_id"] for t in todo}
        for fut in as_completed(futures):
            tid = futures[fut]
            try:
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    ok += 1
                    if ok % 25 == 0 or ok == len(todo):
                        print(f"[{model_name}] Completed {ok}/{len(todo)} (failed: {failed})", flush=True)
            except Exception as e:
                with lock:
                    failed += 1
                    print(f"[{model_name}] Error on {tid}: {e}", flush=True)

    print(f"[{model_name}] Done. Saved to {out_file} (ok: {ok}, failed: {failed})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Generate candidate responses from local vLLM servers.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    p.add_argument("--turns", default="data_gen/raw_turns.jsonl")
    p.add_argument("--out-dir", default="data_gen/responses")
    p.add_argument("--models", nargs="*", help="models to run (default: all models in config.yaml)")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    with open(args.turns) as f:
        turns = [json.loads(line) for line in f if line.strip()]
    gen_cfg = cfg.get("generation", {})
    out_dir = Path(args.out_dir)

    targets = args.models or list(cfg["models"].keys())
    for name in targets:
        if name not in cfg["models"]:
            raise SystemExit(f"Unknown model '{name}'. Available: {list(cfg['models'].keys())}")
        mcfg = cfg["models"][name]
        run_model(name, mcfg["model_id"], mcfg["base_url"], turns, out_dir / f"{name}.jsonl",
                  gen_cfg, args.workers)


if __name__ == "__main__":
    main()
