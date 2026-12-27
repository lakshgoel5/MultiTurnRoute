#!/usr/bin/env python3
"""Section 4.1 auto-regressive evaluation: fixed original user queries + live routed LLM replies.

Reads candidate model URLs, prices, generation params, and encoder settings from scripts/data_gen/config.yaml.
Writes meta.json and log.jsonl in the exact schema expected by scripts/judge_ar_log.py and `multiturnserve arena score`.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from multiturnserve.router import Router, load_router  # noqa: E402
from multiturnserve.serving.vllm import VLLM  # noqa: E402
from multiturnserve.session import Session  # noqa: E402
from multiturnserve.types import Reply  # noqa: E402


class MiniLMEncoder:
    """Matches scripts/data_gen/build_dataset.py (last_hidden_state mean-pool, L2-norm, max 512 tokens)."""

    def __init__(self, model_id: str, history_chars: int = 2000, device: str | None = None):
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.history_chars = history_chars
        print(f"[encoder] loading {model_id} on {self.device} ...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device).eval()

    def __call__(self, texts: list[str]) -> np.ndarray:
        clipped = [t[: self.history_chars] for t in texts]
        enc = self.tok(clipped, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        v = torch.nn.functional.normalize(v, p=2, dim=-1)
        return v.cpu().numpy().astype(np.float32)


class FixedRouter(Router):
    """Always selects one fixed model (e.g. always-80B reference for QNC)."""

    def __init__(self, model: str, models: list[str]):
        self.name = f"always-{model}"
        self.fixed_model = model
        self.models = list(models)

    def decide(self, turn, state) -> str:
        return self.fixed_model


def load_test_convs(turns_path: str, source: str | None, limit: int | None) -> list[dict]:
    by_conv: dict[str, list[tuple[int, str]]] = {}
    with open(turns_path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") != "test":
                continue
            if source and r.get("source") != source:
                continue
            by_conv.setdefault(r["conversation_id"], []).append((int(r["turn"]), r["query"]))
    cards = [
        {"conversation_id": cid, "queries": [q for _, q in sorted(ts)]}
        for cid, ts in sorted(by_conv.items())
    ]
    return cards[:limit] if limit else cards


def build_serving(cfg: dict, models: list[str]) -> dict[str, VLLM]:
    gen_cfg = cfg.get("generation", {})

    serving: dict[str, VLLM] = {}
    for m in models:
        if m not in cfg["models"]:
            raise KeyError(f"Model {m!r} not found in config.yaml models: {list(cfg['models'])}")
        mc = cfg["models"][m]
        extra: dict = {
            "temperature": float(mc.get("temperature", gen_cfg.get("temperature", 0.0))),
            "max_tokens": int(mc.get("max_tokens", gen_cfg.get("max_tokens", 2048))),
        }
        if mc.get("disable_thinking", gen_cfg.get("disable_thinking", True)):
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        serving[m] = VLLM(
            models=[m],
            prices={m: mc["prices"]},
            base_url=mc["base_url"],
            api_key_env=mc.get("api_key_env", gen_cfg.get("api_key_env", "VLLM_API_KEY")),
            model_ids={m: mc["model_id"]},
            timeout=float(mc.get("timeout", gen_cfg.get("timeout", 600))),
            extra=extra,
        )
    return serving


def is_context_overflow(err: Exception) -> bool:
    s = str(err).lower()
    return "http 400" in s and ("context length" in s or "input_tokens" in s or "too long" in s)


def run_trajectory(
    card: dict,
    lam_idx: int,
    lam: float,
    router: Router,
    serving: dict[str, VLLM],
    encoder,
    route_lock: threading.Lock,
    retries: int = 3,
) -> tuple[list[dict], dict | None]:
    """Run one (conversation, lam) trajectory; lock only local routing/embedding, run HTTP calls concurrently."""
    chat_id = f"{card['conversation_id']}|lam{lam_idx}"
    sess = Session(chat_id, router, serving, encoder=encoder)
    rows: list[dict] = []
    err_rec: dict | None = None

    for turn_idx, q in enumerate(card["queries"], start=1):
        sess.messages.append({"role": "user", "content": q})
        with route_lock:
            router.lam = lam
            d = sess.route()

        outcome = None
        last_err: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                outcome = sess.run(d)
                break
            except Exception as e:
                last_err = e
                if is_context_overflow(e):
                    break
                if attempt < retries:
                    time.sleep(min(2 ** attempt, 10))

        if outcome is None:
            sess.messages.pop()  # remove unanswered user message
            err_rec = {
                "conversation_id": card["conversation_id"],
                "chat_id": chat_id,
                "lam_index": lam_idx,
                "lam": lam,
                "failed_turn": turn_idx,
                "total_turns": len(card["queries"]),
                "model": d.model,
                "context_overflow": is_context_overflow(last_err) if last_err else False,
                "error": str(last_err)[:500],
            }
            break

        with route_lock:
            sess.observe(outcome)
        sess.messages.append({"role": "assistant", "content": outcome.text})
        reply = Reply(chat_id, d.t + 1, outcome.model, outcome.text, outcome.cost, outcome.usage)
        u = reply.usage
        rows.append({
            "conversation_id": card["conversation_id"],
            "chat_id": chat_id,
            "lam_index": lam_idx,
            "lam": lam,
            "repeat": 0,
            "turn": reply.turn,
            "query": q,
            "model": reply.model,
            "text": reply.text,
            "n_prompt_tokens": u.prompt_tokens,
            "n_cached_tokens": u.cached_tokens,
            "n_output_tokens": u.output_tokens,
            "cost": reply.cost,
        })

    return rows, err_rec


def main() -> None:
    p = argparse.ArgumentParser(description="Section 4.1 auto-regressive evaluation with live vLLM backends.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--checkpoint", help="Trained router folder or router.pt (e.g. runs/cor_qwen3_5model)")
    group.add_argument("--fixed-model", help="Run a single fixed model (e.g. Qwen3-Next-80B-A3B-Instruct for QNC ref)")
    p.add_argument("--turns", default="data_gen/all_turns.jsonl",
                   help="JSONL with split=='test' turns (all_turns.jsonl or chat.jsonl)")
    p.add_argument("--source", choices=["wildchat", "lmsys"], default="wildchat")
    p.add_argument("--limit", type=int, default=100, help="Number of test conversations (0 = all)")
    p.add_argument("--lams", nargs="+", type=float, default=[0.0, 0.05, 0.1, 0.5, 1.0])
    p.add_argument("--workers", type=int, default=4, help="Concurrent (conv, lam) trajectories")
    p.add_argument("--encoder", default=None, help="Override encoder model_id or local folder path")
    p.add_argument("--device", default=None, help="Encoder device override (e.g. cpu or cuda)")
    p.add_argument("--out", required=True, help="Output directory (writes meta.json, log.jsonl, errors.jsonl)")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    all_pool_models = list(cfg["models"].keys())

    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        ckpt_dir = ckpt_path.parent if ckpt_path.is_file() else ckpt_path
        router = load_router(ckpt_dir)
        models = list(router.models)
        lams = list(args.lams)
        enc_cfg = cfg.get("encoder", {})
        enc_id = args.encoder or enc_cfg.get("model_id", "sentence-transformers/all-MiniLM-L6-v2")
        encoder = MiniLMEncoder(enc_id, int(enc_cfg.get("history_chars", 2000)), args.device) if router.uses_embeddings else None
    else:
        if args.fixed_model not in all_pool_models:
            sys.exit(f"--fixed-model {args.fixed_model!r} not in config models: {all_pool_models}")
        router = FixedRouter(args.fixed_model, all_pool_models)
        models = all_pool_models
        lams = [0.0]
        encoder = None

    serving = build_serving(cfg, models)
    cards = load_test_convs(args.turns, args.source, args.limit or None)
    if not cards:
        sys.exit(f"No test conversations found in {args.turns} (source={args.source})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "track": "autoregressive_sec4",
        "router": router.name,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "models": models,
        "prices": {m: cfg["models"][m]["prices"] for m in models},
        "lams": lams,
        "source": args.source,
        "limit": len(cards),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    log_path = out / "log.jsonl"
    err_path = out / "errors.jsonl"
    done: set[tuple[str, int]] = set()
    if log_path.exists():
        with open(log_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done.add((r["conversation_id"], int(r["lam_index"])))
    if err_path.exists():
        with open(err_path) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("context_overflow"):
                        done.add((r["conversation_id"], int(r["lam_index"])))

    tasks = [(card, i, lam) for card in cards for i, lam in enumerate(lams)
             if (card["conversation_id"], i) not in done]
    total_trajs = len(cards) * len(lams)
    print(
        f"[eval] router={router.name} | convs={len(cards)} | lams={lams} | "
        f"pending={len(tasks)}/{total_trajs} | workers={args.workers}",
        flush=True,
    )
    if not tasks:
        return

    route_lock = threading.Lock()
    write_lock = threading.Lock()
    cached_hits = 0
    total_t2plus = 0
    err_count = 0

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(run_trajectory, card, i, lam, router, serving, encoder, route_lock)
            for card, i, lam in tasks
        ]
        for done_idx, fut in enumerate(as_completed(futs), start=1):
            rows, err_rec = fut.result()
            with write_lock:
                if rows:
                    with open(log_path, "a") as f:
                        for r in rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                            if r["turn"] >= 2:
                                total_t2plus += 1
                                if r["n_cached_tokens"] > 0:
                                    cached_hits += 1
                if err_rec:
                    err_count += 1
                    with open(err_path, "a") as f:
                        f.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                    tag = "ctx-overflow" if err_rec["context_overflow"] else "error"
                    print(
                        f"[{router.name}] {tag} on {err_rec['chat_id']} turn {err_rec['failed_turn']}/{err_rec['total_turns']} "
                        f"({err_rec['model']}): {err_rec['error'][:120]}",
                        flush=True,
                    )

            if done_idx == 1 or done_idx % 10 == 0 or done_idx == len(tasks):
                print(
                    f"[{router.name}] {done_idx}/{len(tasks)} trajectories done "
                    f"(errors={err_count}) | turn2+ cache hits: {cached_hits}/{total_t2plus}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
