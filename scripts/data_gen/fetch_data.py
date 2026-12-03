#!/usr/bin/env python3
"""Fetch and preprocess WildChat and/or LMSYS-Chat-1M once (Paper Appendix B)."""
import argparse
import hashlib
import json
import random
from pathlib import Path

# Paper Appendix B fixed preprocessing settings
HF_DATASETS = {
    "wildchat": ("allenai/WildChat-1M", "train"),
    "lmsys": ("lmsys/lmsys-chat-1m", "train"),
}
MIN_TURNS = 2
MIN_QUERY_CHARS = 10
POOL_MULTIPLIER = 5  # stream N * 5 valid convs before random sampling


def split_of(conv_id: str, test_frac: float = 0.2) -> str:
    # Deterministic 80/20 conversation-level split (matches multiturnserve/arena/data.py)
    h = int(hashlib.md5(conv_id.encode()).hexdigest(), 16) % 1000
    return "test" if h < test_frac * 1000 else "train"


def extract_pairs(messages: list) -> list:
    # Convert raw message list into clean (user, assistant) turn pairs
    pairs = []
    i = 0
    while i + 1 < len(messages):
        u, a = messages[i], messages[i + 1]
        if u.get("role") == "user" and a.get("role") == "assistant":
            u_text = (u.get("content") or "").strip()
            a_text = (a.get("content") or "").strip()
            if u_text and a_text:
                pairs.append((u_text, a_text))
            i += 2
        else:
            i += 1
    return pairs


def filter_conversation(row: dict) -> tuple[list | None, str | None]:
    # Returns (pairs, None) if valid, else (None, drop_reason)
    lang = (row.get("language") or "").strip().lower()
    if lang and lang not in ("english", "en"):
        return None, "non_english"
    pairs = extract_pairs(row.get("conversation") or [])
    if len(pairs) < MIN_TURNS:
        return None, "too_few_turns"
    if any(len(u) < MIN_QUERY_CHARS for u, _ in pairs):
        return None, "short_query"
    return pairs, None


def fetch_source(source: str, n_convs: int, seed: int) -> list:
    from datasets import load_dataset

    hf_id, hf_split = HF_DATASETS[source]
    print(f"[{source}] streaming {hf_id} ({hf_split}) ...", flush=True)
    ds = load_dataset(hf_id, split=hf_split, streaming=True)

    target_pool = n_convs * POOL_MULTIPLIER
    kept = []
    stats = {"scanned": 0, "non_english": 0, "too_few_turns": 0, "short_query": 0}

    for idx, row in enumerate(ds):
        stats["scanned"] += 1
        pairs, reason = filter_conversation(row)
        if reason is not None:
            stats[reason] += 1
            continue
        cid = f"{source}_{row.get('conversation_id') or row.get('conversation_hash') or idx}"
        kept.append((cid, pairs))
        if len(kept) >= target_pool:
            break

    rng = random.Random(seed)
    if len(kept) > n_convs:
        kept = rng.sample(kept, n_convs)

    # Expand each conversation into per-turn records with shared original history (Eq. 10)
    turns = []
    n_train, n_test = 0, 0
    for cid, pairs in kept:
        split = split_of(cid)
        if split == "train":
            n_train += 1
        else:
            n_test += 1
        history = []
        for t, (query, orig_answer) in enumerate(pairs, start=1):
            turns.append({
                "turn_id": f"{cid}_t{t}",
                "conversation_id": cid,
                "turn": t,
                "n_turns": len(pairs),
                "source": source,
                "split": split,
                "language": "English",
                "history": list(history),
                "query": query,
                "original_answer": orig_answer,
            })
            history.append({"user": query, "assistant": orig_answer})

    removed = stats["non_english"] + stats["too_few_turns"] + stats["short_query"]
    print(
        f"[{source}] scanned={stats['scanned']} | removed={removed} "
        f"(non_english={stats['non_english']}, <2_turns={stats['too_few_turns']}, "
        f"query<10_chars={stats['short_query']}) | valid_pool={stats['scanned'] - removed} "
        f"-> sampled={len(kept)} convs (train={n_train}, test={n_test}, turns={len(turns)})",
        flush=True,
    )
    return turns


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch and filter WildChat / LMSYS-Chat-1M (Paper Appendix B).")
    p.add_argument("--sources", nargs="+", default=["wildchat", "lmsys"], choices=["wildchat", "lmsys"])
    p.add_argument("--n-convs", type=int, default=30, help="conversations per source (e.g. 30 validation, 20000 full)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data_gen/raw_turns.jsonl")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_turns = []
    for src in args.sources:
        all_turns.extend(fetch_source(src, args.n_convs, args.seed))

    with open(out_path, "w") as f:
        for row in all_turns:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"-> wrote {len(all_turns)} total turns to {out_path}")


if __name__ == "__main__":
    main()
