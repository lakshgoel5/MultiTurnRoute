#!/usr/bin/env python3
"""Fetch and uniformly sample 20,000 filtered conversations per corpus (Paper Section 4.1 & Appendix B)."""
import argparse
import hashlib
import json
import random
from pathlib import Path

# Paper Section 4.1 & Appendix B fixed settings
HF_DATASETS = {
    "wildchat": ("allenai/WildChat-1M", "train"),
    "lmsys": ("lmsys/lmsys-chat-1m", "train"),
}
MIN_TURNS = 2
MIN_QUERY_CHARS = 10
PAPER_N_CONVS = 20_000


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


def fetch_source(source: str, n_convs: int, seed: int, out_file) -> int:
    from datasets import load_dataset

    hf_id, hf_split = HF_DATASETS[source]
    print(f"[{source}] streaming {hf_id} ({hf_split}) to sample {n_convs:,} valid conversations ...", flush=True)
    ds = load_dataset(hf_id, split=hf_split, streaming=True)

    rng = random.Random(seed)
    reservoir = []
    stats = {"scanned": 0, "non_english": 0, "too_few_turns": 0, "short_query": 0, "valid": 0}

    # Reservoir sampling gives a uniform random sample of n_convs over the entire filtered corpus
    for idx, row in enumerate(ds):
        stats["scanned"] += 1
        pairs, reason = filter_conversation(row)
        if reason is not None:
            stats[reason] += 1
        else:
            stats["valid"] += 1
            cid = f"{source}_{row.get('conversation_id') or row.get('conversation_hash') or idx}"
            if len(reservoir) < n_convs:
                reservoir.append((cid, pairs))
            else:
                j = rng.randrange(stats["valid"])
                if j < n_convs:
                    reservoir[j] = (cid, pairs)

        if stats["scanned"] % 100_000 == 0:
            print(f"[{source}] scanned={stats['scanned']:,} valid={stats['valid']:,}", flush=True)

    # Expand sampled conversations into per-turn records with shared original history (Eq. 10)
    n_turns_written, n_train, n_test = 0, 0, 0
    for cid, pairs in reservoir:
        split = split_of(cid)
        if split == "train":
            n_train += 1
        else:
            n_test += 1
        history = []
        for t, (query, orig_answer) in enumerate(pairs, start=1):
            rec = {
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
            }
            out_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_turns_written += 1
            history.append({"user": query, "assistant": orig_answer})

    removed = stats["non_english"] + stats["too_few_turns"] + stats["short_query"]
    print(
        f"[{source}] DONE | scanned={stats['scanned']:,} | removed={removed:,} "
        f"(non_english={stats['non_english']:,}, <2_turns={stats['too_few_turns']:,}, "
        f"query<10_chars={stats['short_query']:,}) | valid={stats['valid']:,} "
        f"-> sampled={len(reservoir):,} convs (train={n_train:,}, test={n_test:,}, turns={n_turns_written:,})",
        flush=True,
    )
    return n_turns_written


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch 20,000 filtered conversations per corpus (Paper Section 4.1).")
    p.add_argument("--sources", nargs="+", default=["wildchat", "lmsys"], choices=["wildchat", "lmsys"])
    p.add_argument("--n-convs", type=int, default=PAPER_N_CONVS, help="conversations per source (paper default: 20000)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data_gen/all_turns.jsonl")
    p.add_argument("--append", action="store_true", help="append to existing --out instead of overwriting")
    args = p.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total_turns = 0
    mode = "a" if args.append else "w"
    with open(out_path, mode) as f:
        for src in args.sources:
            total_turns += fetch_source(src, args.n_convs, args.seed, f)
    print(f"-> {'appended' if args.append else 'wrote'} {total_turns:,} turns to {out_path}")


if __name__ == "__main__":
    main()
