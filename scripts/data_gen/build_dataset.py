#!/usr/bin/env python3
"""Merge responses + judge scores into chat.jsonl, prices.json, verification reports, and optional embeddings."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml


def load_by_turn(path: Path) -> dict:
    if not path.exists():
        return {}
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["turn_id"]] = r
    return out


def static_cost_usd(n_prompt: int, n_output: int, price: dict) -> float:
    return (n_prompt * price["input"] + n_output * price["output"]) / 1e6


def write_verify_report(rows: list, models: list, out_dir: Path) -> None:
    # Group turns by dataset source -> conversation_id for easy manual inspection
    by_source = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_source[r["source"]][r["conversation_id"]].append(r)

    for source, convs in by_source.items():
        lines = [f"# Manual Verification Report — `{source}`\n"]
        # Summary table: mean judge score per model
        lines.append("## Summary\n")
        lines.append("| Model | Rated Turns | Mean Score (1-10) | Mean Quality (0-1) |")
        lines.append("|---|---:|---:|---:|")
        for m in models:
            scores = [r["labels"][m]["judge_score"] for cs in convs.values() for r in cs
                      if m in r["labels"] and r["labels"][m]["judge_score"] is not None]
            if scores:
                mean_s = sum(scores) / len(scores)
                lines.append(f"| `{m}` | {len(scores)} | {mean_s:.2f} | {(mean_s - 1) / 9:.4f} |")
            else:
                lines.append(f"| `{m}` | 0 | - | - |")
        lines.append("")

        # Per-conversation breakdown
        for idx, (cid, turns) in enumerate(convs.items(), start=1):
            turns.sort(key=lambda x: x["turn"])
            lines.append(f"---\n## Conversation {idx}: `{cid}` ({len(turns)} turns, split={turns[0]['split']})\n")
            for r in turns:
                lines.append(f"### Turn {r['turn']} (`{r['turn_id']}`)\n")
                lines.append(f"**User Query:**\n> {r['query'].replace(chr(10), chr(10) + '> ')}\n")
                for m in models:
                    resp = r["responses"].get(m)
                    lab = r["labels"].get(m)
                    if not resp:
                        continue
                    score_str = f"{lab['judge_score']}/10" if (lab and lab["judge_score"] is not None) else "UNSCORED"
                    repaired = " *(repaired)*" if (lab and lab.get("judge_repaired")) else ""
                    reasoning = (lab.get("judge_reasoning") or "") if lab else ""
                    lines.append(f"#### `{m}` — Score: **{score_str}**{repaired} "
                                 f"(prompt={resp['n_prompt_tokens']}t, out={resp['n_output_tokens']}t)\n")
                    if reasoning:
                        lines.append(f"**Judge Reasoning:** {reasoning}\n")
                    lines.append(f"```text\n{resp['text']}\n```\n")

        report_path = out_dir / f"verify_{source}.md"
        report_path.write_text("\n".join(lines))
        print(f"-> wrote manual verification report: {report_path}")


def build_embeddings(rows: list, out_dir: Path, enc_cfg: dict) -> None:
    # Precompute frozen turn embeddings (q, a, h) for multiturnserve train / arena replay
    import torch
    from transformers import AutoModel, AutoTokenizer

    model_id = enc_cfg.get("model_id", "sentence-transformers/all-MiniLM-L6-v2")
    history_chars = int(enc_cfg.get("history_chars", 2000))
    batch_size = int(enc_cfg.get("batch_size", 64))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[embeddings] loading {model_id} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()

    def encode(texts: list) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            vecs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(vecs, axis=0)

    ids = [r["turn_id"] for r in rows]
    q_texts = [r["query"][:history_chars] for r in rows]
    a_texts = [r["original_answer"][:history_chars] for r in rows]
    # Matches multiturnserve/parts/encoder.py history_text() format
    h_texts = [
        ("".join(f"User: {p['user']}\nAssistant: {p['assistant']}\n" for p in r["history"])
         + f"User: {r['query']}")[-history_chars:]
        for r in rows
    ]

    print(f"[embeddings] encoding {len(rows)} turns (q, a, h) ...", flush=True)
    q_emb = encode(q_texts)
    a_emb = encode(a_texts)
    h_emb = encode(h_texts)

    emb_dir = out_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    # Filename matches multiturnserve/arena/embeddings.py FILES["chat"]
    emb_path = emb_dir / "emb_chat_granite3b.npz"
    np.savez(emb_path, ids=np.array(ids, dtype=object), q=q_emb, a=a_emb, h=h_emb)
    print(f"-> wrote embeddings {q_emb.shape} to {emb_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build chat.jsonl, prices.json, verification report, and optional embeddings.")
    p.add_argument("--config", default="scripts/data_gen/config.yaml")
    p.add_argument("--turns", default="data_gen/raw_turns.jsonl")
    p.add_argument("--responses-dir", default="data_gen/responses")
    p.add_argument("--judged-dir", default="data_gen/judged")
    p.add_argument("--out-dir", default="data_gen/dataset", help="output MTS_DATA_DIR folder")
    p.add_argument("--models", nargs="*", help="subset of models (default: all in config)")
    p.add_argument("--build-embeddings", action="store_true", help="also precompute embeddings/*.npz for training")
    args = p.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    models = args.models or list(cfg["models"].keys())
    prices = {m: cfg["models"][m]["prices"] for m in models}

    turns = [json.loads(line) for line in open(args.turns) if line.strip()]
    resp_dir, judged_dir = Path(args.responses_dir), Path(args.judged_dir)
    resps = {m: load_by_turn(resp_dir / f"{m}.jsonl") for m in models}
    judged = {m: load_by_turn(judged_dir / f"{m}.jsonl") for m in models}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    merged = []
    for t in turns:
        tid = t["turn_id"]
        row_resps, row_labels, row_costs = {}, {}, {}
        for m in models:
            if tid in resps[m]:
                r = resps[m][tid]
                row_resps[m] = {
                    "text": r["text"],
                    "n_prompt_tokens": r["n_prompt_tokens"],
                    "n_output_tokens": r["n_output_tokens"],
                    "finish": r.get("finish", "stop"),
                }
                row_costs[m] = static_cost_usd(r["n_prompt_tokens"], r["n_output_tokens"], prices[m])
            if tid in judged[m]:
                j = judged[m][tid]
                row_labels[m] = {
                    "judge_quality": j["judge_quality"],
                    "judge_expected_score": j["judge_expected_score"],
                    "judge_score": j["judge_score"],
                    "judge_repaired": j["judge_repaired"],
                    "judge_reasoning": j.get("judge_reasoning", ""),
                }
        merged.append({
            **t,
            "responses": row_resps,
            "labels": row_labels,
            "static_cost_usd": row_costs,
        })

    # Write chat.jsonl and prices.json in MultiTurnRoute's MTS_DATA_DIR layout
    chat_path = out_dir / "chat.jsonl"
    with open(chat_path, "w") as f:
        for row in merged:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "prices.json").write_text(json.dumps(prices, indent=2))
    print(f"-> wrote {len(merged)} turns to {chat_path}")
    print(f"-> wrote {out_dir / 'prices.json'}")

    write_verify_report(merged, models, out_dir)

    if args.build_embeddings:
        build_embeddings(merged, out_dir, cfg.get("encoder", {}))


if __name__ == "__main__":
    main()
