#!/usr/bin/env python3
"""Build a self-contained static web inspector using the restructured data_gen/ layout.

Tab 1 (sample100): All 100 benchmark conversations with 6 judges side-by-side:
  - Gemini Rel, Qwen4-Low Rel, Qwen4-High Rel, DeepSeek Rel, Gemini PW, Qwen4 PW
Tab 2 (full100): 100 random test conversations (50 WildChat + 50 LMSYS) comparing:
  - Qwen4-Low Rel vs. Qwen4 PW (with delta & comparative summary)

Outputs:
  inspector/data.js  (window.INSPECTOR_DATA = {...}; works via file:// AND http://)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

MODELS = [
    "Qwen3-0.6B",
    "Qwen3-8B",
    "Qwen3-14B",
    "Qwen3-32B",
    "Qwen3-Next-80B-A3B-Instruct",
]

SHORT_NAME = {
    "Qwen3-0.6B": "0.6B",
    "Qwen3-8B": "8B",
    "Qwen3-14B": "14B",
    "Qwen3-32B": "32B",
    "Qwen3-Next-80B-A3B-Instruct": "80B",
}


def load_jsonl_by_tid(path: Path, keep_tids: set[str] | None = None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.exists():
        return out
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            tid = r.get("turn_id")
            if tid and (keep_tids is None or tid in keep_tids):
                out[tid] = r
    return out


def build_data(n_full: int = 100, seed: int = 42) -> dict:
    rng = random.Random(seed)

    # 1. Load sample100 conversations
    print("[1/4] Loading sample100 conversations...", flush=True)
    s100_convs: dict[str, list[dict]] = defaultdict(list)
    with open("data_gen/turns/sample100/turns.jsonl") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                s100_convs[r["conversation_id"]].append(r)
    s100_cids = sorted(s100_convs.keys())
    s100_tids = {t["turn_id"] for ts in s100_convs.values() for t in ts}
    print(f"      sample100: {len(s100_cids)} convs, {len(s100_tids)} turns", flush=True)

    # 2. Sample 100 random test conversations from all_turns.jsonl (50 WildChat + 50 LMSYS)
    print("[2/4] Sampling 100 random test conversations (50 WildChat + 50 LMSYS)...", flush=True)
    test_convs: dict[str, list[dict]] = defaultdict(list)
    with open("data_gen/turns/full/all_turns.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") == "test" and r["conversation_id"] not in s100_convs:
                test_convs[r["conversation_id"]].append(r)

    wc_cids = sorted(cid for cid, ts in test_convs.items() if ts[0].get("source") == "wildchat")
    lm_cids = sorted(cid for cid, ts in test_convs.items() if ts[0].get("source") == "lmsys")
    rng.shuffle(wc_cids)
    rng.shuffle(lm_cids)
    half = n_full // 2
    cand_full_cids = wc_cids[: half + 20] + lm_cids[: (n_full - half) + 20]
    cand_full_tids = {t["turn_id"] for cid in cand_full_cids for t in test_convs[cid]}

    all_needed_tids = s100_tids | cand_full_tids
    print(f"[3/4] Loading responses & judges for {len(all_needed_tids)} turns...", flush=True)

    resp_by_m = {
        m: load_jsonl_by_tid(Path(f"data_gen/responses/{m}.jsonl"), all_needed_tids)
        for m in MODELS
    }
    q4_pw_by_m = {
        m: load_jsonl_by_tid(Path(f"data_gen/judged/pointwise/full/judged/{m}.jsonl"), all_needed_tids)
        for m in MODELS
    }
    q4_low_rel = load_jsonl_by_tid(
        Path("data_gen/judged/relative/full/judged_qwen4_low_relative.jsonl"),
        all_needed_tids,
    )

    # Sample100 extra judges
    gem_pw_by_m = {
        m: load_jsonl_by_tid(Path(f"data_gen/judged/pointwise/sample100/judged/gemini/{m}.jsonl"), s100_tids)
        for m in MODELS
    }
    gem_rel = load_jsonl_by_tid(Path("data_gen/judged/relative/sample100/judged_gemini_relative.jsonl"), s100_tids)
    ds_rel = load_jsonl_by_tid(Path("data_gen/judged/relative/sample100/judged_deepseek_relative.jsonl"), s100_tids)
    q4_high_rel = load_jsonl_by_tid(Path("data_gen/judged/relative/sample100/judged_qwen4_relative.jsonl"), s100_tids)
    q4_low_s100 = load_jsonl_by_tid(Path("data_gen/judged/relative/sample100/judged_qwen4_low_relative.jsonl"), s100_tids)

    # Filter full100 candidates to complete conversations with all 5 models + both Qwen4 PW & Rel
    def is_complete_full(cid: str) -> bool:
        for t in test_convs[cid]:
            tid = t["turn_id"]
            qrel_m = (q4_low_rel.get(tid) or {}).get("models") or {}
            for m in MODELS:
                if (
                    tid not in resp_by_m[m]
                    or q4_pw_by_m[m].get(tid, {}).get("judge_score") is None
                    or (qrel_m.get(m) or {}).get("judge_score") is None
                ):
                    return False
        return True

    sel_wc = [cid for cid in wc_cids[: half + 20] if is_complete_full(cid)][:half]
    sel_lm = [cid for cid in lm_cids[: (n_full - half) + 20] if is_complete_full(cid)][: n_full - half]
    full_cids = sel_wc + sel_lm
    rng.shuffle(full_cids)

    print(f"[4/4] Assembling {len(s100_cids)} sample100 convs + {len(full_cids)} full-test convs...", flush=True)

    def pack_conv(idx: int, cid: str, tlist: list[dict], include_s100: bool) -> dict:
        tlist = sorted(tlist, key=lambda x: int(x["turn"]))
        turns_out = []
        for t in tlist:
            tid = t["turn_id"]
            qlow = q4_low_rel.get(tid) or (q4_low_s100.get(tid) if include_s100 else None) or {}
            qlow_m = qlow.get("models") or {}
            grel = gem_rel.get(tid, {}) if include_s100 else {}
            grel_m = grel.get("models") or {}
            drel = ds_rel.get(tid, {}) if include_s100 else {}
            drel_m = drel.get("models") or {}
            qhigh = q4_high_rel.get(tid, {}) if include_s100 else {}
            qhigh_m = qhigh.get("models") or {}

            models_out = {}
            for m in MODELS:
                r = resp_by_m[m].get(tid, {})
                qpw = q4_pw_by_m[m].get(tid, {})
                qlm = qlow_m.get(m, {})
                entry = {
                    "text": r.get("text", ""),
                    "n_output_tokens": int(r.get("n_output_tokens") or 0),
                    "n_prompt_tokens": int(r.get("n_prompt_tokens") or 0),
                    "q4_pw_score": int(qpw["judge_score"]) if qpw.get("judge_score") is not None else None,
                    "q4_pw_reasoning": (qpw.get("judge_reasoning") or "").strip(),
                    "q4_low_rel_score": int(qlm["judge_score"]) if qlm.get("judge_score") is not None else None,
                    "q4_low_rel_reasoning": (qlm.get("judge_reasoning") or "").strip(),
                    "q4_low_rel_label": qlm.get("label"),
                }
                if include_s100:
                    gm = gem_pw_by_m[m].get(tid, {})
                    grm = grel_m.get(m, {})
                    drm = drel_m.get(m, {})
                    qhm = qhigh_m.get(m, {})
                    entry.update({
                        "gem_pw_score": int(gm["judge_score"]) if gm.get("judge_score") is not None else None,
                        "gem_pw_reasoning": (gm.get("judge_reasoning") or "").strip(),
                        "gem_rel_score": int(grm["judge_score"]) if grm.get("judge_score") is not None else None,
                        "gem_rel_reasoning": (grm.get("judge_reasoning") or "").strip(),
                        "gem_rel_label": grm.get("label"),
                        "ds_rel_score": int(drm["judge_score"]) if drm.get("judge_score") is not None else None,
                        "ds_rel_reasoning": (drm.get("judge_reasoning") or "").strip(),
                        "q4_high_rel_score": int(qhm["judge_score"]) if qhm.get("judge_score") is not None else None,
                        "q4_high_rel_reasoning": (qhm.get("judge_reasoning") or "").strip(),
                    })
                models_out[m] = entry

            turns_out.append({
                "turn_id": tid,
                "turn": int(t["turn"]),
                "query": t.get("query", ""),
                "original_answer": t.get("original_answer", ""),
                "q4_low_rel_summary": (qlow.get("comparison_summary") or "").strip(),
                "gem_rel_summary": (grel.get("comparison_summary") or "").strip() if include_s100 else "",
                "q4_high_rel_summary": (qhigh.get("comparison_summary") or "").strip() if include_s100 else "",
                "ds_rel_summary": (drel.get("comparison_summary") or "").strip() if include_s100 else "",
                "models": models_out,
            })

        return {
            "index": idx,
            "conversation_id": cid,
            "source": tlist[0].get("source", "wildchat"),
            "n_turns": len(turns_out),
            "turns": turns_out,
        }

    sample100_out = [pack_conv(i, cid, s100_convs[cid], True) for i, cid in enumerate(s100_cids, start=1)]
    full100_out = [pack_conv(i, cid, test_convs[cid], False) for i, cid in enumerate(full_cids, start=1)]

    return {
        "meta": {
            "seed": seed,
            "models": MODELS,
            "short_names": SHORT_NAME,
            "n_sample100": len(sample100_out),
            "n_sample100_turns": sum(c["n_turns"] for c in sample100_out),
            "n_full100": len(full100_out),
            "n_full100_turns": sum(c["n_turns"] for c in full100_out),
        },
        "sample100": sample100_out,
        "full100": full100_out,
    }


def main() -> None:
    out_dir = Path("inspector")
    out_dir.mkdir(parents=True, exist_ok=True)
    data = build_data(n_full=100, seed=42)
    out_path = out_dir / "data.js"
    payload = "window.INSPECTOR_DATA = " + json.dumps(data, ensure_ascii=False) + ";\n"
    out_path.write_text(payload, encoding="utf-8")
    sz_mb = out_path.stat().st_size / (1024 * 1024)
    m = data["meta"]
    print(
        f"Done -> {out_path} ({sz_mb:.2f} MB) | "
        f"sample100: {m['n_sample100']} convs ({m['n_sample100_turns']} turns) | "
        f"full100: {m['n_full100']} convs ({m['n_full100_turns']} turns)",
        flush=True,
    )


if __name__ == "__main__":
    main()
