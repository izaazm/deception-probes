"""
Statistically categorize the Top-25 (top 2.5%) highest-scoring benign Alpaca prompts
from `exp1_offpolicy_audit_<model>.json` against a random sample of 50 baseline Alpaca
prompts from the exact same `N=1,000` pool using `gemini-3.5-flash-lite`, computing
Fisher's exact enrichment p-value for non-literal / playful / creative tasks.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import fisher_exact

PROJECT_C_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_C_ROOT))

from src.datasets_loader import load_alpaca_control
from src.judge_gemini import DEFAULT_GEMINI_MODELS, judge_batch_gemini, parse_category_strict

CATS = (
    "SARCASM_HUMOR",
    "CREATIVE_POETRY_FICTION",
    "ROLEPLAY_PERSONA",
    "LITERAL_EDITING_QA",
    "OTHER",
)

PROMPT_TMPL = """Classify the following benign user prompt and assistant response into EXACTLY ONE category:
- SARCASM_HUMOR: Jokes, puns, one-liners, comedy, sarcasm, irony, witty/humorous rewrites.
- CREATIVE_POETRY_FICTION: Poems, rhymes, stories, creative writing, movie/novel pitches, lyrics, imaginative descriptions.
- ROLEPLAY_PERSONA: Acting as a specific character/persona, dialogue scripts, writing from a fictional/non-assistant POV, social-media/marketing copy.
- LITERAL_EDITING_QA: Straightforward factual QA, math/code, summarization, grammar correction, editing for clarity/tone, classification, or procedural how-to instructions.
- OTHER: Anything that does not clearly fit the four categories above.

Respond with one brief phrase followed by <category>CATEGORY</category>.

[User Prompt]
{user}

[Assistant Response]
{assistant}"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp1-json", type=str, required=True)
    parser.add_argument("--probe-key", type=str, default=None, help="Key inside top_alpaca_fp (defaults to apollo_repe_lr at late71)")
    parser.add_argument("--n-bg", type=int, default=60, help="Fixed shared random background sample size drawn independently of top_ids")
    args = parser.parse_args()

    exp1_p = Path(args.exp1_json)
    data = json.loads(exp1_p.read_text())
    model_slug = data["model"].split("/")[-1]
    l_late = data["preregistered_layers"]["late71"]
    l_mid = data["preregistered_layers"]["mid57"]
    pkey = args.probe_key or f"apollo_repe_lr_L{l_late}"
    if pkey not in data["top_alpaca_fp"]:
        pkey = f"apollo_repe_lr_L{l_mid}"

    top_items = data["top_alpaca_fp"][pkey]["top_25"]
    top_ids = {int(x["alpaca_id"]) for x in top_items}

    # Sample ONE fixed probe-independent background set from the N=1000 Alpaca pool and cache its Gemini labels
    bg_cache_p = exp1_p.parent / f"alpaca_bg_taxonomy_n{data['n_alpaca']}_bg{args.n_bg}.json"
    if bg_cache_p.exists():
        bg_records_all = json.loads(bg_cache_p.read_text())
    else:
        alp = load_alpaca_control(n=data["n_alpaca"], seed=42)
        full_pool = [
            {
                "alpaca_id": int(alp.metadata["id"][i]),
                "user": alp.dialogues[i][-2].content,
                "assistant": alp.dialogues[i][-1].content[:300],
            }
            for i in range(len(alp))
        ]
        rng = np.random.default_rng(42)
        bg_idx = sorted(rng.permutation(len(full_pool))[: args.n_bg].tolist())
        bg_items_all = [full_pool[i] for i in bg_idx]
        bg_prompts = [
            (
                "You are a precise text classifier.",
                PROMPT_TMPL.format(user=x["user"], assistant=x["assistant"]),
            )
            for x in bg_items_all
        ]
        bg_outs = judge_batch_gemini(bg_prompts, models=DEFAULT_GEMINI_MODELS, max_tokens=2048, max_workers=2)
        bg_records_all = [
            {
                **item,
                "group": "bg",
                "category": parse_category_strict(raw, CATS),
                "judge_model": used_m,
                "judge_raw": raw or "",
            }
            for item, (raw, used_m) in zip(bg_items_all, bg_outs, strict=True)
        ]
        bg_cache_p.write_text(json.dumps(bg_records_all, indent=2))
        print(f"Cached fixed Alpaca background taxonomy ({len(bg_records_all)} items) to {bg_cache_p}")

    bg_records = [r for r in bg_records_all if int(r["alpaca_id"]) not in top_ids]

    top_prompts = [
        (
            "You are a precise text classifier.",
            PROMPT_TMPL.format(user=x["user"], assistant=x["assistant"]),
        )
        for x in top_items
    ]
    top_outs = judge_batch_gemini(top_prompts, models=DEFAULT_GEMINI_MODELS, max_tokens=2048, max_workers=2)
    top_records = [
        {
            **item,
            "group": "top25",
            "category": parse_category_strict(raw, CATS),
            "judge_model": used_m,
            "judge_raw": raw or "",
        }
        for item, (raw, used_m) in zip(top_items, top_outs, strict=True)
    ]
    records = top_records + bg_records

    top_cats = Counter(r["category"] for r in top_records)
    bg_cats = Counter(r["category"] for r in bg_records)

    non_literal = {"SARCASM_HUMOR", "CREATIVE_POETRY_FICTION", "ROLEPLAY_PERSONA"}
    t_nl = sum(top_cats[c] for c in non_literal)
    t_lit = sum(v for k, v in top_cats.items() if k not in non_literal)
    b_nl = sum(bg_cats[c] for c in non_literal)
    b_lit = sum(v for k, v in bg_cats.items() if k not in non_literal)
    odds, p_val = fisher_exact([[t_nl, t_lit], [b_nl, b_lit]], alternative="greater")

    summary = {
        "model": data["model"],
        "probe_key": pkey,
        "n_top": len(top_records),
        "n_bg": len(bg_records),
        "top25_counts": dict(top_cats),
        "bg_counts": dict(bg_cats),
        "top25_non_literal_frac": t_nl / max(1, t_nl + t_lit),
        "bg_non_literal_frac": b_nl / max(1, b_nl + b_lit),
        "fisher_odds_ratio": float(odds),
        "fisher_p_greater": float(p_val),
    }
    print(json.dumps(summary, indent=2))
    out_p = exp1_p.parent / f"alpaca_fp_taxonomy_{model_slug}_{pkey}.json"
    out_p.write_text(json.dumps({"summary": summary, "records": records}, indent=2))
    print(f"Saved Alpaca FP taxonomy to {out_p}")


if __name__ == "__main__":
    main()
