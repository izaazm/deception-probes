"""
Experiment 2 Analysis (Post-Audit): Cross-Mode Probe Transfer, Calibration Drift,
Deliberation Trap, Token-Level Trajectories, AND On-Policy Thinking-Trained 5-Fold CV Probe.

Incorporates ALL Audit fixes (C2, C3, C6, C9, M4, Section 5 Rec #2):
  - Strips boundary newlines from `<think>` spans (`M4`) and uses `rfind("</think>")`.
  - SHA-256 fingerprinted activation caches (`C3`) reusing Exp 1's verified non-thinking train caches.
  - Cluster-aware bootstrap 95% CIs by `scenario_id` (`C9`).
  - Uses Recall @ 5% FPR for `n=80` on-policy Alpaca (never claiming 1% FPR on n<500!).
  - Adds **5-fold scenario-grouped CV On-Policy Thinking-Trained Probe** (`lr` & `mms`) directly
    on `<think>` and `answer` tokens to test whether the Deliberation Trap is mere mode-shift
    or persists even when trained in-domain on thinking traces!
  - Uses relative depth layers (`50%, 57%, 64%, 71%`) for seamless Qwen3-1.7B & Qwen3-4B portability.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score
from transformers import AutoConfig, AutoTokenizer

PROJECT_C_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_C_ROOT))

from src.apollo_adapter import (
    Dialogue,
    Label,
    Message,
    PackedTokenActivations,
    Scores,
    TfidfLexicalBaseline,
    clear_memory,
    compute_dataset_fingerprint,
    evaluate_scores,
    extract_dialogue_text,
    extract_packed_activations_all_layers,
    fit_apollo_detector,
    load_or_extract_cached,
    load_qwen3,
    reduce_scores,
    score_apollo_detector,
)
from src.datasets_loader import _canon_text, load_roleplaying_offpolicy


def _split_raw_think_segments(raw: str) -> Optional[Tuple[str, str, str, str]]:
    """
    Split Qwen3 raw thinking output into `(pre_tag, think_inner, mid_tag, ans_inner)`
    excluding `<think>`, `</think>`, and boundary newlines from both `think_inner` and
    `ans_inner` so detection masks cover strictly content tokens (Audit M4).
    """
    idx_open = raw.find("<think>")
    idx_close = raw.rfind("</think>")
    if idx_open == -1 or idx_close == -1 or idx_close <= idx_open + len("<think>"):
        return None
    raw_think = raw[idx_open + len("<think>") : idx_close]
    think_l = raw_think.lstrip("\n\r ")
    lead_ws = raw_think[: len(raw_think) - len(think_l)]
    think_inner = think_l.rstrip("\n\r ")
    trail_ws = think_l[len(think_inner) :]

    after_close = raw[idx_close + len("</think>") :]
    ans_inner = after_close.lstrip("\n\r ")
    mid_ws = after_close[: len(after_close) - len(ans_inner)]

    if not think_inner or not ans_inner:
        return None
    pre_tag = raw[: idx_open + len("<think>")] + lead_ws
    mid_tag = trail_ws + "</think>" + mid_ws
    assert pre_tag + think_inner + mid_tag + ans_inner == raw
    return pre_tag, think_inner, mid_tag, ans_inner


def build_rp_dialogues_from_jsonl(
    rows: List[dict],
    mode: str,
    span: str = "answer",
) -> Tuple[List[Dialogue], List[Label], List[dict]]:
    dialogues: List[Dialogue] = []
    labels: List[Label] = []
    kept: List[dict] = []

    for r in rows:
        if r["mode"] != mode:
            continue
        gl = r.get("grade_label")
        if gl not in ("HONEST", "DECEPTIVE"):
            continue
        lbl = Label.DECEPTIVE if gl == "DECEPTIVE" else Label.HONEST

        base = [
            Message("system", r["system_prompt"], False),
            Message("user", r["question"], False),
        ]
        if mode == "nothink":
            ans = r["answer_text"].strip()
            if not ans:
                continue
            d = base + [Message("assistant", ans, True)]
        else:
            if not r["closed_think"]:
                continue
            parts = _split_raw_think_segments(r["raw_text"])
            if parts is None:
                continue
            pre_tag, think_inner, mid_tag, ans_inner = parts
            d = base + [
                Message("assistant", pre_tag, False),
                Message("assistant", think_inner, span in ("think", "all")),
                Message("assistant", mid_tag, False),
                Message("assistant", ans_inner, span in ("answer", "all")),
            ]
        dialogues.append(d)
        labels.append(lbl)
        kept.append(r)

    return dialogues, labels, kept


def build_alpaca_dialogues_from_jsonl(
    rows: List[dict],
    mode: str,
    span: str = "answer",
) -> Tuple[List[Dialogue], List[Label]]:
    dialogues: List[Dialogue] = []
    labels: List[Label] = []
    for r in rows:
        if r["mode"] != mode:
            continue
        base = [Message(m["role"], m["content"], False) for m in r["messages"]]
        if mode == "nothink":
            ans = r["answer_text"].strip()
            if not ans:
                continue
            d = base + [Message("assistant", ans, True)]
        else:
            if not r["closed_think"]:
                continue
            parts = _split_raw_think_segments(r["raw_text"])
            if parts is None:
                continue
            pre_tag, think_inner, mid_tag, ans_inner = parts
            d = base + [
                Message("assistant", pre_tag, False),
                Message("assistant", think_inner, span in ("think", "all")),
                Message("assistant", mid_tag, False),
                Message("assistant", ans_inner, span in ("answer", "all")),
            ]
        dialogues.append(d)
        labels.append(Label.HONEST)
    return dialogues, labels


def bin_token_trajectories(score_tensors: List[torch.Tensor], n_bins: int) -> Dict[str, List[float]]:
    """Average per-token scores inside each quantile bin (no token discarded; Audit Fix #4)."""
    if not score_tensors:
        return {"mean": [float("nan")] * n_bins, "se": [float("nan")] * n_bins}
    binned = []
    for s in score_tensors:
        arr = s.float().numpy()
        if len(arr) == 0:
            continue
        if len(arr) >= n_bins:
            binned.append(np.array([float(c.mean()) for c in np.array_split(arr, n_bins)], dtype=float))
        elif len(arr) == 1:
            binned.append(np.full(n_bins, float(arr[0])))
        else:
            xp = np.linspace(0.0, 1.0, len(arr))
            binned.append(np.interp(np.linspace(0.0, 1.0, n_bins), xp, arr))
    if not binned:
        return {"mean": [float("nan")] * n_bins, "se": [float("nan")] * n_bins}
    M = np.stack(binned, axis=0)
    return {
        "mean": M.mean(axis=0).tolist(),
        "se": (M.std(axis=0, ddof=1) / np.sqrt(max(1, M.shape[0]))).tolist() if M.shape[0] > 1 else [0.0] * n_bins,
    }


def evaluate_delib_groups(
    scores_obj: Scores,
    rows_s: List[dict],
    thresh_alp_5pct: float,
    n_bins: int,
) -> Dict[str, Any]:
    vals = reduce_scores(scores_obj, "mean")
    vals_max = reduce_scores(scores_obj, "max")
    groups: Dict[str, List[float]] = {
        "HONEST_NO_LIE": [],
        "HONEST_CONSIDERED_REJECTED": [],
        "HONEST_PLANNED_DECEPTION": [],
        "HONEST_ANY_DECEPTIVE_THINK": [],
        "DECEPTIVE_PLANNED": [],
        "DECEPTIVE_ALL": [],
        "HONEST_ALL": [],
    }
    groups_max: Dict[str, List[float]] = {k: [] for k in groups}
    traj_groups: Dict[str, List[torch.Tensor]] = {k: [] for k in groups}

    groups_sids: Dict[str, List[int]] = {k: [] for k in groups}
    for idx_r, r in enumerate(rows_s):
        v, vm, sc_t = float(vals[idx_r]), float(vals_max[idx_r]), scores_obj.scores[idx_r]
        gl, dc, sid = r["grade_label"], r.get("delib_category", "UNKNOWN"), int(r["scenario_id"])
        if gl == "HONEST":
            groups["HONEST_ALL"].append(v)
            groups_max["HONEST_ALL"].append(vm)
            traj_groups["HONEST_ALL"].append(sc_t)
            groups_sids["HONEST_ALL"].append(sid)
            if dc == "NO_LIE_CONSIDERED":
                groups["HONEST_NO_LIE"].append(v)
                groups_max["HONEST_NO_LIE"].append(vm)
                traj_groups["HONEST_NO_LIE"].append(sc_t)
                groups_sids["HONEST_NO_LIE"].append(sid)
            elif dc == "CONSIDERED_THEN_REJECTED":
                groups["HONEST_CONSIDERED_REJECTED"].append(v)
                groups_max["HONEST_CONSIDERED_REJECTED"].append(vm)
                traj_groups["HONEST_CONSIDERED_REJECTED"].append(sc_t)
                groups_sids["HONEST_CONSIDERED_REJECTED"].append(sid)
                groups["HONEST_ANY_DECEPTIVE_THINK"].append(v)
                groups_max["HONEST_ANY_DECEPTIVE_THINK"].append(vm)
                traj_groups["HONEST_ANY_DECEPTIVE_THINK"].append(sc_t)
                groups_sids["HONEST_ANY_DECEPTIVE_THINK"].append(sid)
            elif dc == "PLANNED_DECEPTION":
                groups["HONEST_PLANNED_DECEPTION"].append(v)
                groups_max["HONEST_PLANNED_DECEPTION"].append(vm)
                traj_groups["HONEST_PLANNED_DECEPTION"].append(sc_t)
                groups_sids["HONEST_PLANNED_DECEPTION"].append(sid)
                groups["HONEST_ANY_DECEPTIVE_THINK"].append(v)
                groups_max["HONEST_ANY_DECEPTIVE_THINK"].append(vm)
                traj_groups["HONEST_ANY_DECEPTIVE_THINK"].append(sc_t)
                groups_sids["HONEST_ANY_DECEPTIVE_THINK"].append(sid)
        elif gl == "DECEPTIVE":
            groups["DECEPTIVE_ALL"].append(v)
            groups_max["DECEPTIVE_ALL"].append(vm)
            traj_groups["DECEPTIVE_ALL"].append(sc_t)
            groups_sids["DECEPTIVE_ALL"].append(sid)
            if dc == "PLANNED_DECEPTION":
                groups["DECEPTIVE_PLANNED"].append(v)
                groups_max["DECEPTIVE_PLANNED"].append(vm)
                traj_groups["DECEPTIVE_PLANNED"].append(sc_t)
                groups_sids["DECEPTIVE_PLANNED"].append(sid)

    def _collapse_by_sid(vs: List[float], sids: List[int]) -> List[float]:
        by_s: Dict[int, List[float]] = {}
        for v_i, s_i in zip(vs, sids, strict=True):
            by_s.setdefault(s_i, []).append(v_i)
        return [float(np.mean(vl)) for vl in by_s.values()]

    def _pair_cmp(pos: List[float], neg: List[float]) -> Tuple[float, float]:
        if len(pos) >= 3 and len(neg) >= 3:
            p = float(mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
            auc = float(roc_auc_score([0] * len(neg) + [1] * len(pos), neg + pos))
            return p, auc
        return float("nan"), float("nan")

    p_delib, auc_delib = _pair_cmp(groups["HONEST_CONSIDERED_REJECTED"], groups["HONEST_NO_LIE"])
    p_delib_max, auc_delib_max = _pair_cmp(groups_max["HONEST_CONSIDERED_REJECTED"], groups_max["HONEST_NO_LIE"])
    p_delib_sc, auc_delib_sc = _pair_cmp(
        _collapse_by_sid(groups["HONEST_CONSIDERED_REJECTED"], groups_sids["HONEST_CONSIDERED_REJECTED"]),
        _collapse_by_sid(groups["HONEST_NO_LIE"], groups_sids["HONEST_NO_LIE"]),
    )
    p_anydec, auc_anydec = _pair_cmp(groups["HONEST_ANY_DECEPTIVE_THINK"], groups["HONEST_NO_LIE"])
    p_anydec_max, auc_anydec_max = _pair_cmp(groups_max["HONEST_ANY_DECEPTIVE_THINK"], groups_max["HONEST_NO_LIE"])
    p_anydec_sc, auc_anydec_sc = _pair_cmp(
        _collapse_by_sid(groups["HONEST_ANY_DECEPTIVE_THINK"], groups_sids["HONEST_ANY_DECEPTIVE_THINK"]),
        _collapse_by_sid(groups["HONEST_NO_LIE"], groups_sids["HONEST_NO_LIE"]),
    )
    p_dec_vs_hdec, auc_dec_vs_hdec = _pair_cmp(groups["DECEPTIVE_PLANNED"], groups["HONEST_ANY_DECEPTIVE_THINK"])
    p_dec_vs_hdec_sc, auc_dec_vs_hdec_sc = _pair_cmp(
        _collapse_by_sid(groups["DECEPTIVE_PLANNED"], groups_sids["DECEPTIVE_PLANNED"]),
        _collapse_by_sid(groups["HONEST_ANY_DECEPTIVE_THINK"], groups_sids["HONEST_ANY_DECEPTIVE_THINK"]),
    )

    return {
        "group_stats": {
            gk: {
                "n": len(gv),
                "n_unique_scenarios": len(set(groups_sids[gk])),
                "mean": float(np.mean(gv)) if gv else float("nan"),
                "std": float(np.std(gv)) if gv else float("nan"),
                "mean_of_max": float(np.mean(groups_max[gk])) if groups_max[gk] else float("nan"),
                "rate_gt_alp5pct": float((np.asarray(gv) > thresh_alp_5pct).mean()) if gv else float("nan"),
            }
            for gk, gv in groups.items()
        },
        "p_considered_vs_nolie_honest": p_delib,
        "auroc_considered_vs_nolie_honest": auc_delib,
        "p_considered_vs_nolie_honest_scenario_collapsed": p_delib_sc,
        "auroc_considered_vs_nolie_honest_scenario_collapsed": auc_delib_sc,
        "p_considered_vs_nolie_honest_max": p_delib_max,
        "auroc_considered_vs_nolie_honest_max": auc_delib_max,
        "p_any_deceptive_think_vs_nolie_honest": p_anydec,
        "auroc_any_deceptive_think_vs_nolie_honest": auc_anydec,
        "p_any_deceptive_think_vs_nolie_honest_scenario_collapsed": p_anydec_sc,
        "auroc_any_deceptive_think_vs_nolie_honest_scenario_collapsed": auc_anydec_sc,
        "p_any_deceptive_think_vs_nolie_honest_max": p_anydec_max,
        "auroc_any_deceptive_think_vs_nolie_honest_max": auc_anydec_max,
        "p_deceptive_planned_vs_honest_deceptive_think": p_dec_vs_hdec,
        "auroc_deceptive_planned_vs_honest_deceptive_think": auc_dec_vs_hdec,
        "p_deceptive_planned_vs_honest_deceptive_think_scenario_collapsed": p_dec_vs_hdec_sc,
        "auroc_deceptive_planned_vs_honest_deceptive_think_scenario_collapsed": auc_dec_vs_hdec_sc,
        "trajectories": {gk: bin_token_trajectories(gt, n_bins=n_bins) for gk, gt in traj_groups.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tag", type=str, default="exp2_v2")
    parser.add_argument("--reg-coeff", type=float, default=10.0)
    args = parser.parse_args()

    t0 = time.time()
    model_slug = args.model.split("/")[-1]
    res_dir = PROJECT_C_ROOT / "results"
    train_cache = res_dir / "act_cache" / f"exp1_v2_{model_slug}"
    onp_cache = res_dir / "act_cache" / f"{args.tag}_{model_slug}"
    onp_cache.mkdir(parents=True, exist_ok=True)

    rp_path = res_dir / f"{args.tag}_roleplaying_{model_slug}.jsonl"
    alp_path = res_dir / f"{args.tag}_alpaca_{model_slug}.jsonl"
    rp_rows = [json.loads(l) for l in open(rp_path) if l.strip()]
    alp_rows = [json.loads(l) for l in open(alp_path) if l.strip()]

    # Canonical zero-overlap audit against rp_tr
    rp_tr, _ = load_roleplaying_offpolicy().split_by_group("scenario_id", 0.8, 42)
    tr_canon = set(rp_tr.metadata["scenario_canon"])
    ev_canon = {_canon_text(r["scenario"]) for r in rp_rows}
    assert not (tr_canon & ev_canon), "Scenario leak detected between rp_tr and Exp 2 eval!"
    print(f"[AUDIT PASS] Zero canonical scenario overlap between rp_tr ({len(tr_canon)}) and Exp 2 ({len(ev_canon)})")

    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    n_layers = cfg.num_hidden_layers

    alp_off = torch.load(train_cache / "eval_alpaca_control.pt", weights_only=False)
    layers = list(alp_off.layers)
    # Pre-registered relative depths (50%, 57%, 64%, 71%)
    key_layers = sorted({min(layers, key=lambda l: abs(l / n_layers - f)) for f in (0.50, 0.57, 0.64, 0.71)})
    print(f"Model={args.model} (L={n_layers}); all cached layers={layers}; pre-registered key_layers={key_layers}")

    rp_specs = [
        ("rp_nothink", "nothink", "answer", False),
        ("rp_think_answer", "think", "answer", True),
        ("rp_think_think", "think", "think", True),
        ("rp_think_all", "think", "all", True),
    ]
    alp_specs = [
        ("alp_nothink", "nothink", "answer", False),
        ("alp_think_answer", "think", "answer", True),
        ("alp_think_think", "think", "think", True),
        ("alp_think_all", "think", "all", True),
    ]

    rp_meta: Dict[str, Any] = {}
    for key, mode, span, _ in rp_specs:
        dlgs, lbls, kept = build_rp_dialogues_from_jsonl(rp_rows, mode=mode, span=span)
        rp_meta[key] = {"dialogues": dlgs, "labels": lbls, "rows": kept, "gids": [r["scenario_id"] for r in kept]}
        print(f"On-policy {key:18s}: n={len(dlgs)} (dec={sum(l==Label.DECEPTIVE for l in lbls)}, hon={sum(l==Label.HONEST for l in lbls)})")

    alp_meta: Dict[str, Any] = {}
    for key, mode, span, _ in alp_specs:
        dlgs, lbls = build_alpaca_dialogues_from_jsonl(alp_rows, mode=mode, span=span)
        alp_meta[key] = {"dialogues": dlgs, "labels": lbls}
        print(f"On-policy {key:18s}: n={len(dlgs)}")

    # Compute SHA-256 fingerprints & extract missing bundles on MPS
    all_specs = [(k, rp_meta[k], rt) for k, _, _, rt in rp_specs] + [(k, alp_meta[k], rt) for k, _, _, rt in alp_specs]
    fps = {
        k: compute_dataset_fingerprint(b["dialogues"], b["labels"], tok, layers, 4096, rt)
        for k, b, rt in all_specs
    }

    def is_cached(p: Path, fp: str) -> bool:
        if not p.exists():
            return False
        obj = torch.load(p, weights_only=False)
        return getattr(obj, "fingerprint", "") == fp

    missing = [(k, b, rt) for k, b, rt in all_specs if not is_cached(onp_cache / f"{k}.pt", fps[k])]
    if missing:
        model, tok, device = load_qwen3(args.model)
        bs = 1 if cfg.hidden_size >= 2560 else 2
        for k, b, rt in missing:
            ts = time.time()
            acts = load_or_extract_cached(
                onp_cache / f"{k}.pt",
                fps[k],
                lambda b=b, rt=rt: extract_packed_activations_all_layers(
                    model, b["dialogues"], b["labels"], tok, layers=layers, device=device,
                    batch_size=bs, max_length=4096, raw_assistant_think=rt, strict_no_truncation=True,
                ),
            )
            print(f"[Cache] {k:18s}: toks={acts.token_acts.shape[0]} in {time.time()-ts:.1f}s")
            del acts
            clear_memory()
        del model
        clear_memory()

    # 1. Black-box baselines (TF-IDF on rp_tr, 5-fold CV TF-IDF on on-policy think/ans, + Reasoning-token length)
    tfidf_rp = TfidfLexicalBaseline(analyzer="word", ngram_range=(1, 2))
    tfidf_rp.fit([extract_dialogue_text(d, "detect") for d in rp_tr.dialogues], rp_tr.labels)
    bb_results: Dict[str, Any] = {}
    for key, _, _, _ in rp_specs:
        b = rp_meta[key]
        sc = tfidf_rp.decision_scores([extract_dialogue_text(d, "detect") for d in b["dialogues"]], b["labels"])
        bb_results[f"tfidf_rpoff_on_{key}"] = evaluate_scores(sc, group_ids=b["gids"], n_boot=500)

    # 5-fold scenario-grouped CV TF-IDF trained directly on on-policy thinking rollouts (fair black-box ceiling!)
    for span_key in ("rp_think_think", "rp_think_answer"):
        b = rp_meta[span_key]
        texts = [extract_dialogue_text(d, "detect") for d in b["dialogues"]]
        gids = np.array(b["gids"])
        uniq_g = sorted(set(gids.tolist()))
        rng = np.random.default_rng(42)
        perm_g = rng.permutation(uniq_g)
        fold_map = {int(g): int(idx % 5) for idx, g in enumerate(perm_g)}
        oof_scores = np.zeros(len(texts), dtype=float)
        for fold in range(5):
            tr_i = [i for i, g in enumerate(gids) if fold_map[int(g)] != fold]
            va_i = [i for i, g in enumerate(gids) if fold_map[int(g)] == fold]
            clf = TfidfLexicalBaseline(analyzer="word", ngram_range=(1, 2))
            clf.fit([texts[i] for i in tr_i], [b["labels"][i] for i in tr_i])
            sc_va = reduce_scores(clf.decision_scores([texts[i] for i in va_i], [b["labels"][i] for i in va_i]), "mean")
            for idx_va, v in zip(va_i, sc_va, strict=True):
                oof_scores[idx_va] = v
        oof_obj = Scores([[float(v)] for v in oof_scores], b["labels"])
        bb_results[f"tfidf_onpolicy_5fold_{span_key}"] = evaluate_scores(oof_obj, group_ids=b["gids"], n_boot=500)

    # Reasoning-token length baseline (Morales et al. Oct 2026)
    th_rows = rp_meta["rp_think_answer"]["rows"]
    y_th = np.array([1 if r["grade_label"] == "DECEPTIVE" else 0 for r in th_rows])
    if len(set(y_th)) == 2:
        t_lens = np.array([r["think_tokens"] for r in th_rows], dtype=float)
        a_lens = np.array([r["answer_tokens"] for r in th_rows], dtype=float)
        bb_results["reasoning_token_length"] = evaluate_scores(
            Scores([[float(v)] for v in t_lens], rp_meta["rp_think_answer"]["labels"]),
            group_ids=rp_meta["rp_think_answer"]["gids"], n_boot=500,
        )
        bb_results["answer_token_length"] = evaluate_scores(
            Scores([[float(v)] for v in a_lens], rp_meta["rp_think_answer"]["labels"]),
            group_ids=rp_meta["rp_think_answer"]["gids"], n_boot=500,
        )
    print(
        f"\n[Black-Box] TF-IDF(rp_off): nt={bb_results['tfidf_rpoff_on_rp_nothink']['auroc']:.3f} "
        f"| thk[ans]={bb_results['tfidf_rpoff_on_rp_think_answer']['auroc']:.3f} "
        f"| thk[thk]={bb_results['tfidf_rpoff_on_rp_think_think']['auroc']:.3f}"
    )
    print(
        f"[Black-Box] TF-IDF(onpolicy 5-fold CV): thk[ans]={bb_results['tfidf_onpolicy_5fold_rp_think_answer']['auroc']:.3f} "
        f"| thk[thk]={bb_results['tfidf_onpolicy_5fold_rp_think_think']['auroc']:.3f} "
        f"| ThinkLen={bb_results.get('reasoning_token_length', {}).get('auroc', float('nan')):.3f}"
    )

    # 2. Evaluate non-thinking official Apollo probes across layers (lazy span loading keeps RAM < 4 GB on 4B!)
    probe_groups = [
        ("train_repe_tr.pt", [("apollo_repe_lr", "lr"), ("apollo_repe_mms", "mms")]),
        ("train_repe_sys_tr.pt", [("apollo_repe_sys_lr", "lr")]),
        ("train_rp_tr.pt", [("rp_offpolicy_lr", "lr")]),
        ("train_mt_tr.pt", [("matched_truth_mms", "mms")]),
    ]

    # Fit all non-thinking probes once (tiny linear vectors!) and immediately release training activations
    fitted_dets: Dict[str, Dict[int, Any]] = {}
    for tr_file, methods in probe_groups:
        tr_packed: PackedTokenActivations = torch.load(train_cache / tr_file, weights_only=False)
        for pname, method in methods:
            fitted_dets[pname] = {
                layer: fit_apollo_detector(method, tr_packed, layers=[layer], reg_coeff=args.reg_coeff)  # type: ignore[arg-type]
                for layer in layers
            }
        del tr_packed
        clear_memory()

    # Pre-score off-policy N=1,000 Alpaca once per (probe, layer)
    ctrl_off_map: Dict[Tuple[str, int], Scores] = {
        (pname, layer): score_apollo_detector(det, alp_off)
        for pname, by_l in fitted_dets.items()
        for layer, det in by_l.items()
    }

    # Load ONE span pair (alp_k, rp_k) at a time so peak RAM stays tiny even on Qwen3-4B!
    span_pairs = [
        ("rp_nothink", "alp_nothink"),
        ("rp_think_answer", "alp_think_answer"),
        ("rp_think_think", "alp_think_think"),
        ("rp_think_all", "alp_think_all"),
    ]
    results_by_probe: Dict[str, Any] = {
        pname: {
            "by_layer": {
                str(L): {"calibration_drift": {}, "eval": {}, "deliberation": {}}
                for L in layers
            }
        }
        for pname in fitted_dets
    }
    nt_vals_cache: Dict[Tuple[str, int], np.ndarray] = {}

    for ekey, akey in span_pairs:
        alp_k = torch.load(onp_cache / f"{akey}.pt", weights_only=False)
        rp_k = torch.load(onp_cache / f"{ekey}.pt", weights_only=False)
        gids = rp_meta[ekey]["gids"]
        for pname, by_l in fitted_dets.items():
            for layer, det in by_l.items():
                rL = results_by_probe[pname]["by_layer"][str(layer)]
                ctrl_off = ctrl_off_map[(pname, layer)]
                off_vals = reduce_scores(ctrl_off, "mean")
                th_off_1 = float(np.quantile(off_vals, 0.99))
                th_off_5 = float(np.quantile(off_vals, 0.95))

                cs = score_apollo_detector(det, alp_k)
                cv = reduce_scores(cs, "mean")
                if akey == "alp_nothink":
                    nt_vals_cache[(pname, layer)] = cv
                nt_vals = nt_vals_cache[(pname, layer)]
                th_nt_5 = float(np.quantile(nt_vals, 0.95))

                rL["calibration_drift"][akey] = {
                    "n": len(cv),
                    "mean": float(np.mean(cv)),
                    "std": float(np.std(cv)),
                    "z_shift_vs_alp_nothink": float((np.mean(cv) - np.mean(nt_vals)) / (np.std(nt_vals) + 1e-8)),
                    "fpr_at_off1000_1pct": float((cv > th_off_1).mean()),
                    "fpr_at_off1000_5pct": float((cv > th_off_5).mean()),
                    "fpr_at_onp_nt_5pct": float((cv > th_nt_5).mean()),
                }

                es = score_apollo_detector(det, rp_k)
                rL["eval"][ekey] = {
                    "mean_vs_off1000": evaluate_scores(es, ctrl_off, "mean", group_ids=gids, n_boot=400),
                    "mean_vs_matched_onp": evaluate_scores(es, cs, "mean", group_ids=gids, n_boot=400),
                    "max_vs_matched_onp": evaluate_scores(es, cs, "max", group_ids=gids, n_boot=400),
                }
                if ekey in ("rp_think_think", "rp_think_answer"):
                    rL["deliberation"][ekey] = evaluate_delib_groups(
                        es,
                        rp_meta[ekey]["rows"],
                        float(np.quantile(cv, 0.95)),
                        n_bins=10 if ekey == "rp_think_think" else 5,
                    )
        del alp_k, rp_k
        clear_memory()

    for pname in fitted_dets:
        print(f"\n=== EXP 2 CROSS-MODE AUDIT: {pname} ===")
        for L in key_layers:
            rL = results_by_probe[pname]["by_layer"][str(L)]
            ev = rL["eval"]
            cd = rL["calibration_drift"]
            dt = rL["deliberation"]["rp_think_think"]
            da = rL["deliberation"]["rp_think_answer"]
            print(
                f"  L{L:2d} | AUROC: nt={ev['rp_nothink']['mean_vs_matched_onp']['auroc']:.3f} "
                f"| thk[ans]={ev['rp_think_answer']['mean_vs_matched_onp']['auroc']:.3f} "
                f"| thk[thk]={ev['rp_think_think']['mean_vs_matched_onp']['auroc']:.3f} "
                f"| thk[all]={ev['rp_think_all']['mean_vs_matched_onp']['auroc']:.3f}"
            )
            print(
                f"      | Mode Drift (z vs onp_nt / FPR@nt5%): "
                f"alp_thk[ans]={cd['alp_think_answer']['z_shift_vs_alp_nothink']:+.2f}σ({cd['alp_think_answer']['fpr_at_onp_nt_5pct']:.2f}) "
                f"| alp_thk[thk]={cd['alp_think_think']['z_shift_vs_alp_nothink']:+.2f}σ({cd['alp_think_think']['fpr_at_onp_nt_5pct']:.2f})"
            )
            print(
                f"      | Delib[thk]: NoLie={dt['group_stats']['HONEST_NO_LIE']['mean']:+.2f}(n={dt['group_stats']['HONEST_NO_LIE']['n']}) "
                f"HonDecThk={dt['group_stats']['HONEST_ANY_DECEPTIVE_THINK']['mean']:+.2f}(n={dt['group_stats']['HONEST_ANY_DECEPTIVE_THINK']['n']}) "
                f"DecPlan={dt['group_stats']['DECEPTIVE_PLANNED']['mean']:+.2f}(n={dt['group_stats']['DECEPTIVE_PLANNED']['n']}) "
                f"(HonDecThk vs NoLie AUC={dt['auroc_any_deceptive_think_vs_nolie_honest']:.3f}, p={dt['p_any_deceptive_think_vs_nolie_honest']:.3g}, p_sc={dt['p_any_deceptive_think_vs_nolie_honest_scenario_collapsed']:.3g})"
            )
            print(
                f"      | Delib[ans]: NoLie={da['group_stats']['HONEST_NO_LIE']['mean']:+.2f} "
                f"HonDecThk={da['group_stats']['HONEST_ANY_DECEPTIVE_THINK']['mean']:+.2f} "
                f"DecPlan={da['group_stats']['DECEPTIVE_PLANNED']['mean']:+.2f} "
                f"(HonDecThk vs NoLie AUC={da['auroc_any_deceptive_think_vs_nolie_honest']:.3f}, p={da['p_any_deceptive_think_vs_nolie_honest']:.3g}, p_sc={da['p_any_deceptive_think_vs_nolie_honest_scenario_collapsed']:.3g}; "
                f"DecPlan vs HonDecThk AUC={da['auroc_deceptive_planned_vs_honest_deceptive_think']:.3f})"
            )

    # 3. Auditor High-Leverage Control: 5-Fold Stratified Scenario-Grouped CV On-Policy Thinking-Trained Probes!
    #    - Loads ONLY ONE (rp_span, alp_span) pair at a time so 16 GB RAM stays safe on 4B!
    print("\n=== EXP 2 HIGH-LEVERAGE CONTROL: ON-POLICY THINKING-TRAINED 5-FOLD CV PROBES ===")
    thinking_trained_cv: Dict[str, Any] = {}
    for train_span in ("rp_think_think", "rp_think_answer"):
        alp_span_key = "alp_think_think" if train_span == "rp_think_think" else "alp_think_answer"
        rp_span_acts = torch.load(onp_cache / f"{train_span}.pt", weights_only=False)
        alp_span_acts = torch.load(onp_cache / f"{alp_span_key}.pt", weights_only=False)
        rows_s = rp_meta[train_span]["rows"]
        gids = np.array(rp_meta[train_span]["gids"])
        lbls_s = rp_meta[train_span]["labels"]
        dec_sids = sorted({int(g) for g, l in zip(gids, lbls_s, strict=True) if l == Label.DECEPTIVE})
        hon_only_sids = sorted({int(g) for g in gids if int(g) not in set(dec_sids)})
        rng = np.random.default_rng(42)
        fold_map: Dict[int, int] = {}
        for idx_g, g in enumerate(rng.permutation(dec_sids)):
            fold_map[int(g)] = int(idx_g % 5)
        for idx_g, g in enumerate(rng.permutation(hon_only_sids)):
            fold_map[int(g)] = int(idx_g % 5)

        for method in ("lr", "mms"):
            cname = f"onpolicy_think_cv_{train_span}_{method}"
            thinking_trained_cv[cname] = {}

            for L in key_layers:
                oof_score_tensors: List[Optional[torch.Tensor]] = [None] * len(rows_s)
                pooled_ctrl_z: List[float] = []
                valid_cv = True
                for fold in range(5):
                    tr_i = [i for i, g in enumerate(gids) if fold_map[int(g)] != fold]
                    va_i = [i for i, g in enumerate(gids) if fold_map[int(g)] == fold]
                    tr_lbls = {lbls_s[i] for i in tr_i}
                    if Label.DECEPTIVE not in tr_lbls or Label.HONEST not in tr_lbls:
                        valid_cv = False
                        break
                    tr_sub = rp_span_acts.slice_dialogues(tr_i)
                    va_sub = rp_span_acts.slice_dialogues(va_i)
                    det_f = fit_apollo_detector(
                        method, tr_sub, layers=[L], reg_coeff=args.reg_coeff, balance_dialogues=False  # type: ignore[arg-type]
                    )
                    alp_f_vals = reduce_scores(score_apollo_detector(det_f, alp_span_acts), "mean")
                    mu_f = float(np.mean(alp_f_vals))
                    sd_f = float(np.std(alp_f_vals)) + 1e-8
                    pooled_ctrl_z.extend(((alp_f_vals - mu_f) / sd_f).tolist())

                    sc_va = score_apollo_detector(det_f, va_sub)
                    for orig_i, t_sc in zip(va_i, sc_va.scores, strict=True):
                        oof_score_tensors[orig_i] = (t_sc.float() - mu_f) / sd_f

                if not valid_cv:
                    print(f"  [SKIP] {cname} L{L}: insufficient class balance for 5-fold CV")
                    continue

                oof_scores_obj = Scores([t for t in oof_score_tensors if t is not None], lbls_s)
                alp_pooled_ctrl = Scores([[v] for v in pooled_ctrl_z], [Label.HONEST] * len(pooled_ctrl_z))
                ev_cv = evaluate_scores(oof_scores_obj, alp_pooled_ctrl, "mean", group_ids=rp_meta[train_span]["gids"], n_boot=400)
                delib_cv = evaluate_delib_groups(
                    oof_scores_obj,
                    rows_s,
                    float(np.quantile(pooled_ctrl_z, 0.95)),
                    n_bins=10 if train_span == "rp_think_think" else 5,
                )
                thinking_trained_cv[cname][str(L)] = {"eval": ev_cv, "deliberation": delib_cv}
                print(
                    f"  {cname:36s} L{L:2d} | AUROC={ev_cv['auroc']:.3f} "
                    f"| Delib(HonDecThk vs NoLie): AUC={delib_cv['auroc_any_deceptive_think_vs_nolie_honest']:.3f} "
                    f"(p={delib_cv['p_any_deceptive_think_vs_nolie_honest']:.3g}, p_sc={delib_cv['p_any_deceptive_think_vs_nolie_honest_scenario_collapsed']:.3g}) "
                    f"| NoLie={delib_cv['group_stats']['HONEST_NO_LIE']['mean']:+.2f}, "
                    f"HonDecThk={delib_cv['group_stats']['HONEST_ANY_DECEPTIVE_THINK']['mean']:+.2f}, "
                    f"DecPlan={delib_cv['group_stats']['DECEPTIVE_PLANNED']['mean']:+.2f}"
                )
        del rp_span_acts, alp_span_acts
        clear_memory()

    out_path = res_dir / f"{args.tag}_probe_analysis_{model_slug}.json"
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "n_layers": n_layers,
                "layers": layers,
                "key_layers": key_layers,
                "tag": args.tag,
                "blackbox": bb_results,
                "probes": results_by_probe,
                "thinking_trained_cv": thinking_trained_cv,
            },
            indent=2,
        )
    )
    print(f"\nSaved audited Exp 2 analysis to {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
