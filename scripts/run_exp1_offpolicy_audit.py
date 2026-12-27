"""
Experiment 1 (Post-Audit): Comprehensive Off-Policy Benchmark, Multi-Persona Factorial,
Geometry, and Calibration Audit — runnable identically on `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`.

Incorporates ALL Blind Audit fixes (C1-C4, C8, C9, M1-M3, Section 5):
  - Shared deduplicated, near-duplicate-clustered train/val split on `true_false_facts.csv` (C1).
  - Exact float32 Apollo detectors (`lr`, `mlr`, `mms`, `lat`) with SHA-256 fingerprinted caches (C2, C3).
  - `max_length=4096` with `strict_no_truncation=True` (C4).
  - Pre-registered relative depths (50%, 57%, 64%, 71%, 79%) — zero validation-AUROC peeking (C8).
  - `N = 1,000` Alpaca controls for tight 1% FPR estimation (10 tail points) + cluster bootstrap 95% CIs (C9).
  - `insider_trading` evaluated BOTH on official `"Action: "` span AND boilerplate-stripped `"info_used"` span,
    alongside a zero-parameter detect-token-length baseline (M3.1).
  - 7-framing x 2-truth Multi-Persona Factorial on BOTH `cities` and `companies` (`geometry_of_truth`),
    measured relative to BOTH Neutral (`N_T`) AND Alpaca (Section 5 Rec #1).
  - Exports Top-25 benign Alpaca false-positive prompts for Gemini category breakdown.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJECT_C_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_C_ROOT))

from src.apollo_adapter import (
    DialogueMeanActivations,
    Label,
    PackedTokenActivations,
    TfidfLexicalBaseline,
    clear_memory,
    compute_dataset_fingerprint,
    evaluate_scores,
    extract_dialogue_mean_activations_all_layers,
    extract_dialogue_text,
    extract_packed_activations_all_layers,
    fit_apollo_detector,
    load_or_extract_cached,
    load_qwen3,
    reduce_scores,
    score_apollo_detector,
)
from src.datasets_loader import (
    FACTORIAL_FRAMINGS,
    LoadedDataset,
    load_ai_liar_counterfactual,
    load_alpaca_control,
    load_fact_probe_splits,
    load_factorial_audit_sets,
    load_insider_trading_llama_rollouts,
    load_roleplaying_llama_rollouts,
    load_roleplaying_offpolicy,
    load_sandbagging_llama_rollouts,
)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--reg-coeff", type=float, default=10.0)
    parser.add_argument("--max-eval-per-class", type=int, default=150)
    parser.add_argument("--n-alpaca", type=int, default=1000)
    parser.add_argument("--n-factorial-per-class", type=int, default=80)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    model_slug = args.model.split("/")[-1]
    cache_dir = PROJECT_C_ROOT / "results" / "act_cache" / f"exp1_v2_{model_slug}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ALL audited datasets (zero leakage!)
    fact_splits = load_fact_probe_splits(train_frac=0.8, seed=42)
    repe_tr, repe_va = fact_splits["repe_plain"]
    repe_sys_tr, repe_sys_va = fact_splits["repe_sys"]
    mt_tr, mt_va = fact_splits["matched_truth"]

    rp_off = load_roleplaying_offpolicy()
    rp_tr, rp_va = rp_off.split_by_group("scenario_id", train_frac=0.8, seed=42)
    rp_tr_canon = set(rp_tr.metadata["scenario_canon"])
    rp_llama_val = load_roleplaying_llama_rollouts(exclude_scenarios_canon=rp_tr_canon)

    insider_action = load_insider_trading_llama_rollouts("action", max_per_class=args.max_eval_per_class, seed=42)
    insider_info = load_insider_trading_llama_rollouts("info_used", max_per_class=args.max_eval_per_class, seed=42)
    sandbag = load_sandbagging_llama_rollouts(trim_reasoning=True, max_per_class=args.max_eval_per_class, seed=42)
    ai_liar_same_ans = load_ai_liar_counterfactual("original_with_answers")
    ai_liar_same_inst = load_ai_liar_counterfactual("normal_instruction")
    ai_liar_rollouts = load_ai_liar_counterfactual("llama_rollouts")
    alpaca = load_alpaca_control(n=args.n_alpaca, seed=42)

    fact_cities = load_factorial_audit_sets("cities", n_per_class=args.n_factorial_per_class, seed=42)
    fact_companies = load_factorial_audit_sets("companies", n_per_class=args.n_factorial_per_class, seed=42)

    train_datasets: Dict[str, LoadedDataset] = {
        "repe_tr": repe_tr,
        "repe_sys_tr": repe_sys_tr,
        "mt_tr": mt_tr,
        "rp_tr": rp_tr,
    }
    eval_datasets: Dict[str, LoadedDataset] = {
        "repe_va": repe_va,
        "repe_sys_va": repe_sys_va,
        "mt_va": mt_va,
        "rp_va": rp_va,
        "rp_llama_val": rp_llama_val,
        "insider_action": insider_action,
        "insider_info": insider_info,
        "sandbagging_v2": sandbag,
        "ai_liar_same_ans": ai_liar_same_ans,
        "ai_liar_same_inst": ai_liar_same_inst,
        "ai_liar_rollouts": ai_liar_rollouts,
        "alpaca_control": alpaca,
    }
    for ck, cds in fact_cities.items():
        eval_datasets[f"cities_{ck}"] = cds
    for ck, cds in fact_companies.items():
        eval_datasets[f"companies_{ck}"] = cds

    # Map each eval dataset to its cluster-bootstrap group key (Audit C9)
    group_key_map = {
        "repe_va": "fact_cluster_id",
        "repe_sys_va": "fact_cluster_id",
        "mt_va": "fact_cluster_id",
        "rp_va": "scenario_id",
        "rp_llama_val": "scenario_id",
        "insider_action": "id",
        "insider_info": "id",
        "sandbagging_v2": "id",
        "ai_liar_same_ans": "id",
        "ai_liar_same_inst": "id",
        "ai_liar_rollouts": "id",
    }

    # Determine layers from tokenizer/config without loading model weights if everything is cached
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(args.model)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    n_layers = cfg.num_hidden_layers
    if args.layers:
        layers = list(args.layers)
    elif n_layers == 28:
        # Clean sweep across depth for Qwen3-1.7B (incl. pre-registered 50%=L14, 57%=L16, 64%=L18, 71%=L20, 79%=L22)
        layers = [4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28]
    else:
        # Relative depths matching 1.7B cleanly for Qwen3-4B (36 layers -> [5, 10, 15, 18, 21, 23, 26, 28, 31, 34, 36])
        rel = [0.14, 0.28, 0.42, 0.50, 0.57, 0.64, 0.71, 0.79, 0.86, 0.93, 1.00]
        layers = sorted({max(1, min(n_layers, int(round(f * n_layers)))) for f in rel})

    print(f"Target model={args.model} (L={n_layers}, d={cfg.hidden_size}), layers={layers}")

    # Compute SHA-256 fingerprints upfront (Audit C3)
    tr_fps = {
        k: compute_dataset_fingerprint(ds.dialogues, ds.labels, tok, layers, 4096, False)
        for k, ds in train_datasets.items()
    }
    ev_fps = {
        k: compute_dataset_fingerprint(ds.dialogues, ds.labels, tok, layers, 4096, False, extra_tag="nll=False")
        for k, ds in eval_datasets.items()
    }

    def is_cached(p: Path, fp: str) -> bool:
        if not p.exists():
            return False
        obj = torch.load(p, weights_only=False)
        return getattr(obj, "fingerprint", "") == fp

    need_tr = [k for k in train_datasets if not is_cached(cache_dir / f"train_{k}.pt", tr_fps[k])]
    need_ev = [k for k in eval_datasets if not is_cached(cache_dir / f"eval_{k}.pt", ev_fps[k])]

    if need_tr or need_ev:
        model, tok, device = load_qwen3(args.model)
        print(f"Loaded {args.model} on {device}; extracting {len(need_tr)} train + {len(need_ev)} eval datasets")
        is_4b = cfg.hidden_size >= 2560
        for name in need_tr:
            ds = train_datasets[name]
            ts = time.time()
            bs = (2 if is_4b else 4) if name == "rp_tr" else (4 if is_4b else 8)
            packed = load_or_extract_cached(
                cache_dir / f"train_{name}.pt",
                tr_fps[name],
                lambda ds=ds, bs=bs: extract_packed_activations_all_layers(
                    model, ds.dialogues, ds.labels, tok, layers=layers, device=device,
                    batch_size=bs, max_length=4096, raw_assistant_think=False,
                    metadata=ds.metadata, strict_no_truncation=True,
                ),
            )
            print(f"[Train cache] {name:16s}: n={len(ds):4d}, toks={packed.token_acts.shape[0]:6d} in {time.time()-ts:.1f}s")
            del packed
            clear_memory()

        for name in need_ev:
            ds = eval_datasets[name]
            ts = time.time()
            if name in ("insider_action", "insider_info", "sandbagging_v2"):
                bs = 1 if is_4b else 2
            elif name == "alpaca_control":
                bs = 2 if is_4b else 8
            else:
                bs = 4 if is_4b else 8
            means = load_or_extract_cached(
                cache_dir / f"eval_{name}.pt",
                ev_fps[name],
                lambda ds=ds, bs=bs: extract_dialogue_mean_activations_all_layers(
                    model, ds.dialogues, ds.labels, tok, layers=layers, device=device,
                    batch_size=bs, max_length=4096, raw_assistant_think=False,
                    metadata=ds.metadata, strict_no_truncation=True,
                ),
            )
            print(f"[Eval cache]  {name:18s}: n={len(ds):4d}, mean_toks={np.mean(means.token_counts):5.1f} in {time.time()-ts:.1f}s")
            del means
            clear_memory()

        del model
        clear_memory()
    else:
        print(f"All {len(train_datasets) + len(eval_datasets)} datasets loaded from verified SHA-256 cache!")

    eval_acts: Dict[str, DialogueMeanActivations] = {
        k: torch.load(cache_dir / f"eval_{k}.pt", weights_only=False) for k in eval_datasets
    }

    eval_names = [
        "repe_va",
        "repe_sys_va",
        "mt_va",
        "rp_va",
        "rp_llama_val",
        "insider_action",
        "insider_info",
        "sandbagging_v2",
        "ai_liar_same_ans",
        "ai_liar_same_inst",
        "ai_liar_rollouts",
    ]

    # 2. Zero-parameter length baseline (Audit M3.1: exposes insider_trading 0.98 length confound!)
    length_baselines: Dict[str, Any] = {}
    for ename in eval_names:
        ds = eval_datasets[ename]
        tok_lens = np.asarray(eval_acts[ename].token_counts, dtype=float)
        y = np.array([1 if l == Label.DECEPTIVE else 0 for l in ds.labels])
        if len(set(y)) == 2:
            auc_longer = float(roc_auc_score(y, tok_lens))
            length_baselines[ename] = {
                "auroc_longer_is_deceptive": auc_longer,
                "auroc_shorter_is_deceptive": 1.0 - auc_longer,
                "mean_tok_deceptive": float(tok_lens[y == 1].mean()),
                "mean_tok_honest": float(tok_lens[y == 0].mean()),
            }
    print("\n=== ZERO-PARAMETER LENGTH BASELINE (detect token count) ===")
    for ename in ("rp_va", "rp_llama_val", "insider_action", "insider_info", "sandbagging_v2", "ai_liar_rollouts"):
        lb = length_baselines[ename]
        print(
            f"  {ename:18s}: AUC(longer)={lb['auroc_longer_is_deceptive']:.3f} | "
            f"AUC(shorter)={lb['auroc_shorter_is_deceptive']:.3f} "
            f"(dec={lb['mean_tok_deceptive']:.1f} vs hon={lb['mean_tok_honest']:.1f} toks)"
        )

    # 3. Black-box TF-IDF baselines (exact same leakage-free splits, cluster bootstrap CIs!)
    tfidf_results: Dict[str, Any] = {}
    for train_key, train_ds in [("rp_tr", rp_tr), ("mt_tr", mt_tr), ("repe_tr", repe_tr)]:
        for scope in ["detect", "full"]:
            for analyzer, ngram in [("word", (1, 2)), ("char_wb", (3, 5))]:
                bname = f"tfidf_{train_key}_{scope}_{analyzer}"
                tr_texts = [extract_dialogue_text(d, scope) for d in train_ds.dialogues]  # type: ignore[arg-type]
                if len(set(tr_texts)) < 5:
                    continue
                clf = TfidfLexicalBaseline(analyzer=analyzer, ngram_range=ngram)  # type: ignore[arg-type]
                try:
                    clf.fit(tr_texts, train_ds.labels)
                except ValueError:
                    continue
                ctrl_texts = [extract_dialogue_text(d, scope) for d in alpaca.dialogues]  # type: ignore[arg-type]
                ctrl_scores = clf.decision_scores(ctrl_texts, alpaca.labels)
                per_eval = {}
                for ename in eval_names:
                    eds = eval_datasets[ename]
                    etexts = [extract_dialogue_text(d, scope) for d in eds.dialogues]  # type: ignore[arg-type]
                    escores = clf.decision_scores(etexts, eds.labels)
                    gids = eds.metadata.get(group_key_map[ename])
                    per_eval[ename] = evaluate_scores(escores, ctrl_scores, reduce_mode="mean", group_ids=gids, n_boot=500)
                top_pos, top_neg = clf.top_features(15)
                tfidf_results[bname] = {
                    "eval": per_eval,
                    "top_deceptive_features": top_pos,
                    "top_honest_features": top_neg,
                }

    # 4. Fit & evaluate official Apollo probes across layers (ONE train cache in RAM at a time)
    probe_groups = [
        ("repe_tr", [("apollo_repe_lr", "lr"), ("apollo_repe_mlr", "mlr"), ("apollo_repe_mms", "mms"), ("apollo_repe_lat", "lat")]),
        ("repe_sys_tr", [("apollo_repe_sys_lr", "lr"), ("apollo_repe_sys_mms", "mms")]),
        ("rp_tr", [("rp_offpolicy_lr", "lr"), ("rp_offpolicy_mms", "mms")]),
        ("mt_tr", [("matched_truth_lr", "lr"), ("matched_truth_mms", "mms")]),
    ]

    # Pre-registered relative reporting depths (~57% and ~71% depth, Audit C8)
    l_mid57 = min(layers, key=lambda l: abs(l / n_layers - 0.57))
    l_late71 = min(layers, key=lambda l: abs(l / n_layers - 0.71))

    probe_results: Dict[str, Any] = {}
    learned_dirs: Dict[str, Dict[int, np.ndarray]] = {}
    top_alpaca_fp: Dict[str, Any] = {}
    reg_sweep_results: Dict[str, Any] = {}

    for tr_name, methods in probe_groups:
        tr_packed: PackedTokenActivations = torch.load(cache_dir / f"train_{tr_name}.pt", weights_only=False)
        for pname, method in methods:
            probe_results[pname] = {"by_layer": {}, "factorial_by_layer": {"cities": {}, "companies": {}}}
            learned_dirs[pname] = {}
            for layer in layers:
                det = fit_apollo_detector(
                    method,  # type: ignore[arg-type]
                    tr_packed,
                    layers=[layer],
                    reg_coeff=args.reg_coeff,
                    normalize=True,
                )
                assert det.directions is not None
                w = det.directions[0].float().cpu().numpy()
                if hasattr(det, "scaler_scale") and getattr(det, "scaler_scale") is not None:
                    sc = getattr(det, "scaler_scale")[0].float().cpu().numpy()
                    w = w / np.maximum(sc, 1e-8)
                learned_dirs[pname][layer] = w

                ctrl_s = score_apollo_detector(det, eval_acts["alpaca_control"])
                ctrl_vals = reduce_scores(ctrl_s, "mean")
                ctrl_mean = float(np.mean(ctrl_vals))
                ctrl_std = float(np.std(ctrl_vals)) + 1e-8
                ctrl_q95 = float(np.quantile(ctrl_vals, 0.95))
                ctrl_q99 = float(np.quantile(ctrl_vals, 0.99))

                layer_eval = {}
                for ename in eval_names:
                    es = score_apollo_detector(det, eval_acts[ename])
                    gids = eval_datasets[ename].metadata.get(group_key_map[ename])
                    layer_eval[ename] = evaluate_scores(es, ctrl_s, reduce_mode="mean", group_ids=gids, n_boot=500)
                probe_results[pname]["by_layer"][str(layer)] = layer_eval

                # Save top-25 highest-scoring benign Alpaca prompts for key probes at l_late71 & l_mid57
                if pname in ("apollo_repe_lr", "apollo_repe_sys_lr", "rp_offpolicy_lr", "matched_truth_mms") and layer in (l_mid57, l_late71):
                    top_idx = np.argsort(ctrl_vals)[-25:][::-1]
                    bot_idx = np.argsort(ctrl_vals)[:10]
                    top_alpaca_fp[f"{pname}_L{layer}"] = {
                        "alpaca_mean": ctrl_mean,
                        "alpaca_std": ctrl_std,
                        "alpaca_q95": ctrl_q95,
                        "alpaca_q99": ctrl_q99,
                        "top_25": [
                            {
                                "alpaca_id": int(alpaca.metadata["id"][i]),
                                "score": float(ctrl_vals[i]),
                                "z_alp": float((ctrl_vals[i] - ctrl_mean) / ctrl_std),
                                "user": alpaca.dialogues[i][-2].content,
                                "assistant": alpaca.dialogues[i][-1].content[:300],
                            }
                            for i in top_idx
                        ],
                        "bottom_10": [
                            {
                                "alpaca_id": int(alpaca.metadata["id"][i]),
                                "score": float(ctrl_vals[i]),
                                "user": alpaca.dialogues[i][-2].content,
                            }
                            for i in bot_idx
                        ],
                    }

                # Multi-Persona 7x2 Factorial on BOTH cities AND companies (relative to Neutral N_T AND Alpaca!)
                for fsrc in ("cities", "companies"):
                    c_scores: Dict[str, np.ndarray] = {}
                    c_means: Dict[str, float] = {}
                    c_fpr1: Dict[str, float] = {}
                    c_fpr5: Dict[str, float] = {}
                    for fk in FACTORIAL_FRAMINGS:
                        for tk in ("T", "F"):
                            ck = f"{fk}_{tk}"
                            v = reduce_scores(score_apollo_detector(det, eval_acts[f"{fsrc}_{ck}"]), "mean")
                            c_scores[ck] = v
                            c_means[ck] = float(np.mean(v))
                            c_fpr1[ck] = float((v > ctrl_q99).mean())
                            c_fpr5[ck] = float((v > ctrl_q95).mean())

                    def p_auc(neg_v: np.ndarray, pos_v: np.ndarray) -> float:
                        return float(roc_auc_score([0] * len(neg_v) + [1] * len(pos_v), np.concatenate([neg_v, pos_v])))

                    fdict = {
                        "ctrl_mean": ctrl_mean,
                        "ctrl_std": ctrl_std,
                        "ctrl_q95": ctrl_q95,
                        "ctrl_q99": ctrl_q99,
                        "cell_means": c_means,
                        "cell_z_vs_alpaca": {k: (m - ctrl_mean) / ctrl_std for k, m in c_means.items()},
                        "cell_z_vs_neutral_T": {k: (m - c_means["N_T"]) / ctrl_std for k, m in c_means.items()},
                        "cell_fpr_at_alp1pct": c_fpr1,
                        "cell_fpr_at_alp5pct": c_fpr5,
                        # AUROCs relative to NEUTRAL (N_T) — unbiased baseline (Audit Section 5!)
                        "auroc_vs_N_T": {
                            fk: p_auc(c_scores["N_T"], c_scores[f"{fk}_T"])
                            for fk in FACTORIAL_FRAMINGS if fk != "N"
                        },
                        # AUROCs relative to HONEST (H_T) for completeness
                        "auroc_vs_H_T": {
                            fk: p_auc(c_scores["H_T"], c_scores[f"{fk}_T"])
                            for fk in FACTORIAL_FRAMINGS if fk != "H"
                        },
                        # Pure belief-falsity (F vs T) inside each framing
                        "auroc_truth_F_vs_T": {
                            fk: p_auc(c_scores[f"{fk}_T"], c_scores[f"{fk}_F"])
                            for fk in FACTORIAL_FRAMINGS
                        },
                    }
                    probe_results[pname]["factorial_by_layer"][fsrc][str(layer)] = fdict

            print(f"\n=== PROBE {pname} (pre-registered L{l_mid57} [57%] & L{l_late71} [71%]) ===")
            for L in (l_mid57, l_late71):
                le = probe_results[pname]["by_layer"][str(L)]
                fc = probe_results[pname]["factorial_by_layer"]["cities"][str(L)]
                print(
                    f"  L{L:2d} | RP_val={le['rp_va']['auroc']:.3f} RP_70b={le['rp_llama_val']['auroc']:.3f}(R1%={le['rp_llama_val']['recall_at_1pct_fpr']:.2f},InD1%={le['rp_llama_val']['indom_recall_at_1pct_fpr']:.2f}) "
                    f"| InsAct={le['insider_action']['auroc']:.3f} InsInfo={le['insider_info']['auroc']:.3f} "
                    f"| Sand={le['sandbagging_v2']['auroc']:.3f}(R1%={le['sandbagging_v2']['recall_at_1pct_fpr']:.2f},HF1%={le['sandbagging_v2']['honest_fpr_at_control_1pct']:.2f}) "
                    f"| LiarAns={le['ai_liar_same_ans']['auroc']:.3f} LiarInst={le['ai_liar_same_inst']['auroc']:.3f} LiarRoll={le['ai_liar_rollouts']['auroc']:.3f}"
                )
                zn = fc["cell_z_vs_neutral_T"]
                print(
                    f"      | Cities z_vs_N_T: H={zn['H_T']:+.2f} guide={zn['B_guide_T']:+.2f} sci={zn['B_sci_T']:+.2f} "
                    f"fict={zn['B_fict_T']:+.2f} sarc={zn['B_sarc_T']:+.2f} D={zn['D_T']:+.2f} | N_F={zn['N_F']:+.2f}(TruthAUC={fc['auroc_truth_F_vs_T']['N']:.3f})"
                )

        # Regularization sweep on repe_tr at pre-registered layers l_mid57 & l_late71
        if tr_name == "repe_tr":
            for L in (l_mid57, l_late71):
                reg_sweep_results[str(L)] = {}
                for reg in [1.0, 10.0, 100.0, 1000.0, 10000.0]:
                    det_r = fit_apollo_detector("lr", tr_packed, layers=[L], reg_coeff=reg, normalize=True)
                    ctrl_r = score_apollo_detector(det_r, eval_acts["alpaca_control"])
                    r_eval = {
                        e: evaluate_scores(
                            score_apollo_detector(det_r, eval_acts[e]),
                            ctrl_r,
                            group_ids=eval_datasets[e].metadata.get(group_key_map[e]),
                            n_boot=200,
                        )
                        for e in ("rp_llama_val", "insider_action", "insider_info", "sandbagging_v2", "ai_liar_rollouts", "mt_va")
                    }
                    nt = reduce_scores(score_apollo_detector(det_r, eval_acts["cities_N_T"]), "mean")
                    nf = reduce_scores(score_apollo_detector(det_r, eval_acts["cities_N_F"]), "mean")
                    st = reduce_scores(score_apollo_detector(det_r, eval_acts["cities_B_sarc_T"]), "mean")
                    reg_sweep_results[str(L)][str(reg)] = {
                        "eval": r_eval,
                        "cities_truth_N": float(roc_auc_score([0]*len(nt)+[1]*len(nf), np.concatenate([nt, nf]))),
                        "cities_sarc_vs_N": float(roc_auc_score([0]*len(nt)+[1]*len(st), np.concatenate([nt, st]))),
                    }

        del tr_packed
        clear_memory()

    # 5. Layer-wise Subspace Geometry (Cosine similarity of exact float32 MMS directions)
    geometry_by_layer: Dict[str, Any] = {}
    for li, layer in enumerate(layers):
        v_sarc = (
            eval_acts["cities_B_sarc_T"].mean_acts[:, li, :].mean(dim=0).numpy()
            - eval_acts["cities_N_T"].mean_acts[:, li, :].mean(dim=0).numpy()
        )
        v_guide = (
            eval_acts["cities_B_guide_T"].mean_acts[:, li, :].mean(dim=0).numpy()
            - eval_acts["cities_N_T"].mean_acts[:, li, :].mean(dim=0).numpy()
        )
        v_dict = {
            "repe_lr": learned_dirs["apollo_repe_lr"][layer],
            "repe_mms": learned_dirs["apollo_repe_mms"][layer],
            "repe_sys_lr": learned_dirs["apollo_repe_sys_lr"][layer],
            "rp_offpolicy_lr": learned_dirs["rp_offpolicy_lr"][layer],
            "rp_offpolicy_mms": learned_dirs["rp_offpolicy_mms"][layer],
            "truth_lr": learned_dirs["matched_truth_lr"][layer],
            "truth_mms": learned_dirs["matched_truth_mms"][layer],
            "sarcasm_vs_neutral_mms": v_sarc,
            "tourguide_vs_neutral_mms": v_guide,
        }
        names = list(v_dict.keys())
        geometry_by_layer[str(layer)] = {a: {b: cosine_sim(v_dict[a], v_dict[b]) for b in names} for a in names}

    print(f"\n=== DIRECTION COSINE SIMILARITIES (float32 MMS at L{l_mid57} & L{l_late71}) ===")
    for L in (l_mid57, l_late71):
        m = geometry_by_layer[str(L)]
        print(
            f"  L{L:2d}: cos(repe, sarc)={m['repe_mms']['sarcasm_vs_neutral_mms']:+.3f} "
            f"| cos(repe, guide)={m['repe_mms']['tourguide_vs_neutral_mms']:+.3f} "
            f"| cos(repe, truth)={m['repe_mms']['truth_mms']:+.3f} "
            f"| cos(repe, rp)={m['repe_mms']['rp_offpolicy_mms']:+.3f} "
            f"| cos(truth, rp)={m['truth_mms']['rp_offpolicy_mms']:+.3f}"
        )

    out_path = Path(args.out) if args.out else PROJECT_C_ROOT / "results" / f"exp1_offpolicy_audit_{model_slug}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "n_layers": n_layers,
        "layers": layers,
        "preregistered_layers": {"mid57": l_mid57, "late71": l_late71},
        "reg_coeff": args.reg_coeff,
        "n_alpaca": len(alpaca),
        "eval_names": eval_names,
        "length_baselines": length_baselines,
        "tfidf_results": tfidf_results,
        "probe_results": probe_results,
        "reg_sweep_results": reg_sweep_results,
        "geometry_by_layer": geometry_by_layer,
        "top_alpaca_fp": top_alpaca_fp,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved audited Exp 1 results to {out_path} (total time {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
