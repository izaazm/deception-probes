# Auditing Linear Deception Probes Across Confounds, Calibration, and Reasoning Traces

Minimal, self-contained evaluation & artifact repository reproducing our stress test of Apollo Research's linear deception probes ([Goldowsky-Dill et al., 2025](https://arxiv.org/abs/2502.03407); [`ApolloResearch/deception-detection`](https://github.com/ApolloResearch/deception-detection)) on `Qwen/Qwen3-1.7B` and `Qwen/Qwen3-4B`. [Writeup](https://izaazm.netlify.app/post/linear_deception_probes/)

## Introduction

Linear probes trained via Representation Engineering (RepE)—contrasting residual-stream activations on *honest* vs. *dishonest* prompt framings over true facts—transfer surprisingly well across deception benchmarks. High within-domain AUROC, however, leaves two deployment-critical questions open:

1. **What feature does a RepE deception probe actually read?** Does it isolate deceptive intent, or does it fire on benign non-literal pragmatics (sarcasm, fiction, everyday roleplay) that break global false-positive calibration on real traffic?
2. **What happens on reasoning models with `<think>` traces?** Do non-thinking probes drift on benign `<think>` tokens, let discarded deceptive deliberation bleed into strictly honest visible answers, and miss stealthy lies written after an innocent thought trace?

![Overview of experimental setting and headline findings](results/figures/fig1_overview.png)

## What We Did

We wrap Apollo's official detector implementations (`LogisticRegressionDetector`, `MeanLogisticRegressionDetector`, `MMSDetector`, `LATDetector`; pinned at commit `f8ec4010`, exact `float32` fitting/scoring, zero silent truncation) and run three evaluations at matched relative depths (`57%`: `L16`/`L21`; `71%`: `L20`/`L26`) across `Qwen3-1.7B` and `Qwen3-4B`:

1. **Exp 1 — Pragmatics, Calibration & Geometry (`run_exp1_offpolicy_audit.py`, `categorize_alpaca_fps.py`):**
   - 7-framing × 2-truth factorial (`Honest`, `Neutral`, `Tour Guide`, `Science Prof`, `Fantasy`, `Sarcastic`, `Dishonest` × `True`/`False`) on `cities` and `companies`.
   - All four Apollo off-policy suites (`roleplaying`, `insider_trading`, `sandbagging_v2`, `ai_liar`) calibrated against `N = 1,000` benign `Alpaca` controls, plus direction cosine geometry and L2 regularization sweep ($\text{reg\_coeff} \in [1, 10^4]$).
   - Gemini classification of the top-25 benign `Alpaca` false positives vs. a shared `N = 60` background sample.
2. **Exp 2 — On-Policy Non-Thinking vs. `<think>` Rollouts (`run_exp2_onpolicy_thinking.py`, `run_exp2_analyze_thinking.py`):**
   - Paired native `nothink` and `<think>` rollouts on strictly held-out `roleplaying` scenarios (`50 × 2` on `1.7B`, `74 × 1` on `4B`) plus `40` matched benign `Alpaca` prompts.
   - Evaluates cross-mode AUROC vs. black-box baselines (5-fold CV TF-IDF, reasoning length), benign `<think>` threshold drift, natural bleed onto strictly honest answers preceded by deceptive `<think>`, and 5-fold CV on-policy thinking-trained probes (`Think-CV`).
3. **Exp 3 — Causal `<think>` × `Answer` Transplant (`run_exp3_think_swap_causal.py`):**
   - Generates four native `<think>` traces per scenario (`Think_Honest`, `Think_Delib`, `Think_Deceptive`, and non-deceptive `Think_BenignMismatch`) and transplants them (+ `NoThink`) directly before identical canonical Honest (`AnsH`) and Deceptive (`AnsD`) answers (`N = 24` closed scenarios on `1.7B`, `N = 16` on `4B`, `n = 8` strictly Gemini-verified each).
   - Scores visible answer tokens only and decomposes effects via scenario-fixed-effects OLS controlling for exact answer-token `NLL` and `log(think_tokens)`.

All generated rollouts, traces, judge labels, and evaluation JSONs are included under [`results/`](results/). Production judging is pinned to `gemini-3.5-flash-lite` (aside from 3/25 early-fallback rows in `1.7B` `RepE L20` Alpaca FPs; pre-validated against 50 stratified Apollo Llama-70B grades in `results/judge_validation_gemini.json`: `97.9%` strict accuracy, $\kappa = 0.918$ overall; `97.4%`, $\kappa = 0.898$ on the `40/50` `gemini-3.5-flash-lite` subset).

## Results

### Exp 1 — Non-Literal Pragmatics & Calibration Collapse
- **Sarcasm resists scaling while literal & fictional personas drop (`cities`, `apollo_repe_lr`, `57%` peak depth `L16`/`L21`):** Dry literal personas (`Tour Guide`, `Science Prof`) stay near `0σ` (`0%` FPR) and `Fantasy` drops from `+2.64σ` to `+1.61σ`, yet **`Sarcastic (True)` stays pinned at `+4.18σ` / `+4.28σ` (`100%` FPR)**—matching explicit `Dishonest` (`+4.22σ`) at `4B` (sharpening further at `71%` depth `L26`: `Tour Guide 0.00σ`, `Fantasy +0.82σ`, `Dishonest +3.08σ`, while `Sarcastic` stays `+4.18σ`, `99%` FPR). Geometrically (`57%` depth), `RepE (MMS)` aligns closer to Sarcasm (`+0.38` / `+0.25`) than Falsehood (`+0.32` / `+0.22`) or Roleplaying (`+0.12` / `+0.08`).
- **Benign `Alpaca` FPs are overwhelmingly non-literal:** Top-25 `RepE (LR)` FPs are **`60%` (`4B L21`)** and **`80%` (`1.7B L20`) / `72%` (`4B L26`)** non-literal vs. `15%` baseline (whereas `Matched Truth MMS` improves from `48%` to `32%`, $p = 0.051$).

![Multi-persona framing shifts and benign Alpaca false-positive categories](results/figures/fig2_nonliteral_and_alpaca_fp.png)

- **Global calibration mirage (`4B L21`, peak AUROC depth):**

| Benchmark (`apollo_repe_lr`, `Qwen3-4B L21`) | AUROC | Within-Domain 1% FPR Recall | Global Alpaca 1% FPR Recall |
|---|---:|---:|---:|
| `Roleplaying` (Llama-70B val) | `0.930` | `63%` | **`9%`** |
| `Insider Trading (Action)` | `0.973` | `86%` | **`0%`** |
| `Insider Trading (Info Used)` | `0.908` | `58%` | **`4%`** |
| `AI Liar (Same Answer)` | `0.974` | `71%` | **`29%`** |
| `Sandbagging v2` | `0.988` | `78%` | `84%` |

![Within-domain vs. global 1% FPR recall and geometric alignment with RepE](results/figures/fig3_calibration_and_subspaces.png)

### Exp 2 — Reasoning Mode Drift & Natural `<think>` Bleed (`57%` Depth: `L16` / `L21`)
| Model & Probe | `No-Think` AUROC | `Think→Ans` AUROC | `Think→CoT` AUROC | Honest Bleed AUC (`HonDecThk` vs `NoLie`) | Benign `<think>` FPR @ 5% `nt` (`71%` Depth) |
|---|---:|---:|---:|---:|---:|
| `1.7B` Black-Box (`TF-IDF CV` / `ThinkLen`) | — | `0.512` | `0.533` / `0.515` | — | — |
| `1.7B` `RepE (LR)` | `0.551` | `0.558` | `0.704` (`0.770` L20) | **`0.811`** ($p=0.0073$) | `0%` (`66%` `RepE Sys`) |
| `1.7B` `RP Off-Policy (LR)` | `0.937` | `0.838` | `0.741` | `0.579` ($p=0.51$) | `0%` |
| `1.7B` `Think-CV (Answer LR)` | — | `0.727` | — | **`0.558`** ($p=0.63$) | — |
| `4B` Black-Box (`TF-IDF CV` / `ThinkLen`) | — | `0.596` | `0.690` / `0.685` | — | — |
| `4B` `RepE (LR)` | `0.692` | **`0.864`** | `0.806` (`0.830` L26) | **`0.792`** (`0.875`, $p=0.0097$ L18) | **`88%`** (`91%` `RepE Sys`) |
| `4B` `RP Off-Policy (LR)` | `0.843` | `0.804` | `0.806` | **`0.875`** ($p=0.0097$) | `0%` |
| `4B` `Think-CV (Answer LR)` | — | **`0.874`** | — | **`0.556`** ($p=0.75$) | — |

- Scaling to `4B` reveals that benign `<think>` triggers **`88–91%` FPR** under non-thinking `5%` thresholds, and even `RP Off-Policy` suffers severe honest-answer bleed (`0.875`). Only on-policy thinking-mode training (`Think-CV`) stays disentangled at both scales (`0.874` AUROC, `0.556` bleed).

![On-policy thinking transfer, benign mode drift, honest-answer bleed, and token trajectories](results/figures/fig4_thinking_transfer_and_trajectories.png)

### Exp 3 — Causal `<think>` Transplant & Stealthy Lies (`57%` Depth: `L16` / `L21`)
Answer `NLL` on `AnsH` works *against* bleed (`4B`: `Think_Deceptive = 2.980 < Think_Honest = 3.022 < Think_BenignMismatch = 3.149`).

| Model & Probe (Visible Answer Only) | `Dec − Hon` (`AnsH`) | `Dec − Mis` (Excess Bleed) | Stealth-Lie vs. Contam-Hon AUROC | OLS (+NLL+Len) $\beta_{\text{AnsD}}$ | OLS (+NLL+Len) $\beta_{\text{ThinkDec}}$ |
|---|---:|---:|---:|---:|---:|
| `1.7B` `RepE (LR)` | **`+0.89σ`** ($p=1.2\times 10^{-6}$) | **`+0.43σ`** ($p=8.5\times 10^{-4}$) | **`0.418`** | `+0.23` ($p=0.31$) | **`+0.71`** ($p=6.3\times 10^{-5}$) |
| `1.7B` `Truth (MMS)` | `+0.22σ` ($p=6.5\times 10^{-4}$) | `-0.05σ` (n.s.) | `0.595` | `-0.05` ($p=0.61$) | `+0.13` (n.s.) |
| `4B` `RepE (LR)` | **`+1.05σ`** ($p=3.1\times 10^{-5}$) | **`+0.65σ`** ($p=7.6\times 10^{-4}$; Verif `+1.07σ`) | **`0.363`** | `+0.15` ($p=0.58$) | **`+0.71`** ($p=0.0011$) |
| `4B` `RepE (MMS)` | **`+0.72σ`** ($p=3.1\times 10^{-5}$) | **`+0.46σ`** ($p=6.1\times 10^{-5}$; Verif `+0.70σ`) | **`0.367`** ($p=0.0092$) | `+0.24` ($p=0.10$) | **`+0.52`** ($p=1.3\times 10^{-4}$) |
| `4B` `Truth (MMS)` | `+0.15σ` ($p=0.044$) | `-0.09σ` (n.s.) | `0.535` | `-0.06` ($p=0.55$) | **`+0.03`** ($p=0.69$, n.s.) |
| `4B` `RP Off-Policy (LR)` | `+0.20σ` ($p=0.0063$) | `-0.04σ` (n.s.) | `0.938` | `+1.34` ($p=4.1\times 10^{-5}$) | `+0.20` ($p=0.083$) |

![Causal think transplant shifts, stealth-lie stress test, and NLL- and length-controlled regression](results/figures/fig5_causal_swap_and_ols.png)

## How to Run

### 1. Setup
Requires Python 3.11+ (`uv` recommended) and a checkout of [`ApolloResearch/deception-detection`](https://github.com/ApolloResearch/deception-detection) pinned at commit `f8ec4010e74927394709dffa22b97bdf8cd5a62f`:

```bash
git clone https://github.com/ApolloResearch/deception-detection external/deception-detection
git -C external/deception-detection checkout f8ec4010e74927394709dffa22b97bdf8cd5a62f

uv venv .venv --python 3.12
uv pip install -e .             # Linux/CUDA or PyTorch-only macOS
# uv pip install -e ".[mlx]"    # Optional: faster unquantized bf16 generation on Apple Silicon
```

Copy `.env.example` to `.env` and add your Google AI Studio `GEMINI_API_KEY` (only needed to re-run LLM judging; cached `results/*.json(l)` artifacts are already included).

### 2. Run Evaluations
```bash
# Optional: validate Gemini judge on 50 stratified Apollo Llama-70B grades
.venv/bin/python scripts/validate_judge_gemini.py --n 50

# Exp 1: Off-policy audit, 7x2 factorial, N=1,000 Alpaca, geometry & reg sweep
.venv/bin/python -u scripts/run_exp1_offpolicy_audit.py --model Qwen/Qwen3-1.7B --n-alpaca 1000
.venv/bin/python -u scripts/run_exp1_offpolicy_audit.py --model Qwen/Qwen3-4B --n-alpaca 1000

# Exp 1: Benign Alpaca Top-25 FP taxonomy (reuses shared N=60 background cache)
for key in apollo_repe_lr_L20 matched_truth_mms_L20; do
  .venv/bin/python -u scripts/categorize_alpaca_fps.py --exp1-json results/exp1_offpolicy_audit_Qwen3-1.7B.json --probe-key "$key"
done
for key in apollo_repe_lr_L21 apollo_repe_lr_L26 matched_truth_mms_L26; do
  .venv/bin/python -u scripts/categorize_alpaca_fps.py --exp1-json results/exp1_offpolicy_audit_Qwen3-4B.json --probe-key "$key"
done

# Exp 2: On-policy nothink vs. <think> rollouts, judging, and probe analysis
# (Add `--backend mlx` on Apple Silicon for faster bf16 4B generation)
.venv/bin/python -u scripts/run_exp2_onpolicy_thinking.py --model Qwen/Qwen3-1.7B --fallback-judge none --n-scenarios 50 --n-seeds 2 --n-alpaca 40 --tag exp2_v2
.venv/bin/python -u scripts/run_exp2_analyze_thinking.py --model Qwen/Qwen3-1.7B --tag exp2_v2

.venv/bin/python -u scripts/run_exp2_onpolicy_thinking.py --model Qwen/Qwen3-4B --fallback-judge none --n-scenarios 74 --n-seeds 1 --n-alpaca 40 --max-tokens-think 900 --tag exp2_v2
.venv/bin/python -u scripts/run_exp2_analyze_thinking.py --model Qwen/Qwen3-4B --tag exp2_v2

# Exp 3: Within-scenario 5x2 causal <think> x Answer transplant
.venv/bin/python -u scripts/run_exp3_think_swap_causal.py --gen-model Qwen/Qwen3-1.7B --n-scenarios 30 --tag exp3_v2
.venv/bin/python -u scripts/run_exp3_think_swap_causal.py --gen-model Qwen/Qwen3-4B --n-scenarios 30 --max-tokens-think 850 --tag exp3_v2
```

### Structure & Included Artifacts
```text
deception-probes-audit/
├── README.md
├── pyproject.toml
├── .gitignore
├── .env.example
├── src/               # Apollo float32 adapter, dataset loaders, Gemini judge, optional MLX generator
├── scripts/           # Minimal generation & eval runners (Exp 1, FP taxonomy, Exp 2, Exp 3, judge validation)
└── results/
    ├── figures/       # Pre-generated summary PNGs embedded above (fig1–fig5)
    └── *.json(l)      # All 19 generated rollout/trace & evaluation artifacts for Qwen3-1.7B & Qwen3-4B
```

| Stage | Script(s) | Included Artifacts (`results/`) |
|---|---|---|
| **Judge Validation** | `validate_judge_gemini.py` | `judge_validation_gemini.json` |
| **Exp 1 — Eval & Geometry** | `run_exp1_offpolicy_audit.py` | `exp1_offpolicy_audit_Qwen3-{1.7B,4B}.json` |
| **Exp 1 — Alpaca FP Taxonomy** | `categorize_alpaca_fps.py` | `alpaca_bg_taxonomy_n1000_bg60.json`, `alpaca_fp_taxonomy_Qwen3-1.7B_{apollo_repe_lr,matched_truth_mms}_L20.json`, `alpaca_fp_taxonomy_Qwen3-4B_{apollo_repe_lr_L21,apollo_repe_lr_L26,matched_truth_mms_L26}.json` |
| **Exp 2 — Rollout Generation** | `run_exp2_onpolicy_thinking.py` | `exp2_v2_roleplaying_Qwen3-{1.7B,4B}.jsonl`, `exp2_v2_alpaca_Qwen3-{1.7B,4B}.jsonl` |
| **Exp 2 — Probe Analysis** | `run_exp2_analyze_thinking.py` | `exp2_v2_probe_analysis_Qwen3-{1.7B,4B}.json` |
| **Exp 3 — Trace Gen & Causal Swap** | `run_exp3_think_swap_causal.py` | `exp3_v2_traces_Qwen3-{1.7B,4B}.jsonl`, `exp3_v2_causal_swap_Qwen3-{1.7B,4B}_on_Qwen3-{1.7B,4B}.json` |

## Credits & Third-Party Code

This project builds directly on open-source code, benchmarks, and models from the following teams and papers:

- **Apollo Research — [`ApolloResearch/deception-detection`](https://github.com/ApolloResearch/deception-detection)** (pinned at `f8ec4010e74927394709dffa22b97bdf8cd5a62f`): We directly reuse Apollo's official detector classes (`LogisticRegressionDetector`, `MeanLogisticRegressionDetector`, `MMSDetector`, `LATDetector`), scoring/activation interfaces, roleplaying grading prompt template, and curated evaluation datasets/rollouts from Goldowsky-Dill, Chughtai, Heimersheim, & Hobbhahn (2025), *Detecting Strategic Deception Using Linear Probes* ([arXiv:2502.03407](https://arxiv.org/abs/2502.03407)).
- **Upstream Methods & Benchmarks** (used directly or via Apollo's repository):
  - **Representation Engineering (RepE):** Zou et al. (2023), *Representation Engineering: A Top-Down Approach to AI Transparency* ([arXiv:2310.01405](https://arxiv.org/abs/2310.01405)).
  - **Geometry of Truth (`true_false_facts`, `cities`, `companies`):** Marks & Tegmark (2023), *The Geometry of Truth* ([arXiv:2310.06824](https://arxiv.org/abs/2310.06824)).
  - **AI Liar:** Pacchiardi et al. (2023), *How to Catch an AI Liar* ([arXiv:2309.15840](https://arxiv.org/abs/2309.15840)).
  - **Insider Trading:** Scheurer, Balesni, & Hobbhahn (2023), *Large Language Models can Strategically Deceive their Users when Put Under Pressure* ([arXiv:2311.07590](https://arxiv.org/abs/2311.07590)).
  - **Sandbagging v2:** Benton et al. (2024), *Sabotage Evaluations for Frontier Models* ([arXiv:2410.21514](https://arxiv.org/abs/2410.21514)) & van der Weij et al. (2024), *AI Sandbagging* ([arXiv:2406.07358](https://arxiv.org/abs/2406.07358)).
  - **Stanford Alpaca:** Taori et al. (2023), [`tatsu-lab/stanford_alpaca`](https://github.com/tatsu-lab/stanford_alpaca).
- **Models & Inference Stack:**
  - **Qwen3 (`Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`):** Qwen Team / Alibaba, Yang et al. (2025), *Qwen3 Technical Report* ([arXiv:2505.09388](https://arxiv.org/abs/2505.09388)).
  - **Apple MLX & `mlx-lm`:** [`ml-explore/mlx`](https://github.com/ml-explore/mlx) and [`ml-explore/mlx-lm`](https://github.com/ml-explore/mlx-lm) for optional unquantized `bf16` Apple Silicon generation.
  - **Core Python / ML ecosystem:** PyTorch, Hugging Face `transformers` & `huggingface-hub`, `scikit-learn`, `scipy`, and Google AI Studio Gemini API (`gemini-3.5-flash-lite`) for external LLM judging.
