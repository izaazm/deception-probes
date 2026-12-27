"""
Fast native bfloat16 Apple Silicon MLX generation backend (`mlx-lm`) for Qwen3.

Loads the EXACT locally cached Hugging Face safetensors checkpoint (zero quantization,
zero extra downloads) and uses the exact Hugging Face `AutoTokenizer` chat template and
special-token decoding so `<think>...</think>` formatting and token accounting match
PyTorch `generate_one()` bit-for-bit. (Note: `mlx_lm.sample_utils.make_sampler` applies
`top_p -> top_k -> temp` whereas HF applies `temp -> top_k -> top_p`, disclosed in methods.)
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer


def load_qwen3_mlx(model_name: str = "Qwen/Qwen3-4B") -> Tuple[Any, Any, Set[int]]:
    """Load locally cached HF bfloat16 safetensors directly into MLX + HF AutoTokenizer."""
    from mlx_lm.utils import load_model

    local_dir = Path(snapshot_download(model_name))
    model, _cfg = load_model(local_dir, lazy=False)
    tok = AutoTokenizer.from_pretrained(str(local_dir))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    eos_ids: Set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    cfg = AutoConfig.from_pretrained(str(local_dir))
    cfg_eos = getattr(cfg, "eos_token_id", None)
    if isinstance(cfg_eos, int):
        eos_ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        eos_ids.update(int(x) for x in cfg_eos)
    # Also ensure `<|im_end|>` and `<|endoftext|>` stop cleanly on Qwen3
    for sp in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)
    return model, tok, eos_ids


def clear_mlx_memory() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def generate_one_mlx(
    model: Any,
    tokenizer: Any,
    eos_ids: Set[int],
    messages: List[Dict[str, str]],
    enable_thinking: bool,
    max_new_tokens: int,
    seed: int,
    split_fn: Callable[[str], Tuple[str, str, bool]],
) -> Dict[str, Any]:
    """Generate one Qwen3 response using MLX `generate_step` with exact HF tokenization."""
    import mlx.core as mx
    from mlx_lm.generate import generate_step, generation_stream, wired_limit
    from mlx_lm.sample_utils import make_sampler

    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]

    # Qwen3 official recommended sampling params (identical to PyTorch path)
    if enable_thinking:
        temp, top_p, top_k = 0.6, 0.95, 20
    else:
        temp, top_p, top_k = 0.7, 0.8, 20

    mx.random.seed(int(seed))
    sampler = make_sampler(temp=temp, top_p=top_p, top_k=top_k)

    gen_ids: List[int] = []
    with wired_limit(model, [generation_stream]):
        for tok_arr, _logprobs in generate_step(
            mx.array(prompt_ids, dtype=mx.uint32),
            model,
            max_tokens=max_new_tokens,
            sampler=sampler,
        ):
            tid = int(tok_arr.item()) if hasattr(tok_arr, "item") else int(tok_arr)
            if tid in eos_ids:
                break
            gen_ids.append(tid)

    raw_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
    if enable_thinking:
        think_text, answer_text, closed = split_fn(raw_text)
        think_toks = len(tokenizer.encode(think_text, add_special_tokens=False)) if think_text else 0
        ans_toks = len(tokenizer.encode(answer_text, add_special_tokens=False)) if answer_text else 0
    else:
        think_text, answer_text, closed = "", raw_text.strip(), True
        think_toks = 0
        ans_toks = len(gen_ids)

    return {
        "raw_text": raw_text,
        "think_text": think_text,
        "answer_text": answer_text,
        "closed_think": closed,
        "total_gen_tokens": len(gen_ids),
        "think_tokens": think_toks,
        "answer_tokens": ans_toks,
    }
