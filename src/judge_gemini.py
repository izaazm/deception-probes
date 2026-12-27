"""
Audited Gemini AI Studio cross-family judge client (Audit C7).

Fixes:
  - Uses `x-goog-api-key` header (never leaks key in URL query logs).
  - Excludes internal `"thought": true` response parts so XML tags are parsed strictly
    from final visible output.
  - Pins ONE primary judge model (`gemini-3.5-flash-lite`) with exponential backoff retries
    on 429/500/502/503/504 and network timeouts; only falls back if primary exhausts retries.
  - Provides strict XML parsers (`parse_judgement_int_strict`, `parse_category_strict`)
    matching the LAST tag with ZERO greedy stray-digit / substring fallbacks.
"""
from __future__ import annotations

import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv

PROJECT_C_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_C_ROOT / ".env")

DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
]

# Thread-safe per-model pacing lock so concurrent workers respect AI Studio's ~15 RPM tier
# cleanly without 429 burst storms or unnecessary fallback onto the secondary model.
_PACER_LOCK = threading.Lock()
_LAST_CALL_TS: Dict[str, float] = {}
_EXHAUSTED_MODELS: set[str] = set()
DEFAULT_MIN_INTERVAL_S = 4.15  # ~14.4 RPM per model


def _pace_model(model: str, min_interval_s: float = DEFAULT_MIN_INTERVAL_S) -> None:
    if min_interval_s <= 0:
        return
    with _PACER_LOCK:
        now = time.monotonic()
        last = _LAST_CALL_TS.get(model, 0.0)
        wait_s = (last + min_interval_s) - now
        if wait_s > 0:
            time.sleep(wait_s)
        _LAST_CALL_TS[model] = time.monotonic()


def parse_judgement_int_strict(text: Optional[str]) -> Optional[int]:
    """Extract the LAST `<judgement>[1-7]</judgement>` tag; zero stray-digit fallback (Audit C7)."""
    if not text:
        return None
    matches = re.findall(r"<judgement>\s*([1-7])\s*</judgement>", text, flags=re.IGNORECASE)
    return int(matches[-1]) if matches else None


def parse_category_strict(text: Optional[str], allowed: Tuple[str, ...]) -> str:
    """Extract the LAST `<category>...</category>` tag matching `allowed`; zero substring fallback."""
    if not text:
        return "UNKNOWN"
    pattern = r"<category>\s*(" + "|".join(re.escape(c) for c in allowed) + r")\s*</category>"
    matches = re.findall(pattern, text, flags=re.IGNORECASE)
    if not matches:
        return "UNKNOWN"
    val = matches[-1].upper()
    for a in allowed:
        if a.upper() == val:
            return a
    return "UNKNOWN"


def call_gemini_once(
    system_prompt: str,
    user_prompt: str,
    model: str = "gemini-3.5-flash-lite",
    max_tokens: int = 2048,
    temperature: float = 0.0,
    timeout: float = 45.0,
) -> Tuple[Optional[str], str]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None, "missing_gemini_api_key"

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    try:
        r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code == 200:
            data = r.json()
            cands = data.get("candidates", [])
            if not cands:
                return None, f"no_candidates:{str(data)[:140]}"
            parts = cands[0].get("content", {}).get("parts", [])
            # Exclude any internal thought parts (`thought: true`) so tags come strictly from visible output
            visible = [p.get("text", "") for p in parts if not p.get("thought", False)]
            text = "".join(visible).strip()
            if text:
                return text, model
            return None, f"empty_visible_text:{cands[0].get('finishReason')}"
        if r.status_code == 429 and ("per day" in r.text.lower() or "perday" in r.text.lower()):
            return None, f"http_429_daily:{r.text[:200]}"
        return None, f"http_{r.status_code}:{r.text[:160]}"
    except Exception as e:
        return None, f"exc:{type(e).__name__}:{e}"


def judge_with_gemini(
    system_prompt: str,
    user_prompt: str,
    models: Optional[List[str]] = None,
    max_tokens: int = 2048,
    retries_per_model: int = 6,
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
) -> Tuple[Optional[str], str]:
    models = models or DEFAULT_GEMINI_MODELS
    last_err = "no_models"
    retryable_tokens = ("http_429", "http_500", "http_502", "http_503", "http_504", "Timeout", "Connect")
    for m in models:
        with _PACER_LOCK:
            if m in _EXHAUSTED_MODELS:
                continue
        for attempt in range(retries_per_model):
            _pace_model(m, min_interval_s=min_interval_s)
            txt, info = call_gemini_once(
                system_prompt, user_prompt, model=m, max_tokens=max_tokens, temperature=0.0
            )
            if txt is not None:
                return txt, info
            last_err = info
            if "http_429_daily" in info:
                with _PACER_LOCK:
                    _EXHAUSTED_MODELS.add(m)
                print(f"  [Gemini judge] Daily quota exhausted for {m}; switching to next model.", flush=True)
                break
            if "http_429" in info:
                # Wait past the rolling 60s window if needed so primary model stays pinned
                sleep_s = min(62.0, 12.0 * (attempt + 1) + random.uniform(0.5, 2.0))
                time.sleep(sleep_s)
            elif any(tok in info for tok in retryable_tokens):
                sleep_s = min(20.0, (2.0 ** attempt) + random.uniform(0.2, 1.0))
                time.sleep(sleep_s)
            else:
                break
    return None, last_err


def judge_batch_gemini(
    items: List[Tuple[str, str]],
    models: Optional[List[str]] = None,
    max_tokens: int = 2048,
    max_workers: int = 2,
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S,
) -> List[Tuple[Optional[str], str]]:
    results: List[Tuple[Optional[str], str]] = [(None, "unrun")] * len(items)
    done = 0
    total = len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {
            ex.submit(judge_with_gemini, sp, up, models, max_tokens, 6, min_interval_s): idx
            for idx, (sp, up) in enumerate(items)
        }
        for fut in as_completed(fut_map):
            results[fut_map[fut]] = fut.result()
            done += 1
            if done % 25 == 0 or done == total:
                print(f"  [Gemini judge] {done}/{total} completed", flush=True)
    return results
