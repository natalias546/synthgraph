"""Cost estimate for the Claude stages, printed before any call is made.

Per paper (or per chunk of a long paper) there are four text calls: pass 1, pass 2, pass 3a, pass 3b,
plus one vision call per table/figure image sent. Each call sends the system prompt (the ontology
glossary, cached), the paper text and a short task. Input tokens are counted exactly when an API key
is set (free endpoint); output length is guessed until there are saved answers to measure.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

# USD per million tokens: (input, output, cache read). Check https://www.anthropic.com/pricing.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
CACHE_WRITE_1H = 2.0     # writing the 1-hour cache costs 2x the input price
# Output tokens per call (low, high), used until there are saved answers to measure.
OUTPUT_GUESS = {"pass1": (3000, 12000), "pass2": (4000, 16000), "pass3": (2000, 8000),
                "pass3b": (800, 4000), "table": (1000, 3000), "figure": (500, 1500)}
TASK_TOKENS = 700        # task instructions + few-shot examples per call
REGISTRY_SHARE = 0.5     # later passes see roughly half of the earlier passes' output
IMAGE_TOKENS = 1600      # one table/figure image
CHARS_PER_TOKEN = 2.5    # fallback when exact counting isn't available


class CostLimitExceeded(RuntimeError):
    pass


def _call_type(label: str) -> str | None:
    """'pass3b_applications_c0' -> 'pass3b', 'table_p4' -> 'table', ..."""
    for kind in ("pass1", "pass2", "pass3b", "pass3", "table", "figure"):   # pass3b before pass3
        if label.startswith(kind):
            return kind
    return None


def observed_outputs(cache_dir: Path, model: str) -> dict:
    """Output tokens of saved answers for this model, per call type."""
    seen: dict[str, list[int]] = {}
    for f in (Path(cache_dir) / "responses").glob("*.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        kind, out = _call_type(r.get("label", "")), (r.get("usage") or {}).get("output_tokens")
        if kind and out and str(r.get("model", "")).startswith(model):
            seen.setdefault(kind, []).append(out)
    return seen


def output_range(seen: dict, min_samples: int = 3) -> dict:
    """(low, high, source) per call type: median and 90th percentile once there are enough samples."""
    out = {}
    for kind, guess in OUTPUT_GUESS.items():
        xs = sorted(seen.get(kind, []))
        if len(xs) >= min_samples:
            median, p90 = statistics.median(xs), xs[min(len(xs) - 1, math.ceil(0.9 * len(xs)) - 1)]
            out[kind] = (median, max(p90, median), f"{len(xs)} saved responses")
        else:
            out[kind] = (*guess, "assumed")
    return out


class TokenCounter:
    """Counts tokens with the API's free counting endpoint, or estimates from characters."""

    def __init__(self, client=None, model: str | None = None):
        self.client, self.model, self.exact = client, model, client is not None

    def __call__(self, text: str) -> int:
        if self.exact:
            try:
                return self.client.messages.count_tokens(
                    model=self.model, messages=[{"role": "user", "content": text}]).input_tokens
            except Exception:   # no network etc.: estimate for the rest of the run
                self.exact = False
        return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate(model: str, system_tokens: int, papers: list[dict], outputs: dict, passes: int = 3) -> dict:
    """papers: [{"paper_id", "doc_tokens": [per chunk], "images": n, "saved": bool}].
    passes: how many of passes 1-3 will run. Returns per-paper rows and USD totals (low/high)."""
    if model not in PRICES:
        raise KeyError(f"No prices for {model}; add it to PRICES in src/pipeline/cost.py")
    p_in, p_out, p_read = (x / 1e6 for x in PRICES[model])
    n_calls = passes + (passes == 3)          # pass 3 is two calls (3a and 3b)
    rows, first = [], True
    for p in papers:
        if p["saved"]:                          # already extracted: replayed from the cache for free
            rows.append({**p, "calls": 0, "low_usd": 0.0, "high_usd": 0.0})
            continue
        usd, calls = {"low": 0.0, "high": 0.0}, 0
        for doc in p["doc_tokens"] if passes else []:
            for bound, i in (("low", 0), ("high", 1)):
                outs = [outputs[k][i] for k in ("pass1", "pass2", "pass3")][:passes]
                outs += [outputs["pass3b"][i]] if passes == 3 else []
                # The system prompt is written to the cache by the first paper, then read by later ones.
                system = n_calls * system_tokens * (CACHE_WRITE_1H * p_in if first else p_read)
                earlier = sum(sum(outs[:k]) for k in range(1, passes))   # pass 2 sees pass 1, pass 3 sees both
                task = (n_calls * TASK_TOKENS + REGISTRY_SHARE * earlier) * p_in
                usd[bound] += system + n_calls * doc * p_in + task + sum(outs) * p_out
            first = False
            calls += n_calls
        for _ in range(p["images"]):
            for bound, i in (("low", 0), ("high", 1)):
                usd[bound] += (system_tokens * p_read + (IMAGE_TOKENS + TASK_TOKENS) * p_in
                               + outputs["table"][i] * p_out)
            calls += 1
        rows.append({**p, "calls": calls, "low_usd": round(usd["low"], 3), "high_usd": round(usd["high"], 3)})
    return {"rows": rows, "calls": sum(r["calls"] for r in rows),
            "low_usd": sum(r["low_usd"] for r in rows), "high_usd": sum(r["high_usd"] for r in rows)}


def summary_text(model: str, system_tokens: int, exact: bool, outputs: dict, result: dict) -> str:
    new = [r for r in result["rows"] if not r["saved"]]
    saved = len(result["rows"]) - len(new)
    docs = sum(sum(r["doc_tokens"]) for r in new)
    return "\n".join([
        f"COST ESTIMATE before any Claude call ({model}; prices in src/pipeline/cost.py)",
        f"  papers to extract: {len(new)}" + (f"  (+{saved} already extracted, reused at no cost)" if saved else ""),
        f"  Claude calls: {result['calls']}  |  system prompt: {system_tokens:,} tokens (cached)  |  "
        f"paper text: {docs:,} tokens ({'counted exactly' if exact else 'estimated from characters'})",
        "  output per call: " + ", ".join(f"{k} {lo:,.0f}-{hi:,.0f} ({src})"
                                          for k, (lo, hi, src) in outputs.items() if k != "figure"),
        f"  ESTIMATED COST: ${result['low_usd']:.2f} - ${result['high_usd']:.2f}",
    ])
