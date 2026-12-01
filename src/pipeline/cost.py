"""Offline, per-call output and cost forecasting for SynthGraph.

In four_pass mode, each paper/chunk makes four text calls (1, 2, 3a, 3b).
In algorithmic mode, Pass 1/2 run locally. The default focused mode calls
Claude only for explicitly unresolved ambiguity IDs (zero calls if none).
The legacy broad mode retains Pass 3a and optional 3b for comparison.
The ontology resolver runs offline. There is still one optional vision call per
table crop sent to Claude (and per figure with figure_vision). Each call sends its mode-specific system prompt and a task-specific source
excerpt. The full ontology glossary is used only by four_pass; algorithmic
mode uses the compact context system prompt. Only the system prefix is cached. Each pass has its own
output schema, which is part of the cached prefix, so the system prompt is written once per pass in a
run and read for later papers, and the paper text is written by every pass. The task text (with the
registry of earlier passes) is never cached.

All cost previews use local character-to-token estimates; they NEVER contact a provider,
including token-counting endpoints. Output estimates are heuristics refined by
locally archived successful AND truncated attempts (a truncation is a lower bound
on required output). Estimates and retry scenarios are not guaranteed limits.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

# USD per million tokens: (input, output, cache read). Writing the 5-minute cache costs 1.25 x input,
# the 1-hour cache 2 x input. Check https://www.anthropic.com/pricing before large runs.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
}
CACHE_WRITE = 1.25      # 5-minute entries (not used by the pipeline now; kept for reference)
CACHE_WRITE_1H = 2.0    # 1-hour entries (the system prompt; Config.system_cache_ttl)

# Output tokens per call (including thinking) assumed until real responses exist: (low, high).
OUTPUT_GUESS = {"pass1": (3000, 12000), "pass2": (4000, 16000), "pass3": (2000, 8000), "pass3b": (800, 4000),
                "context3a": (500, 5000), "context3b": (300, 3000), "focus3a": (100, 1500),
                "table": (1000, 3000), "figure": (500, 1500), "resolve": (600, 2000)}
# Ontology adjudication (small model, after pass 3): batches of up to 15 unmatched terms with their
# candidate classes. Calls per paper drop as the shared decision memory fills up.
RESOLVE_CALLS_PER_PAPER = (1, 5)
RESOLVE_INPUT_TOKENS = 4500
TASK_TOKENS = 700          # fixed task instructions + few-shot examples, per pass call
REGISTRY_SHARE = 0.5       # the registry passed to passes 2-3 is roughly half the earlier passes' output
IMAGE_TOKENS = 1600        # a table/figure crop after the API's resize (about the maximum)
CHARS_PER_TOKEN = 2.5      # fallback when token counting isn't available; papers with formulas measured ~2.6


class CostLimitExceeded(RuntimeError):
    pass


def _call_type(label: str) -> str | None:
    if label.startswith("alg_focus3a"):
        return "focus3a"
    if label.startswith("alg_context3a"):
        return "context3a"
    if label.startswith("alg_context3b"):
        return "context3b"
    for k in ("pass1", "pass2", "pass3b", "pass3"):   # pass3b before pass3 (prefix)
        if label.startswith(k):
            return k
    if label.startswith("table"):
        return "table"
    if label.startswith("figure"):
        return "figure"
    if label.startswith("resolve_"):
        return "resolve"
    return None


def observed_outputs(cache_dir: Path, model: str) -> dict:
    """Output tokens of saved responses for this model, per call type."""
    seen: dict[str, list[int]] = {}
    for f in (Path(cache_dir) / "responses").glob("*.json"):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        kind = _call_type(r.get("label", ""))
        out = (r.get("usage") or {}).get("output_tokens")
        if kind and out and str(r.get("model", "")).startswith(model):
            seen.setdefault(kind, []).append(out)
    return seen


def output_range(seen: dict, min_samples: int = 3) -> dict:
    """(low, high, source) per call type: median and 90th percentile once there are enough samples."""
    out = {}
    for kind, guess in OUTPUT_GUESS.items():
        xs = sorted(seen.get(kind, []))
        if len(xs) >= min_samples:
            p90 = xs[min(len(xs) - 1, math.ceil(0.9 * len(xs)) - 1)]
            out[kind] = (statistics.median(xs), max(p90, statistics.median(xs)), f"{len(xs)} saved responses")
        else:
            out[kind] = (*guess, "assumed")
    return out


class TokenCounter:
    """Local-only approximation. The client argument is ignored intentionally.

    Preflight is guaranteed not to send even a token-counting HTTP request.
    ``exact`` is always False so reports disclose the approximation.
    """
    def __init__(self, client=None, model: str | None = None):
        self.client, self.model, self.exact = None, model, False

    def __call__(self, text: str) -> int:
        return math.ceil(len(text) / CHARS_PER_TOKEN)



def prompt_workload(task: str) -> dict:
    """Read prompt-local registry features without a network call or full paper parse.

    The Pass 3a task embeds ``scientific_terms.concepts`` and ``mentions``.
    We count *possibilities*, not verified extracted entities or relationships.
    """
    result = {"unique_concepts": 0, "source_mentions": 0, "questions": 0,
              "registry_items": 0}
    start = task.find("{")
    if start < 0:
        return result
    try:
        payload, _ = json.JSONDecoder().raw_decode(task[start:])
    except (ValueError, TypeError):
        return result
    if not isinstance(payload, dict):
        return result
    terms = payload.get("scientific_terms") or {}
    if isinstance(terms, dict):
        result["unique_concepts"] = len(terms.get("concepts") or {})
        result["source_mentions"] = len(terms.get("mentions") or [])
    questions = payload.get("questions") or []
    if isinstance(questions, list):
        result["questions"] = sum((len(q.get("issues") or []) if "issues" in q else 1)
                                  for q in questions if isinstance(q, dict))
    focused_terms = payload.get("terms_in_questions")
    if isinstance(focused_terms, list):
        result["unique_concepts"] = len(focused_terms)
        result["source_mentions"] = sum(len(t.get('surface_terms') or []) for t in focused_terms
                                        if isinstance(t, dict))
    registry = payload.get("registry") or {}
    if isinstance(registry, dict):
        result["registry_items"] = sum(len(v) for v in registry.values() if isinstance(v, list))
    return result


def observed_calls(cache_dir: Path, model: str, response_dir: Path | None = None) -> dict[str, list[dict]]:
    """Deduplicated *local* usage records, including max_tokens partials.

    Historical response JSON and archive JSON may be the same API call. Count
    that call only once; reject mock rows without real provider token usage.
    Partial output is right-censored: emitted tokens, not completed output.
    """
    cache_dir = Path(cache_dir)
    response_dir = Path(response_dir or cache_dir.parent / "llm_responses")
    files = list((cache_dir / "responses").glob("*.json"))
    files += list(response_dir.glob("*/*.json"))
    files += list(response_dir.glob("*/partials/*.json"))
    seen = set()
    result: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(files):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict):
                continue
            if not str(record.get("model", "")).startswith(model):
                continue
            kind = _call_type(str(record.get("label") or ""))
            usage = record.get("usage") or {}
            output = usage.get("output_tokens")
            if not kind or not isinstance(output, (int, float)) or output <= 0:
                continue
            # Response ID is the unique provider call; old cache files may
            # have only a content fingerprint and represent one completed call.
            key = record.get("response_id") or record.get("request_sha256") or str(path)
            if key in seen:
                continue
            seen.add(key)
            in_tokens = sum(max(0, int(usage.get(k) or 0)) for k in
                            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            result[kind].append({"output_tokens": int(output), "input_tokens": in_tokens,
                                 "partial": record.get("stop_reason") == "max_tokens"
                                            or bool(record.get("partial")),
                                 "response_id": key})
        except (OSError, ValueError, TypeError, OverflowError):
            continue
    return dict(result)


def predict_output_tokens(kind: str, source_tokens: int, task_tokens: int, *,
                          features: dict | None = None,
                          observations: dict[str, list[dict]] | None = None,
                          system_tokens: int = 0,
                          max_output_tokens: int = 32000) -> dict:
    """Forecast JSON output *demand* (which may exceed max_tokens).

    This is a conservative, transparent approximation, NOT a trained model.
    It uses task size, source size, source-local concept/mention counts and
    optionally prior real outputs of the same pass. A partial is treated only
    as evidence that required output exceeded the recorded limit.
    """
    source_tokens = max(0, int(source_tokens))
    task_tokens = max(0, int(task_tokens))
    features = features or {}
    n_concepts = max(0, int(features.get("unique_concepts") or 0))
    n_mentions = max(0, int(features.get("source_mentions") or 0))
    n_questions = max(0, int(features.get("questions") or 0))
    n_registry = max(0, int(features.get("registry_items") or 0))
    if kind == "focus3a":
        # Bounded one-assessment-per-question JSON, no broad relationship enumeration.
        point = (110 + 0.07 * source_tokens + 0.08 * task_tokens
                 + 120 * n_questions + 18 * n_concepts)
        uncertainty = 1.8
    elif kind == "context3a":
        # The schema is verbose, with one or more citation objects per output.
        point = (400 + 0.44 * source_tokens + 0.53 * task_tokens
                 + 40 * n_concepts + 22 * n_mentions + 115 * n_questions + 18 * n_registry)
        uncertainty = 2.35  # verbose cited JSON can exceed the 32k default
    elif kind == "context3b":
        point = (250 + 0.24 * source_tokens + 0.40 * task_tokens
                 + 20 * n_concepts + 11 * n_mentions + 100 * n_questions)
        uncertainty = 1.7
    else:
        lo, hi = OUTPUT_GUESS.get(kind, (700, 4500))
        point = max((lo + hi) / 2, 0.4 * source_tokens + 0.3 * task_tokens)
        uncertainty = 1.6

    history = (observations or {}).get(kind, [])
    complete_projections = []
    partial_floors = []
    current_input = max(1, system_tokens + source_tokens + task_tokens)
    for h in history:
        observed_input = max(1, int(h.get("input_tokens") or current_input))
        # Avoid one tiny or huge precedent dominating another paper entirely.
        scale = min(3.0, max(0.33, current_input / observed_input))
        sample_out = max(0, int(h.get("output_tokens") or 0)) * scale
        if h.get("partial"):
            partial_floors.append(sample_out)
        else:
            complete_projections.append(sample_out)
    if complete_projections:
        # Keep a local-prompt prior even when only 1-2 previous runs exist.
        weight = 0.5 if len(complete_projections) >= 3 else 0.25
        point = (1 - weight) * point + weight * statistics.median(complete_projections)
    if partial_floors:
        # A truncated response is NOT a completed example: the finished JSON
        # would need at least this many tokens, typically more.
        point = max(point, statistics.median(partial_floors) * 1.20)
    point = max(128, int(math.ceil(point)))
    low = max(64, int(math.floor(point * 0.55)))
    high = int(math.ceil(point * uncertainty))
    if complete_projections:
        xs = sorted(complete_projections)
        high = max(high, int(math.ceil(xs[min(len(xs)-1, math.ceil(0.9 * len(xs))-1)] * 1.25)))
    if partial_floors:
        high = max(high, int(math.ceil(max(partial_floors) * 1.5)))
    high = max(high, point)
    cap = max(1, int(max_output_tokens))
    return {"low": low, "likely": point, "high": high,
            "single_call_output_cap": cap,
            "at_risk_of_truncation": high >= cap,
            "previous_complete": len(complete_projections),
            "previous_truncated": len(partial_floors),
            "method": "offline workload heuristic" + (" + historical usage" if history else ""),
            "features": {"unique_concepts": n_concepts, "source_mentions": n_mentions,
                         "questions": n_questions, "registry_items": n_registry}}


def _retry_high_scenario(prediction: dict, source_tokens: int, task_tokens: int,
                         max_output_tokens: int, max_split_attempts: int) -> tuple[int, float, float]:
    """Extra *hypothetical* split attempts (calls, input tokens, output tokens).

    A capped request can waste its entire output allowance. Subsequent attempts
    resend the full task and only part of the original source. This intentionally
    does not claim to reproduce the exact dynamic split tree.
    """
    cap = max(1, int(max_output_tokens))
    if prediction["high"] < cap or max_split_attempts <= 1:
        return 0, 0.0, 0.0
    # Fail-then-split: initial parent + at least two children, bounded by
    # the actual per-packet attempt limit. Additional pressure means more splits.
    extra = min(max_split_attempts - 1, max(2, math.ceil(prediction["high"] / cap)))
    # Split leaves overlap little source text, but every retry repeats the task.
    # Use a half-packet average, not a false promise of precise request sizes.
    input_tokens = extra * task_tokens + source_tokens * min(extra, 2) / 2
    output_tokens = extra * cap  # conservative: each retry may hit max_tokens
    return extra, input_tokens, output_tokens


def estimate(model: str, system_tokens: int, papers: list[dict], outputs: dict,
             passes: int = 3, mode: str = "four_pass",
             observations: dict[str, list[dict]] | None = None,
             max_output_tokens: int = 32000,
             max_split_attempts: int = 8) -> dict:
    """papers: [{"paper_id", "doc_tokens": [per chunk], "images": n, "saved": bool}]; passes: how many of
    passes 1-3 the run goes up to. Returns per-paper rows and totals in USD (low/high)."""
    if mode not in ("four_pass", "algorithmic"):
        raise ValueError("mode must be four_pass or algorithmic")
    if model not in PRICES:
        raise KeyError(f"No prices for {model}; add it to PRICES in src/pipeline/cost.py")
    p_in, p_out, p_read = (x / 1e6 for x in PRICES[model])
    rows, first = [], True
    seen_cache_prefixes = set()
    for p in papers:
        if p["saved"]:
            rows.append({**p, "calls": 0, "low_usd": 0.0, "high_usd": 0.0})
            continue
        cost = {"low": 0.0, "high": 0.0}
        calls = 0
        risk_calls = 0
        call_predictions = []
        for chunk_i, doc in enumerate(p["doc_tokens"] if passes else []):
            if mode == "algorithmic":
                planned = p.get('algorithmic_inputs_by_chunk') or []
                plan = planned[chunk_i] if chunk_i < len(planned) else None
                if plan is None:
                    # Backward-compatible fallback for old saved estimates.
                    per_chunk = p.get('registry_tokens_by_chunk') or []
                    reg = per_chunk[chunk_i] if chunk_i < len(per_chunk) else p.get('registry_tokens', 0)
                    plan = {'source3a_tokens': doc, 'task3a_tokens': TASK_TOKENS + reg,
                            'source3b_tokens': doc, 'task3b_tokens': TASK_TOKENS + reg,
                            'run3b': True}
                kinds = [(plan.get('call_type', 'context3a'), plan['source3a_tokens'], plan['task3a_tokens'])]
                if plan.get('run3b'):
                    kinds.append(('context3b', plan['source3b_tokens'], plan['task3b_tokens']))
                for kind, source_tokens, task_tokens in kinds:
                    features = plan.get('features3a' if kind in ('context3a', 'focus3a') else 'features3b') or {}
                    pred = predict_output_tokens(
                        kind, source_tokens, task_tokens, features=features,
                        observations=observations, system_tokens=system_tokens,
                        max_output_tokens=max_output_tokens)
                    predicted = {"chunk": p.get('chunks', [])[chunk_i] if chunk_i < len(p.get('chunks', [])) else chunk_i,
                                 "stage": "focused3a" if kind == "focus3a" else "pass3a" if kind == "context3a" else "pass3b",
                                 "source_input_tokens": source_tokens, "task_input_tokens": task_tokens,
                                 **pred}
                    call_predictions.append(predicted)
                    # Each structured output schema has its own cache prefix.
                    first_use = kind not in seen_cache_prefixes
                    seen_cache_prefixes.add(kind)
                    system_price = (CACHE_WRITE_1H * p_in if first_use else p_read)
                    for bound, output in (('low', pred['low']), ('high', pred['high'])):
                        # A single request can never bill more than max_tokens.
                        billed_output = min(max_output_tokens, output)
                        cost[bound] += (system_tokens * system_price
                                        + (source_tokens + task_tokens) * p_in
                                        + billed_output * p_out)
                    extra, extra_input, extra_output = _retry_high_scenario(
                        pred, source_tokens, task_tokens, max_output_tokens, max_split_attempts)
                    predicted['extra_split_calls_high'] = extra
                    predicted['projected_billed_tokens_high'] = min(max_output_tokens, pred['high']) + extra_output
                    risk_calls += extra
                    # Assume the system prefix is a cache read on child requests.
                    cost['high'] += (extra * system_tokens * p_read
                                    + extra_input * p_in + extra_output * p_out)
                    calls += 1
                continue
            for bound, i in (("low", 0), ("high", 1)):
                outs = [outputs[k][i] for k in ("pass1", "pass2", "pass3")][:passes]
                n_calls = passes + (passes == 3)   # pass 3 is two calls (3a relations, 3b applications)
                if passes == 3:
                    outs.append(outputs["pass3b"][i])
                # The output schema is part of the cached prefix, so each pass has its own system-prompt
                # entry (1-hour TTL): written by the first paper, read by every later one (assumes the same
                # pass recurs <1 h apart). The paper text is not cached (each pass sends a different schema).
                sys_cost = n_calls * system_tokens * (CACHE_WRITE_1H * p_in if first else p_read)
                doc_cost = n_calls * doc * p_in
                registries = sum(sum(outs[:k]) for k in range(1, passes))   # pass 2 sees pass 1, pass 3 sees 1+2
                task_cost = (n_calls * TASK_TOKENS + REGISTRY_SHARE * registries) * p_in
                cost[bound] += sys_cost + doc_cost + task_cost + sum(outs) * p_out
            first = False
            calls += passes + (passes == 3)
        for _ in range(p["images"]):
            for bound, i in (("low", 0), ("high", 1)):
                cost[bound] += (system_tokens * p_read + (IMAGE_TOKENS + TASK_TOKENS) * p_in
                                + outputs["table"][i] * p_out)
            calls += 1
        rows.append({**p, "calls": calls, "possible_extra_split_calls_high": risk_calls,
                     "output_predictions": call_predictions,
                     "low_usd": round(cost["low"], 3), "high_usd": round(cost["high"], 3)})
    return {"rows": rows, "low_usd": round(sum(r["low_usd"] for r in rows), 3),
            "high_usd": round(sum(r["high_usd"] for r in rows), 3),
            "calls": sum(r["calls"] for r in rows),
            "possible_extra_split_calls_high": sum(r.get("possible_extra_split_calls_high", 0) for r in rows),
            "output_predictions": [x for r in rows for x in r.get("output_predictions", [])],
            "output_forecast": "offline, model-agnostic heuristic with local usage calibration; not a guarantee",
            "extraction_mode": mode}


def resolver_estimate(model: str, n_papers: int, outputs: dict | None = None) -> dict:
    """Low/high USD for the ontology adjudication calls of n_papers (assumption-based, see constants)."""
    if model not in PRICES or n_papers == 0:
        return {"calls": (0, 0), "low_usd": 0.0, "high_usd": 0.0}
    p_in, p_out, _ = (x / 1e6 for x in PRICES[model])
    out = (outputs or {}).get("resolve") or OUTPUT_GUESS["resolve"]
    lo_calls, hi_calls = (n_papers * c for c in RESOLVE_CALLS_PER_PAPER)
    return {"calls": (lo_calls, hi_calls),
            "low_usd": round(lo_calls * (RESOLVE_INPUT_TOKENS * p_in + out[0] * p_out), 3),
            "high_usd": round(hi_calls * (RESOLVE_INPUT_TOKENS * p_in + out[1] * p_out), 3)}


def summary_text(model: str, system_tokens: int, exact: bool, outputs: dict, result: dict) -> str:
    new = [r for r in result["rows"] if not r["saved"]]
    saved = len(result["rows"]) - len(new)
    docs = sum(sum(r["doc_tokens"]) for r in new)
    lines = [
        f"COST ESTIMATE before any Claude call ({model}; mode={result.get('extraction_mode','four_pass')}; prices in src/pipeline/cost.py)",
        f"  papers to extract: {len(new)}" + (f"  (+{saved} already extracted, assumed reused at no cost)" if saved else ""),
        f"  Claude calls: {result['calls']}  |  system prompt: {system_tokens:,} tokens (cached)  |  "
        f"paper text: {docs:,} tokens ({'counted exactly' if exact else 'estimated from characters'})",
        ("  output tokens: individually forecast from planned source/task and local usage"
         if result.get("output_predictions") else
         "  output per call: " + ", ".join(f"{k} {lo:,.0f}-{hi:,.0f} ({src})" for k, (lo, hi, src) in outputs.items()
                                           if k not in ("figure", "resolve"))),
        *([f"  ontology adjudication ({result['resolver']['model']}): {result['resolver']['calls'][0]}-"
           f"{result['resolver']['calls'][1]} small calls, ${result['resolver']['low_usd']:.2f} - "
           f"${result['resolver']['high_usd']:.2f} (included below)"] if result.get("resolver") else []),
        f"  ESTIMATED COST: ${result['low_usd']:.2f} - ${result['high_usd']:.2f}",
        "  OFFLINE ESTIMATE: local ~2.5 chars/token, no API/token-count requests; "
        "not a spending cap or guaranteed interval.",
    ]
    if result.get('output_predictions'):
        lines.append("  Per-call JSON output demand (low / likely / high tokens; high may exceed cap):")
        for item in result['output_predictions']:
            risk = (f" [TRUNCATION RISK; +{item.get('extra_split_calls_high', 0)} "
                    "possible split calls]" if item['at_risk_of_truncation'] else "")
            lines.append(f"    chunk {item['chunk']} {item['stage']}: "
                         f"{item['low']:,} / {item['likely']:,} / {item['high']:,}" + risk)
        if result.get('possible_extra_split_calls_high'):
            lines.append("  Split-call high-cost scenario includes up to "
                         f"{result['possible_extra_split_calls_high']} possible extra calls; "
                         "not a simulation of the exact retry tree.")
    return "\n".join(lines)


def ontology_gap_llm_upper_bound(model: str, gaps: int, *, batch_size: int = 8) -> dict:
    """Offline *upper-envelope* for short mapping proposals; not provider counting.

    Includes a conservative 1600 input tokens per gap (source snippets,
    ontology choices, schema) and 200 output tokens per gap, with additional
    fixed system overhead. Cached/reused mappings can substantially lower cost.
    Does not predict retransmission/retries or provider pricing changes.
    """
    input_rate, output_rate, _cache_read = PRICES.get(model, PRICES['claude-sonnet-5-5'])
    batches = math.ceil(max(0,gaps)/batch_size)
    in_tokens = gaps*1600 + batches*1500
    out_tokens = gaps*200
    return {'calls_upper':batches, 'input_tokens_upper':in_tokens,
            'output_tokens_upper':out_tokens,
            'high_usd':(input_rate*in_tokens+output_rate*out_tokens)/1_000_000}
