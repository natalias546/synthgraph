"""Claude API wrapper: structured outputs, content-addressed cache, prompt log, usage ledger.

Mirrors the Spangher notebook's `ask()`:
  * the cache key hashes model + system + document + task + images + schema + max_tokens,
    so re-running unchanged cells replays saved responses at no cost;
  * every exact request is written to prompts/ for inspection;
  * incomplete (max_tokens) or refused responses raise instead of becoming empty results;
  * the API key is never printed or saved.
Prompt caching: the output schema (output_config.format) is part of the cached prefix, so each call
type (pass 1, 2, 3, table, figure) has its own cache entry. The system prompt (the ontology glossary,
~90% of the input) is marked with a 1-hour TTL: each call type writes its entry once per run and every
later paper reads it (a 5-minute entry expires before the next paper reaches the same pass). The paper
text is not marked: each pass sends a different schema, so no later call could read it. (One shared
schema for all passes would let them share one entry, but its compiled grammar exceeds the API limit.)
"""
from __future__ import annotations

import base64
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ValidationError

from .io_utils import sha256_bytes, sha256_json, write_json
from .response_archive import (save_llm_response, load_llm_response,
                               archive_cached_responses, save_partial_llm_response, find_partial_llm_response)


class IncompleteOutput(RuntimeError):
    """Output hit max_tokens; the caller should split the input into smaller chunks."""


class SchemaTooComplex(RuntimeError):
    """The API refused an output schema (its compiled grammar is too large). See schemas.py RULES."""


class NoCachedResponse(RuntimeError):
    pass


def _enum_values(schema: dict) -> dict[str, str]:
    """casefold -> canonical value for every enum string in a JSON schema."""
    out = {}

    def walk(x):
        if isinstance(x, dict):
            for v in x.get("enum", []) or []:
                if isinstance(v, str):
                    out.setdefault(v.casefold(), v)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(schema)
    return out


def _all_required(schema):
    """Mark every property required. Optional properties multiply the grammar the API compiles for
    structured outputs (400 "compiled grammar is too large" / "Schema is too complex"); required fields
    that may be null or [] say the same thing. Responses still validate against the Pydantic model."""
    if isinstance(schema, dict):
        if schema.get("type") == "object" and "properties" in schema:
            schema["required"] = list(schema["properties"])
        for v in schema.values():
            _all_required(v)
    elif isinstance(schema, list):
        for v in schema:
            _all_required(v)
    return schema


def _plain_text_for_nullable_strings(schema, names: set | None = None) -> set:
    """Turn 'string or null' properties into plain strings ("" = none) and return their names.
    Each nullable field is a union in the compiled grammar; pass 1 has too many of them."""
    names = set() if names is None else names
    if isinstance(schema, dict):
        for name, prop in (schema.get("properties") or {}).items():
            alts = prop.get("anyOf") if isinstance(prop, dict) else None
            if alts and len(alts) == 2 and {"type": "null"} in alts and any(a == {"type": "string"} for a in alts):
                prop.pop("anyOf")
                prop["type"] = "string"
                names.add(name)
        for v in schema.values():
            _plain_text_for_nullable_strings(v, names)
    elif isinstance(schema, list):
        for v in schema:
            _plain_text_for_nullable_strings(v, names)
    return names


def _blank_to_none(data, names: set):
    """Undo _plain_text_for_nullable_strings on a response: "" back to None for those fields."""
    if isinstance(data, dict):
        return {k: None if k in names and v == "" else _blank_to_none(v, names) for k, v in data.items()}
    if isinstance(data, list):
        return [_blank_to_none(v, names) for v in data]
    return data


def _repair_enum_case(data, enums: dict[str, str]):
    """Structured outputs may differ from enum values only in capitalization; fix that."""
    if isinstance(data, dict):
        return {k: _repair_enum_case(v, enums) for k, v in data.items()}
    if isinstance(data, list):
        return [_repair_enum_case(v, enums) for v in data]
    if isinstance(data, str) and data not in enums.values() and data.casefold() in enums:
        return enums[data.casefold()]
    return data


class ClaudeExtractor:
    def __init__(self, model: str, cache_dir: Path, api_key: str | None, *, max_output_tokens: int = 16000,
                 allow_live_calls: bool = True, use_prompt_caching: bool = True,
                 system_cache_ttl: str = "1h", mock_responder: Callable | None = None,
                 response_dir: Path | None = None, max_chars_per_call: int = 15000,
                 auto_split_on_max_tokens: bool = True, max_split_attempts: int = 8):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.response_dir = Path(response_dir or self.cache_dir.parent / "llm_responses")
        (self.cache_dir / "responses").mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "prompts").mkdir(parents=True, exist_ok=True)
        self.max_output_tokens = max_output_tokens
        self.max_chars_per_call = max_chars_per_call
        self.auto_split_on_max_tokens = auto_split_on_max_tokens
        self.max_split_attempts = max_split_attempts
        self.allow_live_calls = allow_live_calls
        self.use_prompt_caching = use_prompt_caching
        if system_cache_ttl not in ("5m", "1h"):
            raise ValueError("system_cache_ttl must be '5m' or '1h'")
        self.system_cache_ttl = system_cache_ttl
        self.mock_responder = mock_responder
        self.ledger: list[dict] = []
        self.client = None
        if api_key and mock_responder is None:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key, max_retries=4, timeout=900)

    @property
    def status(self) -> dict:
        return {"model": self.model, "api_key_available": self.client is not None,
                "live_calls_enabled": self.allow_live_calls, "mock": self.mock_responder is not None}

    @staticmethod
    def request_schema(schema: type[BaseModel]) -> tuple[dict, set]:
        """The JSON schema exactly as sent in output_config.format, plus the fields where "" means None."""
        from anthropic import transform_schema
        json_schema = _all_required(transform_schema(schema))
        return json_schema, _plain_text_for_nullable_strings(json_schema)

    def check_schemas(self, schemas: dict[str, type[BaseModel]]) -> dict[str, str]:
        """Send each output schema once with a tiny prompt (a few tokens each, ~$0.001 in total) so that a
        schema the API can't compile fails here, by name, before any paper is sent. A schema that passed
        is remembered in cache_dir/schema_checks.json (per model and exact schema), so it is checked only
        again after it changes. Returns {name: "ok" | "remembered" | "skipped (...)"}; raises
        SchemaTooComplex naming every schema that is refused."""
        if self.client is None or not self.allow_live_calls or self.mock_responder is not None:
            return {name: "skipped (no live API calls)" for name in schemas}
        import anthropic
        memo_path = self.cache_dir / "schema_checks.json"
        try:
            memo = json.loads(memo_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            memo = {}
        status, refused = {}, {}
        for name, schema in schemas.items():
            json_schema, _ = self.request_schema(schema)
            key = sha256_json({"model": self.model, "schema": json_schema})
            if memo.get(key) == "ok":
                status[name] = "remembered"
                continue
            try:
                self.client.messages.create(
                    model=self.model, max_tokens=16, system="Schema check.",
                    messages=[{"role": "user", "content": "Reply with minimal JSON that fits the schema."}],
                    output_config={"format": {"type": "json_schema", "schema": json_schema}})
            except anthropic.BadRequestError as exc:
                msg = str(exc)
                if "grammar" in msg.lower() or "schema" in msg.lower():
                    refused[name] = msg
                    continue
                raise
            memo[key] = "ok"
            status[name] = "ok"
        write_json(memo_path, memo)
        if refused:
            raise SchemaTooComplex(
                "The API refused these output schemas (nothing was extracted or charged beyond the check): "
                + ", ".join(refused) + ". Simplify them following the RULES at the top of "
                "src/pipeline/schemas.py.\n" + "\n".join(f"  {k}: {v}" for k, v in refused.items()))
        return status

    def archive_existing_responses(self) -> dict:
        """Copy existing cached responses into the per-paper archive; no API calls."""
        return archive_cached_responses(self.cache_dir, self.response_dir)

    def save_response(self, record: dict) -> Path:
        """Explicitly save one request/response record to the separate archive."""
        return save_llm_response(self.response_dir, record)

    def ask(self, label: str, *, system: str, task: str, schema: type[BaseModel],
            document: str | None = None, images: list[bytes] | None = None,
            paper_id: str = "_", max_tokens: int | None = None) -> dict:
        max_tokens = max_tokens or self.max_output_tokens
        json_schema, blank_means_none = self.request_schema(schema)
        image_hashes = [sha256_bytes(b) for b in images or []]
        request = {
            "model": self.model, "system": system, "document": document, "task": task,
            "images_sha256": image_hashes, "schema": json_schema, "max_tokens": max_tokens,
        }
        digest = sha256_json(request)
        cache_path = self.cache_dir / "responses" / f"{digest}.json"
        safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
        write_json(self.cache_dir / "prompts" / paper_id / f"{safe_label}.json", {"request_sha256": digest, **request})

        if cache_path.exists():
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            data = schema.model_validate(record["data"]).model_dump()
            self.save_response(record)  # Include older cache hits in the separate archive.
            self.ledger.append({"label": label, "paper_id": paper_id, "cached": True, **record.get("usage", {})})
            return data

        # Restore from the independent per-paper archive before considering a
        # live request. This works with allow_live_calls=False and no API key.
        archived = load_llm_response(self.response_dir, paper_id=paper_id, label=label,
                                     request_sha256=digest)
        if archived is not None:
            data = schema.model_validate(archived["data"]).model_dump()
            write_json(cache_path, archived)
            self.ledger.append({"label": label, "paper_id": paper_id, "cached": True, **archived.get("usage", {})})
            return data

        if self.mock_responder is not None:
            data = self.mock_responder(label=label, schema=schema, task=task, document=document)
            data = schema.model_validate(data).model_dump()
            record = {"request_sha256": digest, "label": label, "paper_id": paper_id,
                      "model": "MOCK", "usage": {}, "stop_reason": "mock", "data": data}
            write_json(cache_path, record)
            self.save_response(record)
            self.ledger.append({"label": label, "paper_id": paper_id, "cached": False, "mock": True})
            return data

        # A prior max_tokens result is a breadcrumb for the chunk splitter:
        # do not pay again for the exact already-failed parent request. The
        # caller can split and replay successful child chunks even offline.
        previous_partial = find_partial_llm_response(
            self.response_dir, paper_id=paper_id, label=label, request_sha256=digest)
        if previous_partial is not None:
            raise IncompleteOutput(
                f"{label}: this exact request previously hit max_tokens; "
                f"saved partial at {previous_partial}; retry with smaller source chunks")

        if not self.allow_live_calls or self.client is None:
            raise NoCachedResponse(
                f"{label}: no cached response. Set ANTHROPIC_API_KEY (environment or .env) and allow_live_calls=True.")

        # Cache breakpoint on the system prompt only (identical for every paper; see the module docstring).
        sys_cc = {"cache_control": {"type": "ephemeral", "ttl": self.system_cache_ttl}} if self.use_prompt_caching else {}
        content = []
        if document:
            content.append({"type": "text", "text": document})
        for b in images or []:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.b64encode(b).decode("ascii")}})
        content.append({"type": "text", "text": task})

        t0 = time.time()
        # Streaming avoids the SDK's 10-minute limit for long non-streamed outputs.
        with self.client.messages.stream(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, **sys_cc}],
            messages=[{"role": "user", "content": content}],
            output_config={"format": {"type": "json_schema", "schema": json_schema}},
        ) as stream:
            response = stream.get_final_message()
        usage = response.usage.model_dump() if response.usage else {}
        text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
        if response.stop_reason == "max_tokens":
            # Preserve the *paid* truncated output before raising. It is not
            # valid structured JSON and MUST NOT enter the normal replay cache.
            partial_record = {
                "request_sha256": digest, "label": label, "paper_id": paper_id,
                "response_id": response.id, "model": response.model, "usage": usage,
                "stop_reason": "max_tokens", "partial": True,
                "seconds": round(time.time() - t0, 1),
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "raw_response_text": text,
            }
            path = save_partial_llm_response(self.response_dir, partial_record)
            self.ledger.append({"label": label, "paper_id": paper_id, "cached": False,
                                "partial": True, "stop_reason": "max_tokens", **usage})
            raise IncompleteOutput(
                f"{label}: output hit max_tokens={max_tokens}; "
                f"partial output and token usage saved at {path}")
        if response.stop_reason == "refusal":
            raise RuntimeError(f"{label}: the model refused this request")
        raw = _blank_to_none(json.loads(text), blank_means_none)
        try:
            data = schema.model_validate(raw).model_dump()
        except ValidationError:
            data = schema.model_validate(_repair_enum_case(raw, _enum_values(json_schema))).model_dump()
        record = {
            "request_sha256": digest, "label": label, "paper_id": paper_id,
            "response_id": response.id, "model": response.model, "usage": usage,
            "stop_reason": response.stop_reason, "seconds": round(time.time() - t0, 1),
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "raw_response_text": text,  # Preserve actual LLM output for later offline analysis.
            "data": data,
        }
        write_json(cache_path, record)
        self.save_response(record)
        self.ledger.append({"label": label, "paper_id": paper_id, "cached": False, **usage})
        print(f"  Claude call completed: {label} ({record['seconds']} s)", flush=True)
        return data

    def usage_table(self):
        import pandas as pd
        cols = ["label", "paper_id", "cached", "input_tokens", "output_tokens",
                "cache_creation_input_tokens", "cache_read_input_tokens", "partial", "stop_reason"]
        df = pd.DataFrame(self.ledger)
        return df[[c for c in cols if c in df.columns]] if len(df) else df
