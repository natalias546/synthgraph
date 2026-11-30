"""Readable, per-paper archives of individual LLM responses.

These are independent of the content-addressed request cache. Files include the
validated output and, for new API calls, the raw response text. No credentials are
stored. The exact request digest prevents accidentally replaying a response for a
changed prompt, schema, model or max_tokens setting.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .io_utils import write_json

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _safe_name(value: str, *, max_length: int = 100) -> str:
    """Make filenames safe even if a caller supplies a document path as paper_id."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")[:max_length]
    return name or "unnamed"


def archive_path(root: Path, *, paper_id: str, label: str, request_sha256: str) -> Path:
    """Stable filename: data/llm_responses/<paper>/<label>__<digest>.json."""
    if not _SHA256.fullmatch(request_sha256):
        raise ValueError("request_sha256 must be a 64-character lowercase SHA-256 digest")
    return (Path(root) / _safe_name(paper_id) /
            f"{_safe_name(label)}__{request_sha256}.json")


def save_llm_response(root: Path, record: dict) -> Path:
    """Save one complete LLM cache record in the readable per-paper archive.

    Existing archive entries are treated as immutable: an identical record is
    safe to save again, but a changed record for the same exact request is not
    silently overwritten. This function is local-only and never invokes an API.
    """
    for field in ("paper_id", "label", "request_sha256", "data"):
        if field not in record:
            raise ValueError(f"Cannot archive LLM response without {field!r}")
    path = archive_path(root, paper_id=record["paper_id"], label=record["label"],
                        request_sha256=record["request_sha256"])
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != record:
            raise ValueError(f"Response archive conflict (not overwritten): {path}")
        return path
    return write_json(path, record)


def load_llm_response(root: Path, *, paper_id: str, label: str, request_sha256: str) -> dict | None:
    """Return a response only for the exact original request, or None."""
    path = archive_path(root, paper_id=paper_id, label=label,
                        request_sha256=request_sha256)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if (record.get("request_sha256") != request_sha256 or
            record.get("paper_id") != paper_id or record.get("label") != label or
            "data" not in record):
        raise ValueError(f"Response archive metadata mismatch: {path}")
    return record


def archive_cached_responses(cache_dir: Path, response_dir: Path) -> dict:
    """Backfill existing data/cache/responses/*.json without API calls.

    Older cache records lack raw_response_text because it was not recorded at
    the time; their validated structured data can still be archived/replayed.
    """
    response_cache = Path(cache_dir) / "responses"
    counts = {"archived": 0, "already_present": 0, "skipped": 0,
              "archive_dir": str(Path(response_dir))}
    for cache_file in sorted(response_cache.glob("*.json")):
        record = json.loads(cache_file.read_text(encoding="utf-8"))
        if not all(k in record for k in ("paper_id", "label", "request_sha256", "data")):
            counts["skipped"] += 1
            continue
        if cache_file.stem != record["request_sha256"]:
            raise ValueError(f"Cache file digest does not match record: {cache_file}")
        destination = archive_path(response_dir, paper_id=record["paper_id"],
                                   label=record["label"], request_sha256=record["request_sha256"])
        existed = destination.exists()
        save_llm_response(response_dir, record)
        counts["already_present" if existed else "archived"] += 1
    return counts


def partial_archive_path(root: Path, *, paper_id: str, label: str,
                         request_sha256: str, response_id: str) -> Path:
    """One immutable record per truncated *attempt*, never in the replay cache."""
    if not _SHA256.fullmatch(request_sha256):
        raise ValueError("request_sha256 must be a 64-character lowercase SHA-256 digest")
    return (Path(root) / _safe_name(paper_id) / "partials" /
            f"{_safe_name(label)}__{request_sha256}__{_safe_name(response_id)}.json")


def save_partial_llm_response(root: Path, record: dict) -> Path:
    """Preserve charged output, provider usage and request identity on max_tokens.

    Partial responses intentionally have no ``data`` and cannot satisfy cache
    lookups. A second attempt gets a different provider response_id and file.
    """
    for field in ("paper_id", "label", "request_sha256", "response_id",
                  "raw_response_text", "usage", "stop_reason"):
        if field not in record:
            raise ValueError(f"Cannot archive partial LLM response without {field!r}")
    if record["stop_reason"] != "max_tokens":
        raise ValueError("Only max_tokens outputs belong in the partial archive")
    if "data" in record:
        raise ValueError("Partial responses must not contain replayable validated data")
    path = partial_archive_path(root, paper_id=record["paper_id"], label=record["label"],
                                request_sha256=record["request_sha256"],
                                response_id=record["response_id"])
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != record:
            raise ValueError(f"Partial response archive conflict (not overwritten): {path}")
        return path
    return write_json(path, record)


def find_partial_llm_response(root: Path, *, paper_id: str, label: str,
                              request_sha256: str) -> Path | None:
    """Find a prior truncated attempt for this *exact* request fingerprint.

    The file is an audit breadcrumb, never treated as validated model output.
    """
    if not _SHA256.fullmatch(request_sha256):
        raise ValueError("request_sha256 must be a 64-character lowercase SHA-256 digest")
    folder = Path(root) / _safe_name(paper_id) / "partials"
    pattern = f"{_safe_name(label)}__{request_sha256}__*.json"
    return next(iter(sorted(folder.glob(pattern))), None)
