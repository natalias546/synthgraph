"""Citation-preserving splitting of source packets for LLM extraction.

A packet contains a preamble (paper title, instructions, glossary) followed by
source blocks starting with an original paragraph reference: ``[P1 | ...]``.
Keep whole blocks together when possible. In the rare case that *one* source
block exceeds the configured limit, repeat its source header in both pieces.
Never change the quoted source text, and preserve stable hierarchical chunk IDs.
"""
from __future__ import annotations

import re
from typing import Any

_SOURCE_HEADER = re.compile(r"(?m)^\[([A-Za-z][A-Za-z0-9_]*)\s*\|")
_BREAK = re.compile(r"\n\n|\n|(?<=[.!?;])\s+|\s+")


def _find_nearest_break(text: str, target: int, *, minimum: int = 1) -> int:
    """Select a boundary near the middle, never returning an empty side."""
    candidates = [m.end() for m in _BREAK.finditer(text)
                  if minimum <= m.end() <= len(text) - minimum]
    if candidates:
        return min(candidates, key=lambda x: (abs(x - target), x))
    return max(minimum, min(len(text) - minimum, target))


def _pieces(text: str) -> tuple[str, list[tuple[str | None, str]]]:
    """Return repeated preamble and citation-anchored blocks; supports raw text."""
    markers = list(_SOURCE_HEADER.finditer(text))
    if not markers:
        return "", [(None, text)]
    preamble = text[:markers[0].start()].rstrip("\n")
    blocks = []
    for i, marker in enumerate(markers):
        end = markers[i + 1].start() if i + 1 < len(markers) else len(text)
        blocks.append((marker.group(1), text[marker.start():end].strip("\n")))
    return preamble, blocks


def bisect_document(d: dict[str, Any], *, min_body_chars: int = 128) -> tuple[dict, dict] | None:
    """Return two source-anchored subpackets, or None if too small to split safely.

    Chunk identifiers use ``a``/``b`` suffixes, including recursive retries.
    This makes retry labels deterministic and replays independent cache hits.
    """
    text = d["text"]
    if len(text) < 2 * min_body_chars:
        return None
    preamble, blocks = _pieces(text)
    if len(blocks) >= 2:
        # Split at the whole source-block boundary nearest half of source size.
        target = sum(len(b) for _, b in blocks) / 2
        offset = 0
        cutoff = 1
        best_error = float("inf")
        for i in range(1, len(blocks)):
            offset += len(blocks[i - 1][1])
            error = abs(offset - target)
            if error < best_error:
                best_error, cutoff = error, i
        halves = (blocks[:cutoff], blocks[cutoff:])
        texts = []
        for part in halves:
            body = "\n\n".join(block for _, block in part)
            texts.append((preamble + "\n\n" + body) if preamble else body)
        # Do not replicate a preamble that dwarfs the source, defeating splitting.
        if max(len(t) for t in texts) >= len(text):
            return None
    else:
        source_id, block = blocks[0]
        if source_id is not None:
            header, sep, body = block.partition("\n")
            if not sep or len(body) < 2 * min_body_chars:
                return None
            cut = _find_nearest_break(body, len(body) // 2, minimum=min_body_chars)
            texts = [(preamble + "\n\n" if preamble else "") + header + "\n" + piece
                     for piece in (body[:cut], body[cut:])]
        else:
            cut = _find_nearest_break(block, len(block) // 2, minimum=min_body_chars)
            texts = [block[:cut], block[cut:]]
        if max(len(t) for t in texts) >= len(text):
            return None
    out = []
    for suffix, new_text in zip("ab", texts):
        source_ids = [m.group(1) for m in _SOURCE_HEADER.finditer(new_text)]
        # For raw text without source markers, do not invent paragraph ownership.
        ids = list(dict.fromkeys(source_ids)) if source_ids else list(d.get("paragraph_ids", []))
        out.append({**d, "chunk": f"{d['chunk']}{suffix}", "text": new_text,
                    "paragraph_ids": ids, "chars": len(new_text)})
    return out[0], out[1]


def split_document_to_limit(d: dict[str, Any], max_chars: int, *, max_depth: int = 12) -> list[dict]:
    """Proactively split oversized source packets before they reach the LLM.

    Raises instead of silently sending packets over the limit when one large
    inseparable preamble or source header prevents a provenance-safe split.
    """
    if max_chars < 512:
        raise ValueError("max_chars_per_call must be at least 512")

    def recurse(packet: dict, depth: int) -> list[dict]:
        if len(packet["text"]) <= max_chars:
            return [packet]
        halves = bisect_document(packet)
        if depth >= max_depth or halves is None:
            raise ValueError(
                f"Cannot split source chunk {packet['chunk']} to <= {max_chars} characters "
                f"without losing citation context (size={len(packet['text'])}). "
                "Reduce the source preamble/long passage or raise max_chars_per_call.")
        return recurse(halves[0], depth + 1) + recurse(halves[1], depth + 1)

    return recurse(d, 0)
