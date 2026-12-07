"""Split text packets for the model without breaking citations.

A packet has a header (title, instructions, glossary) and then source blocks that start with a
paragraph reference like [P1 | ...]. We keep whole blocks together when we can. If one block is too
big on its own, its header gets repeated in both halves. The quoted text is never changed.
"""
from __future__ import annotations

import re
from typing import Any

_SOURCE_HEADER = re.compile(r"(?m)^\[([A-Za-z][A-Za-z0-9_]*)\s*\|")
_BREAK = re.compile(r"\n\n|\n|(?<=[.!?;])\s+|\s+")


def _find_nearest_break(text: str, target: int, *, minimum: int = 1) -> int:
    """Pick a split point near the middle, never leaving one side empty."""
    candidates = [m.end() for m in _BREAK.finditer(text)
                  if minimum <= m.end() <= len(text) - minimum]
    if candidates:
        return min(candidates, key=lambda x: (abs(x - target), x))
    return max(minimum, min(len(text) - minimum, target))


def _pieces(text: str) -> tuple[str, list[tuple[str | None, str]]]:
    """Split a packet into its header and source blocks."""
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
    """Split a packet in two, or return None if it's too small to split safely.

    The halves get a/b suffixes so retries are predictable and can reuse the cache.
    """
    text = d["text"]
    if len(text) < 2 * min_body_chars:
        return None
    preamble, blocks = _pieces(text)
    if len(blocks) >= 2:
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
        ids = list(dict.fromkeys(source_ids)) if source_ids else list(d.get("paragraph_ids", []))
        out.append({**d, "chunk": f"{d['chunk']}{suffix}", "text": new_text,
                    "paragraph_ids": ids, "chars": len(new_text)})
    return out[0], out[1]


def split_document_to_limit(d: dict[str, Any], max_chars: int, *, max_depth: int = 12) -> list[dict]:
    """Split packets that are too big before they're sent.

    Raises if a split isn't possible without losing the source references.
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
