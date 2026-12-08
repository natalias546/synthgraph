"""Text cleanup, tuned for materials papers.

Two kinds on purpose:
  * clean_text(): light cleanup, used for what the model sees and what we store
  * match_key(): heavy cleanup, only used to check that quotes exist
"""
from __future__ import annotations

import re
import unicodedata

PRESERVE_HYPHEN_PREFIXES = {
    "as", "post", "non", "self", "high", "low", "single", "room", "well", "solution", "spin",
    "state", "near", "wide", "grazing", "plasma", "laser", "ion", "front", "back", "rear",
}
_SUFFIX = re.compile(r"^(ly|ing|ed|er|est|ness|tion|sion|ment|ple|pared|sent|ty|ity|ive|al|ous|ize|ise|ure|ence|ance)\b")

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
DASHES = {"−": "-", "‐": "-", "‑": "-", "­": ""}


def clean_text(text: str) -> str:
    for k, v in {**LIGATURES, **DASHES}.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    text = text.replace(" ", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join PDF lines into a paragraph and fix hyphenated line breaks carefully."""
    out = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not out:
            out = line
            continue
        m = re.search(r"([A-Za-z0-9]+)-$", out)
        if m and re.match(r"^[a-z]", line):
            left = m.group(1)
            keep = (
                len(left) == 1
                or any(ch.isdigit() for ch in left) 
                or any(ch.isupper() for ch in left[1:])
                or (left.lower() in PRESERVE_HYPHEN_PREFIXES and not _SUFFIX.match(line))
            )
            out = out + line if keep else out[:-1] + line
        else:
            out = out + " " + line
    return clean_text(out)


def match_key(text: str) -> str:
    """Heavy normalization, only for matching quotes (never stored)."""
    text = clean_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("^{", "").replace("}", "")
    text = re.sub(r"[–—]", "-", text)
    text = re.sub(r"[‘’‚‛′]", "'", text)
    text = re.sub(r"[“”„″]", '"', text)
    text = text.replace("μ", "u").replace("°", " deg ").replace("Å", "A")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s*([-/=(),;:])\s*", r"\1", text)
    return text.strip().casefold()


_WORD_END = re.compile(r"^[a-z]{0,4}(tion|sion|ity|ing|ed|ly|ment|ness|ance|ence|ous|ive|able|ible|ical|ure|ism|ist|"
                       r"ize|ise|ated|ating|ation|ductor|ductivity|ductance|ent|ant|ary|ory|al|er|ic)s?$")


def dehyphenate(text: str) -> str:
    """Fix hyphenated line breaks inside one block ("depo- sited" -> "deposited")."""
    def fix(m):
        left, right = m.group(1), m.group(2)
        keep = (len(left) == 1 or any(ch.isdigit() for ch in left) or any(ch.isupper() for ch in left[1:])
                or (left.lower() in PRESERVE_HYPHEN_PREFIXES and not _SUFFIX.match(right))

                or (len(left) >= 5 and len(right) >= 5 and not _WORD_END.match(right)))
        return f"{left}-{right}" if keep else f"{left}{right}"
    return re.sub(r"\b([A-Za-z0-9]+)- ([a-z][A-Za-z]*)", fix, text)
