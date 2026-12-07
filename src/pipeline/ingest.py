"""Older PDF parser (pdfplumber): lines with font info, reading order, superscripts and ruled tables.

Works from the characters, figures out one- vs two-column layout per page and never drops text quietly.
Superscripts are kept as ^{...} because in materials papers they're usually exponents (cm^{-3}), not citations.
"""
from __future__ import annotations

import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import pdfplumber

from .io_utils import sha256_file


def _body_font_size(pdf) -> float:
    sizes = Counter()
    for page in pdf.pages:
        for c in page.chars:
            if c.get("text", "").strip():
                sizes[round(c.get("size", 0), 1)] += 1
    return sizes.most_common(1)[0][0] if sizes else 10.0


def _line_text(chars: list[dict]) -> tuple[str, dict]:
    """Rebuild text from characters, adding spaces at gaps and marking superscripts."""
    chars = sorted((c for c in chars if c.get("text", "") != ""), key=lambda c: c["x0"])
    visible = [c for c in chars if c["text"].strip()]
    if not visible:
        return "", {}
    med_size = statistics.median(c["size"] for c in visible)
    normal = [c for c in visible if c["size"] >= 0.9 * med_size] or visible
    baseline = statistics.median(c["bottom"] for c in normal)

    def script(c):
        if c["size"] >= 0.85 * med_size:
            return ""
        offset = c["bottom"] - baseline
        if offset < -0.2 * med_size:
            return "^"
        return "_" if offset > 0.10 * med_size else ""

    out, prev, active = [], None, ""
    for c in chars:
        t = c["text"]
        gap = prev is not None and c["x0"] - prev["x1"] > 0.22 * max(c["size"], 1)
        mark = script(c) if t.strip() else ""
        if active and (gap or mark != active):
            out.append("}")
            active = ""
        if (gap or not t.strip()) and out and out[-1] != " ":
            out.append(" ")
        if t.strip():
            if mark and mark != active:
                out.append(mark + "{")
                active = mark
            out.append(t)
        prev = c
    if active:
        out.append("}")
    text = "".join(out).replace(" }", "} ").strip()
    fonts = Counter(c.get("fontname", "").split("+")[-1] for c in visible)
    style = {
        "font_size": round(med_size, 1),
        "font": fonts.most_common(1)[0][0],
        "bold_ratio": round(sum("bold" in c.get("fontname", "").lower() for c in visible) / len(visible), 2),
        "italic_ratio": round(
            sum(any(k in c.get("fontname", "").lower() for k in ("italic", "oblique")) for c in visible) / len(visible), 2
        ),
        "x0": round(min(c["x0"] for c in visible), 1),
        "x1": round(max(c["x1"] for c in visible), 1),
        "top": round(min(c["top"] for c in visible), 1),
        "bottom": round(max(c["bottom"] for c in visible), 1),
    }
    return text, style


def _group_lines(chars: list[dict], tol: float = 1.2) -> list[list[dict]]:
    """Group characters into lines.

    First by baseline, then small runs of super/subscripts get attached to the line they sit in, so an
    exponent never ends up on the line above.
    """
    rows: list[list[dict]] = []
    for c in sorted(chars, key=lambda c: c["bottom"]):
        if rows and abs(rows[-1][-1]["bottom"] - c["bottom"]) <= tol:
            rows[-1].append(c)
        else:
            rows.append([c])
    lines: list[list[dict]] = []
    for row in rows:
        row.sort(key=lambda c: c["x0"])
        cur = [row[0]]
        for c in row[1:]:
            vis = [x for x in cur if x.get("text", "").strip()] or cur
            size = statistics.median(x["size"] for x in vis)
            if c["x0"] - max(x["x1"] for x in cur) > 1.0 * size:
                lines.append(cur)
                cur = [c]
            else:
                cur.append(c)
        lines.append(cur)

    def info(ln):
        vis = [c for c in ln if c.get("text", "").strip()] or ln
        size = statistics.median(c["size"] for c in vis)
        return {"size": size, "top": min(c["top"] for c in vis), "bottom": max(c["bottom"] for c in vis),
                "x0": min(c["x0"] for c in vis), "x1": max(c["x1"] for c in vis), "n": len(vis)}

    infos = [info(ln) for ln in lines]
    hosts = [i for i, inf in enumerate(infos)]
    merged = set()
    for i, inf in enumerate(infos):
        best, best_d = None, None
        for j in hosts:
            if j == i or j in merged:
                continue
            h = infos[j]
            if not (inf["size"] < 0.9 * h["size"] and h["n"] > inf["n"]):
                continue
            centre = (inf["top"] + inf["bottom"]) / 2
            if not (h["top"] - 0.3 * h["size"] <= centre <= h["bottom"] + 0.2 * h["size"]):
                continue
            if inf["x1"] < h["x0"] - 5 or inf["x0"] > h["x1"] + 5:
                continue
            if inf["n"] > 12 and not (h["x0"] <= inf["x0"] and inf["x1"] <= h["x1"]):
                continue
            d = abs(centre - (h["top"] + h["bottom"]) / 2)
            if best_d is None or d < best_d:
                best, best_d = j, d
        if best is not None:
            lines[best].extend(lines[i])
            merged.add(i)
    return [ln for i, ln in enumerate(lines) if i not in merged]


def _find_gutter(page, body_size: float) -> float | None:
    """Return the x position of a two-column gutter, or None for single-column pages.

    On a two-column page most line pieces sit fully on one side of the gutter; only full-width lines cross it.
    """
    chars = [c for c in page.chars if c["text"].strip() and c["size"] >= body_size * 0.8]
    if len(chars) < 150:
        return None
    pieces = [(min(c["x0"] for c in ln), max(c["x1"] for c in ln)) for ln in _group_lines(chars) if len(ln) >= 3]
    w = page.width
    best = None
    for i in range(30, 71):
        x = w * i / 100
        left = sum(1 for a, b in pieces if b <= x)
        right = sum(1 for a, b in pieces if a >= x)
        cross = len(pieces) - left - right
        key = (cross, abs(x - w / 2))
        if best is None or key < best[0]:
            best = (key, x, left, right, cross)
    _, x, left, right, cross = best
    if left >= 3 and right >= 3 and cross <= 0.35 * len(pieces):
        return x
    return None


def _inside(c, bbox, pad=1.0):
    x0, top, x1, bottom = bbox
    return x0 - pad <= (c["x0"] + c["x1"]) / 2 <= x1 + pad and top - pad <= (c["top"] + c["bottom"]) / 2 <= bottom + pad


def ingest_pdf(pdf_path: Path) -> dict:
    """Return the source, body font size and each page's layout and blocks."""
    pdf_path = Path(pdf_path)
    result = {
        "source": {"pdf": pdf_path.name, "sha256": sha256_file(pdf_path)},
        "pages": [],
        "warnings": [],
    }
    with pdfplumber.open(pdf_path) as pdf:
        body = _body_font_size(pdf)
        result["body_font_size"] = body
        result["source"]["page_count"] = len(pdf.pages)
        for pno, page in enumerate(pdf.pages, 1):
            page = page.dedupe_chars(tolerance=1)
            tables = []
            try:
                for t_index, t in enumerate(page.find_tables()):
                    rows = [[(cell or "").strip() for cell in row] for row in t.extract()]
                    if len(rows) >= 2 and max(len(r) for r in rows) >= 2:
                        tables.append({"bbox": t.bbox, "rows": rows, "index": t_index})
            except Exception as exc:
                result["warnings"].append(f"page {pno}: table detection failed ({type(exc).__name__})")
            chars = [c for c in page.chars if not any(_inside(c, t["bbox"]) for t in tables)]
            chars = [dict(c, text=unicodedata.normalize("NFC", c.get("text", ""))) for c in chars]

            gutter = _find_gutter(page, body)
            raw_lines = _group_lines(chars)
            records = []
            for line in raw_lines:
                if gutter is not None:
                    x0 = min(c["x0"] for c in line)
                    x1 = max(c["x1"] for c in line)
                    if x0 < gutter - 2 and x1 > gutter + 2:
                        records.append(("span", line))
                    else:
                        records.append(("left" if (x0 + x1) / 2 < gutter else "right", line))
                else:
                    records.append(("single", line))
            records.sort(key=lambda r: min(c["top"] for c in r[1]))
            ordered, pending = [], {"left": [], "right": []}

            def flush():
                ordered.extend(pending["left"])
                ordered.extend(pending["right"])
                pending["left"], pending["right"] = [], []

            for flow, line in records:
                if flow in ("left", "right"):
                    pending[flow].append((flow, line))
                else:
                    flush()
                    ordered.append((flow, line))
            flush()

            blocks = []
            for flow, line in ordered:
                text, style = _line_text(line)
                if text:
                    blocks.append({"kind": "line", "text": text, "flow": flow, **style})
            for t in tables:
                pos = next((i for i, b in enumerate(blocks) if b["top"] > t["bbox"][1]), len(blocks))
                blocks.insert(pos, {"kind": "table", "rows": t["rows"], "top": round(t["bbox"][1], 1),
                                    "bbox": [round(v, 1) for v in t["bbox"]], "flow": "table"})
            for i, b in enumerate(blocks):
                b["id"] = f"p{pno}.b{i}"
            result["pages"].append({
                "page": pno,
                "layout": "two_column" if gutter is not None else "single_or_uncertain",
                "width": page.width, "height": page.height,
                "blocks": blocks,
            })
            if not blocks:
                result["warnings"].append(f"page {pno}: no extractable text (scanned page? needs OCR)")
    return result
