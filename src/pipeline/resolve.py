"""Stage 6 — Entity resolution.

Within a paper: duplicate measurements (e.g. the same value from parsed text and from
a transcribed table) are merged, keeping all evidence.
Across papers: MATERIALS are merged into global nodes by (ontology class, normalized
name/formula). Samples, process steps and measurements are NEVER merged across papers:
they are paper-specific instances. Every original surface form is kept.
"""
from __future__ import annotations

import copy
import hashlib
import re
import unicodedata

from ..ontology_loader import Profile

def material_key(name: str, formula: str | None = None) -> str:
    """Key that decides which materials are the same across papers.

    1. A real formula (checked by pymatgen) becomes its standard reduced form, keeping case:
       Se3Bi2 = Bi2Se3, but Co (cobalt) != CO. Element names known to pymatgen also count
       ("Nickel" = Ni).
    2. Anything else falls back to the cleaned-up, lowercased name or formula text.
    """
    if formula and formula.strip().lower() in ("null", "none", "n/a"):
        formula = None          # a placeholder, not a formula: never merge materials on it
    try:
        from .materials_link import normalize_formula
        checked = normalize_formula(formula, name)
        if checked["status"] == "ok":
            return "formula:" + checked["reduced_formula"]
    except ImportError:            # pymatgen not installed: fall back to text matching
        pass
    s = unicodedata.normalize("NFKC", (formula or name or "")).strip().casefold()
    s = re.sub(r"\s+", " ", s).replace("–", "-")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"\s*(wafers?|films?|layers?|substrates?|thin films?)$", "", s)
    return s


def _value_key(m: dict):
    """Only merge observations of the same quantity under the same conditions.

    Two unresolved properties are *not* the same just because both have class
    OTHER (e.g. RRR and magnetoresistance at the same numeric value).
    """
    v = m.get("value_si") if m.get("value_si") is not None else m.get("value")
    prop = m.get("property_iri") or (
        "unmapped:" + unicodedata.normalize("NFKC", m.get("property_name_in_text") or
                                            m.get("proposed_property_label") or "").casefold().strip()
        if m.get("property_class") == "OTHER" else m.get("property_class")
    )
    conditions = tuple(sorted(
        (str(c.get("name", "")).casefold().strip(), str(c.get("value_text", "")).casefold().strip())
        for c in (m.get("conditions") or []) if isinstance(c, dict)
    ))
    return (tuple(sorted(m.get("sample_ids") or [])), tuple(sorted(m.get("material_ids") or [])),
            prop, None if v is None else round(float(v), 6),
            m.get("value_max"), m.get("unit_si") or m.get("unit"),
            m.get("data_origin"), conditions)


def resolve_paper(validated: dict) -> dict:
    """Merge duplicate measurements within one paper (keeps all evidence and both IDs)."""
    validated = copy.deepcopy(validated)
    kept, seen, merges = [], {}, []
    for it in validated["items"]:
        if it["kind"] == "measurement" and it["status"] != "rejected" and it["data"].get("value") is not None:
            k = _value_key(it["data"])
            if k in seen:
                first = seen[k]
                first["evidence_anchors"] += it["evidence_anchors"]
                first.setdefault("merged_ids", []).append(it["id"])
                merges.append({"kept": first["id"], "merged": it["id"]})
                continue
            seen[k] = it
        kept.append(it)
    return {**validated, "items": kept, "measurement_merges": merges}


def global_material_id(profile: Profile, ontology_class: str, name: str, formula: str | None) -> str:
    iri = profile.iri_for("material", ontology_class) or ontology_class
    key = f"{iri}|{material_key(name, formula)}"
    return "MAT_" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
