"""Entity resolution.

Within a paper, duplicate measurements (e.g. the same value from the text and a table) are merged.
Across papers, materials are merged by class and normalized name or formula. Samples, steps and
measurements are never merged across papers.
"""
from __future__ import annotations

import copy
import hashlib
import re
import unicodedata

from ..ontology_loader import Profile

MATERIAL_SYNONYMS = {
    "c-si": "crystalline silicon", "crystalline si": "crystalline silicon", "monocrystalline silicon": "crystalline silicon",
    "mono-si": "crystalline silicon", "mc-si": "multicrystalline silicon", "poly-si": "polycrystalline silicon",
    "polysilicon": "polycrystalline silicon", "a-si:h": "hydrogenated amorphous silicon", "a-si": "amorphous silicon",
    "si": "silicon", "sinx": "silicon nitride", "sinx:h": "silicon nitride", "si3n4": "silicon nitride",
    "sio2": "silicon dioxide", "siox": "silicon oxide", "al2o3": "aluminium oxide", "alox": "aluminium oxide",
    "aluminum oxide": "aluminium oxide", "ito": "indium tin oxide",
}


def material_key(name: str, formula: str | None = None) -> str:
    s = unicodedata.normalize("NFKC", (formula or name or "")).strip().casefold()
    s = re.sub(r"\s+", " ", s).replace("–", "-")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"\s*(wafers?|films?|layers?|substrates?|thin films?)$", "", s)
    return MATERIAL_SYNONYMS.get(s, s)


def _value_key(m: dict):
    """Only merge measurements of the same thing under the same conditions.

    Two OTHER properties aren't the same just because they have the same value.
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
    """Merge duplicate measurements in one paper, keeping all evidence."""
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
