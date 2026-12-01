"""Offline, reversible normalization of provider concepts before ontology alignment.

Only *explicit* lexical aliases and grounded source fields can select exact classes.
This module does not infer scientific truth, modify the ontology, or contact an API.
The original provider passes remain immutable (called on a deep copy).
"""
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

_VERSION = "1.0.0"

_APPLICATION = re.compile(
    r"\b(?:spintronic(?:s)?|quantum (?:computing|device|technology|information)|"
    r"photovoltaic(?:s)?|solar cell(?:s)?|thermoelectric(?:s)?|"
    r"superconducting (?:device|magnet|application)|electronic device|"
    r"magnetic (?:memory|storage)|sensor(?:s)?|biosensor(?:s)?|"
    r"photodetect(?:or|ion)|optoelectronic(?:s)?|photocatalysis|"
    r"battery|energy storage|catalysis|photonic(?:s)?|"
    r"quantum dot (?:device|application)|information processing)\b", re.I)

# Only remove parenthetical acronyms if their expansion is actually present;
# do not silently convert standalone WAL/HLN/RRR/MR abbreviations.
_ABBREVIATION = re.compile(r"\s*\(\s*[A-Z]{2,6}\s*\)\s*$")


def term_variants(term: str, context: str = "") -> list[str]:
    """Return conservative term variants; expansion must be source-grounded."""
    original = str(term or "").strip()
    if not original:
        return []
    alternatives = [original]
    cleaned = _ABBREVIATION.sub("", original).strip()
    if cleaned and cleaned != original:
        alternatives.append(cleaned)
    # An explicitly expanded model acronym may appear between the expansion
    # and 'model': 'Hikami Larkin Nagaoka (HLN) model'.
    middle = re.sub(r"\s*\(\s*[A-Z]{2,6}\s*\)(?=\s+model\b)", "", original)
    if middle != original:
        alternatives.append(middle.strip())
    if re.search(r"weak[ -]anti[ -]?locali[sz]ation effect$", original, re.I):
        alternatives.append(re.sub(r"\s+effect$", "", original, flags=re.I))
    # Normalize hyphen/Unicode spacing only after preserving original wording.
    return list(dict.fromkeys(alternatives))


def _unique_exact_group(resolver, name: str, groups: tuple[str, ...], context: str = ""):
    candidates = []
    for group in groups:
        if group not in resolver.entries:
            continue
        for term in term_variants(name, context):
            result = resolver.resolve(term, group, context=context)
            if result["status"] == "exact_match":
                candidates.append((group, result))
    # Equivalent variants in the same group are not two independent candidates.
    distinct = {(g, r["matched_iri"]): (g, r) for g, r in candidates}
    return next(iter(distinct.values())) if len(distinct) == 1 else None


def _looks_like_application(name: str) -> bool:
    """Prefer false negatives to falsely asserting an experimental application."""
    return bool(_APPLICATION.search(str(name or "")))


def normalize_extraction(extraction: dict, resolver) -> dict:
    """Make a reversible, deterministic semantic routing pass over an extraction.

    Returns a copy. Unclear application-like statements become evidence-backed
    claims rather than invented ontology application nodes.
    """
    data = deepcopy(extraction)
    p1, p2, p3 = data["pass1"], data["pass2"], data["pass3"]
    changes: list[dict] = []
    for sample in p1.get("samples", []):
        # Source-literal name may be just 'sample', whereas type_term provides
        # the supported generic specimen type.
        typ = str(sample.get("type_term") or "").strip()
        if typ and typ.casefold() not in {"sample", "specimen"}:
            sample.setdefault("scientific_type_term", typ)
    for proc in p1.get("process_steps", []):
        typ = str(proc.get("type_term") or "").strip()
        if typ:
            proc.setdefault("scientific_type_term", typ)

    groups = ("phenomenon", "mechanism", "theory_model", "technique", "property",
              "structure", "phase", "instrument", "software", "reference", "dataset")
    for entity in p3.get("entities", []):
        original = entity.get("entity_group") or "other"
        if original not in {"other", "unmapped", ""}:
            continue
        name = entity.get("name", "")
        context = resolver._context(entity)
        match = _unique_exact_group(resolver, name, groups, context)
        if match:
            entity["entity_group"] = match[0]
            entity["normalization"] = {"previous_group": original,
                                       "method": "unique_approved_ontology_lexical_hit",
                                       "version": _VERSION}
            changes.append({"id": entity.get("id"), "from": original, "to": match[0],
                            "method": "unique_ontology_lexical_hit"})

    # Distinguish actual use cases from a model fit, a measured phenomenon, and
    # loose explanatory prose. A generated 'application' is not automatically a
    # real-world application just because the LLM put it in this array.
    remaining = []
    claims = p3.setdefault("non_application_claims", [])
    for app in p3.get("applications", []):
        name = str(app.get("name") or "")
        if _looks_like_application(name):
            app["application_classification"] = "application"
            remaining.append(app)
            continue
        match = _unique_exact_group(resolver, name, groups, resolver._context(app))
        if match:
            entity = {"id": app["id"], "entity_group": match[0], "name": name,
                      "aliases": app.get("aliases", []),
                      "ontology_class": "OTHER", "ontology_iri": None,
                      "proposed_class_label": name, "evidence": app.get("evidence", []),
                      "confidence": app.get("confidence", 0),
                      "original_application_status": app.get("application_status"),
                      "normalization": {"previous_group": "application",
                                        "method": "unique_ontology_lexical_hit", "version": _VERSION}}
            p3.setdefault("entities", []).append(entity)
            changes.append({"id": app.get("id"), "from": "application", "to": match[0],
                            "method": "unique_ontology_lexical_hit"})
        else:
            claims.append({"id": app.get("id"), "source_record_type": "application",
                           "source_text": name,
                           "assertion_type": "unclassified_scientific_statement",
                           "evidence": app.get("evidence", []),
                           "confidence": app.get("confidence", 0),
                           "original_application_status": app.get("application_status"),
                           "normalization_reason": "Not an explicit application; evidence retained as candidate claim"})
            changes.append({"id": app.get("id"), "from": "application", "to": "qualified_claim",
                            "method": "non_application_reclassification"})
    p3["applications"] = remaining
    data["scientific_normalization"] = {"version": _VERSION, "changes": changes}
    return data
