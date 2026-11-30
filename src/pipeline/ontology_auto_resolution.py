"""Evidence-constrained automatic ontology mapping, independent of LLM confidence.

Tier 1: exact active labels or explicitly defined document abbreviations may be
mapped to EXISTING OWL classes. An LLM choice alone, synonym similarity, a shared
parent, and domain/range compatibility do not establish equivalence.
Tier 2: everything else stays source-grounded and provisional.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..ontology_resolver.resolver import normalize
from .io_utils import write_json
from .ontology_semantic_index import OntologySemanticIndex

POLICY_VERSION = "auto-mapping-1.0"


def _group(group: str) -> str:
    return OntologySemanticIndex.group_for(group)


def existing_target(gap: dict, target_iri: str, resolver) -> bool:
    if not target_iri:
        return False
    if gap.get("gap_type") == "class":
        return (_group(gap.get("group", "")), target_iri) in resolver.by_iri
    if gap.get("gap_type") == "predicate":
        return any(x.ontology_iri == target_iri for x in resolver.profile.relations.values())
    return False


def _explicit_expansion(short: str, long: str, sentence: str) -> bool:
    """Require the exact (unambiguous) short/long definition in original evidence."""
    if not re.fullmatch(r"[A-Za-z]{2,8}", short.strip()):
        return False
    words = re.findall(r"[A-Za-z]+", long)
    if not 2 <= len(words) <= 8 or len(long) > 100:
        return False
    initials = "".join(word[0].upper() for word in words)
    if initials != short.upper():
        return False
    left = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in words) + r"\s*\(\s*" + re.escape(short) + r"\s*\)"
    right = r"(?<!\w)" + re.escape(short) + r"\s*\(\s*" + r"\s+".join(re.escape(w) for w in words) + r"\s*\)"
    return bool(re.search(left, sentence, flags=re.I) or re.search(right, sentence, flags=re.I))


def verify_mapping(gap: dict, target_iri: str, resolver, *, evidence_sentences=()) -> dict | None:
    """Return an auditable local proof or abstain; never trust an LLM's score.

    This purposefully does NOT auto-accept predicates from a name match: their
    subject/object referents and assertion meaning require independent checks.
    """
    if not existing_target(gap, target_iri, resolver) or gap.get("gap_type") != "class":
        return None
    group = _group(gap.get("group", ""))
    term = normalize(gap.get("source_term", ""))
    entry = resolver.by_iri[group, target_iri]
    # Unique active class with exactly the same LABEL (not generic synonym).
    matching = [e for e in resolver.entries.get(group, []) if normalize(e.label) == term]
    if term and len({e.iri for e in matching}) == 1 and matching[0].iri == target_iri:
        return {"rule": "unique_existing_class_label", "source_term": gap["source_term"],
                "ontology_fingerprint": resolver.fingerprint, "policy": POLICY_VERSION}
    # Exact explicit expansion in this source document; not an ungrounded guess.
    if len({e.iri for e in resolver.entries.get(group, []) if normalize(e.label) == normalize(entry.label)}) != 1:
        return None
    for sentence in evidence_sentences:
        if _explicit_expansion(gap.get("source_term", ""), entry.label, sentence):
            return {"rule": "explicit_document_abbreviation", "expansion": entry.label,
                    "source_term": gap["source_term"], "supporting_sentence": sentence[:500],
                    "ontology_fingerprint": resolver.fingerprint, "policy": POLICY_VERSION}
    return None


def local_candidate(gap: dict, resolver, *, evidence_sentences=()) -> dict | None:
    """Find only exactly defensible existing mappings; no fuzzy auto-equivalence."""
    if gap.get("gap_type") != "class":
        return None
    group = _group(gap.get("group", ""))
    choices = []
    for entry in resolver.entries.get(group, []):
        if normalize(entry.label) == normalize(gap.get("source_term")):
            choices.append((entry, verify_mapping(gap, entry.iri, resolver,
                                                   evidence_sentences=evidence_sentences)))
        elif (re.fullmatch(r"[A-Za-z]{2,8}", gap.get("source_term", "")) and
              any(re.search(r"\(\s*" + re.escape(gap["source_term"]) + r"\s*\)", s, re.I)
                  for s in evidence_sentences)):
            if any(_explicit_expansion(gap["source_term"], entry.label, s) for s in evidence_sentences):
                choices.append((entry, verify_mapping(gap, entry.iri, resolver,
                                                       evidence_sentences=evidence_sentences)))
    valid = [(e, proof) for e, proof in choices if proof]
    if len({e.iri for e, _ in valid}) != 1:
        return None
    e, proof = valid[0]
    return {"target_iri": e.iri, "target_label": e.label, "verification": proof}


def memory_hit(record: dict, gap: dict, resolver, *, evidence_sentences=()) -> dict | None:
    """Ontology-version and evidence-aware replay of a previously auto-verified mapping."""
    if not record.get("auto_verified") or record.get("ontology_fingerprint") != resolver.fingerprint:
        return None
    if record.get("auto_policy_version") != POLICY_VERSION:
        return None
    target = record.get("target_iri")
    proof = verify_mapping(gap, target, resolver, evidence_sentences=evidence_sentences)
    return {"target_iri": target, "verification": proof} if proof else None


def save_verified_mapping(registry_path: Path, gap: dict, resolved: dict, resolver) -> None:
    """Persist only independently proven mappings; never overwrite manual approvals."""
    import json
    path = Path(registry_path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": "1.0", "mappings": []}
    if not isinstance(data.get("mappings"), list):
        raise ValueError("Invalid ontology registry")
    key = (gap["gap_type"], gap["group"], gap["source_term"].casefold().strip())
    matches = [m for m in data["mappings"] if (m.get("gap_type"), m.get("group"),
                 m.get("source_term", "").casefold().strip()) == key]
    if any(m.get("approved") and not m.get("auto_verified") for m in matches):
        return  # A human-approved mapping has precedence and is never overwritten.
    data["mappings"] = [m for m in data["mappings"] if m not in matches]
    data["mappings"].append({"gap_type": gap["gap_type"], "group": gap["group"],
        "source_term": key[2], "target_iri": resolved["target_iri"],
        "auto_verified": True, "approved": False, "auto_policy_version": POLICY_VERSION,
        "ontology_fingerprint": resolver.fingerprint,
        "verification": resolved["verification"]})
    write_json(path, data)


def remaining_gap_count(gap_report: dict, resolver, structure: dict, registry_path: Path,
                        *, auto_resolve: bool = True) -> int:
    """Count gaps requiring an optional LLM; pure offline read, never mutates registry."""
    import json
    path = Path(registry_path)
    memory = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"mappings": []}
    registered = {(m.get("gap_type"), m.get("group"), m.get("source_term", "").casefold().strip()): m
                  for m in memory.get("mappings", [])}
    sentences = {ev.get("id"): ev.get("sentence", "") for ev in structure.get("semantic_evidence", [])}
    unresolved = 0
    for gap in gap_report.get("gaps", []):
        key = (gap.get("gap_type"), gap.get("group"), gap.get("source_term", "").casefold().strip())
        saved = registered.get(key, {})
        if saved.get("approved") and existing_target(gap, saved.get("target_iri"), resolver):
            continue
        ev = [sentences[eid] for ref in gap.get("references", [])
              for eid in ref.get("evidence_ids", []) if eid in sentences]
        if auto_resolve and (memory_hit(saved, gap, resolver, evidence_sentences=ev) or
                             local_candidate(gap, resolver, evidence_sentences=ev)):
            continue
        unresolved += 1
    return unresolved
