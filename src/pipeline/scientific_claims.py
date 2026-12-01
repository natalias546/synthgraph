"""Local claim semantics for contextual prose without invented OWL predicates.

This creates a qualified *candidate* assertion layer, not canonical RDF edges.
Evidence, polarity and provenance are retained. A missing OWL predicate is not
considered an ontology class gap.
"""
from __future__ import annotations

import re

RELATION_RULES = (
    ("analyzed_using", r"\b(?:fitt?ed (?:with|using|to)|analy[sz]ed using|hln (?:fit|analysis))\b"),
    ("characterized_by", r"\b(?:characteri[sz]ed (?:by|using)|measured (?:by|using)|performed using|carried out using)\b"),
    ("has_structure", r"\b(?:has? (?:a |an )?(?:rhombohedral|kagome|crystal|layered) structure|form[s]? a kagome|crystalli[sz]es? in)\b"),
    ("indicates_observation", r"\b(?:shows? (?:the )?presence of|indicates?|demonstrates?|reveals?|confirms?|suggests?)\b"),
    ("reported_value", r"\b(?:value of|found to be|obtained value|estimated to be|measured as)\b"),
    ("depends_on", r"\b(?:decreases? as|increases? (?:with|as)|varies? with|depend[s]? on|as temperature increases)\b"),
    ("produced_by", r"\b(?:grown using|synthesi[sz]ed using|prepared using|produced by)\b"),
    ("derived_from", r"\b(?:extracted from|cleaved from|derived from|prepared from)\b"),
    ("has_impurity", r"\b(?:impurities|presence of (?:ni|nickel) impurity|minor impurity)\b"),
    ("compared_with", r"\b(?:compared (?:to|with)|in comparison to|matches with previously reported)\b"),
    ("attributed_to", r"\b(?:due to|attributed to|may be due to|caused by|contributes to|dominat(?:ed|es) by)\b"),
    ("novelty_claim", r"\b(?:first report|to the best of our knowledge|not yet (?:observed|seen))\b"),
)
NEGATION = re.compile(r"\b(?:not|no|without|neither|absence|not yet)\b", re.I)
HEDGE = re.compile(r"\b(?:may|might|could|possible|potential|probably|suggests?|appears?)\b", re.I)
PRIOR = re.compile(r"\b(?:previous(?:ly)? reported|prior (?:study|work)|literature|other studies)\b", re.I)


def normalize_claim(link: dict, claim_id: str, subject_id=None, object_id=None) -> dict:
    phrase = str(link.get("relation_phrase") or "")
    scope = str(link.get("scope") or "")
    evidence = link.get("evidence") or []
    quotes = " ".join(str(e.get("quote") or "") for e in evidence)
    full = " ".join((phrase, scope, quotes))
    candidates = [name for name, pattern in RELATION_RULES if re.search(pattern, phrase, re.I)]
    # Prose as a relation label is common: inspect source quote only if no
    # direct semantic trigger was available in the purported relation.
    if not candidates:
        candidates = [name for name, pattern in RELATION_RULES if re.search(pattern, full, re.I)]
    label = candidates[0] if len(set(candidates)) == 1 else "unclassified_relation"
    polarity = "negated" if NEGATION.search(full) else "hypothetical" if HEDGE.search(full) else "affirmed"
    origin = "cited_prior_work" if PRIOR.search(full) else "current_paper_or_unspecified"
    if label == "novelty_claim":
        claim_type = "literature_novelty"
    elif label in {"attributed_to", "indicates_observation"} or polarity == "hypothetical":
        claim_type = "scientific_interpretation"
    elif label in {"analyzed_using", "characterized_by", "produced_by", "derived_from"}:
        claim_type = "methodological_statement"
    elif label == "reported_value":
        claim_type = "reported_observation"
    else:
        claim_type = "scientific_statement"
    return {
        "id": claim_id, "subject_text": link.get("subject_text"),
        "object_text": link.get("object_text"), "relation_phrase": phrase,
        "subject_id": subject_id, "object_id": object_id,
        "semantic_relation": label, "semantic_relation_candidates": sorted(set(candidates)),
        "assertion_type": claim_type, "polarity": polarity, "origin": origin,
        "scope": scope, "evidence": evidence, "confidence": link.get("probability"),
        "ontology_predicate_iri": None, "graph_tier": "candidate",
        "reason": "Evidence-grounded claim; no compatible active OWL predicate and endpoints confirmed",
    }


def from_non_application(raw: dict) -> dict:
    name = str(raw.get("source_text") or "")
    fake = {"relation_phrase": name, "subject_text": name, "object_text": "",
            "evidence": raw.get("evidence", []), "probability": raw.get("confidence", 0)}
    claim = normalize_claim(fake, raw.get("id", "APP_CLAIM"))
    claim["source_record_type"] = raw.get("source_record_type", "application")
    claim["reason"] = raw.get("normalization_reason", "Non-application scientific statement")
    claim["original_application_status"] = raw.get("original_application_status")
    return claim
