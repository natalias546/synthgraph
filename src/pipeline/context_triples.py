"""Deterministic, evidence-first scientific statements (no LLM and no ontology mutation).

Statements are *propositions*, not verified scientific truths. A literal source
sentence is kept intact. Subject and object labels are for human review; their
internal IDs are stable provenance references, not the semantic display.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from copy import deepcopy
from typing import Any

from .scientific_claims import RELATION_RULES, NEGATION, HEDGE, PRIOR
from .scientific_role_parser import relation_analysis
from .scientific_quality import deduplicate_safe_statements, normalize_display

VERSION = "2.0"


def stable_id(*parts: Any) -> str:
    txt = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()[:18]


def pretty(name: str | None) -> str:
    return str(name or "").strip().replace("_", " ")


def _label(kind: str, row: dict) -> str:
    label = str(row.get("name") or row.get("name_in_paper") or row.get("name_in_text")
                or row.get("property_name_in_text") or row.get("formula")
                or row.get("description") or kind).strip()
    if kind == "sample":
        description = str(row.get("description") or "")
        formula = description.split(';', 1)[0].strip()
        if formula and formula.casefold() not in label.casefold() and re.search(r"\d", formula):
            label = f"{formula} {label}"
    return label


def _evidence(eids: list[str], by_eid: dict) -> list[dict]:
    """Evidence items refer to immutable verbatim semantic sentence spans."""
    return [{"evidence_id": eid, "paragraph_id": e.get("paragraph_id"),
             "page": e.get("page"), "full_sentence": e.get("sentence", ""),
             "span_start": e.get("span_start"), "span_end": e.get("span_end")}
            for eid in dict.fromkeys(eids) if (e := by_eid.get(eid))]


def _matching_eids(row: dict, by_eid: dict) -> list[str]:
    ids = list(row.get("evidence_ids") or [])
    if ids:
        return [i for i in ids if i in by_eid]
    result = []
    for a in row.get("evidence", []):
        pid, quote = a.get("paragraph_id"), str(a.get("quote") or "")
        if not quote:
            continue
        for eid, e in by_eid.items():
            if e.get("paragraph_id") == pid and (quote in e.get("sentence", "") or
                                                  e.get("sentence", "") in quote):
                result.append(eid)
    return list(dict.fromkeys(result))


def _semantics(sentence: str, kind: str) -> dict:
    parsed = relation_analysis(sentence, RELATION_RULES)
    candidates = [hit['relation'] for hit in parsed['candidate_relations']]
    relation = candidates[0] if len(set(candidates)) == 1 else "unclassified_relation"
    return {"origin": "cited_prior_work" if PRIOR.search(sentence) else "current_paper_or_unspecified",
            "modality": "negated" if NEGATION.search(sentence) else (
                "qualified" if HEDGE.search(sentence) else "reported"),
            "claim_kind": kind, "predicate_candidates": list(dict.fromkeys(candidates)),
            "semantic_relation": relation, "relation_parsing": parsed}


def _safe_spo(sentence: str, semantics: dict) -> tuple[dict, dict, dict]:
    """Conservative lexical splitting; unresolved endpoints are visibly tentative.

    For source prose lacking unique entities, do not invent a subject or map an
    OWL predicate. The complete sentence remains the authoritative evidence.
    """
    hits = []
    for name, pattern in RELATION_RULES:
        for m in re.finditer(pattern, sentence, re.I):
            hits.append((m.start(), m.end(), name, m.group(0)))
    if len(hits) != 1:
        return ({"id": None, "label": "Unresolved subject", "status": "unresolved"},
                {"semantic_relation": semantics["semantic_relation"], "label": "Unresolved relation",
                 "ontology_iri": None, "status": "unresolved"},
                {"id": None, "label": "Unresolved object", "status": "unresolved"})
    start, end, name, phrase = hits[0]
    left, right = sentence[:start].strip(" ,;:."), sentence[end:].strip(" ,;:.")
    # Clause splitting is NOT an ontology/endpoint assertion; a sentence may
    # mention several entities and require a proper semantic clarification.
    return ({"id": None, "label": left or "Unresolved subject", "status": "lexical_candidate" if left else "unresolved"},
            {"semantic_relation": name, "label": pretty(phrase),
             "ontology_iri": None, "status": "lexical_candidate"},
            {"id": None, "label": right or "Unresolved object", "status": "lexical_candidate" if right else "unresolved"})


def build_preflight_statements(paper_id: str, structure: dict, registry: dict, *,
                               allowed_evidence_ids=None, resolver=None) -> dict:
    """Create readable, provenance-linked statement records from deterministic data.

    Unknown mappings and ambiguous subject/object roles remain provisional. The
    function never triggers an LLM or treats literal quote matching as proof.
    """
    # Build the source-grounded graph FIRST; legacy statement templates are
    # compatibility/review projections of the same extraction evidence.
    from .scientific_semantic_graph import build_scientific_semantic_graph
    semantic_graph = build_scientific_semantic_graph(
        paper_id, structure, registry, resolver, allowed_evidence_ids=allowed_evidence_ids)
    by_eid = {e["id"]: e for e in structure.get("semantic_evidence", [])}
    allowed = set(allowed_evidence_ids) if allowed_evidence_ids is not None else set(by_eid)
    by_eid = {k: v for k, v in by_eid.items() if k in allowed}
    p1, p2 = registry.get("pass1", {}), registry.get("pass2", {})
    rows = []
    for kind, group in (("material", p1.get("materials", [])),
                        ("product", p1.get("products", [])),
                        ("sample", p1.get("samples", [])),
                        ("process_step", p1.get("process_steps", [])),
                        ("measurement", p2.get("measurements", []))):
        for record in group:
            ids = _matching_eids(record, by_eid)
            if not ids:
                continue
            rows.append({"entity_id": record["id"], "kind": kind,
                         "label": _label(kind, record), "source_record": deepcopy(record),
                         "evidence": _evidence(ids, by_eid),
                         "ontology_class_iri": record.get("ontology_iri")})
    ids_to_entity = {e["entity_id"]: e for e in rows}
    statements = []
    seen = set()

    def add(kind, source_record_id, title, subject, predicate, obj, evidence_ids, *,
            qualifiers=None, raw=None, assertion=None, status="candidate_accepted",
            relation_parsing=None):
        ev = _evidence(evidence_ids, by_eid)
        if not ev:
            return
        # Idempotent when new source assertion IDs overlap or a registry record
        # is repeated. The fingerprint contains the source grounding.
        uid = stable_id(kind, source_record_id, tuple(x["evidence_id"] for x in ev))
        if uid in seen:
            return
        seen.add(uid)
        text = " ".join(e["full_sentence"] for e in ev)
        statements.append({
            "statement_id": "ST_" + uid, "display_id": f"Fact {len(statements)+1}",
            "title": title, "human_statement": title,
            "kind": kind, "source_record_id": source_record_id,
            "subject": deepcopy(subject), "predicate": deepcopy(predicate), "object": deepcopy(obj),
            "qualifiers": deepcopy(qualifiers or {}), "source_sentence": text,
            "evidence": ev,
            "assertion": assertion or _semantics(text, kind),
            "relation_parsing": deepcopy(relation_parsing or {}),
            "resolution": {"method": "algorithmic", "llm_assisted": False,
                            "history": [{"stage": "preflight", "decision": "candidate_generated"}]},
            "validation": {"evidence_status": "literal_source_match",
                           "semantic_status": "candidate_not_verified",
                           "ontology_status": "unresolved", "graph_status": status,
                           "issues": [], "verified_semantic_truth": False},
            "source_record": deepcopy(raw or {}),
            "field_provenance": {field: {"method": "algorithmic",
                                         "evidence_ids": [e["evidence_id"] for e in ev],
                                         "granularity": "source_sentence"}
                                 for field in ("subject", "predicate", "object", "qualifiers")},
        })

    for entity in rows:
        kind, d, eid = entity["kind"], entity["source_record"], entity["entity_id"]
        term = entity["label"]
        subj = {"id": eid, "label": term, "kind": kind, "status": "source_grounded"}
        if kind == "material":
            value = d.get("formula") or term
            add(kind, eid, f"Material {term} has chemical formula {value}", subj,
                {"semantic_relation": "has_formula", "label": "has chemical formula",
                 "ontology_iri": None, "status": "candidate"},
                {"id": None, "label": value, "value": value, "kind": "chemical_formula"},
                [e["evidence_id"] for e in entity["evidence"]], raw=d)
        elif kind == "product":
            add(kind, eid, f"Laboratory consumable: {term}", subj,
                {"semantic_relation": "product_mentioned", "label": "mentioned as laboratory product",
                 "ontology_iri": None, "status": "source_grounded"},
                {"id": None, "label": raw_label if (raw_label := (d.get('entity_role') or 'laboratory_consumable')) else 'product',
                 "kind": "usage_role"},
                [e["evidence_id"] for e in entity["evidence"]], raw=d,
                qualifiers={"entity_role": d.get("entity_role"),
                            "model_designation": d.get("model_designation")})
        elif kind == "sample":
            material_ids = d.get("material_ids", [])
            ob = ids_to_entity.get(material_ids[0]) if len(material_ids) == 1 else None
            label = ob["label"] if ob else "Unresolved sample material"
            add(kind, eid, f"{term} consists of {label}", subj,
                {"semantic_relation": "composed_of", "label": "consists of",
                 "ontology_iri": None, "status": "candidate"},
                {"id": ob["entity_id"] if ob else None, "label": label,
                 "kind": "material", "status": "linked" if ob else "unresolved"},
                [e["evidence_id"] for e in entity["evidence"]], raw=d)
        elif kind == "process_step":
            add(kind, eid, f"Experimental process: {term}", subj,
                {"semantic_relation": "process_reported", "label": "reported experimental process",
                 "ontology_iri": None, "status": "candidate"},
                {"id": None, "label": term, "kind": "process_description"},
                [e["evidence_id"] for e in entity["evidence"]],
                qualifiers={"parameters": d.get("parameters", []), "sample_ids": d.get("output_sample_ids", [])}, raw=d)
        elif kind == "measurement":
            prop = str(d.get("property_name_in_text") or term)
            value = d.get("value")
            unit = d.get("unit")
            target = next((ids_to_entity[x] for x in d.get("sample_ids", [])+d.get("material_ids", [])
                           if x in ids_to_entity), None)
            subj = {"id": target["entity_id"] if target else None,
                    "label": target["label"] if target else "Unresolved measured specimen",
                    "kind": target["kind"] if target else "sample", "status": "linked" if target else "unresolved"}
            val_label = (f"{value} {unit or ''}".strip() if value is not None
                         else str(d.get("value_text") or "Unresolved value"))
            add(kind, eid, f"{subj['label']}: {prop} = {val_label}", subj,
                {"semantic_relation": "has_measurement", "label": f"has measured {prop}",
                 "ontology_iri": None, "status": "candidate"},
                {"id": eid, "label": val_label, "kind": "measurement_result",
                 "value": value, "unit": unit},
                [e["evidence_id"] for e in entity["evidence"]],
                qualifiers={"conditions": d.get("conditions", []), "technique": d.get("technique_name_in_text"),
                            "uncertainty": d.get("uncertainty_text"), "data_origin": d.get("data_origin"),
                            "scientific_role": d.get('scientific_role'),
                            "role_assignments": d.get('role_assignments', [])}, raw=d)

    for event in p2.get('measurement_events', []):
        ids = _matching_eids(event, by_eid)
        if not ids:
            continue
        prop = event.get('property_name_in_text') or 'scientific measurement'
        roles = event.get('quantity_roles', [])
        settings = [q for q in roles if q.get('scientific_role',{}).get('role') in
                    ('experimental_condition','process_parameter','mathematical_condition')]
        add('measurement_event', event['id'],
            f"Measurement of {prop}: settings and analysis constraints reported; numerical result not given",
            {'id':event['id'], 'label':f'Measurement event for {prop}', 'kind':'measurement_event'},
            {'semantic_relation':'measurement_event_record', 'label':'records measurement conditions',
             'ontology_iri':None, 'status':'source_grounded'},
            {'id':None,'label':'; '.join(q.get('text','') for q in settings) or 'No direct numeric result',
             'kind':'experimental_settings'}, ids,
            qualifiers={'quantity_roles':roles, 'measured_result':None,
                        'protocols':event.get('protocols', [])}, raw=event)

    for fit in structure.get("fitted_results", []):
        eids = [i for i in fit.get("evidence_ids", []) if i in by_eid]
        if not eids:
            continue
        sym, value = str(fit.get("parameter_symbol") or "parameter"), str(fit.get("value_text") or "unknown")
        model = fit.get("fitted_model_name")
        add("fit_result", fit.get("id"), f"Fitted {sym} = {value}" + (f" using {model}" if model else ""),
            {"id": fit.get("id"), "label": "Fitting result", "kind": "fit_result"},
            {"semantic_relation": "has_fitted_parameter", "label": "has fitted parameter",
             "ontology_iri": None, "status": "candidate"},
            {"id": None, "label": f"{sym} = {value}", "kind": "fitted_parameter", "value": value},
            eids, qualifiers={"model": model, "conditions": fit.get("conditions", []),
                              "uncertainty": fit.get("uncertainty_notation")}, raw=fit)

    for claim in structure.get("source_assertions", []):
        eids = [i for i in claim.get("evidence_ids", []) if i in by_eid]
        if not eids:
            continue
        clause = str(claim.get("clause") or "").strip()
        if not clause or not all(clause in by_eid[i].get("sentence", "") for i in eids):
            # A nonliteral claim cannot be automatically accepted as grounded.
            continue
        sem = _semantics(clause, claim.get("claim_kind", "source_claim"))
        sub, pred, obj = _safe_spo(clause, sem)
        # Exact material mentions can replace vague lexical subjects, but a
        # paragraph mentioning multiple materials is intentionally unresolved.
        if not sub.get('id'):
            materials = [e for e in rows if e['kind'] == 'material' and
                         re.search(r'(?<![A-Za-z0-9])' + re.escape(str(e['source_record'].get('formula') or e['label']))
                                   + r'(?![A-Za-z0-9])', clause)]
            if len(materials) == 1:
                sub = {'id': materials[0]['entity_id'], 'label': materials[0]['label'],
                       'kind': 'material', 'status': 'literal_source_mention'}
        add("source_claim", claim.get("id"), clause, sub, pred, obj, eids,
            qualifiers={"reference_ids": claim.get("reference_ids", []),
                        "epistemic_status": claim.get("epistemic_status")},
            raw=claim, assertion={**sem, "origin": claim.get("claim_origin") or sem["origin"]},
            relation_parsing=sem.get('relation_parsing'))

    # Preflight ambiguity IDs are linked to SOURCE sentences, not invented
    # semantic subject IDs. One question can concern several statements.
    questions = []
    for q in registry.get("context_questions", registry.get("ambiguities", [])):
        ev_id = q.get("evidence_id")
        if ev_id not in by_eid:
            continue
        matching = [s["statement_id"] for s in statements
                    if ev_id in {e["evidence_id"] for e in s["evidence"]}]
        questions.append({**deepcopy(q), "statement_ids": matching,
                          "source_sentence": by_eid[ev_id].get("sentence")})
    statements = deduplicate_safe_statements(statements)
    for statement in statements:
        normalize_display(statement)
    return {"version": VERSION, "paper_id": paper_id, "semantic_graph": semantic_graph, "entities": rows,
            "statements": statements, "ambiguity_queue": questions,
            "summary": {"entities": len(rows), "statements": len(statements),
                        "ambiguity_questions": len(questions),
                        "by_kind": dict(Counter(s["kind"] for s in statements)),
                        "llm_calls": 0, "ontology_mutations": 0}}
