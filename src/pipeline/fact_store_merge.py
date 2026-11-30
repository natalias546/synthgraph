"""One readable, provenance-preserving store of algorithmic + LLM-assisted facts.

No provider calls. Provider decisions cannot bypass source/ontology validation.
The public 'statements' are the same records for either resolution route; a
single statement is updated, never copied into an independent LLM graph.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy

from .context_triples import stable_id
from .scientific_quality import normalize_display, deduplicate_safe_statements

VERSION = "2.0"


def _linked_sentence_ids(evidence, index, by_pid):
    matched = set()
    for e in evidence:
        if e.get("evidence_id") in index:
            matched.add(e["evidence_id"])
        for sid in e.get("evidence_sentence_ids") or []:
            if sid in index:
                matched.add(sid)
        if not matched and e.get("paragraph_id"):
            quote = str(e.get("quote") or "")
            for s in by_pid.get(e["paragraph_id"], []):
                if quote and (quote in s["sentence"] or s["sentence"] in quote):
                    matched.add(s["id"])
    return sorted(matched)


def _evidence_for(eids, index):
    return [{"evidence_id": sid, "page": index[sid].get("page"),
             "paragraph_id": index[sid].get("paragraph_id"),
             "full_sentence": index[sid].get("sentence"),
             "span_start": index[sid].get("span_start"),
             "span_end": index[sid].get("span_end")}
            for sid in eids if sid in index]


def _status(fact):
    return fact.get("validation", {}).get("graph_status", "needs_review")


def merge_validated_facts(paper_id: str, preflight: dict, legacy_facts: dict,
                          structure: dict, *, context_output=None, resolved=None) -> dict:
    """Merge source-grounded records and audited LLM clarifications.

    The schema stores all *claims* for inspection, while `validated_statements`
    lists only assertions that passed the configured checks. Any unresolved
    claim stays separate from the canonical Neo4j projection.
    """
    context_output = context_output or {}
    result = deepcopy(preflight)
    index = {e["id"]: e for e in structure.get("semantic_evidence", [])}
    by_pid = defaultdict(list)
    for e in index.values():
        by_pid[e["paragraph_id"]].append(e)
    statements = result["statements"]
    by_record = defaultdict(list)
    by_eid = defaultdict(list)
    for st in statements:
        by_record[st.get("source_record_id")].append(st)
        for ev in st.get("evidence", []):
            by_eid[ev["evidence_id"]].append(st)
    by_stmt = {s["statement_id"]: s for s in statements}
    question_by_id = {q['id']: q for q in preflight.get('ambiguity_queue', [])}
    supported_audits = {a['ambiguity_id'] for a in context_output.get('reconciliation_audit', [])
                        if a.get('status') in ('context_supported', 'already_represented')}

    for fact in legacy_facts.get("facts", []):
        record_id = fact.get("source_record_id")
        kind = fact.get("fact_type")
        ev_ids = _linked_sentence_ids(fact.get("provenance", {}).get("evidence", []), index, by_pid)
        if not ev_ids:
            continue
        # A reconciled, source-anchored LLM relationship is an *amendment* to
        # the preflight statement linked by the original ambiguity question,
        # not a second parallel proposition with a new opaque identifier.
        d = fact.get('data') or {}
        qid = d.get('source_ambiguity_id') or fact.get('resolution', {}).get('ambiguity_id')
        if (kind in ('qualified_claim', 'context_relation_candidate') and
                qid in supported_audits and qid in question_by_id):
            candidate_ids = question_by_id[qid].get('statement_ids', [])
            matches = [by_stmt[sid] for sid in candidate_ids if sid in by_stmt and
                       set(ev_ids) & {e['evidence_id'] for e in by_stmt[sid].get('evidence', [])}]
            # An original sentence-level claim is the safest update target.
            targets = [s for s in matches if s['kind'] == 'source_claim']
            if len(targets) == 1:
                target = targets[0]
                subject = str(d.get('subject_text') or '').strip()
                obj = str(d.get('object_text') or '').strip()
                phrase = str(d.get('relation_phrase') or '').strip()
                if subject and obj and phrase:
                    # Meaning is an audited proposal: never inject a predicate
                    # IRI or create an unvalidated canonical graph edge.
                    target['subject']['label'] = subject
                    target['object']['label'] = obj
                    target['predicate']['label'] = phrase
                    if d.get('semantic_relation'):
                        target['predicate']['semantic_relation'] = d['semantic_relation']
                    target['human_statement'] = f"{subject} {phrase} {obj}"
                    target['resolution']['method'] = 'hybrid'
                    target['resolution']['llm_assisted'] = True
                    target['resolution'].setdefault('history', []).append({
                        'stage': 'llm_context_reconciliation', 'ambiguity_id': qid,
                        'source_record_id': record_id,
                        'decision': 'source_supported_candidate_update'})
                    for field in ('subject','predicate','object'):
                        target.setdefault('field_provenance', {}).setdefault(field, {}).update({
                            'method': 'hybrid', 'llm_decision_id': qid,
                            'evidence_ids': ev_ids})
                    # The claim remains provisional unless independent checks
                    # prove its ontology property and both endpoints.
                    continue
        matches = [s for s in by_record.get(record_id, []) if s.get("kind") == kind]
        # Even if a source assertion is also in legacy facts, there must be at
        # most ONE source proposition with the same grounding/record ID.
        if not matches and kind == "source_assertion":
            matches = [s for s in by_record.get(record_id, []) if s.get("kind") == "source_claim"]
        if not matches:
            d = fact.get("data") or {}
            subj_label = str(d.get("subject_text") or d.get("name") or d.get("name_in_paper")
                             or d.get("property_name_in_text") or d.get("name_in_text")
                             or "Unresolved subject")
            pred_label = str(d.get("semantic_relation") or d.get("relation_phrase") or kind)
            obj_label = str(d.get("object_text") or d.get("value_text") or d.get("formula")
                            or d.get("description") or d.get("name") or "Unresolved object")
            uid = "ST_" + stable_id(kind, record_id, tuple(ev_ids))
            if uid in by_stmt:
                matches = [by_stmt[uid]]
            else:
                ev = _evidence_for(ev_ids, index)
                title = f"{subj_label} — {pred_label.replace('_',' ')} — {obj_label}"
                new = {
                    "statement_id": uid, "display_id": f"Fact {len(statements)+1}",
                    "title": title, "human_statement": title, "kind": kind,
                    "source_record_id": record_id,
                    "subject": {"id": d.get("subject_id") or (record_id if kind in (
                        "material", "sample", "process_step", "measurement", "entity") else None),
                                "label": subj_label, "kind": kind},
                    "predicate": {"semantic_relation": d.get("semantic_relation") or kind,
                                  "label": pred_label.replace('_',' '),
                                  "ontology_iri": d.get("ontology_predicate_iri")},
                    "object": {"id": d.get("object_id"), "label": obj_label,
                               "value": d.get("value"), "unit": d.get("unit")},
                    "qualifiers": {"conditions": d.get("conditions", []),
                                   "uncertainty": d.get("uncertainty_text"),
                                   "polarity": d.get("polarity")},
                    "source_sentence": " ".join(e["full_sentence"] for e in ev),
                    "evidence": ev, "assertion": {
                        "origin": d.get("data_origin") or d.get("origin"),
                        "modality": d.get("polarity") or "reported"},
                    "resolution": {"method": fact["resolution"].get("method", "unrecorded"),
                                   "llm_assisted": fact["resolution"].get("llm_assisted", False),
                                   "history": []},
                    "validation": deepcopy(fact.get("validation") or {}),
                    "source_record": deepcopy(d),
                    "field_provenance": {
                        field: {"method": fact["resolution"].get("method", "unrecorded"),
                                "evidence_ids": list(ev_ids),
                                "granularity": "source_sentence"}
                        for field in ("subject", "predicate", "object", "qualifiers")},
                }
                statements.append(new)
                by_stmt[uid] = new
                matches = [new]
        for s in matches:
            s.setdefault("resolution", {}).setdefault("history", []).append({
                "stage": "post_extraction_validation", "source_record_id": record_id,
                "graph_status": _status(fact),
                "method": fact["resolution"].get("method", "unrecorded")})
            # The post-LLM validated status is authoritative for the *record*,
            # but never assert an unmapped arbitrary semantic relation as OWL.
            s["validation"].setdefault("extraction_validation_status", _status(fact))
            if fact["resolution"].get("llm_assisted"):
                s["resolution"]["llm_assisted"] = True
                s["resolution"]["method"] = "hybrid" if (
                    s["resolution"].get("method") == "algorithmic") else "llm"
            # Preserve actual active ontology IRI if the review resolver supplied one.
            iri = fact.get("validation", {}).get("ontology_iri")
            if iri and not s["predicate"].get("ontology_iri") and s.get("kind") == "relation":
                s["predicate"]["ontology_iri"] = iri

    # Attach only audited LLM resolutions to the *original* preflight statement.
    # No synthetic standalone claims are promoted from unrequested LLM prose.
    audits = context_output.get("reconciliation_audit", [])
    questions = {q["id"]: q for q in preflight.get("ambiguity_queue", [])}
    for decision in audits:
        q = questions.get(decision.get("ambiguity_id"))
        if not q:
            continue
        for sid in q.get("statement_ids", []):
            s = by_stmt.get(sid)
            if not s:
                continue
            status = decision.get("status")
            s["resolution"].setdefault("history", []).append({
                "stage": "llm_clarification", "ambiguity_id": decision.get("ambiguity_id"),
                "status": status, "decision_kind": decision.get("decision_kind"),
                "reason_codes": decision.get("reason_codes", []),
                "llm_call_label": decision.get("llm_call_label")})
            if status in ("context_supported", "already_represented"):
                s["resolution"]["llm_assisted"] = True
                s["resolution"]["method"] = "hybrid"
                s.setdefault('field_provenance', {}).setdefault('predicate', {}).update({
                    'method': 'hybrid', 'llm_decision_id': decision.get('ambiguity_id'),
                    'validation_stage': 'post_llm_evidence_check'})
                # LLM support is *not* proof of OWL mapping, causation, or truth.
            else:
                s["validation"].setdefault("notes", []).append(
                    "LLM abstained or source/semantic checks failed")

    # Idempotent deduplication by source grounding, endpoints and semantic kind.
    # Do not collapse distinct conditions or opposite claims.
    dedup = {}
    for s in statements:
        key = (s.get("kind"), tuple(e["evidence_id"] for e in s.get("evidence", [])),
               s["subject"].get("id"), s["predicate"].get("semantic_relation"),
               s["object"].get("id"), str(s.get("qualifiers", {})))
        if key in dedup:
            old = dedup[key]
            old["resolution"].setdefault("history", []).extend(s["resolution"].get("history", []))
            old.setdefault("duplicate_record_ids", []).append(s.get("source_record_id"))
        else:
            dedup[key] = s
    result["statements"] = deduplicate_safe_statements(list(dedup.values()))
    for item in result["statements"]:
        normalize_display(item)
    # The same deterministic structural and ontology checks are run after the
    # LLM merge. LLM confidence can never bypass these safety checks.
    from .graph_semantic_validator import validate_statements
    result = validate_statements(result)
    result["version"] = VERSION
    result["paper_id"] = paper_id
    statuses = Counter(s["validation"].get("graph_status") for s in result["statements"])
    methods = Counter(s["resolution"].get("method") for s in result["statements"])
    result["validated_statement_ids"] = [s["statement_id"] for s in result["statements"]
        if s["validation"].get("graph_status") == "auto_accepted"]
    result["candidate_statement_ids"] = [s["statement_id"] for s in result["statements"]
        if s["validation"].get("graph_status") != "auto_accepted"]
    result["validation_history"] = deepcopy(audits)
    result["summary"] = {"statements": len(result["statements"]),
                         "entities": len(result.get("entities", [])),
                         "by_graph_status": dict(statuses), "by_resolution_method": dict(methods),
                         "validated": len(result["validated_statement_ids"]),
                         "candidates": len(result["candidate_statement_ids"]),
                         "source_grounded": sum(s["validation"].get("evidence_status") == "literal_source_match"
                                                for s in result["statements"]),
                         "llm_calls_in_merge": 0, "ontology_mutations": 0}
    return result


def unresolved_candidates(store: dict) -> dict:
    return {"paper_id": store["paper_id"], "version": store["version"],
            "statements": [deepcopy(s) for s in store["statements"] if s["statement_id"] in
                           set(store.get("candidate_statement_ids", []))],
            "summary": {"candidates": len(store.get("candidate_statement_ids", []))}}
