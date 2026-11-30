"""Offline, symmetric structural / evidence / semantic checks for scientific facts."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from .scientific_quality import scientific_assertion_issues


def _record_issues(statement: dict, entities: dict) -> list[str]:
    """Independently verify the typed-record construction before promotion.

    This guards against a cached/LLM-edited record that kept a stale ontology
    IRI after its scientific meaning, entity identity, or numerical value changed.
    """
    record = statement.get('typed_record') or {}
    if not record: return []
    kind = record.get('kind')
    if kind == 'measurement_event':
        return []  # faithful condition-only event; no value assertion to promote
    if kind not in ('fit','measurement','process_output'):
        return ['unknown_typed_record_kind']
    if kind == 'process_output': return []  # Existing structural rules still apply.
    issues = []
    try:
        value = float(record['value'])
        import math
        if not math.isfinite(value): issues.append('nonfinite_record_value')
    except (TypeError, ValueError, KeyError):
        issues.append('missing_parseable_record_value')
    if kind in ('fit','measurement') and not record.get('numeric_value_in_source'):
        issues.append('numeric_value_not_verified_in_original_source')
    required = record.get('required_links') or []
    expected = ('has_fitted_parameter', 'has_reported_value') if kind == 'fit' else ('has_reported_value',)
    names = {x.get('relation') for x in required}
    if any(x not in names for x in expected):
        issues.append('incomplete_typed_record_links')
    for item in required:
        sub = entities.get(item.get('subject_id'))
        obj = entities.get(item.get('object_id'))
        if not sub or not obj or not item.get('predicate_iri'):
            issues.append('unverified_typed_record_link')
        elif not (sub.get('record_class_iri') and obj.get('record_class_iri')):
            issues.append('untyped_record_link_endpoint')
    primary = required[0] if required else {}
    if ((statement.get('subject') or {}).get('id') != primary.get('subject_id') or
        (statement.get('object') or {}).get('id') != primary.get('object_id') or
        (statement.get('predicate') or {}).get('ontology_iri') != primary.get('predicate_iri')):
        issues.append('primary_record_link_mismatch')
    if kind == 'measurement':
        role = ((statement.get('source_record') or {}).get('scientific_role') or {}).get('role')
        if role != 'measured_result':issues.append('measured_role_not_verified')
    if kind == 'fit' and not record.get('symbol'):
        issues.append('missing_fitting_parameter_symbol')
    if not record.get('evidence_ids') or not set(record['evidence_ids']).issubset(
            {x.get('evidence_id') for x in statement.get('evidence', [])}):
        issues.append('typed_record_evidence_mismatch')
    return sorted(set(issues))

def validate_statements(preflight: dict, *, allow_promote: bool = True) -> dict:
    """Check *record* validity, not experimental truth.

    A named, typed and mapped edge may enter canonical graph only if its subject
    and object are source-backed entities, evidence spans are literal, the
    assertion is not hedged/cited, and no blocking issue remains. Bare clause
    splitting, model confidence, or an LLM selection never proves a new edge.
    """
    out = deepcopy(preflight)
    by_id = {e["entity_id"]: e for e in out.get("entities", [])}
    for statement in out.get("statements", []):
        issues = []
        evidence = statement.get("evidence", [])
        if not evidence or any(not e.get("full_sentence") or not e.get("evidence_id")
                               for e in evidence):
            issues.append("missing_source_sentence")
        if statement.get("source_sentence") != " ".join(e["full_sentence"] for e in evidence):
            issues.append("source_sentence_changed")
        if not statement.get("subject", {}).get("label"):
            issues.append("missing_subject_label")
        if not statement.get("predicate", {}).get("semantic_relation"):
            issues.append("missing_predicate")
        if not statement.get("object", {}).get("label"):
            issues.append("missing_object_label")
        predicate = statement.get("predicate", {})
        has_mapping = bool(predicate.get("ontology_iri"))
        subj = by_id.get(statement.get("subject", {}).get("id"))
        obj = by_id.get(statement.get("object", {}).get("id"))
        assertion = statement.get("assertion", {})
        qualified = assertion.get("modality") not in (None, "reported", "affirmed") or (
            assertion.get("origin") in ("cited_prior_work", "mixed_current_and_cited"))
        scientific_issues = scientific_assertion_issues(statement, by_id)
        record_issues = _record_issues(statement, by_id)
        scientific_issues = sorted(set(scientific_issues + record_issues))
        valid_edge = bool(allow_promote and has_mapping and subj and obj and
                          not issues and not scientific_issues and not qualified and
                          statement.get("kind") not in ("source_claim",))
        val = statement.setdefault("validation", {})
        val.update({"evidence_status": "literal_source_match" if not issues else "invalid",
                    "semantic_status": ("scientific_role_conflict" if scientific_issues else
                        "typed_predicate_and_endpoints" if has_mapping and subj and obj
                                       else "candidate_not_verified"),
                    "ontology_status": "mapped" if has_mapping else "unresolved",
                    "graph_status": "auto_accepted" if valid_edge else
                                    "candidate_accepted" if not issues else "needs_review",
                    "issues": sorted(set(val.get("issues", []) + issues + scientific_issues)),
                    "scientific_role_issues": scientific_issues,
                    "scientific_role_validated": not scientific_issues,
                    "verified_semantic_truth": False})
        # Scientific source testimony remains marked as *reported*, not proven.
    out["summary"]["canonical_statements"] = sum(s["validation"]["graph_status"] == "auto_accepted"
                                                    for s in out.get("statements", []))
    out["summary"]["candidate_statements"] = sum(s["validation"]["graph_status"] != "auto_accepted"
                                                    for s in out.get("statements", []))
    return out


def write_preflight_rdf(preflight: dict, path: Path) -> int:
    """RDF statement records with provenance; no unverified domain triples.

    Uses existing OWL object predicate IRIs *only* for fully validated mapped
    edges. Unknown relations are literal candidates and never minted into OWL.
    """
    from rdflib import Graph, Namespace, Literal, URIRef
    from rdflib.namespace import RDF, RDFS, XSD, PROV
    import json
    from urllib.parse import quote

    kg = Namespace("https://w3id.org/matsci/instances/preflight/")
    g = Graph()
    g.bind("pf", kg); g.bind("prov", PROV)
    pid = preflight.get("paper_id", "paper")
    def ref(kind, code):
        return URIRef(str(kg) + quote(str(pid), safe="") + "/" + kind + "/" + quote(str(code), safe=""))
    for e in preflight.get("entities", []):
        node = ref("entity", e["entity_id"])
        g.add((node, RDF.type, kg.ScientificEntity))
        g.add((node, RDFS.label, Literal(e["label"])))
        iri = (e.get("ontology_alignment") or {}).get("iri")
        if iri:
            g.add((node, RDF.type, URIRef(iri)))
    for s in preflight.get("statements", []):
        node = ref("statement", s["statement_id"])
        g.add((node, RDF.type, RDF.Statement))
        g.add((node, RDFS.label, Literal(s["title"])))
        g.add((node, kg.sourceSentence, Literal(s["source_sentence"])))
        g.add((node, kg.semanticRelation, Literal(s["predicate"].get("semantic_relation") or "unmapped")))
        g.add((node, kg.graphStatus, Literal(s["validation"].get("graph_status", "candidate_accepted"))))
        g.add((node, kg.qualifiersJSON, Literal(json.dumps(s.get("qualifiers") or {}, ensure_ascii=False))))
        for role in ("subject", "object"):
            part = s.get(role, {})
            entity = part.get("id")
            if entity:
                g.add((node, kg[role + "Entity"], ref("entity", entity)))
            g.add((node, kg[role + "Label"], Literal(part.get("label", ""))))
        for ev in s.get("evidence", []):
            evid = ref("evidence", ev["evidence_id"])
            g.add((evid, RDF.type, kg.SourceSentence))
            g.add((evid, RDF.value, Literal(ev["full_sentence"])))
            if ev.get("page") is not None:
                g.add((evid, kg.page, Literal(ev["page"])))
            g.add((node, PROV.wasDerivedFrom, evid))
        predicate_iri = s.get("predicate", {}).get("ontology_iri")
        if predicate_iri and s["validation"].get("graph_status") == "auto_accepted":
            su, ob = s["subject"].get("id"), s["object"].get("id")
            if su and ob:
                subj, obj, pred = ref("entity", su), ref("entity", ob), URIRef(predicate_iri)
                g.add((node, RDF.subject, subj));g.add((node, RDF.predicate, pred));g.add((node, RDF.object, obj))
                g.add((subj, pred, obj))
                # The fitting record's value is a SECOND verified record edge.
                # It is not represented by a fabricated OWL predicate or by
                # using a numeric literal as an object-property endpoint.
                for link in (s.get('typed_record') or {}).get('required_links', []):
                    if (link.get('subject_id') and link.get('object_id') and
                        link.get('predicate_iri')):
                        g.add((ref('entity',link['subject_id']),
                               URIRef(link['predicate_iri']),ref('entity',link['object_id'])))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    g.serialize(destination=str(path), format="turtle")
    return len(g)


def optional_shacl_check(rdf_file: Path, shapes_file: Path) -> dict:
    """Use pySHACL if installed. No network access or paid API calls."""
    try:
        from pyshacl import validate
    except ImportError:
        return {"performed": False, "reason": "pyshacl_not_installed",
                "local_semantic_checks_already_performed": True}
    conforms, _results_graph, report = validate(str(rdf_file), shacl_graph=str(shapes_file),
                                                   inference="none", abort_on_first=False)
    return {"performed": True, "conforms": bool(conforms), "report": str(report)[:4000]}
