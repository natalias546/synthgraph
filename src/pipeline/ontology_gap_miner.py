"""Local, conservative ontology alignment and repeatable gap clustering.

Never creates a canonical OWL axiom or asserts a fuzzy match as equivalence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from .context_triples import stable_id
from .ontology_semantic_index import OntologySemanticIndex

SEMANTIC_TO_PROFILE = {
    "composed_of": "composed_of", "derived_from": "derived_from",
    "compared_with": "compared_with", "produced_by": "produced_by",
    "intended_for": "intended_for", "depends_on": "influences",
}


# Internal schema roles are not a missing OWL vocabulary.  They are stored as
# qualified statement nodes / literals by the RDF pre-flight writer.
INTERNAL_RELATIONS = {
    "has_formula", "has_measurement", "has_fitted_parameter", "process_reported",
    "measurement_event_record", "product_mentioned",
    "novelty_claim", "indicates_observation", "reported_value",
}


def align_preflight(preflight: dict, resolver) -> dict:
    """Reuse the SAME resolver and ontology profile groups as later stages.

    Physical specimens/formulas are OWL individuals, not newly invented classes.
    Source-only predicates do not acquire semantics from a label resemblance.
    """
    out = deepcopy(preflight)
    index = OntologySemanticIndex(resolver)
    for row in out.get('entities', []):
        # Source RDF and the unified store must share typed record identities.
        # Revalidate any preexisting record class against the active ontology.
        typed_iri = row.get('record_class_iri')
        cls = (index.ontology.classes.get(typed_iri) if index.ontology and typed_iri else None)
        if cls and not cls.deprecated:
            row['ontology_alignment'] = {'iri': typed_iri, 'label': cls.label,
                'status':'typed_existing_owl_record', 'method':'existing_owl_record_identity'}
            row['ontology_class_iri'] = typed_iri
            continue
        kind, term = row.get('kind'), row.get('label', '')
        profile_group = index.group_for(kind)
        # Formula designations name material *individuals*.  A broad existing
        # Material class is safe; an unverified exact material class is not.
        if kind in ('material', 'product'):
            match = index.broad_class('material')
            if match:
                match = {**match, 'entity_semantics': ('commercial_product' if kind == 'product' else 'material_individual'),
                         'formula': row.get('source_record', {}).get('formula')}
        else:
            match = index.exact_class(term, profile_group)
            if not match and kind in ('sample','process_step'):
                match = index.broad_class(profile_group)
        row['ontology_alignment'] = match or {
            'iri': None, 'status': 'unresolved', 'requested_group': profile_group}
        row['ontology_class_iri'] = (match or {}).get('iri')
    types = {e['entity_id']: e for e in out.get('entities', [])}
    for stmt in out.get('statements', []):
        pred = stmt['predicate']
        relation = pred.get('semantic_relation') or 'unclassified_relation'
        rel = SEMANTIC_TO_PROFILE.get(relation, relation)
        spec = resolver.profile.relations.get(rel)
        subj = types.get(stmt.get('subject', {}).get('id'))
        obj = types.get(stmt.get('object', {}).get('id'))
        subj_kind = (subj or {}).get('kind', '')
        obj_kind = (obj or {}).get('kind', '')
        # The record-level alignment path does not reuse legacy sample/property
        # endpoint groups.  It checks the existing property's *actual* OWL
        # domain/range plus the complete class hierarchy, for both endpoints.
        record = stmt.get('typed_record') or {}
        record_spec = index.verify_record_relation(rel,
            (subj or {}).get('record_class_iri'), (obj or {}).get('record_class_iri')) if record else None
        iri = (record_spec or {}).get('property_iri')
        if not iri:
            iri = index.registered_relation(rel, subj_kind, obj_kind) if subj and obj else None
        # A registered predicate with compatible explicitly typed endpoints is
        # necessary, but scientific validation can still reject the edge.
        if iri:
            pred.update({'ontology_iri': iri, 'status': 'mapped',
                         'alignment_method': ('existing_owl_record_and_verified_endpoints' if record_spec else 'registered_relation_and_typed_endpoints')})
            stmt['validation']['ontology_status'] = 'mapped'
        else:
            pred['ontology_iri'] = None
            pred['status'] = 'provisional'
            stmt['validation']['ontology_status'] = 'unresolved'
            if record and record.get('status') == 'constructed_from_existing_source_record':
                reason = 'record_property_owl_domain_range_or_link_incomplete'
            elif relation in INTERNAL_RELATIONS:
                reason = 'internal_statement_role_not_owl_property'
            elif relation == 'unclassified_relation':
                reason = (stmt.get('relation_parsing') or {}).get('parsing_status', 'relation_not_parsed')
            elif not subj or not obj:
                reason = 'untyped_or_missing_subject_or_object'
            elif spec and not spec.ontology_iri:
                reason = 'registered_relation_has_no_owl_property'
            elif spec:
                reason = 'registered_relation_endpoint_type_conflict'
            else:
                reason = 'no_registered_ontology_predicate'
            stmt.setdefault('validation', {})['ontology_gap_reason'] = reason
    out['summary']['ontology_mutations'] = 0
    out['summary']['ontology_alignment_version'] = 'hybrid-2.0'
    return out


def cluster_gaps(preflight: dict, resolver=None) -> dict:
    """Differentiate *missing vocabulary* from parsing / endpoint / schema issues.

    Includes all unresolved diagnostics; `is_ontology_gap=True` is required for
    an entry to be treated as a genuine missing-vocabulary candidate.
    """
    index = OntologySemanticIndex(resolver) if resolver is not None else None
    clusters = defaultdict(list)
    descriptors = {}
    def add(typ, group, term, ref, *, reason, ontology_gap, category, parent=None,
            alternatives=None, action='retain source-grounded candidate'):
        key = (typ, group, str(term).casefold().strip(), reason)
        clusters[key].append(ref)
        descriptors[key] = {'gap_reason': reason, 'is_ontology_gap': bool(ontology_gap),
                            'proposed_ontology_category': category,
                            'proposed_parent_label': (parent or {}).get('parent_label'),
                            'proposed_parent_iri': (parent or {}).get('parent_iri'),
                            'existing_candidates': alternatives or [],
                            'recommended_action': action}
    for e in preflight.get('entities', []):
        if (e.get('ontology_alignment') or {}).get('iri'):
            continue
        kind, name = e.get('kind',''), e.get('label','')
        category = index.group_for(kind) if index else kind
        hint = index.proposed_parent(kind) if index else {'category':category}
        add('class', kind, name,
            {'entity_id': e['entity_id'], 'evidence_ids': [x['evidence_id'] for x in e.get('evidence',[])]},
            reason='no_safe_existing_class', ontology_gap=True, category=category,
            parent=hint,
            alternatives=index.alternatives(name, category) if index else [],
            action='propose a class under existing superclass only if scientifically necessary')
    for st in preflight.get('statements', []):
        if st.get('predicate',{}).get('ontology_iri'):
            continue
        relation = st.get('predicate',{}).get('semantic_relation') or 'unclassified_relation'
        reason = st.get('validation',{}).get('ontology_gap_reason')
        if not reason:
            if relation in INTERNAL_RELATIONS:reason='internal_statement_role_not_owl_property'
            elif relation=='unclassified_relation':reason='relation_not_parsed'
            else:reason='no_registered_ontology_predicate'
        if reason in ('internal_statement_role_not_owl_property', 'record_property_owl_domain_range_or_link_incomplete'):
            typ, category, is_gap, action = ('representation', 'statement_schema', False,
                'serialize with existing evidence/measurement record fields, not a new OWL predicate')
        elif relation == 'unclassified_relation' or reason in ('no_relation_cue','ambiguous_relation_cue','relation_not_parsed'):
            typ, category, is_gap, action = ('relation_parsing','scientific_relation',False,
                'parse grammatical relation and its participants before ontology lookup')
        elif reason in ('untyped_or_missing_subject_or_object','registered_relation_endpoint_type_conflict'):
            typ, category, is_gap, action = ('endpoint','typed_scientific_relation',False,
                'resolve both typed endpoints and role before ontology property alignment')
        else:
            typ, category, is_gap, action = ('predicate','owl_object_or_data_property',True,
                'retrieve registered properties and propose a compatible existing ontology category')
        add(typ, st.get('kind','source_claim'), relation,
            {'statement_id':st['statement_id'], 'evidence_ids':[x['evidence_id'] for x in st.get('evidence',[])]},
            reason=reason, ontology_gap=is_gap, category=category, action=action)
    gaps=[]
    for (typ, group, name, reason), refs in sorted(clusters.items()):
        gap={**{'gap_id':'GAP_'+(stable_id(typ,group,name) if typ in ('class','predicate') else stable_id(typ,group,name,reason)),
                'gap_type':typ, 'group':group, 'source_term':name,
                'occurrences':len(refs), 'references':refs,
                'proposed_status':'provisional_only', 'canonical_ontology_modified':False},
             **descriptors[(typ,group,name,reason)]}
        gaps.append(gap)
    return {'version':'2.0', 'gaps':gaps,
            'summary':{'total_clusters':len(gaps),
                       'genuine_ontology_gaps':sum(g['is_ontology_gap'] for g in gaps),
                       'non_vocabulary_diagnostics':sum(not g['is_ontology_gap'] for g in gaps),
                       'by_type':dict(Counter(g['gap_type'] for g in gaps)),
                       'canonical_ontology_modified':False}}


def resolution_audit(before: dict, after: dict, proposals: dict | None = None) -> dict:
    """Report final residual gaps instead of misleading pre-LLM inventory."""
    remaining = {x['gap_id'] for x in after.get('gaps', [])}
    choices = {x['gap_id']:x for x in (proposals or {}).get('proposals', [])}
    rows=[]
    for item in before.get('gaps',[]):
        proposal = choices.get(item['gap_id'],{})
        resolved=item['gap_id'] not in remaining
        rows.append({**item, 'resolution_status':'resolved' if resolved else 'unresolved',
                     'proposal_status':proposal.get('status'),
                     'proposed_target_iri':proposal.get('target_iri')})
    return {'version':'2.0', 'rows':rows,
            'summary':{'initial_clusters':len(rows), 'resolved_clusters':sum(
                x['resolution_status']=='resolved' for x in rows),
                'remaining_clusters':len(after.get('gaps', [])),
                'remaining_genuine_ontology_gaps':after.get('summary',{}).get('genuine_ontology_gaps',0)}}


def list_missing_ontology(gaps: dict) -> list[dict]:
    """Notebook-ready rows: only actual missing-vocabulary possibilities."""
    return [{k:g.get(k) for k in ('gap_id','gap_type','group','source_term',
               'occurrences','gap_reason','proposed_ontology_category',
               'proposed_parent_label','proposed_parent_iri','existing_candidates',
               'recommended_action','proposed_status')}
            for g in gaps.get('gaps',[]) if g.get('is_ontology_gap', True)]


def write_proposed_vocabulary(gaps: dict, path: Path, proposals: dict | None = None) -> int:
    """Write SKOS candidate records, *not* new OWL classes/properties."""
    from rdflib import Graph, Namespace, Literal, RDF
    from rdflib.namespace import SKOS, DCTERMS
    g = Graph()
    ns = Namespace("https://w3id.org/matsci/proposals/")
    g.bind("proposals", ns)
    g.bind("skos", SKOS)
    for gap in gaps.get("gaps", []):
        if not gap.get('is_ontology_gap', True):
            continue
        node = ns[gap["gap_id"]]
        g.add((node, RDF.type, SKOS.Concept))
        g.add((node, SKOS.prefLabel, Literal(gap["source_term"])))
        g.add((node, SKOS.scopeNote, Literal(
            "Unreviewed extracted vocabulary proposal; not canonical OWL")))
        g.add((node, DCTERMS.type, Literal(gap["gap_type"])))
        g.add((node, ns.proposedOntologyCategory, Literal(gap.get('proposed_ontology_category','unknown'))))
        if gap.get('proposed_parent_iri'):
            g.add((node, ns.proposedParentIRI, Literal(gap['proposed_parent_iri'])))
    if proposals:
        from rdflib import URIRef
        for proposal in proposals.get('proposals', []):
            if proposal.get('status') != 'extension_proposal_unapproved':
                continue
            node = ns[proposal['gap_id']]
            if proposal.get('proposed_label'):
                g.add((node, SKOS.altLabel, Literal(proposal['proposed_label'])))
            if proposal.get('proposed_definition'):
                g.add((node, SKOS.definition, Literal(proposal['proposed_definition'])))
            if proposal.get('proposed_parent_iri'):
                # Store proposed parent as annotation, never an OWL superclass axiom.
                g.add((node, ns.proposedParentIRI, Literal(proposal['proposed_parent_iri'])))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    g.serialize(destination=str(path), format="turtle")
    return len(g)


def aggregate_gaps(extractions_dir: Path, destination: Path) -> dict:
    """Cross-paper gap memory assembled from saved local artifacts, no APIs."""
    import json
    clusters = defaultdict(list)
    for path in sorted(Path(extractions_dir).glob('*/preflight/ontology_gaps.json')):
        record = json.loads(path.read_text(encoding='utf-8'))
        pid = path.parent.parent.name
        for gap in record.get('gaps', []):
            # Cross-paper ontology memory must not learn a lexical parser failure
            # or an internal statement field as if it were a missing OWL axiom.
            if not gap.get('is_ontology_gap', True):
                continue
            key = (gap['gap_type'], gap['group'], gap['source_term'].casefold())
            clusters[key].append({'paper_id': pid, 'gap_id': gap['gap_id'],
                                  'references': gap['references']})
    results = []
    for (kind, group, term), occurrences in sorted(clusters.items()):
        results.append({'gap_id': 'GAP_' + stable_id(kind, group, term),
                        'gap_type': kind, 'group': group, 'source_term': term,
                        'papers': sorted({x['paper_id'] for x in occurrences}),
                        'paper_count': len({x['paper_id'] for x in occurrences}),
                        'provisional_only': True, 'approved_alias': False,
                        'occurrences': occurrences})
    result = {'version': '1.0', 'clusters': results,
              'summary': {'clusters': len(results),
                          'shared_across_papers': sum(x['paper_count'] > 1 for x in results),
                          'model_calls': 0, 'canonical_mutations': 0}}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def suggest_abbreviation_aliases(structure: dict) -> list[dict]:
    """Candidate abbreviations from explicit `long phrase (ABC)` mentions only."""
    import re
    proposals = {}
    pattern = re.compile(r'([A-Za-z][A-Za-z\- ]{7,65})\s*\(([A-Z]{2,6})\)')
    for e in structure.get('semantic_evidence', []):
        sentence = e.get('sentence', '')
        for match in pattern.finditer(sentence):
            phrase, abbreviation = match.group(1).strip(), match.group(2)
            words = phrase.replace('-', ' ').split()
            # Only standard last-N-word initials are safe candidates, and even
            # then they are not automatically approved OWL equivalences.
            initials = ''.join(w[0].upper() for w in words[-len(abbreviation):])
            if initials != abbreviation:
                continue
            key = (abbreviation, ' '.join(words[-len(abbreviation):]))
            proposals.setdefault(key, {'abbreviation': abbreviation,
                                       'expansion': key[1], 'status': 'candidate_not_approved',
                                       'evidence_ids': []})['evidence_ids'].append(e['id'])
    return list(proposals.values())
