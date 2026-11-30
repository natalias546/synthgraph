"""Single paper-local fact store linking deterministic, LLM and evidence records.

Canonical graph eligibility is unchanged: only pre-existing auto_accepted
validated items are eligible. Source assertions are candidate-only, even if an
algorithm extracted them without an LLM. No API or ontology mutation occurs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import re

VERSION = '1.0'


def _norm(text):
    return re.sub(r'\s+', ' ', str(text or '')).strip().casefold()


def _item_identity(kind, data):
    if kind == 'material':
        return {'subject': data.get('id'), 'predicate': 'has_formula',
                'object': data.get('formula') or data.get('name')}
    if kind == 'sample':
        return {'subject': data.get('id'), 'predicate': 'specimen_of_material',
                'object': data.get('material_ids') or None}
    if kind == 'measurement':
        return {'subject': (data.get('sample_ids') or data.get('material_ids') or [None])[0],
                'predicate': data.get('property_name_in_text') or data.get('property_term'),
                'object': {'value': data.get('value'), 'value_text': data.get('value_text'),
                           'unit': data.get('unit'), 'conditions': data.get('conditions', [])}}
    if kind == 'relation':
        return {'subject': data.get('subject_id'), 'predicate': data.get('predicate'),
                'object': data.get('object_id')}
    if kind in ('context_relation_candidate', 'qualified_claim'):
        return {'subject': data.get('subject_id') or data.get('subject_text'),
                'predicate': data.get('semantic_relation') or data.get('relation_phrase'),
                'object': data.get('object_id') or data.get('object_text')}
    if kind == 'process_step':
        return {'subject': data.get('id'), 'predicate': 'process_named',
                'object': data.get('name_in_text')}
    return {'subject': data.get('id'), 'predicate': kind,
            'object': data.get('name') or data.get('name_in_text') or data.get('name_in_paper')}


def _method(data, kind):
    extracted = data.get('extraction_method') or data.get('reconciliation_method')
    if extracted in ('llm_context_only', 'llm_targeted_ambiguity') or str(extracted).startswith('llm_'):
        return 'llm', extracted
    if data.get('source_ambiguity_id') or extracted == 'typed_exact_source_anchors':
        return 'hybrid', extracted or 'typed_exact_source_anchors'
    if extracted and extracted not in ('not_recorded',):
        return 'algorithmic', extracted
    return 'unrecorded', 'not_recorded'


def _anchors(item):
    return [{k: a.get(k) for k in ('paragraph_id', 'page', 'quote', 'anchor',
                                   'literal_match', 'evidence_sentence_ids',
                                   'span_start', 'span_end') if k in a}
            for a in item.get('evidence_anchors', [])]


def _fields(data, evidence, method):
    # Each preserved source field has an explicit, queryable evidence mapping.
    # A field may still be inferred from a combined source; do not claim that
    # it has a more precise span than is actually available.
    excluded = {'evidence', 'review_status'}
    return {name: {'method': method, 'evidence_sentence_ids': sorted({sid
                     for a in evidence for sid in a.get('evidence_sentence_ids', [])}),
                   'evidence_paragraph_ids': sorted({a['paragraph_id'] for a in evidence
                                                   if a.get('paragraph_id')}),
                   'granularity': 'record_level_evidence_not_independently_verified'}
            for name, value in data.items() if name not in excluded and value is not None}


def build_unified_fact_store(paper_id: str, resolved: dict, *, registry=None,
                             structure=None, context_output=None,
                             approved_evidence_ids=None) -> dict:
    """Build a single fact list, including otherwise-unmapped source claims.

    A source clause matching an already validated fact's evidence and semantic
    kind becomes a provenance link on that fact, not a duplicate assertion.
    Other clauses remain provisional independently searchable facts.
    """
    registry = registry or {}
    structure = structure or {}
    context_output = context_output or {}
    allowed = set(approved_evidence_ids) if approved_evidence_ids is not None else None
    sentence_index = {e['id']: e for e in structure.get('semantic_evidence', [])}
    facts = []
    by_sentence = defaultdict(list)
    for item in resolved.get('items', []):
        kind = item.get('kind', 'unknown')
        d = deepcopy(item.get('data') or {})
        method, detailed = _method(d, kind)
        ev = _anchors(item)
        fid = f"{paper_id}:{kind}:{item.get('id')}"
        identity = _item_identity(kind, d)
        sentence_ids = {sid for a in ev for sid in a.get('evidence_sentence_ids', [])}
        for sid in sentence_ids:
            by_sentence[sid].append(fid)
        ontology_iri = (d.get('ontology_iri') or d.get('matched_iri')
                        or d.get('property_iri') or d.get('ontology_predicate_iri'))
        fact = {
            'fact_id': fid, 'source_record_id': item.get('id'), 'paper_id': paper_id,
            'fact_type': kind, **identity, 'data': d,
            'resolution': {'method': method, 'detail': detailed,
                           'llm_assisted': method in ('llm', 'hybrid'),
                           'ambiguity_id': d.get('source_ambiguity_id'),
                           'llm_call_label': d.get('llm_call_label'),
                           'confidence_uncalibrated': d.get('confidence')},
            'validation': {'evidence_status': (
                 'literal_source_match' if ev and all(a.get('literal_match') is True for a in ev)
                 else 'unverified_or_nonliteral'),
                 'ontology_status': ('mapped' if ontology_iri else
                                     'provisional_or_unresolved'),
                 'ontology_iri': ontology_iri,
                 'graph_status': item.get('status'),
                 'issues': item.get('issues', []),
                 'notes': item.get('notes', []),
                 'verified_semantic_truth': False},
            'provenance': {'evidence': ev, 'source_assertion_ids': [],
                           'source_ambiguity_id': d.get('source_ambiguity_id')},
            'field_provenance': _fields(d, ev, method),
        }
        facts.append(fact)
    by_id = {x['fact_id']: x for x in facts}
    skipped = 0
    source_claims = 0
    covered = 0
    supported_types = {'observation': {'measurement'},
                       'calculation': {'measurement'},
                       'scientific_statement': {'entity', 'material', 'sample', 'process_step', 'parameter'},
                       'comparison': {'comparison'},
                       'interpretation': {'qualified_claim', 'context_relation_candidate'}}
    for a in structure.get('source_assertions', []):
        evidence_ids = [e for e in a.get('evidence_ids', []) if e in sentence_index]
        if not evidence_ids or (allowed is not None and not set(evidence_ids) <= allowed):
            skipped += 1
            continue
        clause = str(a.get('clause') or '').strip()
        if not clause:
            continue
        linked = set().union(*(set(by_sentence.get(e, ())) for e in evidence_ids))
        literal_covers = []
        for fid in linked:
            x = by_id[fid]
            if x['fact_type'] not in supported_types.get(a.get('claim_kind'), set()):
                continue
            if any(clause in str(ev.get('quote') or '') for ev in x['provenance']['evidence']):
                literal_covers.append(fid)
        if literal_covers:
            for fid in literal_covers:
                by_id[fid]['provenance']['source_assertion_ids'].append(a['id'])
            covered += 1
            continue
        anchor_list = []
        for eid in evidence_ids:
            e = sentence_index[eid]
            text = e.get('sentence', '')
            pos = text.find(clause)
            if pos < 0:
                continue
            anchor_list.append({'paragraph_id': e['paragraph_id'], 'page': e.get('page'),
                                'evidence_sentence_ids': [eid], 'quote': clause,
                                'anchor': 'exact', 'literal_match': True,
                                'span_start': e.get('span_start', 0) + pos,
                                'span_end': e.get('span_start', 0) + pos + len(clause)})
        grounded = len(anchor_list) == len(evidence_ids)
        facts.append({
            'fact_id': f"{paper_id}:source_assertion:{a['id']}",
            'source_record_id': a['id'], 'paper_id': paper_id,
            'fact_type': 'source_assertion',
            'subject': None, 'predicate': a.get('claim_kind'), 'object': clause,
            'data': deepcopy(a),
            'resolution': {'method': 'algorithmic', 'detail': 'source_clause_classifier',
                           'llm_assisted': False, 'confidence_uncalibrated': None,
                           'ambiguity_id': None},
            'validation': {'evidence_status': 'literal_source_match' if grounded else 'unverified_or_nonliteral',
                           'ontology_status': 'not_attempted', 'ontology_iri': None,
                           'graph_status': 'candidate_accepted' if grounded else 'needs_review',
                           'issues': [] if grounded else ['source_clause_not_literal'],
                           'notes': ['source candidate; not a canonical ontology assertion'],
                           'verified_semantic_truth': False},
            'provenance': {'evidence': anchor_list, 'source_assertion_ids': [a['id']],
                           'reference_ids': a.get('reference_ids', []),
                           'overlaps_fact_ids': sorted(linked)},
            'field_provenance': _fields(a, anchor_list, 'algorithmic'),
        })
        source_claims += 1
    statuses = Counter(f['validation']['graph_status'] for f in facts)
    methods = Counter(f['resolution']['method'] for f in facts)
    return {
        'version': VERSION, 'paper_id': paper_id, 'facts': facts,
        'ambiguity_decisions': context_output.get('reconciliation_audit', []),
        'unresolved_ambiguities': [{'id': q.get('id'), 'paragraph_id': q.get('paragraph_id'),
                                    'reason': q.get('reason')}
                                   for q in registry.get('ambiguities', [])
                                   if q.get('id') not in {a.get('ambiguity_id') for a in
                                       context_output.get('reconciliation_audit', [])
                                       if a.get('status') in ('context_supported', 'already_represented')}],
        'summary': {'total_facts': len(facts), 'by_graph_status': dict(statuses),
                    'by_resolution_method': dict(methods),
                    'additional_source_claims': source_claims,
                    'source_assertions_linked_to_validated_items': covered,
                    'source_assertions_excluded_or_not_selected': skipped,
                    'ontology_mutation': False, 'llm_calls_in_builder': 0},
        'canonical_fact_ids': [f['fact_id'] for f in facts
                               if f['fact_type'] != 'source_assertion'
                               and f['validation']['graph_status'] == 'auto_accepted'],
        'candidate_fact_ids': [f['fact_id'] for f in facts
                               if f['validation']['graph_status'] != 'auto_accepted'
                               or f['fact_type'] == 'source_assertion'],
    }
