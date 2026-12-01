"""Join source-grounded LLM context assessments to deterministic preflight ambiguities.

This is a *pure* reconciliation layer: it does not assign ontology classes,
produce OWL IRIs, or modify the preflight registry or original LLM response.
An unrecognized, off-source, or incompatible assessment always abstains.
"""
from __future__ import annotations

from copy import deepcopy
from collections import defaultdict

from ..ontology_resolver.resolver import normalize
from .io_utils import sha256_json

KINDS = frozenset({
    'term_sense', 'entity_coreference', 'specimen_link', 'quantity_role',
    'relation_scope', 'claim_origin', 'no_supported_mapping', 'abstain',
})


def _anchors(assess, evidence_by_id, paragraph_by_id):
    """Every evidence quote must be a literal span of its asserted source paragraph."""
    anchors = []
    for ev in assess.get('evidence', []):
        pid, quote = ev.get('paragraph_id'), ev.get('quote')
        if not pid or not quote or quote not in paragraph_by_id.get(pid, ''):
            return []
        anchors.append({'paragraph_id': pid, 'quote': quote})
    return anchors


def _term(term_id, terms, paragraph_ids, quotes):
    row = terms.get(term_id)
    if not row or row.get('paragraph_id') not in paragraph_ids:
        return None
    surface = [normalize(s) for s in row.get('surface_terms', ()) if s]
    if not surface or not any(any(s in normalize(q) for s in surface) for q in quotes):
        return None
    return row


def reconcile_context(registry: dict, context_output: dict, structure: dict) -> dict:
    """Create new candidate links and a decision audit, leaving originals unchanged.

    A source-supported ``relation_scope`` assessment needs *two distinct valid*
    source-term IDs and a source-language relation phrase. A speculative
    interpretation or high model score is never enough to create a link.
    Other typed assessments are useful semantic metadata but never silently
    rewrite specimen, quantity, or class assignments.
    """
    out = deepcopy(context_output)
    ambiguity = {a['id']: a for a in registry.get('ambiguities', []) if a.get('id')}
    terms = {t['id']: t for t in registry.get('ontology_term_candidates', []) if t.get('id')}
    paragraphs = {p['id']: p.get('text', '') for p in structure.get('paragraphs', [])}
    evidence = {e['id']: e for e in structure.get('semantic_evidence', [])}
    audit, proposed = [], []
    existing = {
        (normalize(l.get('subject_text')), normalize(l.get('relation_phrase')),
         normalize(l.get('object_text')), tuple(sorted(e.get('paragraph_id') for e in l.get('evidence', []))))
        for l in out.get('context_links', [])
    }
    for a in out.get('context_assessments', []):
        ambiguity_id = a.get('ambiguity_id')
        original = ambiguity.get(ambiguity_id)
        kind = a.get('decision_kind') or 'abstain'
        anchors = _anchors(a, evidence, paragraphs)
        reasons = []
        if original is None:
            reasons.append('unknown_ambiguity_id')
        if kind not in KINDS:
            reasons.append('invalid_decision_kind')
        if not anchors:
            reasons.append('missing_exact_source_anchor')
        if original is not None and anchors:
            allowed_pid = original.get('paragraph_id')
            if not any(e['paragraph_id'] == allowed_pid for e in anchors):
                reasons.append('off_source_assessment')
            if original.get('evidence_id') not in evidence:
                reasons.append('unknown_source_evidence')
        if a.get('still_ambiguous', True):
            reasons.append('still_ambiguous')
        if kind in ('no_supported_mapping', 'abstain'):
            reasons.append('intentional_abstention')
        status = 'context_supported' if not reasons else 'abstained'
        created = None
        if status == 'context_supported' and kind == 'relation_scope':
            sid, oid = a.get('subject_term_id'), a.get('object_term_id')
            term_paragraph = {x['paragraph_id'] for x in anchors}
            quotes = [x['quote'] for x in anchors]
            s = _term(sid, terms, term_paragraph, quotes)
            o = _term(oid, terms, term_paragraph, quotes)
            phrase = str(a.get('relation_phrase') or '').strip()
            if not s or not o or sid == oid or not phrase or len(phrase) > 120:
                status = 'abstained'
                reasons.append('missing_or_unanchored_relation_terms')
            else:
                subject = s['surface_terms'][0]
                object_ = o['surface_terms'][0]
                key = (normalize(subject), normalize(phrase), normalize(object_),
                       tuple(sorted(x['paragraph_id'] for x in anchors)))
                if key not in existing:
                    created = {'subject_text': subject, 'relation_phrase': phrase,
                               'object_text': object_, 'subject_term_id': sid,
                               'object_term_id': oid, 'scope': a.get('scope') or '',
                               'evidence': anchors, 'probability': a.get('probability', 0),
                               'source_ambiguity_id': ambiguity_id,
                               'llm_call_label': a.get('llm_call_label'),
                               'reconciliation_method': 'typed_exact_source_anchors',
                               'resolution_status': 'awaiting_ontology_resolver'}
                    proposed.append(created)
                    existing.add(key)
                else:
                    status = 'already_represented'
        entry = {'ambiguity_id': ambiguity_id, 'decision_kind': kind, 'status': status,
                 'reason_codes': sorted(set(reasons)), 'evidence': anchors,
                 'interpretation': a.get('interpretation', ''),
                 'llm_call_label': a.get('llm_call_label'),
                 'source_support_probability_uncalibrated': a.get('probability'),
                 'created_link': bool(created)}
        entry['fingerprint'] = sha256_json(entry)
        audit.append(entry)
    out.setdefault('context_links', []).extend(proposed)
    out['reconciliation_audit'] = audit
    out['reconciliation_summary'] = {
        'assessments': len(audit), 'new_links': len(proposed),
        'abstained': sum(a['status'] == 'abstained' for a in audit),
        'context_supported': sum(a['status'] == 'context_supported' for a in audit),
    }
    return {'extraction': out, 'audit': audit, 'summary': out['reconciliation_summary'],
            'source_fingerprint': sha256_json(structure.get('semantic_evidence', [])),
            'registry_fingerprint': sha256_json(registry)}
