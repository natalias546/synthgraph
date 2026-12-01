"""Revalidate authoritative stores immediately before graph packaging/publish.

A reviewed Markdown file is not scientific proof. Publishing is permitted when
all canonical statements still pass the current local validation policy and
unresolved candidates are segregated. No API, database, or ontology changes.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy

from .graph_semantic_validator import validate_statements

READINESS_POLICY_VERSION = 'scientific-publication-v2'


def assess_publication(store: dict) -> dict:
    original = store.get('statements', [])
    rechecked = validate_statements({
        'entities': deepcopy(store.get('entities', [])),
        'statements': deepcopy(original),
        'summary': {},
    })['statements']
    by_id = {x['statement_id']: x for x in rechecked}
    blockers = []
    candidates = []
    duplicates = []
    seen = {}
    for st in original:
        sid = st.get('statement_id', '')
        current = by_id.get(sid, {})
        saved_status = (st.get('validation') or {}).get('graph_status')
        verified_status = (current.get('validation') or {}).get('graph_status')
        tier = (st.get('publication') or {}).get('tier')
        effective = 'canonical' if verified_status == 'auto_accepted' else 'candidate'
        if saved_status == 'auto_accepted' and verified_status != 'auto_accepted':
            blockers.append({'statement_id': sid, 'reason':'canonical_fails_current_scientific_validation',
                             'issues':current.get('validation', {}).get('scientific_role_issues', [])})
        if tier == 'canonical' and verified_status != 'auto_accepted':
            blockers.append({'statement_id': sid, 'reason':'publication_tier_disagrees_with_current_validator'})
        if tier not in (None, 'canonical', 'candidate', 'excluded'):
            blockers.append({'statement_id': sid, 'reason':'unknown_publication_tier'})
        if verified_status != 'auto_accepted':
            candidates.append({'statement_id':sid,
                'reason':'; '.join((current.get('validation') or {}).get('scientific_role_issues') or
                    (current.get('validation') or {}).get('issues', [])) or 'ontology_or_endpoint_unresolved'})
        subj = st.get('subject', {});obj = st.get('object', {})
        if saved_status == 'auto_accepted' and (not subj.get('id') or not obj.get('id')):
            blockers.append({'statement_id':sid,'reason':'canonical_missing_endpoint'})
        # Exact repeated assertion in same epistemic/condition scope indicates
        # a deduplication failure, not evidence of independent validation.
        if subj.get('id') and obj.get('id') and saved_status == 'auto_accepted':
            k=(st.get('kind'), subj['id'], st.get('predicate',{}).get('semantic_relation'),
               obj['id'], repr(st.get('qualifiers') or {}),
               repr(st.get('assertion') or {}))
            if k in seen:
                duplicates.append({'statement_id':sid,'same_as':seen[k]})
            else:
                seen[k]=sid
    if duplicates:
        blockers.append({'reason':'duplicate_canonical_relationships','duplicates':duplicates})
    # A canonical statement cannot exist twice under the same ID.
    ids=[s.get('statement_id') for s in original]
    if len(ids)!=len(set(ids)):
        blockers.append({'reason':'duplicate_statement_identifiers'})
    return {'version':READINESS_POLICY_VERSION,'ready':not blockers,
            'canonical_checked':sum(x.get('validation',{}).get('graph_status')=='auto_accepted' for x in original),
            'candidate_checked':len(candidates),'blockers':blockers,
            'candidate_diagnostics':candidates,
            'policy':'canonical edges must pass source, scientific role, ontology and identity checks; candidates remain separate'}
