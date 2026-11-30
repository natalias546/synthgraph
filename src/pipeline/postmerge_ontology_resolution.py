"""One post-merge ontology-resolution attempt for EVERY scientific statement.

Regardless of whether a source record came from a deterministic pass, a hybrid
clarification, or an LLM, it is (re)aligned against the currently active ontology
AFTER all modifications have been merged.  This is intentionally offline and
read-only: an accepted candidate is NOT automatically a canonical assertion.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from ..ontology_resolver.resolver import normalize
from .graph_semantic_validator import validate_statements
from .ontology_gap_llm import apply_approved_registry, propose_gap_mappings
from .ontology_gap_miner import align_preflight, cluster_gaps

POSTMERGE_ONTOLOGY_POLICY = 'universal-semantic-graph-3.0'


def _source_ids(row: dict) -> set[str]:
    return {e.get('evidence_id') for e in row.get('evidence', []) if e.get('evidence_id')}


def _link_unambiguous_endpoints(record: dict) -> None:
    """Link only unique, identical source-grounded entity labels.

    Never fuzzy-match, guess a scientific referent, or link across unrelated
    papers/paragraphs merely because an entity has the same broad noun phrase.
    An existing correct ID stays authoritative; an unsupported LLM-edited ID
    will be dropped rather than retained as if its meaning were unchanged.
    """
    by_id = {e['entity_id']: e for e in record.get('entities', [])}
    by_label: dict[str, list[dict]] = defaultdict(list)
    for entity in by_id.values():
        label = normalize(entity.get('label', ''))
        if label:
            by_label[label].append(entity)
    for statement in record.get('statements', []):
        for part_name in ('subject', 'object'):
            part = statement.get(part_name) or {}
            label = normalize(part.get('label', ''))
            linked = by_id.get(part.get('id'))
            field_method = ((statement.get('field_provenance') or {}).get(part_name) or {}).get('method')
            # If a model changed a lexical label but kept an old ID, the ID
            # cannot silently acquire the model's new semantics.
            if linked and field_method in ('hybrid', 'llm') and label and label != normalize(linked.get('label','')):
                part['id'] = None
                linked = None
                statement.setdefault('resolution',{}).setdefault('history',[]).append({
                    'stage': 'post_merge_entity_linking', 'part': part_name,
                    'decision': 'discard_mismatched_updated_identifier'})
            if linked:
                continue
            if part.get('id') is not None:
                # Legacy facts may use record IDs that do not exist in the
                # post-merge typed entity table.  Do not treat those IDs as
                # resolved; only the same-evidence exact link can repair them.
                statement.setdefault('resolution',{}).setdefault('history',[]).append({
                    'stage': 'post_merge_entity_linking', 'part': part_name,
                    'decision': 'unresolved_legacy_identifier', 'old_id':part['id']})
                part['id'] = None
            if not label or label in ('sample', 'specimen', 'crystal', 'material', 'measurement',
                                       'single crystal', 'fit result', 'fitting result'):
                continue
            candidates = by_label.get(label, [])
            if len(candidates) != 1:
                continue
            candidate = candidates[0]
            # A matched label must co-occur in exactly the source sentence
            # supporting this statement, not just elsewhere in the paper.
            if not (_source_ids(candidate) & _source_ids(statement)):
                continue
            part['id'] = candidate['entity_id']
            part['status'] = 'unique_exact_evidence_link'
            statement.setdefault('resolution', {}).setdefault('history', []).append({
                'stage': 'post_merge_entity_linking', 'part': part_name,
                'decision': 'unique_exact_same_evidence', 'entity_id': candidate['entity_id']})


def _reason(statement: dict, by_id: dict) -> tuple[str, list[str]]:
    val = statement.get('validation') or {}
    pred = statement.get('predicate') or {}
    kind = statement.get('kind', '')
    rel = pred.get('semantic_relation')
    subjects = by_id.get((statement.get('subject') or {}).get('id'))
    objects = by_id.get((statement.get('object') or {}).get('id'))
    blockers = []
    if val.get('evidence_status') != 'literal_source_match':
        blockers.append('source_evidence_not_verified')
    for issue in val.get('scientific_role_issues', []):
        blockers.append('scientific_role:' + issue)
    if not pred.get('ontology_iri'):
        if val.get('ontology_gap_reason'):
            blockers.append(val['ontology_gap_reason'])
        elif rel == 'unclassified_relation':
            blockers.append('scientific_relation_not_parsed')
        else:
            blockers.append('no_verified_ontology_predicate')
    if not subjects:
        blockers.append('unresolved_subject_entity')
    if not objects:
        blockers.append('unresolved_object_entity_or_value')
    if kind == 'source_claim':
        blockers.append('untyped_source_claim_requires_role_verification')
    assertion = statement.get('assertion') or {}
    if assertion.get('modality') not in (None, 'reported', 'affirmed'):
        blockers.append('qualified_or_negated_assertion')
    if assertion.get('origin') in ('cited_prior_work', 'mixed_current_and_cited'):
        blockers.append('not_a_current_study_fact')
    if (statement.get('typed_record') or {}).get('kind') in ('fit','measurement') and not pred.get('ontology_iri'):
        blockers.append('typed_record_needs_existing_owl_property_or_endpoint')
    if val.get('graph_status') == 'auto_accepted':
        return 'canonical_ready', []
    if pred.get('ontology_iri'):
        return 'mapped_but_provisional', list(dict.fromkeys(blockers))
    if val.get('ontology_gap_reason') in ('internal_statement_role_not_owl_property','record_property_owl_domain_range_or_link_incomplete'):
        return 'needs_typed_record_or_data_property', list(dict.fromkeys(blockers))
    if rel == 'unclassified_relation':
        return 'needs_scientific_relation_parsing', list(dict.fromkeys(blockers))
    if not subjects or not objects:
        return 'needs_endpoint_resolution', list(dict.fromkeys(blockers))
    return 'needs_existing_or_new_property', list(dict.fromkeys(blockers))


def resolve_unified_statements(merged: dict, resolver, *, proposals: dict | None = None,
                               registry_path: Path | None = None,
                               structure: dict | None = None,
                               auto_resolve: bool = True) -> dict:
    """Refresh ontology resolution for all algorithmic, hybrid and LLM facts.

    Revalidates mappings against the *active* ontology after the final merge,
    rather than assuming pre-LLM IRI assignments still apply to edited labels.
    A registered relationship must have compatible endpoint types.  Internal
    numeric/measurement schema roles remain typed candidates until a defensible
    property/value representation is supplied.
    """
    out = deepcopy(merged)
    _link_unambiguous_endpoints(out)
    from .typed_record_reconciliation import reconcile_typed_records
    reconcile_typed_records(out, resolver, structure=structure)
    from .scientific_relation_recovery import recover_source_relations
    recover_source_relations(out, resolver)
    out = align_preflight(out, resolver)
    if proposals:
        out = apply_approved_registry(out, proposals, resolver)
    # Reuse registry decisions for gaps CREATED by hybrid/LLM amendments after
    # pre-flight. Offline by construction; this never invokes the model.
    additional = None
    if registry_path is not None and structure is not None:
        additional = propose_gap_mappings(
            cluster_gaps(out, resolver), resolver, structure, registry_path,
            enable_llm=False, auto_resolve=auto_resolve,
            paper_id=out.get('paper_id','_'))
        out = apply_approved_registry(out, additional, resolver)
    combined = {x['gap_id']:x for x in (proposals or {}).get('proposals', [])}
    for prop in (additional or {}).get('proposals', []):
        prev = combined.get(prop['gap_id'], {})
        if prev.get('approved') or prev.get('auto_validated'):
            continue
        combined[prop['gap_id']] = prop
    all_proposals = list(combined.values())
    out['merged_ontology_mapping_proposals'] = {
        'paper_id':out.get('paper_id','_'), 'proposals':all_proposals,
        'summary': {'model_calls': (proposals or {}).get('summary',{}).get('model_calls',0),
                    'automatically_validated':sum(bool(x.get('auto_validated')) for x in all_proposals),
                    'approved_registry_hits':sum(bool(x.get('approved')) for x in all_proposals),
                    'postmerge_local_only': True}}
    out = validate_statements(out)
    # The semantic graph is the common RDF-ready representation for all
    # algorithmic, hybrid and LLM amendments; statements are its audit views.
    from .scientific_semantic_graph import merge_unified_semantic_graph
    merge_unified_semantic_graph(out, structure=structure, resolver=resolver)
    by_id = {e['entity_id']: e for e in out.get('entities', [])}
    by_method, by_outcome = defaultdict(Counter), Counter()
    audit = []
    for st in out.get('statements', []):
        method = (st.get('resolution') or {}).get('method') or 'unknown'
        status, blockers = _reason(st, by_id)
        pred = st.get('predicate') or {}
        attempt = {
            'stage': 'post_merge_ontology_resolution',
            'policy_version': POSTMERGE_ONTOLOGY_POLICY,
            'method': method,
            'attempted': True,
            'status': status,
            'ontology_predicate_iri': pred.get('ontology_iri'),
            'predicate_alignment_method': pred.get('alignment_method'),
            'subject_ontology_class_iri': (by_id.get((st.get('subject') or {}).get('id')) or {}).get('ontology_class_iri'),
            'object_ontology_class_iri': (by_id.get((st.get('object') or {}).get('id')) or {}).get('ontology_class_iri'),
            'blockers': blockers,
        }
        st['ontology_resolution'] = attempt
        st.setdefault('validation', {})['ontology_resolution_attempted'] = True
        st['validation']['ontology_resolution_status'] = status
        st['validation']['ontology_resolution_blockers'] = blockers
        st.setdefault('resolution', {}).setdefault('history', []).append({
            'stage': 'post_merge_ontology_resolution',
            'policy_version': POSTMERGE_ONTOLOGY_POLICY,
            'decision': status,
            'active_resolver_fingerprint': getattr(resolver, 'fingerprint', None)})
        by_method[method][status] += 1
        by_outcome[status] += 1
        audit.append({'statement_id': st['statement_id'],
                      'display_id': st.get('display_id'),
                      'method': method, 'statement': st.get('human_statement'),
                      'kind': st.get('kind'), **attempt})
    out['postmerge_ontology_resolution'] = {
        'version': POSTMERGE_ONTOLOGY_POLICY,
        'ontology_fingerprint': getattr(resolver,'fingerprint',None),
        'all_methods_processed': True,
        'typed_records':out.get('typed_record_reconciliation', {}),
        'relation_recovery':out.get('scientific_relation_recovery', {}),
        'summary': {'attempted': len(audit),
                    'by_resolution_method': {k:dict(v) for k,v in sorted(by_method.items())},
                    'by_outcome': dict(by_outcome),
                    'mapped_predicates': sum(bool((s.get('predicate') or {}).get('ontology_iri')) for s in out.get('statements', [])),
                    'canonical_after_validation': by_outcome['canonical_ready']},
        'statements': audit,
    }
    out.setdefault('summary', {}).update({
        'postmerge_ontology_attempts': len(audit),
        'postmerge_ontology_by_method': {k:dict(v) for k,v in sorted(by_method.items())},
        'postmerge_ontology_mapped_predicates': out['postmerge_ontology_resolution']['summary']['mapped_predicates'],
        'postmerge_ontology_policy': POSTMERGE_ONTOLOGY_POLICY,
        'typed_record_reconciliation':out.get('typed_record_reconciliation', {}),
    })
    return out
