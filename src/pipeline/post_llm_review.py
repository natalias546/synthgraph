"""Independent, human-optional post-LLM mapping manifest and manual override overlay.

The source package and provider outputs are immutable. Only mapping_decisions.json
is human editable; the output manifest is a deterministic derived audit.
"""
from __future__ import annotations

import json
import os
import tempfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from .io_utils import sha256_json, read_json
from .mapping_dependencies import (mapping_id, mapping_dependency, source_hash,
                                    record_by_id, invalidated_mapping_ids)
from .review_priority import rank_mapping
from ..ontology_resolver.resolver import normalize

CLASS_ROLES = {
    'material': ('ontology_class', 'ontology_iri', 'proposed_class_label'),
    'sample': ('ontology_class', 'ontology_iri', 'proposed_class_label'),
    'process': ('ontology_class', 'ontology_iri', 'proposed_class_label'),
    'parameter': ('attribute_class', 'ontology_iri', 'proposed_class_label'),
    'measurement_property': ('property_class', 'property_iri', 'proposed_property_label'),
    'measurement_technique': ('technique_class', 'technique_iri', 'proposed_technique_label'),
    'scientific_entity': ('ontology_class', 'ontology_iri', 'proposed_class_label'),
    'application': ('ontology_class', 'ontology_iri', 'proposed_class_label'),
}


def read_mapping_decisions(path: Path) -> dict:
    p = Path(path)
    return read_json(p) if p.exists() else {'version': 1, 'decisions': []}


def _atomic_save(path: Path, value: dict):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.mapping-', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def set_mapping_override(path: Path, manifest_item: dict, selected_iri: str,
                         resolver, *, note: str = '') -> dict:
    """Explicit reviewer action. Reject unsupported IRIs, wrong groups and stale inputs.

    Do not call this from a pipeline stage. Caller must display the original
    evidence and choose an active IRI; selection is never inferred by an LLM.
    """
    role = manifest_item.get('role')
    group = manifest_item.get('group')
    if role not in CLASS_ROLES or (group, selected_iri) not in resolver.by_iri:
        raise ValueError('Override must select an existing active OWL class in the correct ontology group')
    if not manifest_item.get('source_fingerprint'):
        raise ValueError('Review item has no source dependency fingerprint')
    decisions = read_mapping_decisions(path)
    old = [d for d in decisions.get('decisions', []) if d.get('mapping_id') != manifest_item['mapping_id']]
    old.append({'mapping_id': manifest_item['mapping_id'], 'record_id': manifest_item['record_id'],
                'role': role, 'group': group, 'selected_iri': selected_iri,
                'source_fingerprint': manifest_item['source_fingerprint'],
                'review_status': 'reviewed', 'note': note,
                'updated_at': datetime.now(timezone.utc).isoformat()})
    result = {'version': 1, 'decisions': sorted(old, key=lambda d: d['mapping_id'])}
    p = Path(path)
    if p.exists():
        import shutil
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        shutil.copyfile(p, p.with_name(p.stem + '.backup_' + stamp + p.suffix))
    _atomic_save(p, result)
    return result


def apply_mapping_overrides(resolved: dict, decisions: dict, resolver, structure: dict) -> dict:
    """Apply only source-current active-class overrides to a *copy* of resolved data."""
    result = deepcopy(resolved)
    by_report = {(r.get('id'), r.get('role')): r for r in result.get('ontology_resolution', [])}
    applied, skipped = [], []
    for d in decisions.get('decisions', []):
        record_id, role = d.get('record_id'), d.get('role')
        report = by_report.get((record_id, role))
        obj = record_by_id(result, record_id)
        active = resolver.by_iri.get((d.get('group'), d.get('selected_iri')))
        if not report or role not in CLASS_ROLES or obj is None or active is None:
            skipped.append({'mapping_id': d.get('mapping_id'), 'reason': 'missing_report_record_or_active_iri'})
            continue
        if d.get('mapping_id') != mapping_id(record_id, role):
            skipped.append({'mapping_id': d.get('mapping_id'), 'reason': 'mapping_identity_mismatch'})
            continue
        if report.get('group') != d.get('group') or d.get('review_status') != 'reviewed':
            skipped.append({'mapping_id': d['mapping_id'], 'reason': 'group_or_review_status_mismatch'})
            continue
        if d.get('source_fingerprint') != source_hash(record_id, result, structure):
            skipped.append({'mapping_id': d['mapping_id'], 'reason': 'stale_source_evidence'})
            continue
        field, iri_field, proposed = CLASS_ROLES[role]
        obj[field] = active.label
        obj[iri_field] = active.iri
        obj[proposed] = None
        report.update({'matched_label': active.label, 'matched_iri': active.iri,
                       'status': 'reviewed_override', 'method': 'human_override',
                       'requires_review': False, 'reason': 'Active class selected by reviewer'})
        applied.append(d['mapping_id'])
    result['mapping_override_audit'] = {'applied': applied, 'skipped': skipped}
    return result


def build_post_llm_manifest(validated: dict, resolved: dict, structure: dict, resolver,
                            decisions: dict | None = None, old_manifest: dict | None = None) -> dict:
    """Read-only machine mapping audit, with stable IDs and per-mapping dependencies."""
    decisions_by_id = {d['mapping_id']: d for d in (decisions or {}).get('decisions', [])}
    validation_by_id = {item.get('id'): item for item in validated.get('items', [])}
    mappings = []
    for report in resolved.get('ontology_resolution', []):
        record_id, role = report.get('id'), report.get('role')
        if not record_id or not role:
            continue
        mid = mapping_id(record_id, role)
        validation = validation_by_id.get(record_id, {})
        status = report.get('status')
        if status in ('exact_match','reviewed_override'):
            mapping_status = 'unique_exact' if status == 'exact_match' else 'reviewed_override'
        elif status in ('broad_instance_type', 'typed_instance', 'existing_instance_type'):
            mapping_status = 'broad_typed'
        elif status == 'qualified_claim':
            mapping_status = 'qualified_claim'
        elif status == 'qualified_mention':
            mapping_status = 'untyped_mention'
        elif status == 'ambiguous':
            mapping_status = 'ambiguous'
        elif status == 'context_rejected':
            mapping_status = 'incompatible'
        elif status in ('missing_class','out_of_group','unresolved_term','unknown_group'):
            mapping_status = 'unmatched'
        else:
            mapping_status = 'candidate_only'
        source = source_hash(record_id, resolved, structure)
        decision = decisions_by_id.get(mid)
        reviewed = bool(decision and decision.get('source_fingerprint') == source
                        and decision.get('review_status') == 'reviewed')
        item = {
            'mapping_id': mid, 'record_id': record_id, 'role': role, 'group': report.get('group'),
            'source_term': report.get('term'), 'matched_iri': report.get('matched_iri'),
            'candidate_iris': [c.get('iri') for c in report.get('candidates', []) if c.get('iri')],
            'mapping_status': mapping_status, 'validation_status': validation.get('status'),
            'evidence_status': validation.get('evidence_status', 'uncertain'),
            'alignment_status': validation.get('alignment_status', 'unresolved'),
            'assertion_status': validation.get('assertion_status', 'direct_or_reported'),
            'graph_tier': validation.get('graph_tier', report.get('graph_tier','candidate')),
            'reason': report.get('reason'),
            'review_status': ('reviewed' if reviewed else
                              'not_required' if mapping_status in ('unique_exact','broad_typed','qualified_claim','untyped_mention')
                              else 'not reviewed'),
            'source_fingerprint': source,
            'dependencies': mapping_dependency(report, resolved, structure, resolver),
        }
        item.update(rank_mapping(item))
        mappings.append(item)
    # Review by DISTINCT scientific term / ontology neighborhood, not one row
    # per repeated sentence. The full per-record audit remains in mappings.
    groups = {}
    for row in mappings:
        if row['review_status'] == 'not_required':
            continue
        key = (row['role'], row['group'], normalize(row['source_term']), row['mapping_status'])
        group = groups.setdefault(key, {
            'role': row['role'], 'group': row['group'], 'source_term': row['source_term'],
            'mapping_status': row['mapping_status'], 'mapping_ids': [], 'record_ids': [],
            'review_priority_score': 0, 'review_priority_reasons': [],
        })
        group['mapping_ids'].append(row['mapping_id'])
        group['record_ids'].append(row['record_id'])
        group['review_priority_score'] = max(group['review_priority_score'], row['review_priority_score'])
        group['review_priority_reasons'] = sorted(set(group['review_priority_reasons'] + row['review_priority_reasons']))
    review_clusters = list(groups.values())
    for group in review_clusters:
        score = group['review_priority_score']
        group['review_priority'] = 'high' if score >= 60 else 'medium' if score >= 30 else 'low'
        group['count'] = len(group['mapping_ids'])
    review_clusters.sort(key=lambda x: (-x['review_priority_score'], -x['count'],
                                        x['role'], x['source_term'] or ''))
    mappings.sort(key=lambda m: (-m['review_priority_score'], m['mapping_id']))
    result = {'version': 2, 'resolver_version': resolver.fingerprint,
              'source_version': sha256_json(structure.get('semantic_evidence', [])),
              'mappings': mappings,
              'review_clusters': review_clusters,
              'counts': {'mapping_count': len(mappings),
                         'review_cluster_count': len(review_clusters),
                         'qualified_claim_count': sum(m['mapping_status'] == 'qualified_claim' for m in mappings),
                         'untyped_mention_count': sum(m['mapping_status'] == 'untyped_mention' for m in mappings),
                         'broad_typed_count': sum(m['mapping_status'] == 'broad_typed' for m in mappings),
                         'auto_accepted': sum(i.get('status') == 'auto_accepted' for i in validated.get('items', [])),
                         'unresolved': sum(m['mapping_status'] in ('ambiguous','unmatched','incompatible') for m in mappings)}}
    result['invalidated_mapping_ids'] = invalidated_mapping_ids(old_manifest or {}, result) if old_manifest else []
    return result
