"""Mapping-level dependency snapshots, independent of broad pipeline-stage caches."""
from __future__ import annotations

from .io_utils import sha256_json
from ..ontology_resolver.resolver import normalize


def mapping_id(record_id: str, role: str) -> str:
    return 'MAP_' + sha256_json([record_id, role])[:16]


def record_by_id(resolved: dict, record_id: str):
    for pass_key, group in [('pass1','materials'),('pass1','samples'),('pass1','process_steps'),
                            ('pass2','measurements'),('pass3','entities'),('pass3','applications')]:
        for record in resolved.get(pass_key, {}).get(group, []):
            if record.get('id') == record_id:
                return record
            if group == 'process_steps':
                for param in record.get('parameters', []):
                    if param.get('id') == record_id:
                        return param
    if isinstance(record_id, str) and record_id.startswith('CTXREL'):
        try:
            index = int(record_id[6:]) - 1
            return resolved.get('pass3', {}).get('context_links', [])[index]
        except (ValueError, IndexError, TypeError):
            return None
    for obj in resolved.get('pass3', {}).get('claims', []):
        if obj.get('id') == record_id:
            return obj
    for obj in resolved.get('pass3', {}).get('non_application_claims', []):
        if obj.get('id') == record_id:
            return obj
    for obj in resolved.get('pass3', {}).get('relations', []):
        if obj.get('id') == record_id:
            return obj
    return None


def source_hash(record_id, resolved: dict, structure: dict):
    """Fingerprint only cited source paragraphs, not the entire paper."""
    r = record_by_id(resolved, record_id)
    if r is None:
        return sha256_json([])
    pars = {p['id']: p.get('text','') for p in structure.get('paragraphs', [])}
    references = [(e.get('paragraph_id'), e.get('quote')) for e in r.get('evidence', [])]
    return sha256_json({'id': record_id, 'evidence': references,
                        'source': [(p, pars.get(p)) for p, _ in references]})


def neighborhood_hash(report, resolver):
    """Only matched/possible IRIs and this term's exact hits; unrelated OWL edits do not invalidate."""
    group, term = report.get('group'), report.get('term')
    entries = []
    if group in resolver.entries:
        for entry, match in resolver._hits(group, term):
            entries.append((entry.iri, entry.label, entry.synonyms, match))
    for c in report.get('candidates', []):
        if c.get('iri'):
            entry = resolver.by_iri.get((group, c['iri']))
            if entry:
                entries.append((entry.iri, entry.label, entry.synonyms, 'candidate'))
    iri = report.get('matched_iri')
    matched = resolver.by_iri.get((group, iri))
    if matched:
        entries.append((matched.iri, matched.label, matched.synonyms, 'matched'))
    ontology = getattr(getattr(resolver, 'profile', None), 'ontology', None)
    if ontology is not None:
        for candidate_iri in {report.get('matched_iri')} | {c.get('iri') for c in report.get('candidates', [])}:
            if not candidate_iri:
                continue
            cls = ontology.classes.get(candidate_iri)
            if cls:
                entries.append(('class_neighborhood', cls.iri, tuple(cls.parents),
                                cls.definition, tuple(cls.synonyms), bool(cls.deprecated)))
            for prop in ontology.properties.values():
                if prop.iri == candidate_iri:
                    entries.append(('property_constraints', prop.iri, tuple(prop.domain), tuple(prop.range)))
    return sha256_json(sorted(set(str(x) for x in entries)))


def mapping_dependency(report, resolved, structure, resolver):
    return {
        'source_fingerprint': source_hash(report.get('id'), resolved, structure),
        'ontology_neighborhood_fingerprint': neighborhood_hash(report, resolver),
        'interpretation_fingerprint': sha256_json({
            'id': report.get('id'), 'role': report.get('role'), 'term': report.get('term'),
            'status': report.get('status'), 'candidates': report.get('candidates', []),
            'matched_iri': report.get('matched_iri')}),
    }


def invalidated_mapping_ids(old_manifest: dict, new_manifest: dict) -> list[str]:
    old = {m['mapping_id']: m.get('dependencies') for m in old_manifest.get('mappings', [])}
    new = {m['mapping_id']: m.get('dependencies') for m in new_manifest.get('mappings', [])}
    return sorted(k for k in set(old)|set(new) if old.get(k) != new.get(k))
