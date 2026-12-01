"""General scientific-role and publication-quality checks.

These guards are deliberately conservative: a scientifically plausible OWL edge
is not a license to publish an unsupported composition or measurement claim.
Every rejected assertion remains reviewable as a candidate.
"""
from __future__ import annotations
import re
from collections import defaultdict
from copy import deepcopy

from .scientific_entity_identity import (chemical_formula, extract_product_mentions,
                                         PRODUCT_CONTEXT, source_context)

_SPECIMEN = re.compile(r'\b(?:single[- ]?crystals?|polycrystallin\w*|samples?|'
                       r'specimens?|flakes?|films?|pellets?|wafers?)\b', re.I)


def scientific_assertion_issues(statement: dict, entities: dict) -> list[str]:
    issues = []
    kind = str(statement.get('kind') or '')
    sem = str((statement.get('predicate') or {}).get('semantic_relation') or '')
    subject = statement.get('subject') or {}
    obj = statement.get('object') or {}
    raw = statement.get('source_record') or {}
    evidence = statement.get('evidence') or []
    source = ' '.join(str(e.get('full_sentence') or '') for e in evidence)
    sub_row = entities.get(subject.get('id')) or {}
    obj_row = entities.get(obj.get('id')) or {}
    if kind == 'material':
        formula = str(raw.get('formula') or raw.get('original_formula_notation') or '')
        if formula and not chemical_formula(formula):
            issues.append('nonchemical_designation_misclassified_as_formula')
    if kind == 'measurement':
        role = (raw.get('scientific_role') or {}).get('role')
        if role and role != 'measured_result':
            issues.append('quantity_not_supported_as_measured_result')
        if not role and raw.get('value') is not None:
            issues.append('measurement_result_role_not_verified')
    if kind == 'measurement_event':
        # No measured numerical result is asserted by a condition-only event.
        if raw.get('measurement_result') is not None:
            issues.append('event_result_requires_separate_measurement_validation')
    if sem == 'composed_of' or kind == 'sample':
        sample = sub_row.get('source_record') or raw
        material = obj_row.get('source_record') or {}
        formula = str(material.get('formula') or sample.get('description', '').split(';')[0]).strip()
        if subject.get('id') == obj.get('id') and subject.get('id'):
            issues.append('self_composition_assertion')
        if (sub_row and sub_row.get('kind') != 'sample') or (obj_row and obj_row.get('kind') != 'material'):
            issues.append('composition_endpoints_not_sample_and_material')
        if not chemical_formula(formula):
            issues.append('composition_material_not_a_valid_chemical_formula')
        if formula and formula.replace(' ', '') not in source.replace(' ', ''):
            issues.append('composition_formula_not_explicit_in_source_sentence')
        if not _SPECIMEN.search(source):
            issues.append('no_specimen_reference_in_source_sentence')
        if extract_product_mentions(source) and (not chemical_formula(formula) or
                                                 formula.casefold() in source.casefold()):
            issues.append('commercial_consumable_cannot_be_a_specimen_by_proximity')
        if source_context(source) == 'cited_or_prior_work':
            issues.append('specimen_composition_attributed_to_prior_work')
    # A mapped predicate cannot override the unresolved lexical/role diagnostics.
    if (statement.get('relation_parsing') or {}).get('parsing_status') in ('no_relation_cue', 'ambiguous_relation_cue') and \
       kind == 'source_claim':
        issues.append('scientific_relation_not_independently_parsed')
    return sorted(set(issues))


def normalize_display(statement: dict) -> dict:
    """Deterministically enrich a readable title with *recorded* qualifiers.

    Never infer a condition that was not carried by the extraction record.
    """
    s = statement
    raw = s.get('source_record') or {}
    kind = s.get('kind')
    if kind == 'measurement_event':
        event = raw.get('event_interpretation') or {}
        prop = event.get('measured_property') or raw.get('property_name_in_text') or 'scientific property'
        conditions = event.get('experimental_conditions') or []
        protocols = event.get('protocols') or []
        title = f"{str(prop).capitalize()} measurement"
        if conditions:
            title += '; conditions: ' + ', '.join(q.get('text', '') for q in conditions)
        if protocols:
            title += '; protocols: ' + ', '.join(protocols)
        title += '; no numerical result established' if raw.get('measurement_result') is None else ''
        s['title'] = s['human_statement'] = title
        s.setdefault('qualifiers', {}).update({
            'measured_property': prop, 'protocols': protocols,
            'experimental_conditions': conditions,
            'observable_detection': event.get('observable_detection')})
    elif kind in ('fit_result', 'fitted_result'):
        qualifier = s.get('qualifiers') or {}
        conditions = qualifier.get('conditions') or raw.get('conditions') or []
        details = []
        for condition in conditions:
            if isinstance(condition, dict):
                k = str(condition.get('name') or condition.get('type') or 'condition')
                v = str(condition.get('value_text') or condition.get('value') or '')
                if v:
                    details.append(f'{k}={v}')
            elif str(condition).strip():
                details.append(str(condition).strip())
        for field, label in (('temperature_K','temperature'), ('temperature','temperature'),
                             ('magnetic_field','magnetic field')):
            if raw.get(field) is not None and label not in ' '.join(details).lower():
                value = raw[field]
                details.append(f'{label}={value}' + (' K' if field=='temperature_K' else ''))
        material = raw.get('sample_name') or raw.get('material_name') or raw.get('material_formula')
        original = s.get('title') or s.get('human_statement') or ''
        if material and str(material) not in original:
            original += f' for {material}'
        if details and not any(d in original for d in details):
            original += ' under ' + '; '.join(details)
        s['title'] = s['human_statement'] = original
        if details:
            s.setdefault('qualifiers', {})['readable_conditions'] = details
    elif kind == 'measurement':
        conditions = s.get('qualifiers', {}).get('conditions') or raw.get('conditions') or []
        details = []
        for c in conditions:
            if isinstance(c, dict):
                n = str(c.get('name') or c.get('type') or 'condition')
                v = str(c.get('value_text') or c.get('value') or '')
                if v: details.append(f'{n}: {v}')
            elif c:
                details.append(str(c))
        if details:
            title = str(s.get('title') or '')
            if ' under ' not in title:
                s['title'] = s['human_statement'] = title + ' under ' + '; '.join(details)
    return s


def deduplicate_safe_statements(statements: list[dict]) -> list[dict]:
    """Merge only same typed entities, predicate, value and epistemic scope.

    Distinct specimens, temperatures, treatments, origins, and opposing claims
    MUST remain distinct. Merged statements carry all source sentences.
    """
    result, seen = [], {}
    for statement in statements:
        s = deepcopy(statement)
        subject, obj = s.get('subject') or {}, s.get('object') or {}
        assertion = s.get('assertion') or {}
        if not (subject.get('id') and obj.get('id') and s.get('kind') == 'sample'
                and (s.get('predicate') or {}).get('semantic_relation') == 'composed_of'):
            result.append(s); continue
        qualifiers = s.get('qualifiers') or {}
        if any(qualifiers.get(k) for k in ('conditions','temperature','treatment','uncertainty')):
            result.append(s); continue
        key = (s['kind'], subject['id'], obj['id'],
               assertion.get('origin'), assertion.get('modality'))
        existing = seen.get(key)
        if existing is None:
            seen[key] = s
            result.append(s)
            continue
        known = {x.get('evidence_id') for x in existing.get('evidence', [])}
        for ev in s.get('evidence', []):
            if ev.get('evidence_id') not in known:
                existing.setdefault('evidence', []).append(ev)
                known.add(ev.get('evidence_id'))
        existing['source_sentence'] = ' '.join(x.get('full_sentence','') for x in existing['evidence'])
        existing.setdefault('duplicate_record_ids', []).append(s.get('source_record_id'))
        existing.setdefault('resolution', {}).setdefault('history', []).append({
            'stage': 'scientific_identity_deduplication',
            'merged_statement_id': s.get('statement_id'),
            'reason': 'same_specimen_same_material_same_epistemic_scope'})
    return result
