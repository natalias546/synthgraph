"""Risk-weighted, deduplicable mapping review priorities (offline)."""
from __future__ import annotations


def rank_mapping(mapping: dict, downstream_impact: int = 0) -> dict:
    status = mapping.get('mapping_status') or 'unmatched'
    ambiguity = len(mapping.get('candidate_iris') or [])
    role = mapping.get('role') or ''
    evidence = mapping.get('evidence_status') or 'uncertain'
    assertion = mapping.get('assertion_status') or ''
    reasons, score = [], 0
    if status in ('unmatched', 'ambiguous', 'incompatible', 'unsupported_evidence', 'abstained'):
        score += 30; reasons.append('unresolved_or_incompatible_mapping')
    if status in ('broad_typed', 'qualified_claim'):
        score += 0  # valid candidate representation, NOT a canonical exact mapping
    if ambiguity > 1 and status != 'qualified_claim':
        score += min(20, 5*ambiguity)
        reasons.append('multiple_plausible_ontology_candidates')
    if evidence == 'unsupported':
        score += 35; reasons.append('source_evidence_unsupported')
    elif evidence == 'uncertain':
        score += 10; reasons.append('source_evidence_not_fully_anchored')
    if 'sample' in role or 'specimen' in role:
        if status in ('unmatched','ambiguous','incompatible'):
            score += 20; reasons.append('sample_identity_impacts_measurements')
    if any(x in role for x in ('relation','claim_origin','provenance')):
        if status not in ('qualified_claim', 'unique_exact') or assertion in ('hypothetical','negated'):
            score += 12; reasons.append('relationship_or_attribution_risk')
    if 'measurement_property' in role and status in ('unmatched', 'incompatible'):
        score += 20; reasons.append('measurement_property_unresolved')
    if downstream_impact:
        score += min(25, 5*downstream_impact)
        reasons.append('dependent_records_affected')
    if mapping.get('validation_status') == 'rejected':
        score += 15; reasons.append('blocking_validation_failure')
    score = min(100, score)
    return {'review_priority_score': score,
            'review_priority': 'high' if score>=60 else 'medium' if score>=30 else 'low',
            'review_priority_reasons': reasons}
