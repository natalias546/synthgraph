"""Deterministic review queue ranking; support probabilities are not calibrated."""
from __future__ import annotations


def rank_mapping(mapping: dict, downstream_impact: int = 0) -> dict:
    status = mapping.get('mapping_status') or 'unmatched'
    ambiguity = len(mapping.get('candidate_iris') or [])
    role = mapping.get('role') or ''
    reasons, score = [], 0
    if status in ('unmatched','ambiguous','incompatible','unsupported_evidence','abstained'):
        score += 35
        reasons.append('unresolved_or_incompatible_mapping')
    if ambiguity > 1:
        score += min(20, 5*ambiguity)
        reasons.append('multiple_plausible_ontology_candidates')
    if 'sample' in role or 'specimen' in role:
        score += 20; reasons.append('sample_identity_impacts_measurements')
    if any(x in role for x in ('relation','claim_origin','provenance')):
        score += 15; reasons.append('relationship_or_attribution_risk')
    if downstream_impact:
        score += min(25, 5*downstream_impact)
        reasons.append('dependent_records_affected')
    score = min(100, score)
    return {'review_priority_score': score,
            'review_priority': 'high' if score>=60 else 'medium' if score>=30 else 'low',
            'review_priority_reasons': reasons}
