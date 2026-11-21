"""Local source-grounding/ontology compatibility gate for contextual graph edges.

This is *not* an independent scientific-truth verification procedure.
"""
from __future__ import annotations

import re

RISKY_PREDICATES = frozenset({'influences', 'causes', 'caused_by', 'derived_from',
                              'intended_for', 'compared_with'})
HEDGE = re.compile(r'\b(?:may|might|could|suggest|potential|possibly|probably|hypothes(?:is|ized))\b', re.I)
NEGATION = re.compile(r'\b(?:not|no|without|neither|absence of)\b', re.I)


def assess_context_relation(obj: dict, spec, anchor_results: list[dict]) -> list[str]:
    """Return reasons preventing automatic *source-grounded* acceptance."""
    reasons = []
    if obj.get('extraction_method') != 'resolver_exact_context_phrase':
        return reasons
    if spec is None or not spec.ontology_iri:
        reasons.append('predicate_has_no_active_ontology_iri')
    if not anchor_results or any(
        a.get('anchor') != 'exact' or not a.get('literal_match', True)
        for a in anchor_results
    ):
        reasons.append('relation_lacks_exact_literal_source_anchor')
    if obj.get('polarity') != 'affirmed':
        reasons.append('relation_not_affirmed')
    if obj.get('support_type') != 'direct' or obj.get('bridge_ids'):
        reasons.append('indirect_or_bridged_inference')
    if spec is not None and spec.name in RISKY_PREDICATES:
        reasons.append('high_risk_causal_comparative_or_intent_relation')
    full = ' '.join([str(obj.get('scope') or ''),
                     *(str(x.get('quote') or '') for x in obj.get('evidence', []))])
    if HEDGE.search(full):
        reasons.append('hypothetical_or_hedged_source')
    if NEGATION.search(full):
        reasons.append('negated_or_absence_source')
    if not obj.get('subject_id') or not obj.get('object_id'):
        reasons.append('unresolved_endpoints')
    if obj.get('subject_id') == obj.get('object_id'):
        reasons.append('self_relation')
    return sorted(set(reasons))
