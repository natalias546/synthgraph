"""Explicitly opt-in, budgeted second-stage contextual clarification.

Not an ontology label assignment mechanism: all model output is source-language
interpretation and must pass local reconciliation and OWL resolution.
"""
from __future__ import annotations

import json
import math

from .algorithmic_context import AmbiguityAssessment, CONTEXT_SYSTEM
from pydantic import BaseModel, Field


class EscalationOutput(BaseModel):
    assessments: list[AmbiguityAssessment] = Field(default_factory=list)
from .cost import PRICES, CHARS_PER_TOKEN


def plan_semantic_escalation(registry: dict, structure: dict, cfg, unresolved_ids=None) -> dict:
    if not getattr(cfg, 'allow_semantic_escalation', False):
        return {'enabled': False, 'questions': [], 'max_usd': 0.0, 'reason': 'disabled_by_default'}
    sources = {e['id']: e for e in structure.get('semantic_evidence', [])}
    unresolved_ids = set(unresolved_ids) if unresolved_ids is not None else None
    limit = max(0, min(int(getattr(cfg,'semantic_escalation_max_questions',3)), 10))
    if limit == 0:
        return {'enabled': True, 'questions': [], 'max_usd': 0.0,
                'reason': 'zero_question_limit', 'will_call': False}
    priority = {'high': 2, 'medium': 1, 'low': 0}
    # A vague missing OWL class cannot be repaired by fabricating a synonym.
    # Escalate only source-specific relation/attribution ambiguities.
    issues = [a for a in registry.get('ambiguities', [])
              if a.get('issue_kind') in ('assertion_context','relation_context')
              and a.get('evidence_id') in sources
              and (unresolved_ids is None or a.get('id') in unresolved_ids)]
    issues.sort(key=lambda a: (-priority.get(a.get('priority'),0), a.get('id','')))
    unique, seen = [], set()
    for a in issues:
        if a['evidence_id'] in seen:
            continue
        unique.append(a); seen.add(a['evidence_id'])
        if len(unique)>=limit:
            break
    questions = [{'ambiguity_id': a['id'], 'evidence_id': a['evidence_id'],
                  'reason': a.get('reason',''), 'scientific_text': sources[a['evidence_id']]['sentence']}
                 for a in unique]
    if not questions:
        return {'enabled': True, 'questions': [], 'max_usd': 0.0, 'reason': 'no_eligible_questions'}
    document = '\n'.join(f"[{q['evidence_id']}] {q['scientific_text']}" for q in questions)
    # Stage-2 targeted retrieval: at most five relevant ontology meanings per
    # source sentence, labels/short definitions only (never IRIs or class IDs).
    # A model uses these as lexical context, NOT selectable ontology assignments.
    matched_evidence_ids = {q['evidence_id'] for q in questions}
    glossary = []
    visited = set()
    for row in registry.get('ontology_term_candidates', []):
        if row.get('evidence_id') not in matched_evidence_ids:
            continue
        for meaning in row.get('possible_meanings', [])[:5]:
            label = str(meaning.get('label') or '').strip()
            if not label or label.casefold() in visited:
                continue
            visited.add(label.casefold())
            glossary.append({'term': str(row.get('canonical_term') or '')[:90],
                             'related_label': label[:90],
                             'definition': str(meaning.get('definition') or '')[:180]})
            if len(glossary) >= 5*len(questions):
                break
        if len(glossary) >= 5*len(questions):
            break
    task = 'Resolve only source-supported context of these ambiguity IDs (no OWL classes/IRIs):\n' + json.dumps(
        {'questions': [{'ambiguity_id': q['ambiguity_id'], 'evidence_id': q['evidence_id'],
                        'reason': q['reason']} for q in questions],
         'related_terminology_not_assignments': glossary},
        ensure_ascii=False, separators=(',',':'))
    # Budget a pessimistic one input token per UTF-8 byte plus schema overhead.
    # This is not a guaranteed billing ceiling if provider prices or policies
    # change, but substantially safer than a 2.5-chars/token average.
    upper_input_tokens = len((document + task + CONTEXT_SYSTEM).encode('utf-8')) + 2048
    budget = max(0.0, float(getattr(cfg, 'semantic_escalation_max_usd', 0.0)))
    # Conservative *upper bound* for one fresh call, including system prefix and
    # declared output cap. Assumes no cache discount; no API required to plan.
    price_in, price_out, _ = PRICES[cfg.model]
    cost_upper = (upper_input_tokens*price_in
                  + min(cfg.max_output_tokens, 2000)*price_out)/1e6
    if cost_upper > budget or budget == 0:
        return {'enabled': True, 'questions': questions, 'max_usd': budget,
                'cost_upper_usd': cost_upper, 'reason': 'budget_exceeded', 'will_call': False}
    return {'enabled': True, 'questions': questions, 'document': document, 'task': task,
            'max_usd': budget, 'cost_upper_usd': cost_upper, 'reason': 'eligible', 'will_call': True}


def run_semantic_escalation(llm, registry, structure, cfg, paper_id: str, unresolved_ids=None) -> dict:
    plan = plan_semantic_escalation(registry, structure, cfg, unresolved_ids=unresolved_ids)
    if not plan.get('will_call'):
        return {'skipped': True, 'reason': plan['reason'], 'plan': plan,
                'context_assessments': [], 'context_links': []}
    answer = llm.ask('alg_semantic_escalation', system=CONTEXT_SYSTEM,
                     document=plan['document'], task=plan['task'],
                     schema=EscalationOutput,
                     paper_id=paper_id, max_tokens=min(cfg.max_output_tokens,2000))
    # Model output is *not* trusted or applied at this boundary. The normal
    # deterministic reconciliation step validates all evidence/term IDs.
    return {'skipped': False, 'reason': 'model_response_pending_reconciliation',
            'cost_upper_usd': plan['cost_upper_usd'],
            'context_assessments': answer.get('assessments', []),
            'context_links': []}
