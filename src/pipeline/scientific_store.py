"""Single authoritative store; validated/candidate files are derived views only."""
from __future__ import annotations

from copy import deepcopy
from collections import Counter


def consolidate_store(merged: dict, *, gap_report: dict|None=None,
                      proposals: dict|None=None, preserve_provisional: bool=True) -> dict:
    result = deepcopy(merged)
    result['version'] = '3.1-universal-semantic-graph'
    # Keep one canonical RDF-compatible semantic graph. Human-readable text
    # and gap categories below are generated VIEWS, never competing stores.
    if result.get('semantic_graph'):
        from .scientific_semantic_graph import render_semantic_statements, graph_alignment_diagnostics
        evidence_index={e.get('evidence_id'):e.get('full_sentence')
                        for st in result.get('statements',[])
                        for e in st.get('evidence',[]) if e.get('evidence_id') and e.get('full_sentence')}
        result['semantic_statements']=render_semantic_statements(result['semantic_graph'],evidence_index)
        result['semantic_graph_diagnostics']=graph_alignment_diagnostics(result['semantic_graph'])
    result['store_type'] = 'scientific_fact_store'
    result['ontology_gaps'] = deepcopy((gap_report or {}).get('gaps', []))
    result['missing_ontology'] = [deepcopy(g) for g in result['ontology_gaps'] if g.get('is_ontology_gap',True)]
    result['ontology_diagnostics'] = [deepcopy(g) for g in result['ontology_gaps'] if not g.get('is_ontology_gap',True)]
    result['ontology_mapping_proposals'] = deepcopy((proposals or {}).get('proposals', []))
    result['ontology_proposal_summary'] = deepcopy((proposals or {}).get('summary', {}))
    result['automatic_mapping_policy'] = {'tiers': ['conservative_canonical', 'provisional_candidate'],
        'human_approval_required': False, 'ontology_mutations': 0}
    by_id = {r['gap_id']:r for r in result['ontology_mapping_proposals']}
    for s in result.get('statements', []):
        val = s.get('validation') or {}
        status = val.get('graph_status', 'needs_review')
        evidence_invalid = val.get('evidence_status') == 'invalid' or bool(
            {'missing_source_sentence','source_sentence_changed'} & set(val.get('issues', [])))
        if evidence_invalid:
            tier = 'excluded'
        elif status == 'auto_accepted':
            tier='canonical'
        elif status in ('candidate_accepted','needs_review'):
            tier='candidate'
        else:
            tier='excluded'
        s['publication'] = {'tier':tier, 'eligible':tier == 'canonical' or (tier == 'candidate' and preserve_provisional),
                            'requires_review':False,  # no mandatory human gate
                            'optional_scientific_review_recommended':tier!='canonical',
                            'validation_status':status}
        applicable = []
        endpoints={s.get('subject',{}).get('id'),s.get('object',{}).get('id')}
        for gap in result['ontology_gaps']:
            if gap.get('gap_type')=='class' and any(
                ref.get('entity_id') in endpoints for ref in gap.get('references',[])):
                applicable.append(gap['gap_id'])
        sem = s.get('predicate',{}).get('semantic_relation')
        for gap in result['ontology_gaps']:
            if gap['gap_type']!='predicate':continue
            if gap['source_term']!=sem or gap['group']!=s.get('kind'):continue
            if any(ref.get('statement_id')==s['statement_id'] for ref in gap.get('references',[])):
                applicable.append(gap['gap_id'])
        s['ontology_gap_ids'] = sorted(set(applicable))
        s['ontology_proposals'] = [deepcopy(by_id[x]) for x in s['ontology_gap_ids'] if x in by_id]
    statuses = Counter(s['publication']['tier'] for s in result.get('statements', []))
    result['validated_statement_ids']=[s['statement_id'] for s in result.get('statements',[])
                                       if s['publication']['tier']=='canonical']
    result['candidate_statement_ids']=[s['statement_id'] for s in result.get('statements',[])
                                       if s['publication']['tier']=='candidate']
    result['excluded_statement_ids']=[s['statement_id'] for s in result.get('statements',[])
                                       if s['publication']['tier']=='excluded']
    result.setdefault('summary',{}).update({'statements':len(result.get('statements',[])),
        'validated':statuses['canonical'], 'candidates':statuses['candidate'],
        'excluded':statuses['excluded'], 'one_authoritative_store':True,
        'ontology_proposal_count':len(result['ontology_mapping_proposals']),
        'genuine_ontology_gap_count':len(result['missing_ontology']),
        'non_vocabulary_diagnostic_count':len(result['ontology_diagnostics']),
        'ontology_gap_llm_calls':result['ontology_proposal_summary'].get('model_calls',0),
        'automatic_mapping_resolutions':result['ontology_proposal_summary'].get('automatically_validated',0)})
    return result
