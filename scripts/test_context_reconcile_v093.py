"""v0.9.3 source-grounded reconciliation and automatic mapping policy regression."""
from __future__ import annotations
import copy,sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.context_reconcile import reconcile_context
from src.pipeline.mapping_policy import assess_context_relation
from src.pipeline.semantic_escalation import plan_semantic_escalation

SRC='SEM characterized surface morphology and EDX determined elemental composition.'
def fixture():
    structure={'paragraphs':[{'id':'P1','text':SRC}],
               'semantic_evidence':[{'id':'P1:s1','paragraph_id':'P1','sentence':SRC}]}
    terms=[{'id':'T1','paragraph_id':'P1','surface_terms':['SEM']},
           {'id':'T2','paragraph_id':'P1','surface_terms':['surface morphology']},
           {'id':'T3','paragraph_id':'P1','surface_terms':['EDX']}]
    reg={'ontology_term_candidates':terms,'ambiguities':[
        {'id':'AMB1','paragraph_id':'P1','evidence_id':'P1:s1',
         'issue_kind':'relation_context','priority':'high','reason':'unclear technique to target'}]}
    a={'ambiguity_id':'AMB1','interpretation':'SEM characterized morphology',
       'evidence':[{'paragraph_id':'P1','quote':'SEM characterized surface morphology'}],
       'probability':0.99,'still_ambiguous':False,'decision_kind':'relation_scope',
       'subject_term_id':'T1','object_term_id':'T2',
       'relation_phrase':'characterized'}
    p3={'context_links':[],'context_assessments':[a]}
    return reg,structure,p3

def test_valid_and_abstain():
    reg,st,p3=fixture()
    a=reconcile_context(reg,p3,st)
    assert len(a['extraction']['context_links'])==1
    assert a['extraction']['context_links'][0]['subject_term_id']=='T1'
    assert a['summary']['new_links']==1
    assert not p3['context_links'], 'original LLM output mutated'
    invalid=copy.deepcopy(p3)
    invalid['context_assessments'][0]['object_term_id']='T999'
    out=reconcile_context(reg,invalid,st)
    assert not out['extraction']['context_links']
    assert 'missing_or_unanchored_relation_terms' in out['audit'][0]['reason_codes']
    invalid=copy.deepcopy(p3)
    invalid['context_assessments'][0]['ambiguity_id']='unknown'
    out=reconcile_context(reg,invalid,st)
    assert not out['extraction']['context_links']
    invalid=copy.deepcopy(p3)
    invalid['context_assessments'][0]['evidence'][0]['quote']='NOT IN PAPER'
    out=reconcile_context(reg,invalid,st)
    assert not out['extraction']['context_links']
    invalid=copy.deepcopy(p3)
    invalid['context_assessments'][0]['still_ambiguous']=True
    assert not reconcile_context(reg,invalid,st)['extraction']['context_links']
    invalid=copy.deepcopy(p3)
    invalid['context_assessments'][0]['decision_kind']='claim_origin'
    assert not reconcile_context(reg,invalid,st)['extraction']['context_links']
    print('PASS: typed, exact-source reconciliation; unknown and off-source abstain')

def test_policy_and_escalation():
    spec=SimpleNamespace(name='composed_of',ontology_iri='urn:real')
    ev=[{'anchor':'exact','literal_match':True}]
    record={'extraction_method':'resolver_exact_context_phrase','polarity':'affirmed',
            'support_type':'direct','subject_id':'S1','object_id':'M1',
            'scope':'observed','evidence':[{'quote':'specimen is composed of material'}]}
    assert not assess_context_relation(record,spec,ev)
    assert 'relation_not_affirmed' in assess_context_relation({**record,'polarity':'negated'},spec,ev)
    assert 'high_risk_causal_comparative_or_intent_relation' in assess_context_relation(
        record, SimpleNamespace(name='influences',ontology_iri='urn:real'),ev)
    assert 'relation_lacks_exact_literal_source_anchor' in assess_context_relation(record,spec,[{'anchor':'found_in_other_paragraph'}])
    reg,st,p3=fixture()
    cfg=SimpleNamespace(allow_semantic_escalation=False,semantic_escalation_max_questions=3,
                        semantic_escalation_max_usd=.25,max_output_tokens=16000,
                        model='claude-sonnet-5-5')
    assert not plan_semantic_escalation(reg,st,cfg)['enabled']
    cfg.allow_semantic_escalation=True
    assert plan_semantic_escalation(reg,st,cfg)['will_call']
    cfg.semantic_escalation_max_usd=0
    assert not plan_semantic_escalation(reg,st,cfg)['will_call']
    assert plan_semantic_escalation(reg,st,cfg)['reason']=='budget_exceeded'
    print('PASS: strict source/polarity/causality policy; opt-in capped escalation')

if __name__=='__main__':
    test_valid_and_abstain();test_policy_and_escalation()
