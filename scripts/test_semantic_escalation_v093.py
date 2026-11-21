"""No-network single-call budget guard and escalation response isolation."""
from __future__ import annotations
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.pipeline.semantic_escalation import plan_semantic_escalation, run_semantic_escalation


def main():
    st={'semantic_evidence':[{'id':'P1:s1','sentence':'The result was consistent with prior work [12].'}]}
    reg={'ambiguities':[{'id':'AMB1','issue_kind':'assertion_context','priority':'high',
                        'evidence_id':'P1:s1','reason':'comparison scope uncertain'}],
         'ontology_term_candidates':[]}
    cfg=SimpleNamespace(allow_semantic_escalation=True,semantic_escalation_max_usd=.25,
                        semantic_escalation_max_questions=3, max_output_tokens=2000,
                        model='claude-sonnet-5-5')
    p=plan_semantic_escalation(reg,st,cfg)
    assert p['will_call'] and len(p['questions'])==1
    class FakeLLM:
        def __init__(self):self.calls=[]
        def ask(self,label,**kw):
            self.calls.append((label,kw))
            assert 'ontology_iri' not in kw['task']
            assert 'context' in kw['system']
            assert kw['max_tokens']==2000
            return {'assessments':[{'ambiguity_id':'AMB1','decision_kind':'claim_origin',
                                    'interpretation':'cited work comparison','probability':.8,
                                    'still_ambiguous':False,
                                    'evidence':[{'paragraph_id':'P1','quote':'result was consistent'}]}]}
    llm=FakeLLM()
    ans=run_semantic_escalation(llm,reg,st,cfg,'Paper')
    assert not ans['skipped'] and len(llm.calls)==1
    assert len(ans['context_assessments'])==1 and not ans['context_links']
    cfg.semantic_escalation_max_usd=0
    ans=run_semantic_escalation(llm,reg,st,cfg,'Paper')
    assert ans['skipped'] and len(llm.calls)==1
    cfg.semantic_escalation_max_usd=.25
    ans=run_semantic_escalation(llm,reg,st,cfg,'Paper',unresolved_ids=[])
    assert ans['skipped'] and len(llm.calls)==1
    print('PASS: exact one opt-in clarification, bounded cost, no class assignment, skip when resolved')

if __name__=='__main__':main()
