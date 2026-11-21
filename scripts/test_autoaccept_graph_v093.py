"""Confirm source-grounded valid contextual relations enter canonical export without review."""
from __future__ import annotations
import sys,tempfile,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.ontology_loader import Ontology,Profile
from src.pipeline.validate import validate_paper
from src.pipeline.export import GraphBuilder


def main(owl):
    profile=Profile(Ontology(owl),ROOT/'ontology/slice_manifest.json')
    statement='The single crystal was composed of Ni3In2S2.'
    ev=[{'paragraph_id':'P1','quote':'single crystal was composed of Ni3In2S2'}]
    p1={'materials':[{'id':'M1','name':'Ni3In2S2','formula':'Ni3In2S2','ontology_class':'Material',
                      'evidence':ev,'confidence':.95}],
        'samples':[{'id':'S1','name_in_paper':'single crystal','ontology_class':'single crystal',
                    'material_ids':['M1'],'description':'a crystal','evidence':ev,'confidence':.95}],
        'process_steps':[]}
    p2={'measurements':[]}
    relation={'id':'R1','subject_id':'S1','object_id':'M1','predicate':'composed_of',
              'predicate_iri':profile.relations['composed_of'].ontology_iri,
              'confidence':.95,'polarity':'affirmed','support_type':'direct',
              'bridge_ids':[],'scope':'observed directly','evidence':ev,
              'extraction_method':'resolver_exact_context_phrase'}
    p3={'entities':[],'applications':[],'unresolved_terms':[],'comparisons':[],
        'relations':[relation], 'context_links':[]}
    pars=[{'id':'P1','text':statement,'page':1,'kind':'text'}]
    result=validate_paper({'pass1':p1,'pass2':p2,'pass3':p3},pars,profile,.85)
    item=next(i for i in result['items'] if i['kind']=='relation')
    assert item['status']=='auto_accepted',item
    builder=GraphBuilder(profile)
    builder.add_paper('PAPER',{'title':'test'},result)
    assert any(e['type']=='COMPOSED_OF' for e in builder.edges),'Defensible relation absent from canonical graph'
    ungrounded=copy.deepcopy(p3)
    ungrounded['relations'][0]['scope']='might be possible'
    guarded=validate_paper({'pass1':p1,'pass2':p2,'pass3':ungrounded},pars,profile,.85)
    item2=next(i for i in guarded['items'] if i['kind']=='relation')
    assert item2['status']=='needs_review' and any('context_policy:' in n for n in item2['notes'])
    candidate=copy.deepcopy(p3)
    candidate['relations']=[]
    candidate['context_links']=[{'subject_text':'single crystal','object_text':'Ni3In2S2',
                                  'relation_phrase':'impossible unmapped predicate','probability':.99,
                                  'resolution_status':'unresolved_context_relation','evidence':ev}]
    cand_val=validate_paper({'pass1':p1,'pass2':p2,'pass3':candidate},pars,profile,.85)
    assert any(i['kind']=='context_relation_candidate' for i in cand_val['items'])
    cand_builder=GraphBuilder(profile,include_statuses=('auto_accepted','needs_review'))
    cand_builder.add_paper('PAPER',{'title':'test'},cand_val)
    assert any(n['label']=='UnresolvedRelation' for n in cand_builder.nodes.values())
    assert not any(n['label']=='UnresolvedRelation' for n in builder.nodes.values())
    print('PASS: valid contextual relation auto accepted + canonical; hedged stays candidate')
    print('PASS: unresolved predicate isolated in candidate graph')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--owl',type=Path,default=ROOT/'ontology/matsci-v11-evidence-context-enriched.owl')
    main(ap.parse_args().owl)
