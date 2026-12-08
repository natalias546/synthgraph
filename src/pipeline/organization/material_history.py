"""What each material went through and what was made, without inventing in-between products."""
from collections import defaultdict

def material_history(model):
    nodes={r['id']:r for r in model['records']};by_source=defaultdict(list);by_target=defaultdict(list)
    for e in model['relationships']:
        if e['source'] not in nodes or e['target'] not in nodes:continue
        by_source[e['source']].append(e);by_target[e['target']].append(e)
    steps=[];materials=defaultdict(list)
    for p in model['records']:
        if p['type']!='ProcessRun':continue
        rid=p['id'];inputs=[];outputs=[];attrs=[]
        for e in by_source[rid]:
            if e['type']=='HAS_INGREDIENT':
                i=nodes[e['target']]
                for ref in by_source[i['id']]:
                    if ref['type']!='REFERS_TO_MATERIAL':continue
                    m=nodes[ref['target']];part={'material_id':m['id'],'label':m['label'],'ingredient_id':i['id'],'role':i['data'].get('role'),'relationship_ids':[e['id'],ref['id']],'evidence_ids':sorted(set(e['evidence_ids'])|set(ref['evidence_ids'])),'verification':[e['verification'],ref['verification']]}
                    inputs.append(part);materials[m['id']].append({'process_id':rid,'participation':'input_or_processed_participant',**part})
            elif e['type']=='HAS_OUTPUT':
                m=nodes[e['target']];part={'material_id':m['id'],'label':m['label'],'relationship_id':e['id'],'evidence_ids':e['evidence_ids'],'verification':e['verification']};outputs.append(part);materials[m['id']].append({'process_id':rid,'participation':'reported_output_candidate',**part})
            elif e['type'] in ('HAS_ATTRIBUTE','HAS_CONDITION'):
                if e['target'] not in attrs:attrs.append(e['target'])
        parent=[e['source'] for e in by_target[rid] if e['type']=='HAS_STEP'];prev=[e['source'] for e in by_target[rid] if e['type']=='PRECEDES'];following=[e['target'] for e in by_source[rid] if e['type']=='PRECEDES']
        steps.append({'process_id':rid,'label':p['label'],'step_index':p['data'].get('event',{}).get('step_index'),'parents':sorted(set(parent)),'preceding':sorted(set(prev)),'following':sorted(set(following)),'participants':inputs,'outputs':outputs,'attribute_ids':attrs,'output_status':'reported_candidate' if outputs else 'not_established','identity_transition':'not_established','evidence_ids':p['evidence_ids']})
    return {'steps':steps,'by_material':dict(materials),'policy':'Only source-supported candidate links; no inferred output, automatic specimen split, or state transition.'}
