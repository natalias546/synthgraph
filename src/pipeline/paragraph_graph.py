"""Graph projection of paragraph records. Candidate-only cross-sentence edges."""
from .scientific_event_frames import stable_id


def project(report, material_nodes, *, extended=True):
    nodes={};edges=[];diags=[]
    def node(id,role,label,ids,attrs):
        nodes[id]={'id':id,'role':role,'label':label,'evidence_ids':sorted(set(ids)), 'attributes':dict(attrs,paragraph_candidate=True),'aliases':[], 'ontology_iri':None,'ontology_class_iri':None}
    def edge(a,rel,b,spans,proof='candidate_unverified'):
        ids=sorted({x['evidence_id'] for x in spans if x})
        edges.append({'id':stable_id('SGE4_',a,rel,b,ids),'subject_id':a,'predicate_role':rel,'object_id':b,'evidence_ids':ids,'ontology_iri':None,'status':'candidate','source_origin':'algorithmic','parsing_proof':proof,'attributes':{'evidence_bundle':[x for x in spans if x],'contextual_candidate':proof=='candidate_unverified'}})
    materials={n['label']:n['id'] for n in material_nodes}
    for s in report['entities']:
        node(s['id'],'specimen',s['label'],[s['span']['evidence_id']],{'mention':s['span'],'composition':s.get('formula'),'identity_status':s.get('identity_status')})
        if s.get('formula') in materials:
            formula_spans=report['material_index'].get(s['formula'],[])
            local=[f for f in formula_spans if f['evidence_id']==s['span']['evidence_id']]
            edge(materials[s['formula']],'has_specimen',s['id'],[s['span'],*local],proof='explicit_paragraph_local_candidate')
    event_ids={ev['id'] for ev in report['events']}
    for ev in report['events']:
        t=ev['trigger']; eid=t['evidence_id']; nid=ev['id']
        node(nid,'process',ev['event_type'],[eid],{'event_frame':ev,'ontology_candidates':ev.get('ontology',{})})
        for p in ev['participants']:
            if p.get('entity_id') in nodes:
                edge(p['entity_id'],'has_process',nid,[t,p['mention'],p.get('antecedent')],proof='explicit_paragraph_local_candidate' if not p.get('antecedent') and ev['resolution_status']=='context_candidate' else 'candidate_unverified')
            elif p.get('formula'):
                formula=p['formula']; mid=materials.get(formula) or stable_id('MAT4_',report['paper_id'],formula)
                if mid not in nodes and mid not in materials.values():node(mid,'material',formula,[p['mention']['evidence_id']],{'formula':formula,'mention':p['mention']})
                edge(nid,'has_input',mid,[t,p['mention']])
        for o in ev['outputs']:
            if o['entity_id'] in nodes:edge(nid,'has_output',o['entity_id'],[t,o['span']])
        for i,q in enumerate(ev['conditions']):
            qid=stable_id('COND4_',nid,i);node(qid,'condition',q['span']['quote'].strip(),[eid],q)
            edge(nid,'has_condition',qid,[t,q['span']])
        if extended:
            by_event={x['id']:x for x in report['events']}
            if ev.get('parent_event_id') in event_ids:
                parent=by_event[ev['parent_event_id']]
                edge(parent['id'],'has_step',nid,[parent['trigger'],t])
            for predecessor in ev.get('preceding_event_ids',[]):
                if predecessor in event_ids:edge(predecessor,'precedes',nid,[by_event[predecessor]['trigger'],t])
            for o in ev['outputs']:
                for p in ev['participants']:
                    if p.get('entity_id') in nodes and o['entity_id'] in nodes and p['entity_id']!=o['entity_id']:
                        edge(o['entity_id'],'derived_from',p['entity_id'],[t,o['span'],p['mention'],p.get('antecedent')])
    diags.extend(report['diagnostics'])
    # Unresolved frames cannot become publishable solely through provenance.
    return {'nodes':list(nodes.values()),'edges':edges,'diagnostics':diags}


def verify_explicit_edge(edge, nodes, evidence):
    """Independently recheck two narrow local patterns; no contextual promotion."""
    import re
    from .scientific_formula import find_formula_mentions
    attrs=edge.get('attributes') or {}; spans=attrs.get('evidence_bundle') or []
    if not spans or len({s['evidence_id'] for s in spans})!=1:return False
    src=nodes.get(edge['source']);dst=nodes.get(edge['target'])
    if not src or not dst:return False
    eid=spans[0]['evidence_id']; text=evidence.get(eid,{}).get('sentence','')
    for s in spans:
        a,b=s['start'],s['end']
        if not 0<=a<b<=len(text) or text[a:b]!=s['quote']:return False
    if re.search(r'\b(?:not|never|may|might|could|if|unless|previously|et al\.)\b',text,re.I):return False
    if edge['type']=='HAS_SPECIMEN':
        mention=(dst.get('attributes') or {}).get('mention') or {}
        if mention.get('evidence_id')!=eid or src['label']!=(dst.get('attributes') or {}).get('composition'):return False
        for f in find_formula_mentions(text):
            if f['composition']['normalized']!=src['label']:continue
            if f['end']<=mention['start'] and not text[f['end']:mention['start']].strip():return True
            if mention['end']<=f['start'] and re.fullmatch(r'\s+of\s+',text[mention['end']:f['start']],re.I):return True
        return False
    if edge['type']=='HAS_PROCESS':
        ev=(dst.get('attributes') or {}).get('event_frame') or {};trigger=ev.get('trigger') or {};parts=ev.get('participants') or []
        if ev.get('category')!='processing' or ev.get('step_index') or ev.get('attribution')!='reported_or_unspecified' or len(parts)!=1:return False
        p=parts[0];m=p.get('mention') or {}; origin=(src.get('attributes') or {}).get('mention') or {}
        if p.get('entity_id')!=src['id'] or p.get('antecedent') or m!=origin or m.get('evidence_id')!=eid:return False
        if not trigger.get('start') or m['end']>trigger['start']:return False
        # Permit a short passive auxiliary, optionally preceded by an explicit
        # composition after the specimen noun; no intervening competing noun.
        between=text[m['end']:trigger['start']]
        if re.fullmatch(r'\s+(?:was|were|is|are)\s+(?:(?:\w+ly|first|then)\s+){0,2}',between,re.I):return True
        return False
    return False
