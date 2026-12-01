"""Profile A literature records: partial, open vocabulary, source-preserving."""
from copy import deepcopy
import re
from collections import Counter
from .concepts import ConceptRegistry
from ..scientific_event_frames import stable_id
from ..scientific_reviewer import digest
from ..numeric_value import SPELLED_OR_NUMBER, magnitude
from ..unit_parser import UNIT, unit_metadata
from ..scientific_context import quantities, paired_value, explicit_value, _UNCERTAIN, _SCALED, _REPEATED_PAIR, _SHARED_PAIR
from ..scientific_event_frames import span as evidence_span

TYPE={'Material':'MaterialIdentity','Specimen':'MaterialRun','Process':'ProcessRun','Measurement':'MeasurementRun','Property':'PropertyKind','Condition':'Condition','Parameter':'Parameter','Value':'Value','Observation':'Observation','Analysis':'AnalysisRecord','ScientificClaim':'ScientificClaim','Publication':'Publication','Evidence':'Evidence','Method':'Method','Model':'Model','Product':'MaterialIdentity','SourceObject':'SourceObject','Citation':'Citation','Interpretation':'Interpretation'}
CAT={'MaterialIdentity':'Material','MaterialRun':'Material','ProcessRun':'Process','MeasurementRun':'Process','PropertyKind':'Property','Condition':'Property','Parameter':'Property','Attribute':'Property'}
def value_from_quote(text):
    approximate = re.fullmatch(r"\s*([~≈∼])\s*(.+)", text)
    if approximate:
        return {**value_from_quote(approximate[2]), "raw": text, "qualifier": "approximate"}
    for pattern in (_UNCERTAIN, _SCALED):
        match = pattern.fullmatch(text.strip())
        if match:
            return {"raw": text, **explicit_value(match)}
    for pattern in (_REPEATED_PAIR, _SHARED_PAIR):
        pair = pattern.fullmatch(text.strip())
        if pair:
            return {'raw': text, 'value': None, **paired_value(pair)}
    m = re.fullmatch(rf'\s*({SPELLED_OR_NUMBER})\s*(' + UNIT + r')\s*', text)
    if not m:
        return {'raw': text, 'value': None, 'unit': None, **unit_metadata('')}
    return {'raw': text, 'value': magnitude(m[1]), 'unit': m[2], **unit_metadata(m[2])}

def organize(report,graph,evidence,index):
    registry=ConceptRegistry(index);pid=report['paper_id'];records={};links={};issues=[]
    evmap={e['id']:e for e in (evidence.values() if isinstance(evidence,dict) else evidence)}
    def record(id,typ,label,ids=(),data=None,status='candidate'):
        ids=sorted(set(ids));r=dict(id=id,type=typ,label=label,evidence_ids=ids,data=deepcopy(data or {}),verification=status,completeness='partial')
        if typ in CAT:r['concept_id']=registry.register(label,CAT[typ],ids)
        if id in records:
            prior=records[id];r['evidence_ids']=sorted(set(r['evidence_ids'])|set(prior['evidence_ids']));r['data']={**prior['data'],**r['data']}
            if prior['verification']!='candidate':r['verification']=prior['verification']
        records[id]=r;return id
    def link(a,t,b,ids=(),status='candidate',data=None):
        for old in links.values():
            if (old['source'],old['type'],old['target'])==(a,t,b) and set(ids)<=set(old['evidence_ids']):return old['id']
        k=stable_id('ORGREL_',pid,a,t,b);new=dict(id=k,source=a,type=t,target=b,evidence_ids=sorted(set(ids)),verification=status,data=deepcopy(data or {}))
        if k in links:
            old=links[k];new['evidence_ids']=sorted(set(new['evidence_ids'])|set(old['evidence_ids']));new['data']={**old['data'],**new['data']}
            if old['verification']!='candidate':new['verification']=old['verification']
        links[k]=new;return k
    native_nodes=graph.get('nodes',[]); native_nodes=native_nodes.values() if isinstance(native_nodes,dict) else native_nodes
    for n in native_nodes:
        typ=TYPE.get(n['type'],'ScientificRecord');attrs=n.get('attributes',{});data={'native_type':n['type'],'native_attributes':attrs}
        if typ in ('Value','Parameter','Condition'):
            raw=attrs.get('value_text') or (attrs.get('span') or {}).get('quote') or n['label'];data['value']=value_from_quote(str(raw));data['origin']='unknown';data['role']=attrs.get('scientific_role') or (attrs.get('role_analysis') or {}).get('role','unresolved')
            if attrs.get('value') is not None:
                data['value']['reported_value']=attrs['value'];data['value']['reported_unit']=attrs.get('unit');data['value'].setdefault('uncertainty',attrs.get('uncertainty'))
        record(n['id'],typ,n['label'],n.get('evidence_ids',[]),data)
    for e in graph.get('relationships',[]):
        if e['source'] in records and e['target'] in records:
            links[e['id']]=dict(id=e['id'],source=e['source'],type=e['type'],target=e['target'],evidence_ids=list(e.get('evidence_ids',[])),verification=e.get('status','candidate'),data={'native_edge_id':e['id'],'native_proof':e.get('parsing_proof'),'native_relationship':deepcopy(e)})
            if e['type'] in ('HAS_RESULT','HAS_VALUE') and records[e['source']]['type'] in ('MeasurementRun','Observation') and records[e['target']]['type']=='Value':
                records[e['target']]['data']['origin']='reported_measurement_candidate'
                records[e['target']]['data']['origin_evidence_edge']=e['id']
    formulas={r['label']:r['id'] for r in records.values() if r['type']=='MaterialIdentity'}
    for formula,spans in report.get('material_index',{}).items():
        if formula not in formulas:formulas[formula]=record(stable_id('MAT7_',pid,formula),'MaterialIdentity',formula,[s['evidence_id'] for s in spans],{'spans':spans})
    for s in report['entities']:
        eid=s['span']['evidence_id'];record(s['id'],'MaterialRun',s['label'],[eid],{'physical_identity_candidate':s['id'],'source_entity':s})
        if s.get('formula') in formulas:link(s['id'],'HAS_COMPOSITION',formulas[s['formula']],[eid])
    for e in report['events']:
        eid=e['trigger']['evidence_id'];rid=e['id'];record(rid,'ProcessRun',e['event_type'],[eid],{'event':e,'reported_execution_status':e.get('attribution'),'specification_id':None,'execution_verified':False})
        # Explicitly stated intended setting is a specification candidate, not a measured realization.
        text=evmap.get(eid,{}).get('sentence','')
        explicit_intent=bool(re.search(r'\b(?:target|planned|intended|set\s+to|setpoint|nominal)\b',text,re.I))
        if explicit_intent and e.get('conditions'):
            spec=record(stable_id('SPEC7_',pid,rid),'ProcessSpec',e['event_type']+' — stated intent',[eid],{'origin':'specified_candidate','source_text':text,'source_event':rid})
            records[rid]['data']['specification_id']=spec;link(rid,'REALIZES_SPECIFICATION',spec,[eid])
        if e["event_type"]=="Mixing":
            ratio = re.search(r"\bratio of\s+(\d+(?:\.\d+)?(?:\s*:\s*\d+(?:\.\d+)?)+)",text,re.I)
            if ratio:
                # Ignore purities in parentheses; identify only explicitly named element symbols.
                from .concepts import ATOMIC_NUMBERS
                prefix = re.sub(r"\([^)]*%[^)]*\)", "",text[:e["trigger"]["start"]])
                symbols = [s for s in re.findall(r"\b[A-Z][a-z]?\b",prefix) if s in ATOMIC_NUMBERS]
                parts = ratio[1].split(":")
                if len(symbols)==len(parts) and len(set(symbols))==len(symbols):
                    records[rid]["data"]["charge_ratio"] = dict(raw=ratio[1],basis="unspecified",
                        parts=[dict(element=s,parts=float(v)) for s,v in zip(symbols,parts)], evidence_id=eid)
        for j,p in enumerate(e['participants']):
            target=p.get('entity_id')
            if not target and p.get('formula'):
                f=p['formula'];target=formulas.get(f)
                if not target:target=formulas[f]=record(stable_id('MAT7_',pid,f),'MaterialIdentity',f,[p['mention']['evidence_id']])
            if target not in records:issues.append({'reason':'unresolved_participant','record_id':rid});continue
            ids=[eid,p['mention']['evidence_id']];ante=p.get('antecedent');ids+= [ante['evidence_id']] if isinstance(ante,dict) and 'evidence_id' in ante else []
            iid=record(stable_id('ING7_',pid,rid,j),'IngredientRun',records[target]['label'],ids,{'role':p['role'],'source_participant':p,'quantity':None,'material_id':target})
            records[iid]['concept_id']=records[target].get('concept_id')
            link(rid,'HAS_INGREDIENT',iid,ids);link(iid,'REFERS_TO_MATERIAL',target,ids)
        if not e['participants']:issues.append({'reason':'unresolved_participant','record_id':rid})
        for o in e['outputs']:
            if o['entity_id'] in records:link(rid,'HAS_OUTPUT',o['entity_id'],[eid,o['span']['evidence_id']])
        for j,q in enumerate(e['conditions']):
            span=q['span'];role=q.get('role_analysis',{}).get('role','unresolved');kind='Parameter' if role=='process_parameter' else 'Condition' if role=='experimental_condition' else 'Attribute'
            # Reuse original paragraph condition IDs to avoid duplicate value records.
            qid=stable_id('COND4_',rid,j)
            a=record(qid,kind,q['kind'],[span['evidence_id']],{'value':value_from_quote(span['quote']),'origin':'unknown','role':role,'source_quantity':q})
            # Keep raw text, optionally attach a candidate normalization rather than guessing a numeric value.
            normalization=[n for n in report.get('normalizations',[]) if n.get('evidence_id')==span['evidence_id'] and n.get('start')==span.get('start') and n.get('end')==span.get('end')]
            if normalization:records[a]['data']['normalizations']=normalization
            if explicit_intent:
                # Candidate intent cue must occur before the value in the same source sentence.
                before=text[max(0,span['start']-70):span['start']] if span['evidence_id']==eid else ''
                if re.search(r'\b(?:target|planned|intended|set\s+to|setpoint|nominal)\b',before,re.I):
                    link(spec,'HAS_ATTRIBUTE',a,[span['evidence_id']]);records[a]['data']['origin']='specified_candidate'
            link(rid,'HAS_ATTRIBUTE',a,[span['evidence_id']])
            if role=='unresolved':issues.append({'reason':'quantity_role_uncertain','record_id':a})
    for e in report['events']:
        for p in e.get('preceding_event_ids',[]):
            if p in records:link(p,'PRECEDES',e['id'],records[p]['evidence_ids']+records[e['id']]['evidence_ids'])
        p=e.get('parent_event_id')
        if p in records:link(p,'HAS_STEP',e['id'],records[p]['evidence_ids']+records[e['id']]['evidence_ids'])
    # Keep source classifications even if no specialized downstream frame exists.
    for c in report['classifications']:
        eid=c['evidence_id'];category=c['category']
        if category in ('processing','composite','ambiguous'):continue
        record(stable_id('CLASS7_',pid,eid,c['start'],category),'ScientificMention',c['text'],[eid],{'classification':c})
    # Preserve unmatched quantities as unbound evidence records, not invented property assignments.
    covered=set()
    for r in records.values():
        d=r['data'];q=d.get('source_quantity',{}).get('span') or d.get('native_attributes',{}).get('span')
        if q and 'evidence_id' in q:covered.add((q['evidence_id'],q.get('start'),q.get('end')))
        # Known native values may not carry offsets. Only skip a literal unique match.
        raw=d.get('value',{}).get('raw')
        if raw:
            for eid in r['evidence_ids']:
                text=evmap.get(eid,{}).get('sentence','')
                if text.count(raw)==1:covered.add((eid,text.index(raw),text.index(raw)+len(raw)))
    for eid,e in evmap.items():
        if e.get('section_role') in ('references','acknowledgements','author_info','front_matter_meta'):continue
        for q in quantities(e['sentence']):
            a,b=q['span_start'],q['span_end']
            if any(i==eid and x is not None and y is not None and x<=a and b<=y for i,x,y in covered):continue
            rid=record(stable_id('UNBOUND7_',pid,eid,a,b),'UnboundAttribute',q['quantity_kind'],[eid],{'value':value_from_quote(q['text']),'origin':'unknown','span':evidence_span(e,a,b),'reason':'no established value binding'})
            issues.append({'reason':'unbound_quantity','record_id':rid})
    # Drop concepts generated from transient projections when no record uses them.
    used={r.get('concept_id') for r in records.values()};registry.concepts={i:c for i,c in registry.concepts.items() if i in used}
    result=dict(profile='A',paper_id=pid,records=list(records.values()),relationships=list(links.values()),concepts=list(registry.concepts.values()),evidence=evmap,issues=issues,source_graph_digest=digest(graph),ontology_sha256=index.data['sha256'],policy='literature candidates; optional domain alignment; no fabricated specification or output')
    from .material_history import material_history
    result['material_history']=material_history(result)
    result['validation']=validate(result)
    return result

def validate(model):
    nodes={r['id']:r for r in model['records']};ev=model['evidence'];errors=[]; warnings=[]
    if len(nodes)!=len(model['records']):errors.append('duplicate record ID')
    for r in model['records']+model['relationships']:
        if not r['evidence_ids']:warnings.append({'id':r['id'],'reason':'missing_evidence'})
        for eid in r['evidence_ids']:
            if eid not in ev:errors.append('unknown evidence: '+eid)
        if 'source' in r and (r['source'] not in nodes or r['target'] not in nodes):errors.append('dangling edge: '+r['id'])
    def check_spans(value,owner):
        if isinstance(value,dict):
            if all(k in value for k in ('evidence_id','start','end','quote')):
                eid=value['evidence_id'];a,b=value['start'],value['end'];text=ev.get(eid,{}).get('sentence','')
                if not isinstance(a,int) or not isinstance(b,int) or not 0<=a<b<=len(text) or text[a:b]!=value['quote']:
                    errors.append('invalid evidence span: '+owner+':'+str(eid))
            for x in value.values():check_spans(x,owner)
        elif isinstance(value,list):
            for x in value:check_spans(x,owner)
    for r in model['records']:check_spans(r['data'],r['id'])
    # Process chronology separate from material identity (same physical sample can recur).
    adjacency={i:set() for i in nodes}
    for e in model['relationships']:
        if e['type']=='PRECEDES' and e['source'] in nodes and e['target'] in nodes:adjacency[e['source']].add(e['target'])
    from collections import deque
    indegree={i:0 for i in nodes}
    for targets in adjacency.values():
        for j in targets:indegree[j]+=1
    queue=deque(i for i,n in indegree.items() if n==0);count=0
    while queue:
        i=queue.popleft();count+=1
        for j in adjacency[i]:
            indegree[j]-=1
            if not indegree[j]:queue.append(j)
    if count!=len(nodes):warnings.append({'reason':'candidate_process_order_cycle'})
    # Strict integrity, flexible completeness: report invalid endpoints and references.
    concepts={c['id'] for c in model['concepts']}
    for r in nodes.values():
        if r.get('concept_id') and r['concept_id'] not in concepts:errors.append('unknown concept: '+r['id'])
    allowed={'HAS_INGREDIENT':({'ProcessRun'},{'IngredientRun'}),'REFERS_TO_MATERIAL':({'IngredientRun'},{'MaterialIdentity','MaterialRun'}),'REALIZES_SPECIFICATION':({'ProcessRun'},{'ProcessSpec'})}
    for e in model['relationships']:
        if e['type'] in allowed and e['source'] in nodes and e['target'] in nodes:
            a,b=allowed[e['type']]
            if nodes[e['source']]['type'] not in a or nodes[e['target']]['type'] not in b:errors.append('invalid role endpoints: '+e['id'])
    return {'structurally_valid':not errors,'errors':errors,'warnings':warnings,'record_counts':dict(Counter(r['type'] for r in nodes.values())),'verification_counts':dict(Counter(e['verification'] for e in model['relationships'])),'unmapped_concepts':sum(c['alignment_status']=='unmapped' for c in model['concepts'])}
