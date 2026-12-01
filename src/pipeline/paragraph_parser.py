"""V4 source-scoped, paragraph-aware scientific event candidate extraction.

This is a conservative rule-based baseline. Neither the model nor a lexical
ontology match can certify scientific truth. Replaying source corrections
rebuilds dependent records rather than silently retaining stale edges.
"""
from collections import Counter, defaultdict
import re
from .discourse_context import DiscourseContext
from .scientific_event_frames import ScientificEvent, stable_id, span
from .event_classifier import classify
from .specimen_lineage import mentions
from .coreference_resolver import resolve
from .scientific_formula import find_formula_mentions
from .scientific_context import quantities
from .result_clauses import CHANGE
from .scientific_role_parser import classify_quantity
from .scientific_token_repair import normalization_candidates
from .scientific_entity_identity_elements import ELEMENTS

_SKIP={'references','acknowledgements','author_info','front_matter_meta'}
_NONPROSE={'reference','bibliographic_entry','figure','table','caption','equation','list_item'}
_PROCESS={'processing','composite','ambiguous'}
_ORDER=re.compile(r'\b(?:then|thereafter|followed by|first|subsequently)\b',re.I)
_COORD=re.compile(r'\b(?:and|then|thereafter|followed by|subsequently)\b',re.I)
_SCOPE=re.compile(r'\b(?:previously|literature|et al\.|may|might|could|not|never|if|unless|would)\b',re.I)


def _ordered_evidence(structure):
    rows=list(structure.get('semantic_evidence',[]))
    porder={p['id']:i for i,p in enumerate(structure.get('paragraphs',[]))}
    if not porder:return rows
    # Stable source order; offsets absent from synthetic fixtures stay stable.
    return [e for _,e in sorted(enumerate(rows),key=lambda x:(porder.get(x[1].get('paragraph_id'),len(porder)),x[1].get('span_start') if isinstance(x[1].get('span_start'),int) else x[0],x[0]))]


def _parts(m):
    return {'role':'processed_specimen','entity_id':m['resolved_entity_id'],'mention':m['span'],'antecedent':m.get('antecedent_evidence')}


def _candidate_materials(e):
    text=e['sentence']; rows=[]
    for f in find_formula_mentions(text):
        rows.append({'role':'input_material','formula':f['composition']['normalized'],'mention':span(e,f['start'],f['end'])})
    # Element symbols explicitly defined in parentheses, not arbitrary capitals.
    for m in re.finditer(r'\b[A-Z][a-z]{2,20}\s*\(([A-Z][a-z]?)\)',text):
        if m[1] in ELEMENTS:rows.append({'role':'input_material','formula':m[1],'mention':span(e,m.start(1),m.end(1))})
    return rows


def _respectively(e, ev):
    text=e['sentence']
    # General equal-length lists of temperatures and durations with units on
    # each item. Shared trailing units are deliberately left for review.
    tpat=r'\d+(?:\.\d+)?\s*°\s*C';dpat=r'\d+(?:\.\d+)?\s*h\b'
    def listpat(p):return p+r'(?:\s*,\s*'+p+r')*\s*,?\s*and\s*'+p
    m=re.search(r'(?P<t>'+listpat(tpat)+r').*?(?P<d>'+listpat(dpat)+r')\s*,?\s*respectively',text,re.I)
    if not m:return []
    ts=list(re.finditer(tpat,m['t']));ds=list(re.finditer(dpat,m['d']))
    if len(ts)!=len(ds) or not 2<=len(ts)<=20:return []
    ev.category='composite';ev.conditions=[];children=[]
    for j,(t,d) in enumerate(zip(ts,ds),1):
        c=ScientificEvent(stable_id('EV4_',ev.id,j),'Heating','processing',ev.trigger,participants=list(ev.participants),parent_event_id=ev.id,step_index=j,attribution=ev.attribution,resolution_status=ev.resolution_status,ontology=ev.ontology)
        c.conditions=[{'kind':kind,'span':span(e,m.start(group)+v.start(),m.start(group)+v.end()),'status':'paired_list_candidate'} for kind,group,v in [('temperature','t',t),('duration','d',d)]]
        if children:c.preceding_event_ids=[children[-1]['id']]
        children.append(c.record())
    return children


def parse_paragraphs(paper_id, structure, *, window=3, ontology=None, decisions=None):
    decisions=decisions or {}; used_decisions=set()
    if window<0:raise ValueError("context window must be nonnegative")
    ctx=DiscourseContext(window=window);events=[];entities={};diagnostics=[];packets=[];mentions_log=[];snapshots={};tokens=[];repairs=[];material_index={};classifications=[]
    evidence=_ordered_evidence(structure); by_par=defaultdict(list)
    for e in evidence:
        by_par[e.get('paragraph_id')].append(e)
        if e.get('source_kind') in _NONPROSE or e.get('section_role') in _SKIP:continue
        for f in find_formula_mentions(e.get('sentence','')):
            formula=f['composition']['normalized'];material_index.setdefault(formula,[]).append(span(e,f['start'],f['end']))
    for e in evidence:
        text=e.get('sentence',''); eid=e['id'];ctx.enter(e)
        if e.get('section_role') in _SKIP:continue
        snapshots[eid]=ctx.snapshot();tokens.extend(span(e,m.start(),m.end()) for m in re.finditer(r'\w+|[^\w\s]',text))
        repairs.extend(dict(r,evidence_id=eid) for r in normalization_candidates(text))
        hits=classify(text,e.get('section_role'))
        prior_method = re.search(r"\bsimilar to (?:our |the )?(?:recent |previous |reported )",text,re.I)
        if prior_method:
            hits = [h for h in hits if h["start"] < prior_method.start()]
        if e.get('source_kind') in _NONPROSE:
            classifications.extend(dict(h,evidence_id=eid,category='source_object_reference') for h in hits);continue
        local=[]
        for m in mentions(e):
            # A formula does not prove two physically distinct specimens are identical.
            # Definite composition-matched references may resolve only if unique.
            scope=[r for r in ctx.recent if not m['formula'] or r.get('formula')==m['formula']]
            antecedent,ranked=resolve(m['label'],scope,focus_id=ctx.focus_id) if m['definite'] else (None,[])
            m['antecedent_candidates']=ranked
            decision=decisions.get(m['id'])
            if decision:
                selected=next((r for r in ranked if r['entity_id']==decision.get('entity_id')),None)
                if not selected or not str(decision.get('reason','')).strip():raise ValueError('Invalid reviewed antecedent decision: '+m['id'])
                antecedent=selected;used_decisions.add(m['id']);m['review_decision']=decision
            if antecedent:
                m['resolved_entity_id']=antecedent['entity_id'];m['antecedent_evidence']=antecedent['evidence']
            elif m['definite'] and ranked:m['resolved_entity_id']=None
            else:
                # An explicit specimen noun is source-supported, even if its
                # lineage is unknown. Definite unresolved identity is flagged.
                m['resolved_entity_id']=m['id'];m['identity_status']='new_candidate' if not m['definite'] else 'unresolved_identity_candidate';entities[m['id']]=m
                # An explicit result noun may identify a previously implicit output.
                # Link it to the last compatible preparation event as a candidate.
                if m['kind']=='mixture' and 'resulting' in m['label'].lower():
                    prior=[x for x in ctx.events if x['event_type'] in ('Mixing','Grinding') and x['attribution']!='literature_or_uncertain']
                    if prior:
                        parent=prior[-1];m['identity_status']='derived_candidate';m['derived_from_event_id']=parent['id']
                        parent['outputs'].append({'entity_id':m['id'],'span':m['span'],'status':'cross_sentence_output_candidate'})
            local.append(m);mentions_log.append(m)
        active_hits=[]
        # Unknown legacy processing stems remain visible as specific review gaps.
        from .scientific_semantic_graph import _PROCESS_HINT
        for legacy in _PROCESS_HINT.finditer(text):
            if not any(h['start']<=legacy.start()<h['end'] for h in hits):
                hits.append({'type':legacy.group(),'category':'property' if legacy.group().lower()=='pressure' else 'specimen_reference' if legacy.group().lower() in ('mixture','mixtures') else 'process_reference' if legacy.group().lower()=='reaction' and re.match(r'\s+method\b',text[legacy.end():],re.I) else 'ambiguous','basis':'unclassified_process_lexeme','start':legacy.start(),'end':legacy.end(),'text':legacy.group()})
        hits.sort(key=lambda x:x['start'])
        for h in hits:
            classifications.append(dict(h,evidence_id=eid))
            if h['category'] in _PROCESS:active_hits.append(h)
            else:diagnostics.append({'evidence_id':eid,'reason':'non_processing_trigger','severity':'informational','classification':h['category'],'trigger':span(e,h['start'],h['end'])})
        prev=None; produced=[];material_parts=_candidate_materials(e)
        for i,h in enumerate(active_hits):
            typ=h['type'];ev=ScientificEvent(stable_id('EV4_',paper_id,eid,h['start']),typ,h['category'],span(e,h['start'],h['end']))
            ev.attribution='literature_or_uncertain' if _SCOPE.search(text) or e.get('section_role')=='introduction' else 'reported_or_unspecified'
            # Restrict participant search to this clause, not arbitrary sentence nouns.
            clause_start=max(text.rfind(';',0,h['start'])+1, prev.trigger['end'] if prev else 0)
            nearby=[m for m in local if clause_start<=m['span']['start'] and m['span']['end']<=h['start'] and m['resolved_entity_id']]
            nearest=nearby[-1] if nearby else None
            coordinated=bool(prev and _COORD.search(text[prev.trigger['end']:h['start']]))
            if coordinated and prev.outputs:
                out=prev.outputs[-1];ev.participants=[{'role':'processed_specimen','entity_id':out['entity_id'],'mention':out['span'],'antecedent':out['span']}]
            elif nearest and len({m['resolved_entity_id'] for m in nearby})==1:
                ev.participants=[_parts(nearest)]
            elif coordinated and prev.participants and not nearby:ev.participants=list(prev.participants)
            elif typ in ('Mixing','Grinding','Weighing') and material_parts:ev.participants=list(material_parts)
            elif (re.search(r'\b(?:heating|cooling)\b',h['text'],re.I) or h['category']=='composite') and not nearby:
                # Implicit subject requires a unique active specimen, no forced recency winner.
                recent=[r for r in ctx.recent if r.get('identity_status')!='unresolved_identity_candidate']
                focused=[r for r in recent if r['id']==ctx.focus_id]
                chosen=focused or recent
                if len(chosen)==1:ev.participants=[{'role':'processed_specimen','entity_id':chosen[0]['id'],'mention':ev.trigger,'antecedent':chosen[0]['span']}]
            end=active_hits[i+1]['start'] if i+1<len(active_hits) else len(text)
            for m in local:
                if h['end']<=m['span']['start']<end and re.search(r'\binto\s+(?:\w+\s+){0,3}$',text[h['end']:m['span']['start']],re.I) and m['resolved_entity_id']:
                    ev.outputs.append({'entity_id':m['resolved_entity_id'],'span':m['span']});produced.append(m)
            change = CHANGE.search(text,h['end'],end)
            condition_end = change.start() if change else end
            if h["type"]=="Crystal growth":
                duration = re.search(r"(\d+(?:\.\d+)?\s+days?)\s+of\s+$",text[:h["start"]],re.I)
                if duration:
                    ev.conditions.append(dict(kind="duration",span=span(e,*duration.span(1)),status="explicit_duration"))
            for q in quantities(text[h['end']:condition_end]):
                a=h['end']+q['span_start'];b=h['end']+q['span_end']
                if any(a<f['end'] and f['start']<b for f in find_formula_mentions(text)):continue
                ev.conditions.append({'kind':q['quantity_kind'],'span':span(e,a,b),'status':'candidate','role_analysis':classify_quantity(text,{**q,'span_start':a,'span_end':b})})
            if prev and _ORDER.search(text[prev.trigger['end']:h['start']]):ev.preceding_event_ids=[prev.id]
            ref=re.search(r'\b(?:in the|the)\s+(first|second|third|fourth)\s+step\b',text,re.I)
            if ref:
                ev.step_index=['first','second','third','fourth'].index(ref.group(1).lower())+1
                matched=[x for x in ctx.events if x.get('step_index')==ev.step_index and x.get('event_type')=='Heating']
                if len(matched)==1:ev.parent_event_id=matched[0]['id']
            if ontology:ev.ontology=ontology.lookup(typ)
            uncertain_identity=any(entities.get(p.get('entity_id'),{}).get('identity_status')=='unresolved_identity_candidate' for p in ev.participants)
            ev.resolution_status='context_candidate' if ev.participants and not uncertain_identity else 'unresolved'
            if h['category']=='ambiguous' or ev.attribution=='literature_or_uncertain':ev.resolution_status='unresolved'
            children=_respectively(e,ev) if typ=='Heating' and 'respectively' in text.lower() else []
            row=ev.record();row['context_ordinal']=ctx.ordinal
            for c in children:c['context_ordinal']=ctx.ordinal
            events.append(row);events.extend(children);ctx.events.extend([row,*children]);prev=ev
            if ev.outputs and ev.attribution!='literature_or_uncertain':ctx.focus_id=ev.outputs[-1]['entity_id']
            # A quench may change state but cannot prove the product is the
            # same pellet identity. Clear focus until an explicit specimen is reintroduced.
            if ev.event_type=='Quenching':ctx.focus_id=None
            if ev.resolution_status=='unresolved':
                reason='ambiguous_event_classification' if h['category']=='ambiguous' else 'uncertain_attribution' if ev.attribution=='literature_or_uncertain' else 'ambiguous_antecedent' if len(nearby)>1 or nearest and len(nearest['antecedent_candidates'])>1 else 'unresolved_coreference' if uncertain_identity else 'missing_event_participant'
                diagnostics.append({'evidence_id':eid,'event_id':ev.id,'reason':reason,'severity':'blocking','trigger':ev.trigger})
                packets.append({'packet_id':stable_id('PK4_',ev.id),'evidence_id':eid,'event':row,'current_paragraph':[{'id':x['id'],'sentence':x['sentence']} for x in by_par[e.get('paragraph_id')]],'preceding_context':snapshots[eid],'local_entities':local,'allowed_actions':['resolve_antecedent','resolve_event_reference','classify_event','split_event','bind_participants','bind_quantity','propose_entity','propose_ontology_mapping','propose_ontology_extension','reject_candidate','abstain']})
        # Only after processing this sentence may its mentions enter context.
        for m in local:
            if m.get('resolved_entity_id')==m['id'] and not _SCOPE.search(text) and e.get('section_role')!='introduction':ctx.remember(m)
        ctx.paragraphs.append({'evidence_id':eid,'paragraph_id':e.get('paragraph_id'),'sentence':text,'ordinal':ctx.ordinal})
    if set(decisions)-used_decisions:raise ValueError('Unknown or stale context decision IDs: '+str(sorted(set(decisions)-used_decisions)))
    return {'version':'paragraph-candidates-4.0','paper_id':paper_id,'material_index':material_index,'entities':list(entities.values()),'mentions':mentions_log,'events':events,'classifications':classifications,'normalizations':repairs,'diagnostics':diagnostics,'packets':packets,'tokens':tokens,'context_snapshots':snapshots,'summary':dict(Counter(d['reason'] for d in diagnostics)),'publication_policy':'staging_only'}


def reconcile(paper_id, structure, **kwargs):
    """Replay from original evidence after corrections; no stale dependent IDs."""
    return parse_paragraphs(paper_id, structure, **kwargs)
