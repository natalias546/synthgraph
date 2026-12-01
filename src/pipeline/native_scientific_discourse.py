"""Source-scoped claim modality, citations, layout anchors and ambiguity proposals.

Author certainty != extraction certainty != source provenance. Claims represent
what an author stated, not independent proof that a physical proposition is true.
No model is invoked, and no unverified language interpretation becomes fact.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re

from .graph_first import _key, _node, _edge
from .scientific_formula import find_formula_mentions

_CITES = re.compile(r'(?<![\w])\[(\d+(?:\s*[,;–-]\s*\d+)*)\]')
_SOURCE_REF = re.compile(r'\b(?:fig(?:ure)?s?|tab(?:le)?s?)\.?\s*(S?\d+[a-z]?)\s*(?:\(([a-d])\))?',re.I)
_HEDGE = re.compile(r'\b(?:may|might|could|possibly|potentially|perhaps|suggests?|implies?|appears?\s+to|likely|consistent\s+with|indicative\s+of|hypothesiz(?:ed|e))\b',re.I)
_STRONG = re.compile(r'\b(?:clearly|unambiguously|definitively|demonstrates?|proves?|evidently|strongly\s+suggests?)\b',re.I)
_CONDITIONAL = re.compile(r'\b(?:if|unless|provided\s+that|assuming|in\s+the\s+event\s+that|only\s+when)\b',re.I)
_NEG = re.compile(r'\b(?:no\s+(?:evidence|detectable|measurable)|not\s+(?:observed|detected|found|measured)|without|does\s+not|did\s+not|neither|absence\s+of)\b',re.I)
_PREVIOUS = re.compile(r'\b(?:previous(?:ly)?|earlier|prior\s+(?:work|stud(?:y|ies)|report)|literature|et\s+al\.)\b',re.I)
_RESULT = re.compile(r'\b(?:measure[ds]?|observed|obtained|found|determined|reported|shows?|exhibits?|calculated|estimated|indicat(?:es?|ing)|demonstrates?)\b',re.I)
_COMPARE = re.compile(r'\b(?:compared\s+with|whereas|consistent\s+with|in\s+agreement|unlike|similar\s+to|higher\s+than|lower\s+than)\b',re.I)
_EXPLAIN = re.compile(r'\b(?:due\s+to|attributed\s+to|arises?\s+from|suggests?|implies?|may\s+originate|is\s+caused)\b',re.I)
_FRAG = re.compile(r'^\s*(?:(?:\([a-h]\)|[a-h]\)|[•*-]|\d+\.)\s*|(?:at|for|with|under)\s+\d+|\b(?:temperature|field|pressure)\s+dependence\b)',re.I)
_MULTINOUN = re.compile(r'\b(?:sample|specimen|crystal|compound|layer|film|phase|substrate|contact|measurement|spectrum|figure|panel|magnetization|resistivity|band\s+gap|temperature|pressure|field|transport)\b',re.I)


def citation_numbers(text):
    out=[]
    for hit in _CITES.finditer(text or ''):
        content=hit.group(1).replace('–','-')
        for item in re.split(r'[,;]\s*',content):
            item=item.strip()
            if '-' in item:
                a,b=item.split('-',1)
                if a.isdigit() and b.isdigit() and 0<int(b)-int(a)<=30:
                    out.extend(range(int(a),int(b)+1))
            elif item.isdigit():out.append(int(item))
    return sorted(set(out))


def claim_semantics(sentence,source_role=None):
    text=str(sentence or '')
    hedges=[m.group(0) for m in _HEDGE.finditer(text)]
    assertive=[m.group(0) for m in _STRONG.finditer(text)]
    conditional=[m.group(0) for m in _CONDITIONAL.finditer(text)]
    negated=[m.group(0) for m in _NEG.finditer(text)]
    citations=citation_numbers(text)
    prior=bool(_PREVIOUS.search(text)) or (bool(citations) and source_role=='introduction')
    comparison=bool(_COMPARE.search(text))
    if conditional:stance='conditional'
    elif hedges:stance='tentative'
    elif assertive:stance='assertive'
    else:stance='reported'
    if comparison:kind='comparison'
    elif _EXPLAIN.search(text):kind='explanatory_hypothesis' if hedges else 'interpretation'
    elif _RESULT.search(text):kind='reported_observation'
    elif conditional:kind='conditional_claim'
    else:kind='scientific_claim'
    support=('cited_literature' if prior and citations else 'literature_attribution' if prior
             else 'source_results_discussion' if source_role in ('results','discussion')
             else 'source_methods' if source_role=='methods' else 'author_prose')
    return {'claim_kind':kind,'author_stance':stance,'polarity':'negative' if negated else 'positive',
            'conditional_scope':conditional,'hedge_cues':hedges,'assertive_cues':assertive,
            'negation_cues':negated,'citation_numbers':citations,
            'attribution':'cited_literature' if prior else 'current_or_unspecified',
            'evidence_support_type':support,
            'support_proof_status':'source_attributed_not_independent',
            'scientific_truth':'not_independently_verified',
            'extraction_confidence':'unscored_requires_calibration'}


def _references(structure):
    """Read real bibliography typography, including multiple references/paragraph.

    PDF text extraction frequently combines numbered references in one block
    or splits a reference across blocks. The separator must look like a
    reference number FOLLOWED BY author typography; arbitrary years, page
    ranges and issue numbers are not interpreted as reference IDs.
    """
    source=[p for p in structure.get('paragraphs',[])
            if p.get('kind')=='reference' or p.get('role')=='references']
    if not source:return {}
    text=' '.join(str(p.get('text') or '') for p in source)
    markers=re.compile(r'(?<![A-Za-z0-9])(?:\[(\d{1,3})\]|'
                       r'\((\d{1,3})\)|'
                       r'(\d{1,3})\.)(?=\s+[A-Z][A-Za-z.\-])')
    hits=list(markers.finditer(text));refs={}
    for i,m in enumerate(hits):
        number=int(next(x for x in m.groups() if x))
        body=text[m.start():(hits[i+1].start() if i+1<len(hits) else len(text))].strip()
        if number>0 and len(body)>12 and number not in refs:
            refs[number]={'text':body[:1800], 'paragraph_id':None,
                          'reference_parse_status':'numbered_bibliography_text_candidate'}
    return refs


def source_objects(structure):
    """Preserve separated captions with explicit figure/table-number anchoring."""
    objects={};links=[];index={}
    for kind in ('figures','tables'):
        typ='figure' if kind=='figures' else 'table'
        for raw in structure.get(kind,[]):
            label=raw.get('label','');caption=raw.get('caption','');identifier=raw.get('paragraph_id') or label
            oid=_key('SRC_',typ,identifier)
            objects[oid]={'id':oid,'kind':typ,'label':label or identifier,'page':raw.get('page'),
                          'paragraph_id':raw.get('paragraph_id'),'caption':caption,
                          'boxes':raw.get('boxes') or [],'rows':raw.get('rows') if typ=='table' else None}
            number=re.search(r'\b(S?\d+[a-z]?)\b',label,re.I)
            if number:index[(typ,number.group(1).casefold())]=oid
    paragraphs={p.get('id'):p for p in structure.get('paragraphs',[])}
    for obj in list(objects.values()):
        if obj['kind']=='table':
            parent=paragraphs.get(obj.get('paragraph_id')) or {}
            rows=parent.get('rows') or obj.get('rows') or []
            if isinstance(rows,list):
                for i,cells in enumerate(rows[:250]):
                    rid=_key('SRC_ROW_',obj['id'],i)
                    objects[rid]={'id':rid,'kind':'table_row','label':f'{obj["label"]} row {i+1}',
                                  'page':obj.get('page'),'paragraph_id':obj.get('paragraph_id'),
                                  'row_index':i,'cells':cells}
                    links.append({'source':obj['id'],'target':rid,'type':'HAS_PART','proof':'source_table_row_structure'})
        elif obj['kind']=='figure':
            caption=obj.get('caption') or ''
            for panel in sorted(set(re.findall(r'\(([a-h])\)',caption,re.I))):
                panel_id=_key('SRC_PANEL_',obj['id'],panel.casefold())
                objects[panel_id]={'id':panel_id,'kind':'figure_panel',
                    'label':f'{obj["label"]} panel ({panel})','page':obj.get('page'),
                    'paragraph_id':obj.get('paragraph_id'),'panel_label':panel}
                links.append({'source':obj['id'],'target':panel_id,
                              'type':'HAS_PART','proof':'literal_caption_panel_label'})
    for p in structure.get('paragraphs',[]):
        ref=p.get('caption_of')
        if p.get('kind')!='caption' or not ref:continue
        m=re.search(r'(figure|table)\s+(S?\d+[a-z]?)',ref,re.I)
        if not m:continue
        target=index.get((m.group(1).lower(),m.group(2).casefold()))
        cid=_key('SRC_', 'caption', p['id'])
        objects[cid]={'id':cid,'kind':'caption','label':p.get('text','')[:200],
                      'page':p.get('page'),'paragraph_id':p['id'],'caption':p.get('text','')}
        if target:links.append({'source':cid,'target':target,'type':'CAPTION_OF','proof':'literal_caption_number'})
    return objects,index,links


def ambiguity_reasons(evidence_row,graph,source_index=None):
    """Transparent proposal-routing cues, never a numeric pseudo-confidence."""
    sentence=evidence_row.get('sentence','')
    reasons=[]
    if _FRAG.search(sentence) or evidence_row.get('source_kind') in ('caption','list_item','footnote'):
        reasons.append('fragment_or_caption_requires_source_object')
    nouns=set(x.group().lower() for x in _MULTINOUN.finditer(sentence))
    formulas={x['composition']['normalized'] for x in find_formula_mentions(sentence)}
    if len(nouns)>=3:reasons.append('multiple_competing_scientific_nouns')
    if len(formulas)>1:reasons.append('multiple_chemical_materials')
    if re.search(r'\b(?:it|they|these|this\s+(?:result|behavior|sample|curve)|which|the\s+latter|the\s+former)\b',sentence,re.I):
        reasons.append('coreference_or_modifier_ambiguity')
    if sentence.count(',')>=3 and len(nouns)>=2:reasons.append('modifier_scope_ambiguity')
    return reasons


def augment_native_graph(graph,structure):
    """Add native qualified claims and source objects to the ONE graph.

    All direct scientific edges still need independent structural verification.
    Citation/claim edges certify authorship and textual reference only.
    """
    out=deepcopy(graph);pid=out['paper_id'];evidence={e['id']:e for e in out['evidence']}
    nodes={n['id']:n for n in out['nodes']};edges={e['id']:e for e in out['relationships']}
    source_index=source_objects(structure)
    objects,index,object_links=source_index
    para_eids=defaultdict(list)
    for row in evidence.values():para_eids[row.get('paragraph_id')].append(row['id'])
    for obj in objects.values():
        src_ids=para_eids.get(obj.get('paragraph_id'),[])
        if not src_ids and obj.get('caption'):
            # Source object can remain a local audit record without forged evidence IDs.
            continue
        nodes[obj['id']]=_node(obj['id'],'SourceObject',obj['label'],src_ids,
                {k:v for k,v in obj.items() if k not in ('id','label')},'source_structure')
    for link in object_links:
        if link['source'] in nodes and link['target'] in nodes:
            ids=nodes[link['source']]['evidence_ids'] or nodes[link['target']]['evidence_ids']
            if ids:
                edge=_edge(link['source'],link['type'],link['target'],ids,link['proof'],'source_structure')
                edges[edge['id']]=edge
    biblio=_references(structure)
    for eid,row in evidence.items():
        sentence=row['sentence'];kind=row.get('source_kind');role=row.get('section_role')
        if kind in ('bibliographic_entry','reference') or role in ('references','acknowledgements','author_info','front_matter'):
            continue
        # Keep non-scientific text locally; do not force it into a claim.
        if not (_RESULT.search(sentence) or _HEDGE.search(sentence) or _CONDITIONAL.search(sentence)
                or _STRONG.search(sentence) or _NEG.search(sentence) or _COMPARE.search(sentence)
                or _CITES.search(sentence) or kind in ('caption','list_item','footnote')):
            continue
        cid=_key('CLAIM_',pid,eid)
        stance=claim_semantics(sentence,role)
        reasons=ambiguity_reasons(row,out)
        stance['ambiguity_reasons']=reasons
        stance['preceding_evidence_id']=row.get('preceding_source_id')
        stance['following_evidence_id']=row.get('following_source_id')
        stance['support_context_sentence']=row.get('preceding_sentence') if (
            stance['assertive_cues'] and row.get('preceding_sentence')) else None
        stance['contextual_support_status']='unverified_context' if stance['support_context_sentence'] else 'not_found'
        nodes[cid]=_node(cid,'ScientificClaim',sentence,[eid],stance,'source_text')
        evid_id=_key('EVID_',pid,eid)
        if evid_id not in nodes:
            nodes[evid_id]=_node(evid_id,'Evidence',sentence,[eid],
                                {'page':row.get('page'),'paragraph_id':row.get('paragraph_id')})
        edge=_edge(cid,'SUPPORTED_BY',evid_id,[eid],'provenance_record','source_text')
        edges[edge['id']]=edge
        # A scientific edge may be associated with a claim even if its scientific
        # mapping remains blocked: preserve source interpretation separately.
        for edge in edges.values():
            if edge['type'] in ('SUPPORTED_BY','FROM_PUBLICATION','CAPTION_OF'):
                continue
            if eid in edge.get('evidence_ids',[]):
                edge.setdefault('claim_ids',[])
                if cid not in edge['claim_ids']:edge['claim_ids'].append(cid)
        for num in stance['citation_numbers']:
            citeid=_key('CITE_',pid,num)
            ref=biblio.get(num)
            nodes[citeid]=_node(citeid,'Citation',f'[{num}]',[eid],
                                {'number':num,'bibliographic_entry':ref['text'] if ref else None,
                                 'reference_status':'resolved_bibliography' if ref else 'unresolved_reference_marker'},
                                'source_text')
            citation_edge=_edge(cid,'CITES',citeid,[eid],'literal_numbered_citation','source_text')
            edges[citation_edge['id']]=citation_edge
        for m in _SOURCE_REF.finditer(sentence):
            # Match source objects by reference number, not physical proximity.
            pre=sentence[max(0,m.start()-8):m.start()+8].lower()
            typ='table' if 'tab' in m.group().lower() else 'figure'
            oid=index.get((typ,m.group(1).casefold()))
            if oid in nodes:
                link=_edge(cid,'REFERS_TO',oid,[eid],'literal_source_object_reference','source_text')
                edges[link['id']]=link
        if kind=='caption':
            ref=row.get('caption_of')
            # Paragraph source mapping is sufficient even when the caption text
            # has been split into a separate semantic evidence record.
            cobj=_key('SRC_','caption',row['paragraph_id'])
            if cobj in nodes:
                link=_edge(cid,'DESCRIBES',cobj,[eid],'literal_caption_paragraph','source_structure')
                edges[link['id']]=link
    # A paper containing only qualified discussion still has attributable
    # evidence and a source Publication node; it does not require a measurement.
    active_eids={e for edge in edges.values() for e in edge.get('evidence_ids',[])}
    pubid=_key('PUB_',pid)
    if active_eids and pubid not in nodes:
        nodes[pubid]=_node(pubid,'Publication',pid,sorted(active_eids)[:1],{'paper_id':pid})
    for eid in sorted(active_eids):
        evid_id=_key('EVID_',pid,eid)
        if evid_id in nodes and pubid in nodes:
            ed=_edge(evid_id,'FROM_PUBLICATION',pubid,[eid],'provenance_record')
            edges[ed['id']]=ed
    for number,bib in biblio.items():
        cited=_key('CITE_',pid,number)
        if cited not in nodes:continue
        priorid=_key('CITED_PUB_',pid,number)
        nodes[priorid]=_node(priorid,'Publication',bib['text'][:350],nodes[cited]['evidence_ids'],
                             {'reference_number':number,'bibliographic_entry':bib['text'],
                              'source_paper_id':pid,'attribution':'cited_publication'})
        ed=_edge(cited,'CITED_WORK',priorid,nodes[cited]['evidence_ids'],
                 'literal_numbered_citation_bibliography','source_text')
        edges[ed['id']]=ed
    # ABOUT is deliberately restricted to one unique, directly evidenced
    # scientific node. Multiple possible subjects remain LLM review packets.
    for claim in [n for n in nodes.values() if n['type']=='ScientificClaim']:
        eid=claim['evidence_ids'][0]
        same=[n for n in nodes.values() if n['type'] in ('Observation','Measurement','Process')
              and eid in n.get('evidence_ids',[])]
        if len(same)==1 and not claim['attributes'].get('ambiguity_reasons'):
            e=_edge(claim['id'],'ABOUT',same[0]['id'],[eid],
                    'source_grounded_unique_scientific_event','source_text')
            edges[e['id']]=e
    diagnostics=list(out.get('diagnostics') or [])
    for paragraph in structure.get('paragraphs',[]):
        if paragraph.get('kind')!='caption' or not paragraph.get('caption_of'):continue
        m=re.search(r'(figure|table)\s+(S?\d+[a-z]?)',paragraph['caption_of'],re.I)
        if not m:continue
        if (m.group(1).lower(),m.group(2).casefold()) not in index:
            diagnostics.append({'id':_key('NGAP_',pid,'unresolved_caption_target',paragraph.get('id')),
                'reason':'unresolved_caption_target','severity':'blocking',
                'paragraph_id':paragraph.get('id'),'target_label':paragraph['caption_of'],
                'evidence_ids':para_eids.get(paragraph.get('id'),[]),
                'why':'Source caption exists, but figure/table source object was not extracted'})
    have_bibliography=bool(biblio)
    if have_bibliography:
        for node in nodes.values():
            if node['type']!='Citation' or node['attributes'].get('reference_status')!='unresolved_reference_marker':
                continue
            diagnostics.append({'id':_key('NGAP_',pid,'unresolved_numbered_reference',node['id']),
                'reason':'unresolved_numbered_reference','severity':'blocking',
                'citation_number':node['attributes']['number'],'evidence_ids':node['evidence_ids']})
    out['diagnostics']=diagnostics
    out['nodes']=list(nodes.values());out['relationships']=list(edges.values())
    out['source_object_index']={f'{t}:{i}':v for (t,i),v in index.items()}
    out['claim_semantics_version']='native-claims-1.0'
    return out
