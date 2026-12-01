"""Native, schema-governed scientific property graph (no per-paper RDF/OWL lookup).

All assertions have one identity and an evidence-backed validation decision.
OWL is generated separately from the schema for interoperability, never used
as a prerequisite for representing a paper's scientific findings.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import re

from .io_utils import sha256_json, write_json
from .scientific_entity_identity import chemical_formula, extract_product_mentions, source_context
from .scientific_formula import find_formula_mentions, normalize_formula

VERSION = 'native-scientific-property-graph-3.0'
_ROLES = {'material':'Material','material_mention':'Material','sample':'Specimen','specimen':'Specimen',
          'product':'Product','process':'Process','process_step':'Process','method':'Method',
          'technique':'Method','property':'Property','measurement':'Measurement',
          'measurement_event':'Measurement','observation':'Observation','value':'Value',
          'condition':'Condition','fit':'Analysis','fit_result':'Analysis','analysis':'Analysis',
          'model':'Model','fitting_parameter':'Parameter','parameter':'Parameter',
          'publication':'Publication','evidence':'Evidence'}
_REL = {'has_specimen':'HAS_SPECIMEN','has_process':'HAS_PROCESS','uses_method':'USES_METHOD',
        'has_condition':'HAS_CONDITION','has_input':'HAS_INPUT','has_output':'HAS_OUTPUT',
        'has_property':'HAS_PROPERTY','has_measurement':'HAS_MEASUREMENT',
        'measures_property':'MEASURES_PROPERTY','has_result':'HAS_VALUE',
        'has_value':'HAS_VALUE','has_fitted_parameter':'HAS_PARAMETER',
        'previous_observation':'PREVIOUS_OBSERVATION','uses_model':'USES_MODEL',
        'has_analysis':'HAS_ANALYSIS','has_step':'HAS_STEP','precedes':'PRECEDES','derived_from':'DERIVED_FROM'}
_FORMULA = re.compile(r'(?<![A-Za-z])(?:[A-Z][a-z]?\s*\d*(?:\.\d+)?\s*){2,10}(?![A-Za-z])')
_SPEC = re.compile(r'\b(?:(?:single|polycrystalline|as[ -]?grown|as[ -]?synthesized|thin[ -]?film)\s+)?(?:crystal|sample|specimen|flake|wafer|pellet)s?\b',re.I)
_DISCOURSE = re.compile(r'\b(?:could|might|may|potentially|hypothesi[sz]e|predicted|assuming)\b',re.I)
_NONVALUE = re.compile(r'\b(?:no|not|without)\s+(?:detectable|measured|observed)\b',re.I)


def _key(prefix,*parts):
    return prefix+sha256('|'.join(map(str,parts)).encode()).hexdigest()[:20]


def load_graph_schema(path=None):
    import yaml
    path=Path(path or Path(__file__).resolve().parents[2]/'config'/'graph_schema.yaml')
    schema=yaml.safe_load(path.read_text(encoding='utf-8'))
    assert isinstance(schema,dict) and isinstance(schema.get('relationships'),dict)
    assert isinstance(schema.get('node_types'),dict)
    for rel,spec in schema['relationships'].items():
        if not re.fullmatch(r'[A-Z][A-Z0-9_]+',rel):raise ValueError('Unsafe relationship: '+rel)
        if not set(spec['from'])<=set(schema['node_types']) or not set(spec['to'])<=set(schema['node_types']):
            raise ValueError('Unknown graph endpoint role: '+rel)
    schema['fingerprint']=sha256_json(schema)
    return schema


def _evidence(structure):
    by_par={p.get('id'):p for p in structure.get('paragraphs', [])}
    return {str(e['id']):{'id':str(e['id']),'sentence':str(e.get('sentence') or ''),
             'paragraph_id':e.get('paragraph_id'),'page':e.get('page'),
             'section_role':e.get('section_role'),
             'source_kind':e.get('source_kind'),'section_id':e.get('section_id'),
             'preceding_source_id':e.get('preceding_source_id'),
             'following_source_id':e.get('following_source_id'),
             'preceding_sentence':e.get('preceding_sentence'),
             'following_sentence':e.get('following_sentence'),
             'span_start':e.get('span_start'),'span_end':e.get('span_end'),
             'caption_of':e.get('caption_of') or (by_par.get(e.get('paragraph_id')) or {}).get('caption_of')}
             for e in structure.get('semantic_evidence',[]) if e.get('id') and e.get('sentence')}


from .numeric_value import NUMBER
from .result_clauses import CHANGE, UNIT

_REPORTED_RESULT = re.compile(
    r"\b(?:obtained|reported|measured|estimated|calculated|observed|fitted)?\s*"
    r"(?:value\s+of|value\s+for|measurement\s+of|result\s+for)\s+"
    r"(?P<property>[A-Za-z][A-Za-z\- ]{2,68}?)\s+"
    r"(?:is|was|equals|=|:)\s*(?:approximately|about|nearly|~|≈)?\s*"
    rf"(?P<value>{NUMBER})(?![\d.]|\s+\d)\s*"
    rf"(?P<unit>{UNIT}|Å)?",re.I)


def _seed_registry(paper_id, structure):
    """Generic fallback candidates, no paper-, property-, or model-specific names.

    Evidence-bound scientific clauses may identify a measured result.  All
    other quantities, including applied-field settings, remain unassigned.
    """
    from .scientific_role_parser import infer_measurement_property,interpret_measurement_event
    from .scientific_context import quantities
    materials={};measurements=[]
    evidence=structure.get('semantic_evidence',[])
    for e in evidence:
        sentence=e.get('sentence') or ''
        for m in find_formula_mentions(sentence):
            formula=m['composition']['normalized']
            rec=materials.setdefault(formula,{'id':_key('MAT_',paper_id,formula),
                 'formula':formula,'name_in_paper':m['text'],'evidence_ids':[],
                 'composition':m['composition']})
            rec['evidence_ids'].append(e['id'])
    for rec in materials.values():rec['evidence_ids']=sorted(set(rec['evidence_ids']))
    for e in evidence:
        text=e.get('sentence','')
        source_formulas={m['composition']['normalized'] for m in find_formula_mentions(text)}
        mentioned=[r for formula,r in materials.items() if formula in source_formulas]
        mids=[r['id'] for r in mentioned] if len(mentioned)==1 else []
        changes = [m for m in CHANGE.finditer(text) if not re.search(r"\b(?:no|without)\s+(?:\w+\s+){0,3}$",text[max(0,m.start()-40):m.start()],re.I)
                   and ("anomaly" not in m["property"].lower() or
                        re.search(r"magnetization|susceptibility|specific.heat", text, re.I))]
        values=list(_REPORTED_RESULT.finditer(text)) + changes
        if len(values)==1:
            match=values[0]
            prop=match.group('property').strip(' ,.;:')
            if (prop and not re.search(r'\b(?:table|figure|study|samples|experiment)\b',prop,re.I)
                   and not re.search(r'\b(?:applied|held|fixed|maintained)\b',text[max(0,match.start()-60):match.end()],re.I)):
                measurements.append({'id':_key('MEAS_',paper_id,e['id'],prop),
                    'property_name_in_text':prop,'value_text':match.group('value'),
                    'unit':match.group('unit'),'evidence_ids':[e['id']],
                    'material_ids':mids,'sample_ids':[],
                    'scientific_role':{'role':'measured_result','basis':['explicit_value_of_property_grammar']}})
                continue
        # A measurement event can exist with *only* experimental conditions;
        # it is never reclassified as a numerical result.
        if re.search(r'\b(?:measurement|measured|curves?|plot|spectroscopy)\b',text,re.I):
            parsed=interpret_measurement_event(text,quantities(text))
            prop=parsed.get('measured_property')
            if prop and parsed.get('experimental_conditions'):
                conditions=[]
                for q in parsed['experimental_conditions']:
                    conditions.append({'name':'experimental setting','value_text':q['text'],
                                       'unit':None,'scientific_role':'experimental_condition'})
                measurements.append({'id':_key('MEAS_',paper_id,e['id'],prop),
                    'property_name_in_text':prop,'value':None,
                    'evidence_ids':[e['id']],'material_ids':mids,'sample_ids':[],
                    'conditions':conditions,
                    'scientific_role':{'role':'measurement_event','basis':['observable_and_setting_grammar']}})
    return {'pass1':{'materials':list(materials.values()),'samples':[], 'process_steps':[]},
            'pass2':{'measurements':measurements}}


def _node(nid,role,label,eids,attrs=None,origin='algorithmic'):
    return {'id':str(nid),'type':role,'label':str(label or role),
            'evidence_ids':sorted(set(eids)), 'attributes':deepcopy(attrs or {}),
            'extraction_origin':origin}


def _edge(src,typ,dst,eids,proof,origin='algorithmic',attrs=None,source_ids=None):
    return {'id':_key('NGE_',src,typ,dst,tuple(sorted(set(eids)))),
            'source':str(src),'type':typ,'target':str(dst),
            'evidence_ids':sorted(set(eids)),'parsing_proof':str(proof or ''),
            'extraction_origin':origin,'source_graph_edge_ids':sorted(set(source_ids or [])),
            'attributes':deepcopy(attrs or {}), 'status':'candidate',
            'blockers':[], 'verification':{}}


def native_from_semantic_graph(paper_id,semantic_graph,structure,schema=None):
    """Convert existing generic source graph; not ontology-dependent.

    Legacy ontology IRIs are intentionally dropped; they may be retained in
    source audit input but never determine publication eligibility.
    """
    schema=schema or load_graph_schema()
    evidence=_evidence(structure)
    nodes={}; edges={}; diagnostics=[]
    original_evidence=_evidence(structure)
    for raw_diag in semantic_graph.get('diagnostics', []):
        diag=deepcopy(raw_diag)
        reason=diag.get('reason')
        parts=[paper_id,reason,diag.get('evidence_id'),diag.get('record_id'),diag.get('observation_id')]
        if diag.get('event_id') or diag.get('trigger'):parts.extend([diag.get('event_id'),(diag.get('trigger') or {}).get('start')])
        diag['id']=_key('NGAP_',*parts)
        section=original_evidence.get(diag.get('evidence_id'),{}).get('section_role')
        diag['severity']=('informational' if reason in ('previous_observation_source_only_no_verified_comparison',)
                         or raw_diag.get('severity')=='informational' or section in ('introduction','references','acknowledgements')
                         else 'blocking')
        diag['evidence_ids']=diag.get('evidence_ids') or ([diag['evidence_id']] if diag.get('evidence_id') else [])
        diagnostics.append(diag)
    aliased={}
    for raw in semantic_graph.get('nodes',[]):
        role=raw.get('role');typ=_ROLES.get(role)
        if role=='material_mention':
            orig=(raw.get('attributes') or {}).get('source_material_id')
            if orig:aliased[raw['id']]=orig
            continue
        if typ is None:
            diagnostics.append({'id':_key('NGAP_',paper_id,'unsupported_extracted_role',raw.get('id')),
                                'severity':'blocking','reason':'unsupported_extracted_role',
                                'raw_role':role,'node_id':raw.get('id'),
                                'evidence_ids':raw.get('evidence_ids',[])})
            continue
        ids=set(raw.get('evidence_ids') or []) & evidence.keys()
        if not ids:continue
        nodes[raw['id']]=_node(raw['id'],typ,raw.get('label'),ids,raw.get('attributes'),raw.get('source_origin','algorithmic'))
    for raw in semantic_graph.get('edges',[]):
        left=aliased.get(raw.get('subject_id'),raw.get('subject_id'))
        right=aliased.get(raw.get('object_id'),raw.get('object_id'))
        role=raw.get('predicate_role');typ=_REL.get(role)
        if typ is None:
            diagnostics.append({'id':_key('NGAP_',paper_id,'unrecognized_relationship',raw.get('id')),
                                'severity':'informational' if role=='has_mention' else 'blocking',
                                'reason':('internal_material_mention_not_an_assertion' if role=='has_mention'
                                          else 'unrecognized_relationship'),
                                'raw_relation':role,'source_edge':raw.get('id'),
                                'evidence_ids':raw.get('evidence_ids',[])})
            continue
        if left==right or left not in nodes or right not in nodes:
            diagnostics.append({'id':_key('NGAP_',paper_id,'missing_or_identical_endpoint',raw.get('id')),
                                'severity':'blocking','reason':'missing_or_identical_endpoint',
                                'source_edge':raw.get('id'),'relation':role,
                                'evidence_ids':raw.get('evidence_ids',[])})
            continue
        ids=sorted(set(raw.get('evidence_ids') or []) & evidence.keys())
        if not ids:continue
        attrs=raw.get('attributes') or {}
        proof=raw.get('parsing_proof') or 'candidate_unverified'
        origin=raw.get('source_origin') or 'algorithmic'
        # A measurement yields an observation; its numerical value belongs to
        # that observation, never directly to a measurement activity.
        if role=='has_result' and nodes[left]['type']=='Measurement' and nodes[right]['type']=='Value':
            obsid=_key('OBS_',paper_id,left,right,tuple(ids))
            nodes[obsid]=_node(obsid,'Observation','Reported measurement value',ids,
                              {'source_measurement_id':left},origin)
            pair=[_edge(left,'HAS_OBSERVATION',obsid,ids,proof,origin,source_ids=[raw['id']]),
                  _edge(obsid,'HAS_VALUE',right,ids,proof,origin,source_ids=[raw['id']])]
            prop_edges=[e for e in semantic_graph.get('edges',[])
                        if e.get('subject_id')==left and e.get('predicate_role')=='measures_property']
            for pe in prop_edges:
                prop=aliased.get(pe.get('object_id'),pe.get('object_id'))
                if prop in nodes and nodes[prop]['type']=='Property':
                    pair.append(_edge(obsid,'HAS_PROPERTY',prop,ids,
                                     'derived_from_explicit_measurement_property_and_value',origin,
                                     source_ids=[raw['id'],pe['id']]))
            for e in pair:edges[e['id']]=e
            continue
        if role=='has_result' and nodes[left]['type']=='Analysis' and nodes[right]['type']=='Value':
            params=[e for e in semantic_graph.get('edges',[])
                    if e.get('subject_id')==left and e.get('predicate_role')=='has_fitted_parameter'
                    and set(e.get('evidence_ids',[])) & set(ids)]
            if len(params)==1:
                param=params[0].get('object_id')
                if param in nodes and nodes[param]['type']=='Parameter':
                    e=_edge(param,'HAS_VALUE',right,ids,proof,origin,source_ids=[raw['id'],params[0]['id']]);edges[e['id']]=e
                    continue
            diagnostics.append({'id':_key('NGAP_',paper_id,'ambiguous_fitting_parameter_for_value',raw['id']),
                                'severity':'blocking','reason':'ambiguous_fitting_parameter_for_value',
                                'source_edge':raw['id'],'parameter_count':len(params),
                                'evidence_ids':ids})
            continue
        e=_edge(left,typ,right,ids,proof,origin,attrs,source_ids=[raw.get('id')]);edges[e['id']]=e
    # Recognize commercial products without turning model designations into compounds.
    for eid,ev in evidence.items():
        for p in extract_product_mentions(ev['sentence']):
            nid=_key('PRODUCT_',paper_id,p['label'].casefold())
            if nid not in nodes:nodes[nid]=_node(nid,'Product',p['label'],[eid],{'product_role':p['role']})
            else:nodes[nid]['evidence_ids']=sorted(set(nodes[nid]['evidence_ids'])|{eid})
    # Link only evidence actually used by scientific graph assertions.
    # Every scientific activity and observation receives an auditable source
    # edge; arbitrary background sentences do not become Neo4j graph nodes.
    used=set(x for e in edges.values() for x in e['evidence_ids'])
    pn=_key('PUB_',paper_id)
    if used:
        nodes[pn]=_node(pn,'Publication',paper_id,sorted(used)[:1],{'paper_id':paper_id})
    for eid in sorted(used):
        ev=evidence[eid]
        evid=_key('EVID_',paper_id,eid)
        nodes[evid]=_node(evid,'Evidence',ev['sentence'],[eid],{'page':ev['page'],'paragraph_id':ev['paragraph_id']})
        edge=_edge(evid,'FROM_PUBLICATION',pn,[eid],'provenance_record')
        edges[edge['id']]=edge
    supported=set()
    for edge in list(edges.values()):
        if edge['type'] in ('FROM_PUBLICATION','SUPPORTED_BY'):continue
        for nodeid in (edge['source'],edge['target']):
            if nodes[nodeid]['type'] not in ('Process','Measurement','Analysis','Observation'):
                continue
            for eid in edge['evidence_ids']:
                evkey=_key('EVID_',paper_id,eid)
                k=(nodeid,eid)
                if k in supported or evkey not in nodes:continue
                supported.add(k)
                source_edge=_edge(nodeid,'SUPPORTED_BY',evkey,[eid],'provenance_record')
                edges[source_edge['id']]=source_edge
    preliminary={'store_type':'native_property_graph','version':VERSION,'schema_version':schema['schema_version'],
            'schema_fingerprint':schema['fingerprint'],'paper_id':paper_id,
            'nodes':list(nodes.values()),'relationships':list(edges.values()),
            'evidence':list(evidence.values()),'diagnostics':diagnostics,
            'resolution_history':[], 'origin_semantic_graph_version':semantic_graph.get('version'),
            'publication':{'ready':False,'reason':'not_validated'}}
    from .native_scientific_discourse import augment_native_graph
    return augment_native_graph(preliminary,structure)


def build_native_graph(paper_id,structure,*,registry=None,extra_semantic_graph=None,schema=None,paragraph_report=None):
    """Create one candidate graph using existing general parser and optional graph amendments."""
    from .scientific_semantic_graph import build_scientific_semantic_graph
    schema=schema or load_graph_schema()
    seed=registry or _seed_registry(paper_id,structure)
    # resolver=None is intentional: graph labels do not require OWL IRIs.
    if paragraph_report is not None:
        paragraph_report=deepcopy(paragraph_report)
        paragraph_report['extended_schema']=all(r in schema['relationships'] for r in ('HAS_STEP','PRECEDES','DERIVED_FROM'))
    sg=build_scientific_semantic_graph(paper_id,structure,seed,resolver=None,paragraph_report=paragraph_report)
    if extra_semantic_graph:
        src_nodes={n['id']:n for n in sg['nodes']}
        src_edges={e['id']:e for e in sg['edges']}
        evidence=_evidence(structure)
        for n in extra_semantic_graph.get('nodes',[]):
            if set(n.get('evidence_ids') or []) <= evidence.keys() and n.get('evidence_ids'):
                src_nodes.setdefault(n['id'],n)
        for e in extra_semantic_graph.get('edges',[]):
            if (e.get('subject_id') in src_nodes and e.get('object_id') in src_nodes
                    and set(e.get('evidence_ids') or [])<=evidence.keys() and e.get('evidence_ids')):
                src_edges.setdefault(e['id'],e)
        sg['nodes']=list(src_nodes.values());sg['edges']=list(src_edges.values())
    graph=native_from_semantic_graph(paper_id,sg,structure,schema)
    if paragraph_report is not None:
        graph['paragraph_report']=paragraph_report
    return graph


def _proof_supported(edge,source_sentence):
    proof=edge.get('parsing_proof','')
    if proof in ('','candidate_unverified','source_record_link','generic_passive_cue_unverified'):
        return False
    # Grammar, explicit text, and source-structured table record proofs are
    # independently observable; confidence or model agreement is not proof.
    return proof.startswith(('explicit_','literal_','same_clause_','same_sentence_',
           'source_table_','single_clause_','locally_explicit_',
           'derived_from_explicit_','source_grounded_','provenance_record',
           'source_mention_record','literal_caption_','literal_numbered_',
           'literal_source_object_','literal_caption_panel_'))


def validate_native_graph(graph,schema=None,decisions=None):
    """Validate relationships first, derive publication from graph decisions.

    A decision may explicitly exclude a disputed extraction with a reason; it
    cannot override type/evidence failures or force canonical publication.
    """
    schema=schema or load_graph_schema()
    if graph.get('schema_fingerprint')!=schema['fingerprint']:
        raise ValueError('Native graph schema changed. Rebuild or migrate before validating.')
    out=deepcopy(graph);nodes={n['id']:n for n in out['nodes']}
    evidence={e['id']:e for e in out['evidence']}
    decisions=decisions if decisions is not None else graph.get('gap_decisions', {})
    decisions=decisions or {}
    if isinstance(decisions,list):decisions={d['edge_id']:d for d in decisions}
    out['gap_decisions']=deepcopy(decisions)
    gaps=[];statuses=Counter()
    for e in out['relationships']:
        errors=[];typ=e['type'];s=nodes.get(e['source']);o=nodes.get(e['target'])
        spec=schema['relationships'].get(typ)
        if spec is None:errors.append('unregistered_relationship')
        elif not s or not o:errors.append('missing_endpoint')
        elif s['type'] not in spec['from'] or o['type'] not in spec['to']:
            errors.append('invalid_endpoint_types')
        ids=e.get('evidence_ids') or []
        if not ids or any(x not in evidence for x in ids):errors.append('missing_source_evidence')
        src=' '.join(evidence[x]['sentence'] for x in ids if x in evidence)
        if typ not in ('FROM_PUBLICATION','HAS_VALUE') and not _proof_supported(e,src):
            errors.append('insufficient_relationship_evidence')
        if typ=='HAS_VALUE' and o and o['type']=='Value':
            value=(o.get('attributes') or {}).get('value')
            if value is None or not any(str(value).strip().replace('−','-') in evidence[x]['sentence'].replace('−','-')
                                        for x in ids if x in evidence):
                errors.append('numeric_value_not_literal_in_source')
        # Unverified previous claims, citations, or interpreted causality are never
        # promoted just because their labels fit this graph schema.
        if typ=='PREVIOUS_OBSERVATION':errors.append('prior_observation_needs_source_comparison')
        bundle=(e.get('attributes') or {}).get('evidence_bundle')
        if e.get('parsing_proof')=='explicit_paragraph_local_candidate':
            from .paragraph_graph import verify_explicit_edge
            if not verify_explicit_edge(e,nodes,evidence):errors.append('paragraph_local_proof_not_supported')
        if bundle is not None:
            for b in bundle:
                ref=evidence.get(b.get('evidence_id'));a=b.get('start');z=b.get('end')
                if (not ref or b.get('evidence_id') not in ids or not isinstance(a,int) or not isinstance(z,int)
                        or not 0<=a<z<=len(ref['sentence']) or ref['sentence'][a:z]!=b.get('quote')):
                    errors.append('invalid_context_evidence_span')
            if (e.get('attributes') or {}).get('contextual_candidate'):
                errors.append('contextual_relation_requires_review')
        if e.get('extraction_origin')=='llm':
            errors.append('llm_relation_not_independently_verified')
        # Qualified, conditional and negated *physical* relationships are not
        # published as unqualified findings. Their source-grounded claim node
        # is an independently publishable attributed statement instead.
        attached=[nodes[x] for x in e.get('claim_ids',[]) if x in nodes and nodes[x]['type']=='ScientificClaim']
        qualified=(typ not in ('CITES','CITED_WORK','REFERS_TO','CAPTION_OF','DESCRIBES',
                               'ABOUT','HAS_INTERPRETATION','SUPPORTED_BY','FROM_PUBLICATION')
                   and any((c.get('attributes') or {}).get('author_stance') in ('tentative','conditional')
                           or (c.get('attributes') or {}).get('polarity')=='negative'
                           for c in attached))
        decision=decisions.get(e['id']) or {}
        if decision.get('decision')=='exclude':
            if not str(decision.get('reason') or '').strip():errors.append('exclusion_requires_reason')
            else:
                e['status']='excluded';e['blockers']=[]
                e['verification']={'decision':'excluded','reason':decision['reason']}
                statuses['excluded']+=1;continue
        # Unsupported physical relationships remain blocking even if a claim
        # node exists. A successfully parsed qualified assertion can instead
        # live as author-attributed claim evidence, not an unconditional edge.
        if qualified and not errors:
            e['status']='qualified';e['blockers']=[]
        else:
            e['status']='verified' if not errors else 'candidate'
            e['blockers']=sorted(set(errors))
        e['verification']={'source_evidence_checked':not ('missing_source_evidence' in errors),
                           'graph_schema_checked':not any(x in errors for x in ('missing_endpoint','invalid_endpoint_types','unregistered_relationship')),
                           'relationship_evidence_checked':not ('insufficient_relationship_evidence' in errors),
                           'automatically_verified':not errors}
        statuses[e['status']]+=1
        if errors:
            gaps.append({'gap_id':_key('NGAP_',out['paper_id'],'edge_validation',e['id']),
                         'edge_id':e['id'],'relationship':typ,
                         'subject':s['label'] if s else e['source'],
                         'object':o['label'] if o else e['target'],
                         'evidence_ids':ids,'reason_codes':e['blockers'],
                         'proposed_category':('relationship_parse' if 'insufficient_relationship_evidence' in errors
                             else 'missing_endpoint' if 'missing_endpoint' in errors
                             else 'graph_schema_or_value'),
                         'recommended_action':'Verify source and correct/exclude this candidate before Neo4j upload'})
    # A source-graph parse gap is not silently discarded merely because the
    # resulting invalid edge could not be represented in the native schema.
    for diagnostic in out.get('diagnostics', []):
        if diagnostic.get('severity')!='blocking':continue
        gap_id=diagnostic['id']
        decision=decisions.get(gap_id) or {}
        if decision.get('decision')=='exclude' and str(decision.get('reason') or '').strip():
            diagnostic['resolution']={'decision':'exclude','reason':decision['reason']}
            continue
        gaps.append({'gap_id':gap_id,'reason_codes':[diagnostic['reason']],
                     'proposed_category':'source_relation_or_endpoint',
                     'evidence_ids':diagnostic.get('evidence_ids',[]),
                     'relationship':diagnostic.get('raw_relation') or diagnostic.get('relation') or '',
                     'subject':diagnostic.get('verb') or diagnostic.get('record_id') or '',
                     'object':'',
                     'recommended_action':'Repair the source role/endpoint parsing or document exclusion for a non-assertion'})
    # Detect incomplete records only where the extractor already asserted a
    # quantitative observation (not for every paper sentence without a number).
    by_src=defaultdict(set)
    for edge in out['relationships']:
        if edge['status']=='verified':by_src[edge['source']].add(edge['type'])
    for node in out['nodes']:
        if node['type']=='Measurement' and any(e['status']!='excluded' and e['source']==node['id'] and e['type']=='HAS_OBSERVATION'
                                                   for e in out['relationships']):
            if 'MEASURES_PROPERTY' not in by_src[node['id']]:
                gaps.append({'gap_id':_key('NGAP_',out['paper_id'],'missing_measured_property',node['id']),
                             'node_id':node['id'],'reason_codes':['missing_measured_property'],
                             'proposed_category':'incomplete_measurement',
                             'recommended_action':'Link the measured property with source evidence or explicitly exclude the record'})
        if node['type']=='Observation' and any(e['status']!='excluded' and e['source']==node['id'] and e['type']=='HAS_VALUE'
                                                   for e in out['relationships']):
            if 'HAS_PROPERTY' not in by_src[node['id']]:
                gaps.append({'gap_id':_key('NGAP_',out['paper_id'],'missing_observation_property',node['id']),
                             'node_id':node['id'],'reason_codes':['missing_observation_property'],
                             'proposed_category':'incomplete_observation',
                             'recommended_action':'Link the observation to its property or exclude the record'})
    out['gaps']=gaps
    # A scientifically meaningful attributed claim is publishable when its
    # original textual provenance was verified, even if no measurement or
    # bibliographic citation exists. That is NOT proof the proposition is true.
    claim_support={e['source'] for e in out['relationships']
                   if e['status']=='verified' and e['type']=='SUPPORTED_BY'}
    supported_claims=sum(n['type']=='ScientificClaim' and n['id'] in claim_support
                         for n in out['nodes'])
    scientific_count=sum(e['status']=='verified' and e['type'] not in
                         ('FROM_PUBLICATION','SUPPORTED_BY','CITES','CITED_WORK',
                          'CAPTION_OF','HAS_PART','REFERS_TO','DESCRIBES','ABOUT')
                         for e in out['relationships']) + supported_claims
    qualified_claims=sum(n['type']=='ScientificClaim' and
            (n.get('attributes') or {}).get('author_stance') in ('tentative','conditional')
            for n in out['nodes'])
    out['validation']={'version':'native-schema-evidence-3.0',
                       'qualified_claim_records':qualified_claims,
                       'attributed_source_claims':supported_claims,
                       'ready':not gaps and scientific_count>0,
                       'counts':dict(statuses),'verified_scientific_relationships':scientific_count,
                       'unresolved_required_gaps':len(gaps),
                       'policy':'strict: no unresolved candidate relationships are uploaded'}
    out['publication']={'ready':out['validation']['ready'],'strict_completeness':True,
                        'unresolved_required_gaps':len(gaps)}
    return out


def apply_gap_decisions(graph,decisions,schema=None):
    """Only documented exclusions are accepted; 'accept' cannot bypass checks."""
    return validate_native_graph(graph,schema,decisions)


def native_review(graph):
    rows=[f'# SynthGraph native scientific graph — {graph["paper_id"]}',
          '',f'**Schema:** {graph["schema_version"]}',
          f'**Publication ready:** {graph.get("validation",{}).get("ready",False)}',
          f'**Validated links:** {graph.get("validation",{}).get("counts",{}).get("verified",0)}',
          f'**Unresolved required gaps:** {len(graph.get("gaps",[]))}',
          '', '## Missing relationships and graph-completion tasks',
          '| Gap ID | Relationship | Subject | Object | Why unresolved | Evidence |',
          '|---|---|---|---|---|---|']
    for g in graph.get('gaps',[]):
        rows.append('| '+ ' | '.join(str(g.get(k,'' )).replace('|','\\|') for k in
                        ('gap_id','relationship','subject','object'))+' | '+', '.join(g['reason_codes'])+
                    ' | '+', '.join(g.get('evidence_ids',[]))+' |')
    rows+=['','## Verified graph relationships',
           '| Source | Relationship | Target | Proof |','|---|---|---|---|']
    nodes={n['id']:n for n in graph.get('nodes',[])}
    for e in graph.get('relationships',[]):
        if e['status']!='verified' or e['type']=='FROM_PUBLICATION':continue
        rows.append('| '+' | '.join([nodes[e['source']]['label'].replace('|','\\|'),e['type'],
                    nodes[e['target']]['label'].replace('|','\\|'),e['parsing_proof']])+' |')
    rows+=['','## Scientific claim semantics',
           '| Claim | Kind | Author stance | Attribution | Citations | Extraction confidence |',
           '|---|---|---|---|---|---|']
    for n in graph.get('nodes',[]):
        if n['type']!='ScientificClaim':continue
        a=n.get('attributes') or {}
        rows.append('| '+' | '.join([n['label'][:135].replace('|','\\|').replace('\n',' '),
                     str(a.get('claim_kind')),str(a.get('author_stance')),
                     str(a.get('attribution')), ', '.join(map(str,a.get('citation_numbers',[]))),
                     str(a.get('extraction_confidence'))])+' |')
    rows+=['','## Interpretation policy','',
           'Verified here means the **source-supported graph structure**, not independent experimental truth.',
           'No paper RDF/TTL is generated. OWL is generated only from the schema for interoperability.',
           'Unresolved or excluded relations remain in the local JSON audit and are never uploaded.']
    return '\n'.join(rows)+'\n'


def save_native_graph(graph, directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    existing=directory/'scientific_fact_store.json'
    if existing.exists():
        from shutil import copy2
        previous=json.loads(existing.read_text(encoding='utf-8'))
        if (previous.get('store_type')!='native_property_graph' or
                previous.get('schema_version')!=graph.get('schema_version')):
            suffix=('legacy' if previous.get('store_type')!='native_property_graph'
                    else 'native_schema_'+str(previous.get('schema_version','unknown')).replace('.','_'))
            backup=directory/('scientific_fact_store_'+suffix+'.json')
            if not backup.exists():copy2(existing,backup)
            old_md=directory/'scientific_fact_store.md'
            markdown_backup=directory/('scientific_fact_store_'+suffix+'.md')
            if old_md.exists() and not markdown_backup.exists():
                copy2(old_md,markdown_backup)
    write_json(existing,graph)
    (directory/'scientific_fact_store.md').write_text(native_review(graph),encoding='utf-8')
    write_json(directory/'graph_gaps.json',{'paper_id':graph['paper_id'],'gaps':graph.get('gaps',[]),
                                            'summary':graph.get('validation',{})})
    return directory
