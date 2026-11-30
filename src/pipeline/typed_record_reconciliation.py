"""Reconcile *existing* source RDF record semantics with the authoritative fact store.

Only OWL vocabulary already declared by the active ontology may be attached.
The source RDF writer remains a provenance view; this module gives its fitting,
measurement, parameter and scientific-value records stable unified-store IDs.
No language-model call, fabricated ontology term, or invented scientific result.
"""
from __future__ import annotations

from copy import deepcopy
import re
from urllib.parse import quote

E = 'https://w3id.org/matsci/ontology/evidence/'
L = 'https://w3id.org/matsci/ontology/literature/'
X = 'https://w3id.org/matsci/ontology/extraction/'
SRC = 'https://w3id.org/matsci/instances/source/'
RECORD_POLICY_VERSION = 'generic-existing-owl-typed-records-2.0'


def _src_iri(paper_id: str, kind: str, identity: str) -> str:
    # EXACT same IRI recipe as source_rdf.write_source_rdf.
    return SRC + quote(str(paper_id), safe='') + '/' + kind + '/' + quote(str(identity), safe='')


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip().replace('−', '-').replace('–', '-')
    m = re.fullmatch(r'\s*([+-]?\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)\s*(?:\(\d+\))?\s*', text)
    if not m:
        return None
    try:
        return float(m.group(1).replace(' ', ''))
    except ValueError:
        return None


def _numeric_in_source(value, source: str) -> bool:
    """Numbers must occur literally in the supplied original evidence span."""
    try:
        target = float(value)
    except (TypeError, ValueError):
        return False
    for matched in re.finditer(r'(?<![A-Za-z0-9])[+−-]?\s*(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9])',source):
        candidate = _number(matched.group(0).replace('−','-'))
        if candidate is not None and abs(candidate-target) < max(1e-9,abs(target)*1e-8):
            return True
    return False


def _eids(st):
    return [e.get('evidence_id') for e in st.get('evidence', []) if e.get('evidence_id')]


def reconcile_typed_records(store: dict, resolver, *, structure: dict | None = None) -> dict:
    """In-place record reconciliation, safe to repeat and independent of origin.

    Returns summary.  Validated links are checked against OWL *again* downstream;
    reconciliation alone never grants canonical status.  The only classes here
    are real active OWL classes; no pseudo-OWL properties are minted.
    """
    from .ontology_semantic_index import OntologySemanticIndex
    from ..ontology_resolver.resolver import normalize

    idx = OntologySemanticIndex(resolver)
    classes = getattr(idx.ontology, 'classes', {}) if idx.ontology else {}
    paper = store.get('paper_id', '_')
    entities = store.setdefault('entities', [])
    by_id = {e['entity_id']:e for e in entities}
    count = 0
    typed = 0
    problems = 0
    linked = []
    fitted = {f.get('id'):f for f in (structure or {}).get('fitted_results', [])}

    def entity(identity, kind, label, class_iri, statement, *, source_kind=None, source_id=None, raw=None):
        nonlocal typed
        cls = classes.get(class_iri)
        if not cls or cls.deprecated:
            return None
        ev = deepcopy(statement.get('evidence') or [])
        if not ev:
            return None
        v = by_id.get(identity)
        if v is None:
            v = {'entity_id':identity, 'kind':kind, 'label':label, 'evidence':ev,
                 'source_record':deepcopy(raw or {}), 'ontology_class_iri':class_iri}
            entities.append(v); by_id[identity] = v; typed += 1
        # Existing entities may have less specific initial typing.  A verified
        # record identity is preferable to a class inferred from a surface name.
        v['record_class_iri'] = class_iri
        v['ontology_class_iri'] = class_iri
        v['ontology_alignment'] = {'iri':class_iri, 'label':cls.label,
            'status':'typed_existing_owl_record', 'method':'existing_owl_record_identity'}
        if source_kind and source_id:
            v['source_rdf_iri'] = _src_iri(paper, source_kind, source_id)
        if not v.get('evidence'):
            v['evidence'] = ev
        return v

    def link(spec_name, sid, oid, *, required=True):
        row = idx.record_relation(spec_name)
        if not row or sid not in by_id or oid not in by_id:
            return None
        subcls = by_id[sid].get('record_class_iri') or by_id[sid].get('ontology_class_iri')
        objcls = by_id[oid].get('record_class_iri') or by_id[oid].get('ontology_class_iri')
        checked = idx.verify_record_relation(spec_name, subcls, objcls)
        if not checked:
            return None
        return {'subject_id':sid,'predicate_iri':checked['property_iri'],
                'object_id':oid,'relation':spec_name,'required':required,
                'verification':'declared_existing_owl_property_with_subclass_compatible_endpoints'}

    def add_context_links(st, rid, raw, *, main_kind):
        """Explicit contextual records; no ungrounded inferred conditions."""
        additional=[]
        # The source must actually contain a material designation in the same
        # evidence text, not merely elsewhere in the paper. Source structures
        # may use a material formula rather than the actual specimen name.
        source=' '.join(e.get('full_sentence','') for e in st.get('evidence',[]))
        raw_materials=[str(raw.get(x) or '').strip() for x in
                       ('sample_name','material_name','material_formula')]
        mentions=[m for m in raw_materials if m and re.search(
            r'(?<![A-Za-z0-9])'+re.escape(m)+r'(?![A-Za-z0-9])',source,re.I)]
        if main_kind=='measurement' and not mentions:
            prev = (st.get('typed_record') or {}).get('measured_on_source') or {}
            term=str(prev.get('label') or '')
            if term and re.search(r'(?<![A-Za-z0-9])'+re.escape(term)+r'(?![A-Za-z0-9])',source,re.I):
                mentions=[term]
        if len(set(mentions)) == 1:
            mention=mentions[0]
            mention_id='MATERIALMENTION::'+rid
            row=entity(mention_id,'material_mention_record',mention,L+'MaterialMention',st,
                       source_kind='material_mention',source_id=rid,
                       raw={'surface':mention,'evidence_ids':_eids(st)})
            if row:
                edge=link('record_measured_on',rid,mention_id)
                if edge: additional.append(edge)
        if main_kind=='fit':
            # Generic: scientific models are source phrases, not a special HLN
            # branch. Prefer an exact existing model class; otherwise retain a
            # broad existing OWL model mention class if one is available.
            model_name = str(raw.get('fitted_model_name') or '').strip()
            # Source may use the acronym of an OWL-known model. The initials
            # must be fully supported by the original source and the model
            # phrase must resolve to one active class; no fuzzy expansion.
            acronym_parts=[w for w in re.findall(r'[A-Za-z]+', model_name)
                           if w.lower() not in ('model','method','theory','equation','fitting')]
            acronym=''.join(w[0].upper() for w in acronym_parts)
            source_model_proof = bool(model_name and (
                re.search(re.escape(model_name),source,re.I) or
                (2 <= len(acronym) <= 8 and re.search(r'(?<![A-Za-z])'+re.escape(acronym)+r'(?![A-Za-z])',source))))
            if source_model_proof:
                model_match=idx.exact_class(model_name,'theory_model')
                model_class=(model_match or {}).get('iri')
                if not model_class:
                    broad=idx.broad_class('theory_model')
                    model_class=(broad or {}).get('iri')
                if not model_class and X+'ScientificModelMention' in classes:
                    model_class=X+'ScientificModelMention'
                if model_class:
                    model_id='MODEL::'+rid
                    model=entity(model_id,'model_record',model_name,model_class,st,
                                 source_kind='model',source_id=rid,raw={'name':model_name})
                    if model:
                        edge=link('uses_fitting_model',rid,model_id,required=False)
                        if edge: additional.append(edge)
        conditions=raw.get('conditions') or []
        for n,condition in enumerate(conditions):
            if not isinstance(condition,dict):continue
            cname=str(condition.get('name') or condition.get('type') or '').strip()
            cvalue=str(condition.get('value_text') or condition.get('value') or '').strip()
            cunit=str(condition.get('unit') or '').strip()
            if not cname or not cvalue or not re.search(re.escape(cvalue),source):
                # Parsed table cell contents or evidence may be reformatted;
                # do not publish a condition unless the value is source-backed.
                continue
            cid='CONDITION::'+rid+'::'+str(n)
            con=entity(cid,'condition_record',f'{cname} = {cvalue} {cunit}'.strip(),
                       L+'ExperimentalConditionRecord',st,
                       source_kind='condition',source_id=rid+'_'+str(n),raw=condition)
            if con:
                edge=link('has_experimental_condition',rid,cid)
                if edge:additional.append(edge)
        return additional

    for st in store.get('statements', []):
        kind = st.get('kind')
        if kind not in ('fit_result','measurement','measurement_event','process_step'):
            continue
        count += 1
        raw = deepcopy(st.get('source_record') or {})
        record_id = st.get('source_record_id')
        ev_ids = _eids(st)
        if not ev_ids:
            continue
        # Old and new pipeline paths use the same source-record ID for fitting.
        if kind == 'fit_result':
            original_fit = fitted.get(record_id) or {}
            # A model may clarify wording, but a different number/symbol for
            # the same source-table row is NOT independently verified.
            if original_fit:
                old_number=_number(original_fit.get('value_text'))
                new_number=_number(raw.get('value_text'))
                old_symbol=str(original_fit.get('parameter_symbol') or '').strip()
                new_symbol=str(raw.get('parameter_symbol') or '').strip()
                if ((old_number is not None and new_number is not None and old_number != new_number) or
                    (old_symbol and new_symbol and old_symbol != new_symbol)):
                    st.setdefault('validation',{})['typed_record_reason']='modified_fit_conflicts_with_original_table_cell'
                    problems += 1;continue
            raw = {**original_fit, **raw}
            symbol = str(raw.get('parameter_symbol') or '').strip()
            value = str(raw.get('value_text') or '').strip()
            if (not symbol or _number(value) is None or
                not _numeric_in_source(_number(value),st.get('source_sentence',''))):
                st.setdefault('validation',{})['typed_record_reason']='no_verified_numeric_fit_parameter'
                problems += 1; continue
            fit_id = str(record_id or st['statement_id'])
            fit = entity(fit_id,'fit_result_record','Fitting result', E+'ModelFittingResultRecord',st,
                         source_kind='fit',source_id=fit_id,raw=raw)
            # The base fitted-parameter class is universally valid. Refine only
            # when a UNIQUE exact ontology term is explicitly supported by the
            # source; never equate a symbol with one specific scientific model.
            pclass = E+'FittedParameterDescription'
            parameter_name = str(raw.get('parameter_name') or '').strip()
            if parameter_name and re.search(re.escape(parameter_name),st.get('source_sentence',''),re.I):
                matches={iri:c for iri,c in classes.items()
                         if not c.deprecated and idx.is_subclass_of(iri,pclass) and
                         normalize(c.label)==normalize(parameter_name)}
                if len(matches)==1:pclass=next(iter(matches))
            param_id='FITPARAM::'+fit_id
            param = entity(param_id,'fitted_parameter_record',f'{symbol} = {value}',pclass,st,
                           source_kind='fitparameter',source_id=fit_id,
                           raw={'parameter_symbol':symbol,'value_text':value,'unit':raw.get('unit')})
            value_id='VALUE::'+fit_id
            val=entity(value_id,'scientific_value_record',str(value),X+'ScientificValueRecord',st,
                       source_kind='value',source_id=fit_id,
                       raw={'value_text':value,'value':_number(value),'unit':raw.get('unit'),
                            'uncertainty_notation':raw.get('uncertainty_notation')})
            if not (fit and param and val):
                problems += 1; continue
            primary=link('has_fitted_parameter',fit_id,param_id)
            value_link=link('has_reported_value',fit_id,value_id)
            if not (primary and value_link):
                st.setdefault('validation',{})['typed_record_reason']='active_owl_record_property_missing_or_incompatible'
                problems += 1; continue
            st['subject']={'id':fit_id,'label':'Fitting result','kind':'fit_result_record','status':'typed_record'}
            st['object']={'id':param_id,'label':f'{symbol} = {value}', 'kind':'fitted_parameter_record','status':'typed_record'}
            st['predicate']={'semantic_relation':'has_fitted_parameter', 'label':'has fitted parameter',
                'ontology_iri':primary['predicate_iri'], 'status':'typed_record_pending_validation',
                'alignment_method':'record_property_verified_against_active_owl'}
            st['typed_record']={'kind':'fit','status':'constructed_from_existing_source_record',
                'record_id':fit_id,'required_links':[primary,value_link],
                'value':_number(value),'unit':raw.get('unit'), 'symbol':symbol,
                'source_rdf_iri':fit['source_rdf_iri'], 'evidence_ids':ev_ids,
                'numeric_value_in_source':True,
                'model':raw.get('fitted_model_name'),'conditions':deepcopy(raw.get('conditions') or [])}
            st['typed_record']['required_links'].extend(add_context_links(st,fit_id,raw,main_kind='fit'))
            linked.append(st['statement_id'])
        elif kind == 'measurement':
            if _number(raw.get('value')) is None:
                # `value_text` is useful only if it can be parsed numerically.
                if _number(raw.get('value_text')) is None:
                    st.setdefault('validation',{})['typed_record_reason']='missing_validated_numeric_measurement_value'
                    problems += 1; continue
            role = (raw.get('scientific_role') or {}).get('role')
            if role != 'measured_result':
                st.setdefault('validation',{})['typed_record_reason']='measured_result_role_not_independently_verified'
                problems += 1; continue
            rawvalue = raw.get('value') if _number(raw.get('value')) is not None else raw.get('value_text')
            if not _numeric_in_source(_number(rawvalue),st.get('source_sentence','')):
                st.setdefault('validation',{})['typed_record_reason']='numeric_value_not_in_original_source_evidence'
                problems += 1; continue
            rid=str(record_id or st['statement_id'])
            measured_property = str(raw.get('property_name_in_text') or '')
            record_cls = L+'ScientificMeasurementRecord'
            # Domain-agnostic refinement: choose a unique existing subclass
            # whose class label is the measured property + "measurement record".
            if measured_property and re.search(re.escape(measured_property),st.get('source_sentence',''),re.I):
                squash=lambda value: re.sub(r'[^a-z0-9]', '',normalize(value))
                candidate_names={squash(measured_property+' measurement record'),
                                 squash(measured_property+' measurement')}
                specific={iri:c for iri,c in classes.items() if not c.deprecated
                          and idx.is_subclass_of(iri,record_cls)
                          and (squash(c.label) in candidate_names or
                               squash(iri.rsplit('/',1)[-1]) in candidate_names)}
                if len(specific)==1:record_cls=next(iter(specific))
            record=entity(rid,'measurement_record',f"Measurement: {measured_property or 'scientific quantity'}",
                    record_cls,st,source_kind='measurement',source_id=rid,raw=raw)
            vid='VALUE::'+rid
            value=entity(vid,'scientific_value_record',str(rawvalue),X+'ScientificValueRecord',st,
                         source_kind='value',source_id=rid,
                         raw={'value':_number(rawvalue),'value_text':str(rawvalue),'unit':raw.get('unit'),
                              'uncertainty':raw.get('uncertainty_text')})
            primary=link('has_reported_value',rid,vid) if record and value else None
            if not primary:
                st.setdefault('validation',{})['typed_record_reason']='active_owl_record_property_missing_or_incompatible'
                problems += 1; continue
            original_subject=deepcopy(st.get('subject') or {})
            st['subject']={'id':rid,'label':record['label'],'kind':'measurement_record','status':'typed_record'}
            st['object']={'id':vid,'label':str(rawvalue)+((' '+str(raw.get('unit'))) if raw.get('unit') else ''),
                          'kind':'scientific_value_record','status':'typed_record'}
            st['predicate']={'semantic_relation':'has_reported_value','label':'has reported property value',
                'ontology_iri':primary['predicate_iri'],'status':'typed_record_pending_validation',
                'alignment_method':'record_property_verified_against_active_owl'}
            st['typed_record']={'kind':'measurement','status':'constructed_from_existing_source_record',
                'record_id':rid,'required_links':[primary], 'value':_number(rawvalue),
                'unit':raw.get('unit'), 'property_name':raw.get('property_name_in_text'),
                'measured_property_class_iri':(idx.exact_class(measured_property,'property') or {}).get('iri'),
                'measured_on_source':original_subject,'evidence_ids':ev_ids,
                'numeric_value_in_source':True,
                'source_rdf_iri':record['source_rdf_iri']}
            st['typed_record']['required_links'].extend(add_context_links(st,rid,raw,main_kind='measurement'))
            linked.append(st['statement_id'])
        elif kind == 'measurement_event':
            # Conditions-only events may be typed, but must not be mistaken for
            # a numerical measured result or canonical value assertion.
            rid=str(record_id or st['statement_id'])
            record=entity(rid,'measurement_record',st.get('subject',{}).get('label') or 'Measurement event',
                          L+'ScientificMeasurementRecord',st,source_kind='measurement',source_id=rid,raw=raw)
            if record:
                st.setdefault('validation',{})['typed_record_reason']='conditions_only_record_no_numerical_result'
                st['typed_record']={'kind':'measurement_event','status':'conditions_only_candidate',
                    'record_id':rid,'required_links':[],'evidence_ids':ev_ids,
                    'source_rdf_iri':record['source_rdf_iri']}
        # Process output can only be mapped when pass1 supplied a single
        # explicitly linked, source-backed sample.  Otherwise preserve candidate.
        elif kind == 'process_step':
            samples=list(raw.get('output_sample_ids') or [])
            sample_id=samples[0] if len(samples)==1 else None
            if (sample_id and sample_id in by_id and
                set(_eids(by_id[sample_id])) & set(ev_ids) and
                re.search(r'\b(grow|grown|synthesiz\w*|produced|prepared|fabricated)\b',
                          st.get('source_sentence',''),re.I)):
                st['subject']={'id':record_id,'label':st.get('subject',{}).get('label','Process'),
                    'kind':'process_step','status':'source_grounded'}
                st['object']={'id':sample_id,'label':by_id[sample_id].get('label','Sample'),
                    'kind':'sample','status':'source_grounded'}
                st['predicate']={'semantic_relation':'has_output','label':'produces sample',
                    'ontology_iri':None,'status':'candidate'}
                st['typed_record']={'kind':'process_output','status':'source_linked_process_to_sample',
                    'record_id':record_id,'required_links':[],'evidence_ids':ev_ids}
                linked.append(st['statement_id'])
    store['typed_record_reconciliation']={'version':RECORD_POLICY_VERSION,
        'attempted':count,'new_typed_entities':typed,'constructed_statements':len(linked),
        'unresolved_record_types':problems,'statement_ids':linked}
    return store['typed_record_reconciliation']
