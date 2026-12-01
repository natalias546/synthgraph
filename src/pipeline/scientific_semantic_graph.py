"""Paper-agnostic evidence graph produced before prose-to-fact rendering.

RDF is a representation, not a natural-language parser.  This module provides
bottom-up linguistic candidates joined with the active OWL profile, preserving
unresolved meanings as reified candidates.  It makes no ontology mutations and
no network/model calls.  The same representation is used preflight and after
algorithmic/hybrid/LLM reconciliation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import re
from urllib.parse import quote

SCHEMA_VERSION = "paper-agnostic-semantic-graph-1.0"
ROLE_GROUP = {"material": "material", "specimen": "sample", "sample": "sample",
              "process": "process", "method": "technique", "measurement": "measurement",
              "property": "property", "value": "value", "condition": "condition",
              "fit": "fit_result", "fitting_parameter": "property",
              "observation": "property", "product": "material", "model": "theory_model"}
# Semantic roles are INTERNAL graph vocabulary, not fictitious OWL predicates.
# Only a property proven to exist in the active OWL can become a canonical edge.
_LINK_ROLES = {"has_specimen", "has_process", "uses_method", "has_condition",
               "has_property", "has_measurement", "measures_property", "has_result",
               "has_value", "has_fitted_parameter", "previous_observation",
               "has_output", "has_input", "compared_with", "uses_model", "has_mention"}
_VERB_STOP = {"reported", "observed", "shown", "studied", "examined", "illustrated",
              "discussed", "mentioned", "described", "provided", "obtained",
              "given", "found", "displayed", "suggested", "indicated", "considered"}
_PROCESS_HINT = re.compile(r"\b(?:synthesi[sz]\w*|grow\w*|grown|anneal\w*|quench\w*|"
                           r"heat\w*|cool\w*|press\w*|mix\w*|grind\w*|cleav\w*|"
                           r"deposit\w*|dope\w*|react\w*|exfoliat\w*|etch\w*|"
                           r"calcina\w*|sinter\w*|mill\w*|melt\w*|cast\w*|"
                           r"fabricat\w*|crystalli[sz]\w*)\b", re.I)
_PASSIVE = re.compile(r"\b(?:was|were|is|are|been|being|had been|has been)\s+"
                      r"((?:[A-Za-z][\w-]*\s+){0,2}[a-zA-Z][\w-]*(?:ed|en))\b", re.I)
_USING = re.compile(r"\b(?:using|via|by means of|through|with)\s+(?:an?\s+|the\s+)?"
                    r"([^,;:.]+?)(?=\s+(?:at|under|for|during|to|and|followed by)\b|[,;:.]|$)", re.I)
_PREVIOUS = re.compile(r"\b(?:previous(?:ly)?|prior|earlier|reported in (?:ref|reference)|literature)\b", re.I)
_HEDGE = re.compile(r"\b(?:may|might|could|suggests?|probably|possibly|potentially)\b", re.I)
_VALUE = re.compile(r"(?<![A-Za-z\d])[+\-−]?\s*(?:\d+(?:\.\d*)?|\.\d+)"
                    r"(?:\s*\(\d+\))?\s*(?:°\s*C|K|eV|meV|nm|µm|mm|cm|"
                    r"Oe|T|Tesla|GPa|MPa|Pa|bar|h|hours|s|ms|%|Å)?(?![A-Za-z\d])")


def _key(*parts):
    return sha256("\x1f".join(str(x) for x in parts).encode()).hexdigest()[:20]


def _norm(text):
    return re.sub(r"\s+", " ", str(text or "").strip()).casefold()


def _source_evidence(row, by_id):
    ids = [str(x) for x in (row.get("evidence_ids") or [])]
    if not ids:
        for ev in row.get("evidence", []):
            ref = ev.get("evidence_id") or ev.get("id")
            if ref: ids.append(str(ref))
            elif ev.get("paragraph_id") and ev.get("quote"):
                for key, source in by_id.items():
                    if source.get("paragraph_id") == ev["paragraph_id"] and ev["quote"] in source.get("sentence", ""):
                        ids.append(key)
    return sorted(set(x for x in ids if x in by_id))


def _material_mention(text, material_nodes):
    matches = []
    from .scientific_formula import find_formula_mentions
    formulas={m['composition']['normalized'] for m in find_formula_mentions(text)}
    for node in material_nodes:
        labels = [node["label"]] + node.get("aliases", [])
        if any(len(label) > 1 and (label in formulas or
                  re.search(r"(?<![A-Za-z\d])" + re.escape(label) + r"(?![A-Za-z\d])", text, re.I))
               for label in labels if label):
            matches.append(node)
    return matches


def _local_process_verb(sentence):
    """Optional dependency grammar; conservative general passive fallback.

    Verb lemmas are taken from the text, never a lookup table of papers/methods.
    Passive patterns without a known process hint remain tentative, not accepted.
    """
    try:
        from .scientific_role_parser import _spacy_parser
        nlp = _spacy_parser()
    except Exception:
        nlp = None
    if nlp:
        try:
            doc = nlp(sentence)
            for token in doc:
                if token.pos_ != "VERB" or token.lemma_.lower() in _VERB_STOP:
                    continue
                children = list(token.children)
                if (any(c.dep_ in ("nsubjpass", "nsubj", "dobj", "obj") for c in children)
                    and (_PROCESS_HINT.fullmatch(token.text) or _PROCESS_HINT.fullmatch(token.lemma_)
                         or any(c.dep_ == "nsubjpass" for c in children))):
                    return token.lemma_.lower(), "spacy_dependency_verb"
        except Exception:
            pass
    hint = _PROCESS_HINT.search(sentence)
    if hint:
        return hint.group(0).lower(), "local_process_lexeme"
    passive = _PASSIVE.search(sentence)
    if passive and passive.group(1).split()[-1].lower() not in _VERB_STOP:
        return passive.group(1).split()[-1].lower(), "generic_passive_cue_unverified"
    return None, None


def build_scientific_semantic_graph(paper_id: str, structure: dict, registry: dict,
                                    resolver=None, *, allowed_evidence_ids=None, paragraph_report=None) -> dict:
    """Primary structured graph of source-scoped entities, events and roles.

    Unverified graph links are retained *only as candidates*. They do not create
    an asserted OWL triple. The renderer may derive readable statements from
    this graph; its IDs also connect to earlier typed source records.
    """
    from .ontology_semantic_index import OntologySemanticIndex
    index = OntologySemanticIndex(resolver) if resolver else None
    evidence = {str(e["id"]): e for e in structure.get("semantic_evidence", []) if e.get("id")}
    if allowed_evidence_ids is not None:
        allowed = set(allowed_evidence_ids)
        evidence = {k:v for k,v in evidence.items() if k in allowed}
    nodes, edges, diags = {}, {}, []

    def add_node(role, label, eids, *, identity=None, source_record_id=None, attrs=None, aliases=None, class_iri=None):
        label = str(label or "").strip()
        if not label or not eids: return None
        eids = sorted(set(x for x in eids if x in evidence))
        if not eids: return None
        nid = str(identity or "SG_" + _key(paper_id, role, label, source_record_id or tuple(eids)))
        old = nodes.get(nid)
        mapping = None
        if index:
            if class_iri and class_iri in (index.ontology.classes if index.ontology else {}):
                mapping = {"iri":class_iri,"proof":"existing_active_owl_type"}
            elif role in ("material", "specimen", "process", "method", "property"):
                mapping = index.exact_class(label, ROLE_GROUP.get(role,role))
                if not mapping and role in ("material", "specimen", "process"):
                    mapping = index.broad_class(ROLE_GROUP[role])
        if old:
            old["evidence_ids"] = sorted(set(old["evidence_ids"]) | set(eids))
            if attrs: old.setdefault("attributes",{}).update({k:v for k,v in attrs.items() if k not in old.get("attributes",{})})
            return old
        row={"id":nid,"role":role,"label":label,"evidence_ids":eids,
             "source_record_id":source_record_id,"ontology_class_iri":(mapping or {}).get("iri"),
             "ontology_proof":(mapping or {}).get("proof") or (mapping or {}).get("method"),
             "attributes":deepcopy(attrs or {}),"aliases":list(aliases or [])}
        nodes[nid]=row
        return row

    def add_edge(left, relation, right, eids, *, proof=None, attrs=None, origin="algorithmic"):
        if not left or not right or left["id"]==right["id"] or relation not in _LINK_ROLES:
            return None
        common=set(left["evidence_ids"]) & set(right["evidence_ids"]) & set(eids)
        if not common:
            # Cross-sentence material/history links are useful but provisional.
            common=set(eids) & (set(left["evidence_ids"]) | set(right["evidence_ids"]))
            if not common: return None
        key="SGE_"+_key(paper_id,left["id"],relation,right["id"],tuple(sorted(common)))
        if key in edges:return edges[key]
        row={"id":key,"subject_id":left["id"],"predicate_role":relation,
             "object_id":right["id"],"evidence_ids":sorted(common),
             "ontology_iri":None,"ontology_proof":None,
             "status":"candidate", "source_origin":origin,
             "attributes":deepcopy(attrs or {}), "parsing_proof":proof or "source_record_link"}
        if index:
            from .ontology_semantic_index import exact_semantic_graph_relation
            mapped=exact_semantic_graph_relation(index,relation,left,right)
            if mapped:
                row["ontology_iri"]=mapped["property_iri"]
                row["ontology_proof"]=mapped["verification"]
                # OWL compatible is not proof the paper claims this link.
                row["status"]="mapped_candidate"
        edges[key]=row
        return row

    # OWL record types are presentation-independent: one helper is shared by
    # all scientific materials, processes, measurements and fitting models.
    L='https://w3id.org/matsci/ontology/literature/'
    X='https://w3id.org/matsci/ontology/extraction/'
    E='https://w3id.org/matsci/ontology/evidence/'
    def material_mention(material, owner, source_ids):
        if not material:return None
        mention=add_node('material_mention',material['label'],source_ids,
                         identity='MATERIALMENTION::'+owner,
                         class_iri=L+'MaterialMention',
                         attrs={'source_material_id':material['id']})
        add_edge(material,'has_mention',mention,source_ids,proof='source_mention_record')
        return mention

    p1,p2=registry.get("pass1",{}),registry.get("pass2",{})
    material_rows={}
    for record in p1.get("materials",[]):
        eids=_source_evidence(record,evidence)
        label=record.get("formula") or record.get("name") or record.get("name_in_paper")
        if not label:continue
        mat=add_node("material",label,eids,identity=record.get("id"),
                     source_record_id=record.get("id"),attrs={"formula":record.get("formula"),
                     "composition":record.get("composition")},
                     aliases=record.get("aliases",[]))
        if mat: material_rows[record.get("id")]=mat
    sample_rows={}
    for record in p1.get("samples",[]):
        eids=_source_evidence(record,evidence)
        name=record.get("name_in_paper") or record.get("name") or record.get("description")
        sample=add_node("specimen",name,eids,identity=record.get("id"),source_record_id=record.get("id"))
        if not sample:continue
        sample_rows[record.get("id")]=sample
        for mat_id in record.get("material_ids",[]):
            material=material_rows.get(mat_id)
            if material and any(x in (evidence[y].get("sentence") or "")
                                for y in eids for x in [str(material.get("label") or "")]):
                add_edge(material,"has_specimen",sample,eids,proof="explicit_material_specimen_record")

    used_process_evidence=set()
    for record in p1.get("process_steps",[]):
        eids=_source_evidence(record,evidence)
        label=record.get("name_in_text") or record.get("type_term")
        process=add_node("process",label,eids,identity=record.get("id"),source_record_id=record.get("id"),
                         attrs={"step_order":record.get("step_order")},
                         class_iri=L+'ProcessDescription')
        if not process:continue
        used_process_evidence.update(eids)
        for sid in record.get("output_sample_ids",[]):
            sample=sample_rows.get(sid)
            if sample:
                add_edge(sample,"has_process",process,eids,proof="explicit_process_sample_link")
                material_id=(sample.get('attributes') or {}).get('source_material_id')
                linked_material=next((material_rows[mid] for mid in record.get('precursor_material_ids',[])
                                      if mid in material_rows),None)
                if linked_material:
                    mention=material_mention(linked_material,process['id'],eids)
                    add_edge(mention,'has_process',process,eids,proof='explicit_process_record_and_material_mention')
        for mid in record.get("precursor_material_ids",[]):
            mat=material_rows.get(mid)
            if mat: add_edge(process,"has_input",mat,eids,proof="explicit_precursor_material_link")
        for eid in eids:
            sentence=evidence[eid].get("sentence", "")
            for method in _USING.finditer(sentence):
                phrase=method.group(1).strip(" ,;.")
                if len(phrase)>90:continue
                mnode=add_node("method",phrase,[eid])
                add_edge(process,"uses_method",mnode,[eid],proof="explicit_using_phrase")
        for n,prm in enumerate(record.get("parameters",[])):
            text=prm.get("value_text") or ""
            eid=next((x for x in eids if text and text in evidence[x].get("sentence", "")),None)
            if eid:
                condition=add_node("condition",(prm.get("name_in_text") or "parameter")+" = "+text,[eid],
                                   identity="CONDITION::"+str(record.get("id"))+"::"+str(n),attrs=prm)
                add_edge(process,"has_condition",condition,[eid],proof="literal_process_parameter")

    # Discover source-supported processes not captured by the original fixed regex.
    # Only one explicitly mentioned material/specimen can be linked in the clause.
    mentions=list(material_rows.values())+list(sample_rows.values())
    for eid,source in evidence.items():
        sentence=source.get("sentence", "")
        if eid in used_process_evidence or paragraph_report is not None:
            continue
        verb,basis=_local_process_verb(sentence)
        if not verb:continue
        # If no process-lexeme is present, a passive grammar by itself is not
        # enough to claim an experiment, except in explicitly Methods sections.
        if basis == "generic_passive_cue_unverified" and source.get("section_role") not in ("methods","experimental","synthesis"):
            continue
        subject_candidates=_material_mention(sentence,mentions)
        process=add_node("process",verb,[eid],identity="PROC::"+_key(paper_id,eid,verb),
                         attrs={"parser_basis":basis},class_iri=L+'ProcessDescription')
        if len(subject_candidates)==1 and basis!="generic_passive_cue_unverified":
            add_edge(subject_candidates[0],"has_process",process,[eid],proof=basis)
            if subject_candidates[0]['role']=='material':
                mention=material_mention(subject_candidates[0],process['id'],[eid])
                add_edge(mention,'has_process',process,[eid],proof='source_grounded_process_and_mention')
        else:
            diags.append({"evidence_id":eid,"reason":"unresolved_process_subject",
                          "verb":verb,"candidate_count":len(subject_candidates)})
        for m in _USING.finditer(sentence):
            phrase=m.group(1).strip(" ,;.")
            if len(phrase)<=90:
                method=add_node("method",phrase,[eid])
                add_edge(process,"uses_method",method,[eid],proof="explicit_using_phrase")
        # Parse arbitrary numeric processing conditions from the same clause;
        # numbers must be introduced as settings, not research outcomes.
        for qidx,m in enumerate(_VALUE.finditer(sentence)):
            text=m.group(0).strip()
            context=sentence[max(0,m.start()-20):m.start()].lower()
            if not re.search(r'\b(?:at|under|for|during|held|to|up to|from)\s*$',context):
                continue
            if not re.search(r'(?:°\s*C|\bK|\bh|\bhours|\bmin|\bs|\bPa|\bbar|\bT|\bOe)\b',text,re.I):
                continue
            con=add_node('condition',text,[eid],identity='CONDITION::'+_key(paper_id,eid,verb,qidx),
                         attrs={'surface':text,'source_role':'process_parameter'})
            add_edge(process,'has_condition',con,[eid],proof='locally_explicit_numeric_process_condition')

    for record in p2.get("measurements",[]):
        eids=_source_evidence(record,evidence)
        label=record.get("property_name_in_text") or record.get("name_in_text")
        if not label:continue
        prop=add_node("property",label,eids,identity="PROP::"+_key(paper_id,_norm(label)))
        measurement=add_node("measurement", "Measurement of "+label,eids,
                             identity=str(record.get("id")),source_record_id=record.get("id"),
                             attrs={"technique":record.get("technique_name_in_text")},
                             class_iri=L+'ScientificMeasurementRecord')
        add_edge(measurement,"measures_property",prop,eids,proof="explicit_measurement_property_record")
        for sid in record.get("sample_ids",[]):
            if sid in sample_rows:add_edge(sample_rows[sid],"has_measurement",measurement,eids)
        for mid in record.get("material_ids",[]):
            if mid in material_rows:
                add_edge(material_rows[mid],"has_measurement",measurement,eids)
                mention=material_mention(material_rows[mid],measurement['id'],eids)
                add_edge(mention,'has_measurement',measurement,eids,proof='explicit_measurement_material_record')
        raw_value=record.get("value") if record.get("value") is not None else record.get("value_text")
        role=(record.get("scientific_role") or {}).get("role")
        if raw_value is not None and role=="measured_result" and any(
            str(raw_value) in evidence[eid].get("sentence", "") for eid in eids):
            unit=record.get("unit")
            node=add_node("value",str(raw_value)+((' '+unit) if unit else ''),eids,
                          identity="VALUE::"+str(record.get("id")),source_record_id=record.get("id"),
                          attrs={"value":raw_value,"unit":unit,"uncertainty":record.get("uncertainty_text")},
                          class_iri=X+'ScientificValueRecord')
            add_edge(measurement,"has_result",node,eids,proof="literal_measured_result")
        else:
            diags.append({"record_id":record.get("id"),"reason":"measurement_value_or_role_unverified"})
        technique=str(record.get("technique_name_in_text") or "").strip()
        if technique and any(technique.lower() in evidence[x].get("sentence", "").lower() for x in eids):
            method=add_node("method",technique,eids)
            add_edge(measurement,"uses_method",method,eids,proof="literal_measurement_technique")
        for n,condition in enumerate(record.get("conditions",[])):
            if not isinstance(condition,dict):continue
            val=str(condition.get("value_text") or condition.get("value") or "")
            name=str(condition.get("name") or "condition")
            c_eids=[x for x in eids if val and val in evidence[x].get("sentence", "")]
            if not c_eids:continue
            node=add_node("condition",f"{name} = {val} {condition.get('unit') or ''}".strip(),c_eids,
                          identity="MCOND::"+str(record.get("id"))+"::"+str(n),attrs=condition,class_iri=L+'ExperimentalConditionRecord')
            add_edge(measurement,"has_condition",node,c_eids,proof="literal_measured_setting")

    # Generic measurement/result clauses: cover unseen properties without a
    # fixed vocabulary such as band gap, magnetization or critical temperature.
    # Grammar must bind the property to its number in the same source sentence.
    from .numeric_value import NUMBER
    from .result_clauses import UNIT
    measure_rx=re.compile(
        r"\b(?:the\s+)?(?P<property>[A-Za-zα-ω][A-Za-zα-ω\w\- ]{2,75}?)\s+"
        r"(?:(?:was|were|is|are)\s+)?(?:measured|determined|estimated|calculated|found|reported)\s+"
        rf"(?:as|to\s+be|of|=)\s*(?P<value>{NUMBER})(?![\d.]|\s+\d)\s*"
        rf"(?P<unit>{UNIT})?",re.I)
    trend_rx=re.compile(r"\b(?P<property>[A-Za-z][A-Za-z\w\- ]{2,60}?)\s+"
                        r"(?P<trend>increased|decreased|improved|deteriorated)\s+"
                        r"(?:after|following|upon)\s+(?P<process>[^,;:.]{3,65})",re.I)
    for eid,source in evidence.items():
        sentence=source.get("sentence","")
        matches=list(measure_rx.finditer(sentence))
        # Only one unambiguous locally stated measurement clause is accepted.
        if len(matches)==1:
            m=matches[0]
            prop_label=m.group('property').strip()
            # Remove only discourse-level lead-in, not scientific adjectives.
            prop_label=re.sub(r'^(?:the|for|in|and|then|thus|finally|additionally)\s+', '',prop_label,flags=re.I).strip()
            # A measured-property noun phrase may be followed by 'of [material]'.
            # Remove that tail ONLY when it is an explicit, uniquely matched
            # material in this same evidence sentence.
            mentioned=_material_mention(sentence,material_rows.values())
            if len(mentioned)==1:
                tail=' of '+mentioned[0]['label']
                if prop_label.lower().endswith(tail.lower()):
                    prop_label=prop_label[:-len(tail)].strip()
            if 3<=len(prop_label)<=65 and not re.search(r'\b(?:figure|table|study|paper)\b',prop_label,re.I):
                value=m.group('value').replace(' ','');unit=m.group('unit')
                if value in sentence:
                    prop=add_node('property',prop_label,[eid],identity='PROP::'+_key(paper_id,_norm(prop_label)))
                    event=add_node('measurement','Measurement of '+prop_label,[eid],
                                   identity='MEASURE::'+_key(paper_id,eid,prop_label),
                                   attrs={'extraction_rule':'general_scientific_value_clause'},
                                   class_iri=L+'ScientificMeasurementRecord')
                    add_edge(event,'measures_property',prop,[eid],proof='same_clause_measurement_grammar')
                    vnode=add_node('value',value+((' '+unit) if unit else ''),[eid],
                                   attrs={'value':value,'unit':unit},
                                   class_iri=X+'ScientificValueRecord')
                    add_edge(event,'has_result',vnode,[eid],proof='same_clause_numeric_evidence')
                    material_matches=_material_mention(sentence,material_rows.values())
                    if len(material_matches)==1:
                        add_edge(material_matches[0],'has_measurement',event,[eid],proof='same_sentence_unique_material')
                        mention=material_mention(material_matches[0],event['id'],[eid])
                        add_edge(mention,'has_measurement',event,[eid],proof='same_sentence_unique_material')
                    elif len(material_matches)!=1:
                        diags.append({'evidence_id':eid,'reason':'unresolved_measured_material',
                                      'candidate_count':len(material_matches)})
                    for using in _USING.finditer(sentence):
                        method=add_node('method',using.group(1).strip(),[eid])
                        add_edge(event,'uses_method',method,[eid],proof='explicit_using_phrase')
        # Temporal change is an observation, not a causal proof of the process.
        changes=list(trend_rx.finditer(sentence))
        if len(changes)==1:
            match=changes[0]
            prop_label=match.group('property').strip()
            if not re.search(r'\b(?:table|figure|results|study)\b',prop_label,re.I):
                prop=add_node('property',prop_label,[eid],identity='PROP::'+_key(paper_id,_norm(prop_label)))
                obs=add_node('observation',match.group(0),[eid],
                             attrs={'trend':match.group('trend').lower(),
                                    'temporal_context':match.group('process').strip(),
                                    'not_a_causal_assertion':True})
                add_edge(obs,'has_property',prop,[eid],proof='single_clause_property_change')
                mat_matches=_material_mention(sentence,material_rows.values())
                if len(mat_matches)==1:
                    add_edge(mat_matches[0],'has_property',prop,[eid],proof='source_reported_property_change')

    for fit in structure.get("fitted_results",[]):
        eids=[eid for eid in fit.get("evidence_ids",[]) if eid in evidence]
        if not eids:continue
        fid=str(fit.get("id"))
        fit_node=add_node("fit","Fitting result",eids,identity=fid,source_record_id=fid,
                          attrs={"model":fit.get("fitted_model_name")},
                          class_iri=E+'ModelFittingResultRecord')
        param=add_node("fitting_parameter",str(fit.get("parameter_symbol") or "parameter"),eids,
                       identity="FITPARAM::"+fid,source_record_id=fid,
                       class_iri=E+'FittedParameterDescription')
        add_edge(fit_node,"has_fitted_parameter",param,eids,proof="source_table_parameter_header")
        value=str(fit.get("value_text") or "")
        if value and any(value in evidence[x].get("sentence", "") for x in eids):
            val=add_node("value",value+(" "+str(fit.get("unit")) if fit.get("unit") else ""),eids,
                         identity="VALUE::"+fid,source_record_id=fid,attrs={"value":value,"unit":fit.get("unit"),
                                                                   "uncertainty":fit.get("uncertainty_notation")},
                         class_iri=X+'ScientificValueRecord')
            add_edge(fit_node,"has_result",val,eids,proof="literal_fit_value")
        model=str(fit.get("fitted_model_name") or "")
        if model and any(model.lower() in evidence[x].get("sentence", "").lower() for x in eids):
            mn=add_node("model",model,eids)
            add_edge(fit_node,"uses_model",mn,eids,proof="literal_fitting_model")
        for n,c in enumerate(fit.get("conditions",[])):
            if isinstance(c,dict):
                v=str(c.get("value_text") or c.get("value") or "")
                ceids=[x for x in eids if v and v in evidence[x].get("sentence", "")]
                if ceids:
                    con=add_node("condition",str(c.get("name") or "condition")+" = "+v,ceids,
                                 identity="FITCOND::"+fid+"::"+str(n),attrs=c,
                                 class_iri=L+'ExperimentalConditionRecord')
                    add_edge(fit_node,"has_condition",con,ceids,proof="literal_fit_condition")

    # Provenance-aware previous observations: do not create a previous value
    # simply because the paper mentions earlier literature.
    for claim in structure.get("source_assertions",[]):
        clause=str(claim.get("clause") or "")
        eids=[x for x in claim.get("evidence_ids",[]) if x in evidence]
        if not clause or not eids or not _PREVIOUS.search(clause):continue
        observation=add_node("observation",clause,eids,identity="PRIOROBS::"+str(claim.get("id")),
                             attrs={"attribution":"cited_or_previous", "unverified_external_truth":True})
        if observation:
            diags.append({"evidence_ids":eids,"reason":"previous_observation_source_only_no_verified_comparison",
                          "observation_id":observation["id"]})

    # Previous observations require a *specific* shared property and material
    # mentioned in both source spans. This is source attribution, not proof of
    # scientific causation or independent verification of cited literature.
    observed=[n for n in nodes.values() if n['role'] in ('observation','measurement')
              and not n.get('attributes',{}).get('unverified_external_truth')]
    previous=[n for n in nodes.values() if n['role']=='observation'
              and n.get('attributes',{}).get('unverified_external_truth')]
    properties=[n for n in nodes.values() if n['role']=='property']
    for prev in previous:
        prev_source=' '.join(evidence[eid].get('sentence','') for eid in prev['evidence_ids'])
        matching_props=[p for p in properties if re.search(
            r'(?<![A-Za-z0-9])'+re.escape(p['label'])+r'(?![A-Za-z0-9])',prev_source,re.I)]
        prev_materials=_material_mention(prev_source,material_rows.values())
        if len(matching_props)!=1 or len(prev_materials)!=1:continue
        prop=matching_props[0]
        for current in observed:
            curr_source=' '.join(evidence[eid].get('sentence','') for eid in current['evidence_ids'])
            if not re.search(r'(?<![A-Za-z0-9])'+re.escape(prop['label'])+r'(?![A-Za-z0-9])',curr_source,re.I):
                continue
            if prev_materials[0]['id'] not in {m['id'] for m in _material_mention(curr_source,material_rows.values())}:
                continue
            combined=sorted(set(current['evidence_ids'])|set(prev['evidence_ids']))
            add_edge(current,'previous_observation',prev,combined,
                     proof='shared_explicit_property_material_and_prior_attribution',
                     attrs={'cited_claim_not_independently_verified':True})

    if paragraph_report is not None:
        from .paragraph_graph import project
        projection=project(paragraph_report,list(material_rows.values()),extended=paragraph_report.get('extended_schema',False))
        for row in projection['nodes']:nodes.setdefault(row['id'],row)
        for row in projection['edges']:edges.setdefault(row['id'],row)
        diags.extend(projection['diagnostics'])
    summary=Counter(n["role"] for n in nodes.values())
    return {"version":SCHEMA_VERSION,"paper_id":paper_id,"nodes":list(nodes.values()),
            "edges":list(edges.values()),"diagnostics":diags,
            "summary":{"nodes":len(nodes),"edges":len(edges),"by_role":dict(summary),
                       "mapped_edges":sum(bool(e["ontology_iri"]) for e in edges.values()),
                       "verified_canonical_edges":0,"owl_mutations":0},
            "provenance_policy":"source-scoped; owl-mapped is not equivalent to scientifically verified"}


def merge_unified_semantic_graph(store:dict, *, structure:dict|None=None,
                                 registry:dict|None=None, resolver=None) -> dict:
    """Preserve one semantic graph and absorb verified typed records and updates.

    The statement store remains an audit/compatibility view; the semantic graph
    owns graph identities, while each statement holds a reference to its graph
    projections.  Merging an LLM amendment never erases preflight provenance.
    """
    sg=deepcopy(store.get("semantic_graph") or {})
    if not sg and structure is not None and registry is not None:
        sg=build_scientific_semantic_graph(store.get("paper_id","paper"),structure,registry,resolver)
    if not sg:return store
    ns={row["id"]:row for row in sg["nodes"]}
    es={row["id"]:row for row in sg["edges"]}
    # Source RDF typed identities are retained exactly, not re-minted.
    for entity in store.get("entities",[]):
        iri=entity.get("record_class_iri")
        if not iri:continue
        sid=entity["entity_id"]
        if sid in ns:
            ns[sid]["ontology_class_iri"]=iri
            ns[sid]["source_rdf_iri"]=entity.get("source_rdf_iri")
            continue
        ns[sid]={"id":sid,"role":entity.get("kind","record"),
                 "label":entity.get("label",sid),
                 "ontology_class_iri":iri,"source_rdf_iri":entity.get("source_rdf_iri"),
                 "evidence_ids":[x.get("evidence_id") for x in entity.get("evidence",[]) if x.get("evidence_id")],
                 "source_record_id":entity.get("entity_id"),"attributes":entity.get("source_record") or {},
                 "ontology_proof":"verified_active_source_record"}
    for st in store.get("statements",[]):
        ids=[]
        ev={x.get("evidence_id") for x in st.get("evidence",[])}
        for e in es.values():
            if ev.intersection(e.get("evidence_ids",[])) and (
                (st.get("subject") or {}).get("id") in (e["subject_id"],e["object_id"]) or
                (st.get("object") or {}).get("id") in (e["subject_id"],e["object_id"])):
                ids.append(e["id"])
        # Reconcile EVERY extraction route, including post-LLM lexical edits.
        # Claims without supported entity IDs become lexical CANDIDATES only.
        subj=st.get('subject') or {}; obj=st.get('object') or {}
        rel=(st.get('predicate') or {}).get('semantic_relation')
        sid,oid=subj.get('id'),obj.get('id')
        if rel and rel!='unclassified_relation' and rel not in ('source_claim',):
            for side,identifier in ((subj,sid),(obj,oid)):
                label=str(side.get('label') or '')
                if identifier and identifier not in ns and label:
                    # This can occur in legacy Pass3 records. A missing typed
                    # entity is a candidate, not automatically a resolved one.
                    ns[identifier]={"id":identifier,"role":side.get('kind') or 'lexical_candidate',
                                    "label":label,"evidence_ids":sorted(ev),
                                    "ontology_class_iri":None,"attributes":{},
                                    "ontology_proof":None}
            if sid in ns and oid in ns and sid!=oid:
                role=rel if rel in _LINK_ROLES else rel
                key='SGE_'+_key(store.get('paper_id'),sid,role,oid,tuple(sorted(ev)))
                old=es.get(key)
                if old is None:
                    old={"id":key,"subject_id":sid,"object_id":oid,
                         "predicate_role":role,"evidence_ids":sorted(ev),
                         "status":"candidate","source_origin":(st.get('resolution') or {}).get('method','algorithmic'),
                         "ontology_iri":None,"ontology_proof":None,"attributes":{
                             "assertion_origin":(st.get('assertion') or {}).get('origin'),
                             "modality":(st.get('assertion') or {}).get('modality')}}
                    es[key]=old
                iri=(st.get('predicate') or {}).get('ontology_iri')
                if iri:
                    old['ontology_iri']=iri
                    old['status']='mapped_candidate'
                    old['ontology_proof']=(st.get('predicate') or {}).get('alignment_method')
                if iri and st.get('validation',{}).get('graph_status')=='auto_accepted':
                    old['status']='canonical';old['validated_statement_id']=st['statement_id']
                ids.append(key)
        for link in (st.get("typed_record") or {}).get("required_links",[]):
            left,right=link.get("subject_id"),link.get("object_id")
            if left not in ns or right not in ns:continue
            key="SGE_"+_key(store.get("paper_id"),left,link.get("relation"),right,tuple(sorted(ev)))
            old=es.get(key)
            if old is None:
                old={"id":key,"subject_id":left,"object_id":right,"predicate_role":link.get("relation"),
                     "evidence_ids":sorted(ev),"status":"candidate",
                     "source_origin":(st.get("resolution") or {}).get("method","algorithmic"),
                     "ontology_iri":None,"ontology_proof":None,"attributes":{}}
                es[key]=old
            if st.get("validation",{}).get("graph_status")=="auto_accepted" and link.get("predicate_iri"):
                old["status"]="canonical";old["ontology_iri"]=link["predicate_iri"]
                old["ontology_proof"]=link.get("verification");old["validated_statement_id"]=st["statement_id"]
            elif link.get("predicate_iri"):
                old["ontology_iri"]=link["predicate_iri"]
                old["status"]="mapped_candidate"
            ids.append(key)
        st["semantic_graph_edge_ids"]=sorted(set(ids))
    sg["nodes"]=list(ns.values());sg["edges"]=list(es.values())
    sg["summary"]={"nodes":len(ns),"edges":len(es),
                    "canonical_edges":sum(e["status"]=="canonical" for e in es.values()),
                    "mapped_edges":sum(bool(e.get("ontology_iri")) for e in es.values()),
                    "candidate_edges":sum(e["status"]!="canonical" for e in es.values()),
                    "owl_mutations":0}
    store["semantic_graph"]=sg
    store.setdefault("summary",{})["semantic_graph"]=sg["summary"]
    return store


def write_semantic_graph_rdf(sg:dict, path:Path, *, canonical_only=False)->int:
    """RDF candidate assertions are reified; only validated links are direct."""
    from rdflib import Graph, Namespace, Literal, URIRef
    from rdflib.namespace import RDF, RDFS, PROV
    g=Graph();base=Namespace("https://w3id.org/matsci/instances/semantic/")
    g.bind("sem",base);g.bind("prov",PROV)
    pid=quote(str(sg.get("paper_id") or "paper"),safe="")
    def node(kind,identity):return URIRef(str(base)+pid+"/"+kind+"/"+quote(str(identity),safe=""))
    nodes={n["id"]:n for n in sg.get("nodes",[])}
    selected=[e for e in sg.get("edges",[]) if not canonical_only or e.get("status")=="canonical"]
    relevant={k for e in selected for k in (e["subject_id"],e["object_id"])}
    for key in relevant:
        n=nodes.get(key)
        if not n:continue
        r=node("entity",key)
        g.add((r,RDF.type,base.ScientificEntity))
        g.add((r,RDFS.label,Literal(n.get("label",""))))
        if n.get("ontology_class_iri"):
            g.add((r,RDF.type,URIRef(n["ontology_class_iri"])))
        if n.get("source_rdf_iri"):
            g.add((r,PROV.wasDerivedFrom,URIRef(n["source_rdf_iri"])))
    for e in selected:
        subj,obj=node("entity",e["subject_id"]),node("entity",e["object_id"])
        st=node("statement",e["id"])
        g.add((st,RDF.type,RDF.Statement))
        g.add((st,RDF.subject,subj));g.add((st,RDF.object,obj))
        g.add((st,base.semanticRole,Literal(e["predicate_role"])))
        g.add((st,base.validationStatus,Literal(e.get("status","candidate"))))
        if e.get("ontology_iri"):
            g.add((st,RDF.predicate,URIRef(e["ontology_iri"])))
        for eid in e.get("evidence_ids",[]):
            g.add((st,PROV.wasDerivedFrom,node("evidence",eid)))
        if e.get("status")=="canonical" and e.get("ontology_iri"):
            g.add((subj,URIRef(e["ontology_iri"]),obj))
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    g.serialize(destination=str(path),format="turtle")
    return len(g)


def render_semantic_statements(sg:dict, evidence_index:dict|None=None)->list[dict]:
    """Human-readable VIEW of the graph; not a second authoritative fact set."""
    evidence_index=evidence_index or {}
    by_id={n['id']:n for n in sg.get('nodes',[])}
    rows=[]
    for edge in sg.get('edges',[]):
        lhs,rhs=by_id.get(edge['subject_id']),by_id.get(edge['object_id'])
        if not lhs or not rhs:continue
        role=edge.get('predicate_role','unresolved').replace('_',' ')
        eids=edge.get('evidence_ids',[])
        rows.append({'graph_edge_id':edge['id'],
            'statement':f"{lhs.get('label')} — {role} → {rhs.get('label')}",
            'subject_role':lhs.get('role'),'object_role':rhs.get('role'),
            'relation':edge.get('predicate_role'),
            'ontology_iri':edge.get('ontology_iri'),
            'ontology_proof':edge.get('ontology_proof'),
            'publication_status':edge.get('status'),
            'source_origin':edge.get('source_origin'),
            'evidence_ids':eids,
            'original_sentences':[evidence_index[i] for i in eids if i in evidence_index]})
    return rows


def graph_alignment_diagnostics(sg:dict)->dict:
    """Separate absent/unaligned OWL predicates from grammar and endpoint errors.

    Missing matches are *suggestions for ontology inventory*, NOT a proof
    that the canonical ontology needs a new property.
    """
    by_id={n['id']:n for n in sg.get('nodes',[])}
    groups=defaultdict(lambda:{'occurrences':0,'source_ids':set(),'endpoint_types':set()})
    for edge in sg.get('edges',[]):
        if edge.get('ontology_iri'):continue
        role=edge.get('predicate_role') or 'unclassified'
        lhs,rhs=by_id.get(edge.get('subject_id'),{}),by_id.get(edge.get('object_id'),{})
        key=(role,lhs.get('role','untyped'),rhs.get('role','untyped'))
        row=groups[key]
        row['occurrences']+=1
        row['source_ids'].update(edge.get('evidence_ids',[]))
        row['endpoint_types'].add((lhs.get('ontology_class_iri'),rhs.get('ontology_class_iri')))
    rows=[]
    for (role,subj,obj),details in sorted(groups.items()):
        rows.append({'source_relation':role,'subject_category':subj,'object_category':obj,
            'occurrences':details['occurrences'],
            'evidence_ids':sorted(details['source_ids']),
            'proposed_ontology_category':'object property (candidate only)',
            'reason':'No independently verified compatible existing OWL property for these exact typed endpoints',
            'suggested_action':'Inspect active OWL vocabulary and domain/range; propose an extension only if genuinely absent',
            'not_a_confirmed_vocabulary_gap':True})
    return {'unmapped_graph_roles':rows,'confirmed_missing_owl_properties':0,
            'interpretation':'Unmapped is not proof of absent vocabulary'}
