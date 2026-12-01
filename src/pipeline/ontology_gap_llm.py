"""Constrained, optional ontology-gap proposals with cache and approved-memory reuse.

The LLM suggests an ID from locally retrieved choices, never an OWL IRI.
Automatic acceptance requires INDEPENDENT deterministic semantic evidence,
never the model's confidence. Unverified proposals stay provisional.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from .io_utils import write_json
from .ontology_semantic_index import OntologySemanticIndex


class GapDecision(BaseModel):
    gap_id: str
    candidate_id: str   # Listed choice, NONE, or UNCERTAIN
    rationale: str = Field(default="", max_length=200)
    proposed_label: str = Field(default="", max_length=100)
    proposed_definition: str = Field(default="", max_length=300)
    proposed_parent_candidate_id: str = ""


class GapDecisions(BaseModel):
    decisions: list[GapDecision]


SYSTEM = """You are a cautious materials-science ontology-mapping assistant.
Only consider the listed gap IDs and candidate IDs. Return one decision for each
input gap. Choose NONE when no existing concept has the same meaning; choose
UNCERTAIN when evidence is insufficient. If no existing candidate has the same
meaning, select NONE and optionally propose a NEW provisional concept label,
brief source-grounded definition, and parent_candidate_id from the listed
choices (or blank). Such a proposal is not an existing OWL mapping. Similarity,
a common superclass, or
compatible types alone do not establish semantic equivalence. Never invent
an ontology IRI, ontology class, RDF triple, or physical relationship. These
are proposals only; they do not alter the ontology. Keep rationales short.
Return every required response field; use an empty string for unused proposal
fields, and do not return unlisted gap/candidate IDs.
"""


def _read_registry(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {"version": "1.0", "mappings": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("mappings"), list):
        raise ValueError("Invalid ontology registry: mappings must be a list")
    return data


def _candidate_choices(gap, resolver, limit=5):
    typ, group, term = gap['gap_type'], gap['group'], gap['source_term']
    options = []
    if typ == 'class':
        from .ontology_semantic_index import OntologySemanticIndex
        group = OntologySemanticIndex.group_for(group)
        if group in resolver.entries:
            result = resolver.resolve(term, group)
            for candidate in result.get('candidates', [])[:limit]:
                iri = candidate.get('iri')
                if (group, iri) in resolver.by_iri:
                    entry = resolver.by_iri[group, iri]
                    options.append({'iri': iri, 'label': entry.label, 'definition': entry.definition[:180]})
            if not options:
                for candidate in resolver._suggestions(group, term, limit=limit):
                    entry = resolver.by_iri.get((group, candidate['iri']))
                    if entry:
                        options.append({'iri': entry.iri, 'label': entry.label,
                                        'definition': entry.definition[:180]})
    elif typ == 'predicate':
        # Only predicates actually registered by the active ontology profile.
        for key, spec in sorted(resolver.profile.relations.items()):
            if spec.ontology_iri and (key == term or term.replace('_', ' ') in key.replace('_', ' ') or
                                      key.replace('_', ' ') in term.replace('_', ' ')):
                options.append({'iri': spec.ontology_iri, 'label': key,
                                'definition': 'Registered ontology relation'})
                if len(options) >= limit:
                    break
    unique = {x['iri']: x for x in options}
    return [{'candidate_id': f'C{i}', **c} for i, c in enumerate(unique.values(), 1)]


def approve_mapping(registry_path: Path, *, gap_type: str, group: str,
                    source_term: str, target_iri: str, resolver, reviewer: str) -> dict:
    """Explicit, auditable approval for a mapping to an *existing* OWL IRI.

    Not called automatically by the LLM or preflight. Semantic approval must
    come from a trusted reviewer; this function checks only identifier validity.
    """
    if not reviewer or not reviewer.strip():
        raise ValueError('A reviewer identifier is required for approval')
    if gap_type == 'class':
        from .ontology_semantic_index import OntologySemanticIndex
        group_key = OntologySemanticIndex.group_for(group)
        if (group_key, target_iri) not in resolver.by_iri:
            raise ValueError('Target is not an existing class in the requested ontology group')
    elif gap_type == 'predicate':
        if target_iri not in {r.ontology_iri for r in resolver.profile.relations.values() if r.ontology_iri}:
            raise ValueError('Target is not a registered existing ontology property')
    else:
        raise ValueError('gap_type must be class or predicate')
    entry = {'gap_type':gap_type, 'group':group, 'source_term':source_term.casefold().strip(),
             'target_iri':target_iri, 'approved':True, 'approved_by':reviewer.strip()}
    data = _read_registry(registry_path)
    data['mappings'] = [m for m in data['mappings'] if not (
        m.get('gap_type')==gap_type and m.get('group')==group and
        m.get('source_term','').casefold()==entry['source_term'])] + [entry]
    write_json(registry_path, data)
    return entry


def propose_gap_mappings(gaps: dict, resolver, structure: dict, registry_path: Path, *,
                         llm=None, enable_llm: bool=False, max_gaps: int=16,
                         batch_size: int=8, paper_id: str='_',
                         auto_resolve: bool=False) -> dict:
    """Reuses approved entries, optionally queries Claude with bounded gap batches.

    No Claude call if enable_llm=False. When live calls are disabled and no exact
    cached response exists, an offline-skipped result is retained rather than
    triggering a request. No model proposal is approved by this function.
    """
    if max_gaps < 0 or batch_size < 1:
        raise ValueError('max_gaps must be nonnegative and batch_size positive')
    memory = _read_registry(registry_path)
    approved = {(m['gap_type'],m['group'],m['source_term'].casefold().strip()):m
                for m in memory['mappings'] if m.get('approved')}
    automated = {(m['gap_type'],m['group'],m['source_term'].casefold().strip()):m
                 for m in memory['mappings'] if m.get('auto_verified')}
    from .ontology_auto_resolution import local_candidate, memory_hit, verify_mapping, save_verified_mapping
    evidence = {e['id']:e.get('sentence','') for e in structure.get('semantic_evidence', [])}
    out = []
    pending = []
    ordered = sorted(gaps.get('gaps', []), key=lambda g:(-g['occurrences'],g['gap_id']))
    for gap in ordered:
        if not gap.get('is_ontology_gap', True):
            out.append({'gap_id':gap['gap_id'], 'gap_type':gap['gap_type'],
                        'source_term':gap['source_term'], 'group':gap['group'],
                        'status':'not_an_ontology_vocabulary_gap',
                        'approved':False, 'target_iri':None})
            continue
        key = (gap['gap_type'],gap['group'],gap['source_term'].casefold().strip())
        evid_ids = list(dict.fromkeys(eid for ref in gap.get('references',[])
                       for eid in ref.get('evidence_ids',[]) if eid in evidence))[:12]
        sentences = [evidence[x] for x in evid_ids]
        known = approved.get(key)
        if known:
            target = known['target_iri']
            choices = _candidate_choices(gap,resolver)
            valid = ((gap['gap_type']=='class' and
                      (OntologySemanticIndex.group_for(gap['group']),target) in resolver.by_iri) or
                     (gap['gap_type']=='predicate' and
                      target in {r.ontology_iri for r in resolver.profile.relations.values() if r.ontology_iri}))
            out.append({'gap_id':gap['gap_id'], 'gap_type':gap['gap_type'],
                        'source_term':gap['source_term'], 'group':gap['group'],
                        'status':'approved_registry' if valid else 'invalid_registry_target',
                        'target_iri':target if valid else None,
                        'reviewed_by':known.get('approved_by'), 'approved':bool(valid),
                        'choices':choices})
            continue
        if auto_resolve:
            auto = memory_hit(automated.get(key, {}), gap, resolver,
                              evidence_sentences=sentences)
            origin = 'auto_validated_registry'
            if not auto:
                auto = local_candidate(gap, resolver, evidence_sentences=sentences)
                origin = 'auto_validated_existing'
            if auto:
                save_verified_mapping(registry_path, gap, auto, resolver)
                out.append({**{k:gap[k] for k in ('gap_id','gap_type','group','source_term')},
                    'status':origin, 'target_iri':auto['target_iri'],
                    'target_label':auto.get('target_label'), 'auto_validated':True,
                    'approved':False, 'verification':auto['verification']})
                continue
        if not enable_llm or len(pending)>=max_gaps:
            out.append({'gap_id':gap['gap_id'], 'gap_type':gap['gap_type'],
                        'source_term':gap['source_term'], 'group':gap['group'],
                        'status':'provisional_no_safe_mapping' if auto_resolve else 'pending_local_or_manual', 'approved':False,
                        'target_iri':None})
            continue
        choices = _candidate_choices(gap,resolver)
        evid_ids = list(dict.fromkeys(eid for ref in gap.get('references',[])
                       for eid in ref.get('evidence_ids',[]) if eid in evidence))[:2]
        pending.append({'gap_id':gap['gap_id'], 'gap_type':gap['gap_type'],
                        'group':gap['group'], 'source_term':gap['source_term'],
                        'evidence':[{'id':x,'sentence':evidence[x][:400]} for x in evid_ids],
                        'choices':choices})
    if enable_llm and pending and llm is None:
        raise ValueError('LLM proposer requested but no LLM provider supplied')
    calls = 0
    for i in range(0,len(pending),batch_size):
        batch = pending[i:i+batch_size]
        valid = {g['gap_id']:{x['candidate_id']:x for x in g['choices']} for g in batch}
        # Ontology definitions and IDs are in the task, not free-form model output.
        task = json.dumps({'gaps':batch, 'allowed_special_choices':['NONE','UNCERTAIN']},
                          ensure_ascii=False, sort_keys=True)
        try:
            response = llm.ask(f'ontology_gaps_{i//batch_size:02d}', system=SYSTEM,
                               task=task, schema=GapDecisions, paper_id=paper_id,
                               max_tokens=max(512, len(batch)*200))
        except Exception as exc:
            # Never conceal provider errors on a live run. Offline missing cache
            # is a normal skipped condition; no surprise paid calls.
            from .llm import NoCachedResponse
            if isinstance(exc, NoCachedResponse) or (
                    isinstance(exc, ModuleNotFoundError) and not llm.allow_live_calls):
                for gap in batch:
                    out.append({**{k:gap[k] for k in ('gap_id','gap_type','group','source_term')},
                                'status':'offline_no_cached_response', 'approved':False,'target_iri':None})
                continue
            raise
        calls+=1
        found = {}
        for d in response.get('decisions',[]):
            gid, choice = d.get('gap_id'), d.get('candidate_id')
            if gid not in valid or gid in found or choice not in valid[gid] and choice not in ('NONE','UNCERTAIN'):
                continue
            found[gid] = d
        for gap in batch:
            decision = found.get(gap['gap_id'], {})
            chosen = valid[gap['gap_id']].get(decision.get('candidate_id'))
            if chosen and auto_resolve:
                proof = verify_mapping(gap, chosen['iri'], resolver,
                    evidence_sentences=[e['sentence'] for e in gap.get('evidence',[])])
                if proof:
                    auto = {'target_iri':chosen['iri'], 'target_label':chosen['label'],
                            'verification':proof}
                    save_verified_mapping(registry_path, gap, auto, resolver)
                    out.append({**{k:gap[k] for k in ('gap_id','gap_type','group','source_term')},
                        'status':'auto_validated_llm_candidate', 'target_iri':chosen['iri'],
                        'target_label':chosen['label'], 'candidate_id':decision.get('candidate_id'),
                        'verification':proof, 'auto_validated':True, 'approved':False,
                        'rationale':str(decision.get('rationale',''))[:200]})
                    continue
            extension = bool(decision.get('candidate_id')=='NONE' and
                             str(decision.get('proposed_label') or '').strip())
            parent_id=decision.get('proposed_parent_candidate_id') or ''
            parent=valid[gap['gap_id']].get(parent_id)
            out.append({**{k:gap[k] for k in ('gap_id','gap_type','group','source_term')},
                        'status':('llm_proposed_unapproved' if chosen else
                                  'extension_proposal_unapproved' if extension else
                                  'llm_abstained' if decision else 'missing_or_invalid_decision'),
                        'candidate_id':decision.get('candidate_id'),
                        'target_iri':chosen['iri'] if chosen else None,
                        'target_label':chosen['label'] if chosen else None,
                        'rationale':str(decision.get('rationale',''))[:200],
                        'proposed_label':str(decision.get('proposed_label',''))[:100] if extension else '',
                        'proposed_definition':str(decision.get('proposed_definition',''))[:300] if extension else '',
                        'proposed_parent_iri':parent['iri'] if parent else None,
                        'approved':False})
    counts=Counter(x['status'] for x in out)
    return {'version':'1.1' if auto_resolve else '1.0','paper_id':paper_id,'proposals':out,
            'summary':{'total':len(out),'by_status':dict(counts),'model_calls':calls,
                       'approved_registry_hits':counts['approved_registry'],
                       'automatically_validated':sum(x.get('auto_validated',False) for x in out),
                       'provisional':sum(not x.get('auto_validated',False) and not x.get('approved',False) for x in out),
                       'canonical_ontology_mutations':0}}


def apply_approved_registry(preflight: dict, proposal_output: dict, resolver) -> dict:
    """Apply only previously approved, existent OWL IRIs to preflight metadata.

    An accepted *class* mapping is not enough to assert an unknown relation;
    predicate mapping needs an exact registered property and compatible,
    source-grounded endpoints. The usual validator runs immediately afterward.
    """
    from copy import deepcopy
    from .context_triples import stable_id
    out = deepcopy(preflight)
    approved = {x['gap_id']: x for x in proposal_output.get('proposals', [])
                if (x.get('status')=='approved_registry' and x.get('approved')) or
                   (x.get('status','').startswith('auto_validated_') and x.get('auto_validated')
                    and x.get('verification',{}).get('ontology_fingerprint') == resolver.fingerprint)}
    for entity in out.get('entities', []):
        typ=entity.get('kind','')
        key='GAP_'+stable_id('class',typ,entity.get('label','').casefold().strip())
        mapping=approved.get(key)
        if not mapping:continue
        iri=mapping['target_iri']
        if mapping.get('auto_validated'):
            from .ontology_auto_resolution import verify_mapping
            source = [ev.get('full_sentence','') for ev in entity.get('evidence', [])]
            gap = {'gap_type':'class','group':typ,'source_term':entity.get('label','')}
            if not verify_mapping(gap, iri, resolver, evidence_sentences=source):
                continue  # Fingerprints alone do not prove semantic meaning.
        if (OntologySemanticIndex.group_for(typ),iri) in resolver.by_iri:
            entity['ontology_alignment']={'iri':iri,'status':'approved_registry',
                                          'method': ('automatic_evidence_policy' if mapping.get('auto_validated') else 'human_approved_mapping_registry')}
            entity['ontology_class_iri']=iri
    by_id={e['entity_id']:e for e in out.get('entities',[])}
    for statement in out.get('statements',[]):
        pred=statement.get('predicate',{})
        key='GAP_'+stable_id('predicate',statement.get('kind'),
                             pred.get('semantic_relation') or 'unclassified_relation')
        mapping=approved.get(key)
        if not mapping:continue
        iri=mapping['target_iri']
        matched=[r for r in resolver.profile.relations.values() if r.ontology_iri==iri]
        subj=by_id.get(statement.get('subject',{}).get('id'))
        obj=by_id.get(statement.get('object',{}).get('id'))
        def kind(x):
            return {'process_step':'process'}.get(x.get('kind'),x.get('kind')) if x else None
        if subj and obj and any(kind(subj) in r.subject_groups and
                                kind(obj) in r.object_groups for r in matched):
            pred.update({'ontology_iri':iri,'status':'mapped',
                         'alignment_method': ('automatic_evidence_policy' if mapping.get('auto_validated') else 'human_approved_mapping_registry')})
            statement.setdefault('validation',{})['ontology_status']='mapped'
    return out
