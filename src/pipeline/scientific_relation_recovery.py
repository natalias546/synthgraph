"""Recover relation cues and their endpoints from the evidence.

This adds to the preflight claims rather than replacing them. Only clear cue/participant pairs are
recovered, and matching a pattern doesn't make anything canonical.
"""
from __future__ import annotations

import re
from collections import Counter
from .scientific_role_parser import relation_analysis
from .scientific_claims import RELATION_RULES


RELATION_RECOVERY_POLICY = 'scientific-relation-recovery-1.0'
PROFILE_NAMES = {
    'compared_with':'compared_with','derived_from':'derived_from',
    'produced_by':'produced_by','depends_on':'influences',
}
IGNORE_SUBJECT_LABELS={'sample','specimen','crystal','material','measurement','single crystal'}


def _evidence_ids(obj):
    return {e.get('evidence_id') for e in obj.get('evidence',[]) if e.get('evidence_id')}


def recover_source_relations(store: dict, resolver) -> dict:
    """Parse relation cues and link entities that are mentioned once.

    Read-only. A claim's original kind isn't changed, and unclear passages stay candidates.
    """
    entities=store.get('entities',[])
    allowed_relations=getattr(resolver.profile,'relations',{})
    counters=Counter()
    for st in store.get('statements',[]):
        if st.get('kind')!='source_claim':continue
        counters['examined']+=1
        sentence=st.get('source_sentence','')
        if not sentence:continue
        parsed=relation_analysis(sentence,list(RELATION_RULES))
        cues={row['relation'] for row in parsed['candidate_relations']}
        if len(cues)!=1:
            counters['ambiguous_or_no_cue']+=1
            st.setdefault('relation_recovery',{})['status']='no_unique_scientific_relation_cue'
            continue
        semantic=next(iter(cues))
        st['relation_recovery']={'status':'unique_source_grammar_cue',
            'semantic_relation':semantic,
            'evidence_ids':sorted(_evidence_ids(st)),
            'parser':'bounded_lexical_and_optional_dependency'}
        counters['unique_grammatical_cue']+=1
        if st.get('predicate',{}).get('semantic_relation')=='unclassified_relation':
            st['predicate']['semantic_relation']=semantic
            st['predicate']['label']=semantic.replace('_',' ')
            st.setdefault('resolution',{}).setdefault('history',[]).append({
                'stage':'scientific_relation_recovery',
                'decision':'unique_source_grammar_cue', 'relation':semantic})
        rel=PROFILE_NAMES.get(semantic)
        spec=allowed_relations.get(rel)
        if not spec or not spec.ontology_iri:
            counters['not_a_registered_owl_relation']+=1
            continue
        typed=[]
        source_ids=_evidence_ids(st)
        for e in entities:
            label=str(e.get('label') or '').strip()
            if (len(label)<3 or label.lower() in IGNORE_SUBJECT_LABELS or
                not (_evidence_ids(e) & source_ids)):
                continue
            if e.get('kind') not in set(spec.subject_groups)|set(spec.object_groups):
                continue
            if re.search(r'(?<![A-Za-z0-9])'+re.escape(label)+r'(?![A-Za-z0-9])',sentence,re.I):
                typed.append(e)
        if len({e['entity_id'] for e in typed})!=2:
            counters['unresolved_or_ambiguous_endpoints']+=1
            continue
        typed.sort(key=lambda row: sentence.lower().find(row['label'].lower()))
        subject, obj=typed
        if subject.get('kind') not in spec.subject_groups or obj.get('kind') not in spec.object_groups:
            counters['incompatible_endpoint_roles']+=1
            continue
        st['subject']={'id':subject['entity_id'],'label':subject['label'],
                       'kind':subject['kind'],'status':'same_evidence_exact_surface'}
        st['object']={'id':obj['entity_id'],'label':obj['label'],
                      'kind':obj['kind'],'status':'same_evidence_exact_surface'}
        st['relation_recovery']['status']='unique_typed_endpoints_source_claim_provisional'
        counters['linked_two_endpoints']+=1
    store['scientific_relation_recovery']={'version':RELATION_RECOVERY_POLICY,
        'by_outcome':dict(counters), 'no_auto_promotion_of_source_claims':True}
    return store['scientific_relation_recovery']
