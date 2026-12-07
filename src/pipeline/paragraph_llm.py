"""Optional model pass over paragraphs, for review only. Doesn't change or promote anything."""
from typing import Literal
from pydantic import BaseModel, Field
import json

class EvidenceSpan(BaseModel):
    evidence_id: str
    start: int
    end: int
    quote: str

class ParagraphProposal(BaseModel):
    packet_id: str
    event_id: str
    action: Literal['resolve_antecedent','resolve_event_reference','classify_event','split_event','bind_participants','bind_quantity','propose_entity','propose_ontology_mapping','propose_ontology_extension','reject_candidate','abstain']
    entity_ids: list[str]=Field(default_factory=list)
    evidence: list[EvidenceSpan]=Field(default_factory=list)
    interpretation: str=''
    ontology_iri: str | None=None


def review(proposal, packet, evidence):
    p=proposal.model_dump() if hasattr(proposal,'model_dump') else dict(proposal)
    errors=[]; by_id={e['id']:e['sentence'] for e in evidence}
    allowed_ids={x['id'] for x in packet.get('current_paragraph',[])}|{x['evidence_id'] for x in packet.get('preceding_context',{}).get('preceding_evidence',[])}
    candidates={x['id'] for x in packet.get('local_entities',[])+packet.get('preceding_context',{}).get('active_entities',[])}
    if p.get('packet_id')!=packet['packet_id'] or p.get('event_id')!=packet['event']['id']:errors.append('packet_or_event_mismatch')
    if p.get('action') not in packet['allowed_actions']:errors.append('action_not_allowed')
    if set(p.get('entity_ids',[]))-candidates:errors.append('unknown_entity_id')
    for ev in p.get('evidence',[]):
        eid=ev['evidence_id'];a=ev['start'];b=ev['end'];quote=ev['quote']
        if eid not in allowed_ids or eid not in by_id or not 0<=a<b<=len(by_id[eid]) or by_id[eid][a:b]!=quote:errors.append('invalid_evidence_span')
    if p.get('action')!='abstain' and not p.get('evidence'):errors.append('missing_evidence')
    if p.get('action')!='abstain' and packet['evidence_id'] not in {x['evidence_id'] for x in p.get('evidence',[])}:errors.append('missing_target_evidence')
    if p.get('action')=='resolve_antecedent' and not p.get('entity_ids'):errors.append('missing_antecedent')
    if p.get('action')=='propose_ontology_mapping' and p.get('ontology_iri') not in {x['iri'] for x in packet['event'].get('ontology',{}).get('candidates',[])}:errors.append('unknown_ontology_candidate')
    return {'proposal':p,'errors':sorted(set(errors)),'status':'rejected' if errors else 'review_required','canonical_mutation':False}


def clarify(report, evidence, client, *, allow_live_calls=False,max_packets=3):
    if not allow_live_calls:raise ValueError('Explicit live-call permission required')
    out=[]
    for packet in report['packets'][:max_packets]:
        answer=client.ask('paragraph_context_review',system='Resolve scientific discourse from provided evidence only. Preserve modality, attribution, and specimen identity. Do not invent IDs or data. Quote exact source spans; abstain if ambiguous.',task='Return one structured review proposal, not a verified scientific fact.',document=json.dumps(packet,ensure_ascii=False),schema=ParagraphProposal,paper_id=report['paper_id'],max_tokens=1200)
        out.append(review(answer,packet,evidence))
    return {'model_calls':len(out),'responses':out,'publication_policy':'review_only'}
