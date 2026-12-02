"""Local relationship-review graph keyed by paper-scoped semantic triples."""
import re
from .paper_review import Citation, StrictModel
from .paper_inspection import digest
from typing import Literal


class ReviewDecision(StrictModel):
    proposal_id: str | None
    replaces_proposal_id: str | None = None
    source: str
    relationship: str
    target: str | None
    verdict: Literal["supported", "contradicted", "unresolved"]
    citations: list[Citation]
    reason: str


from .specimen_review import PendingRecord, PendingLink, stage

class Review(StrictModel):
    pending_records: list[PendingRecord] = []
    pending_links: list[PendingLink] = []
    decisions: list[ReviewDecision]
    unassessed: list[str]


def proposal_id(paper, source, relation, target):
    return "REL_" + digest(paper, source, relation, target)[:24]


def reduction_occurrences(paper):
    """A cited occurrence is a local identity; equal conditions alone never merge runs."""
    runs = {}
    for eid, text in paper["evidence"].items():
        durations = re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h)\b", text, re.I)
        temps = re.findall(r"(\d+(?:\.\d+)?)\s*(?:Â°|\^\{o\})\s*C\b", text)
        if not re.search(r"\b(?:reduced|reduction)\b", text, re.I) or len(durations)!=1 or len(temps)!=1:
            continue
        matches = {s for s,r,t,ids in paper["edges"] if eid in ids and
                   paper["nodes"].get(s,[])[:1]==["ProcessRun"] and
                   paper["nodes"][s][1].lower() in ("reduction","chemical reduction")}
        if len(matches)>1:
            continue
        key = next(iter(matches), "RED_"+digest(paper["paper_id"],eid)[:24])
        runs[key] = dict(evidence_id=eid, duration_h=durations[0],temperature_C=temps[0],label="reduction")
    return runs


def prepare_branch(body, paper):
    body["process_candidates"] = reduction_occurrences(paper)
    props = {}
    def add(s,r,t,state):
        key = proposal_id(paper["paper_id"],s,r,t)
        props.setdefault(key,dict(source=s,relationship=r,target=t,state=state))
    for s,r,t,_ in body["edges"]:
        add(s,r,t,"stored")
    for group in body["questions"]:
        for q in group:
            for field,relation in (("temperature_id","measurement_temperature"),("specimen_id","physical_specimen")):
                if q.get(field):
                    if field=="specimen_id" and q[field].endswith(":material_mention"):
                        relation="measured_material"
                    add(q["value_id"],relation,q[field],"proposed")
    body["proposals"]=props


def graph_snapshot(paper):
    edges={}
    for s,r,t,ids in paper["edges"]:
        k=proposal_id(paper["paper_id"],s,r,t)
        edge=edges.setdefault(k,dict(source=s,relationship=r,target=t,evidence_ids=[]))
        edge["evidence_ids"]=sorted(set(edge["evidence_ids"]).union(ids))
    processes = reduction_occurrences(paper)
    nodes = dict(paper["nodes"])
    for key in processes:
        nodes.setdefault(key, ["ProcessRun", "reduction"])
    return dict(paper_id=paper["paper_id"], nodes=nodes, edges=edges, reviews={}, processes=processes)


def apply_review(graph, body, response, *, legacy=False):
    if graph["paper_id"]!=body["paper_id"]:
        raise ValueError("Paper mismatch")
    blocks=[b["input"] for b in response["content"] if b["type"]=="tool_use" and b["name"]=="review_paper_workflow"]
    if len(blocks)!=1 or response.get("stop_reason")!="tool_use":
        raise ValueError("Incomplete review")
    parsed=[]
    for row in blocks[0]["decisions"]:
        row=dict(row)
        if legacy:
            row.setdefault("proposal_id",None)
            if row["verdict"]=="missing":
                row["verdict"]="supported"
        parsed.append(ReviewDecision.model_validate(row))
    entities=Review.model_validate(dict(blocks[0], decisions=[]))
    stage(graph,body,entities)
    candidates={c["id"]:c for c in body["candidates"]}
    known=set(body["nodes"])|set(candidates)
    for d in parsed:
        s,r,t=d.source,d.relationship,d.target
        ids={c.evidence_id for c in d.citations}
        action="held"
        valid=bool(ids-set(body["context_only"])) and all(c.quote and c.quote in body["evidence"].get(c.evidence_id,"") for c in d.citations)
        if r in ("process_input","process_product"):
            eligible=[k for k,v in body["process_candidates"].items() if v["evidence_id"] in ids]
            if s.startswith("proposed:") and len(eligible)==1:
                s=eligible[0]
            valid=valid and s in eligible and s in graph["processes"]
        k=proposal_id(graph["paper_id"],s,r,t)
        valid=valid and (not d.proposal_id or (k==d.proposal_id and k in body["proposals"]))
        old = body["proposals"].get(d.replaces_proposal_id, {})
        if d.replaces_proposal_id:
            valid = valid and old.get("source")==s and old.get("relationship")==r and old.get("target")!=t
        if r=="measurement_temperature" and s in candidates and t in candidates:
            origin, destination = candidates[s]["evidence_id"], candidates[t]["evidence_id"]
            if origin != destination:
                compatible = {ref["evidence_id"] for ref in body.get("retrieved",{}).get(s,[]) if not ref["conflicting_specimen"]}
                valid = valid and destination in compatible and {origin,destination} <= ids
        typed=(r in ("measured_material","measurement_temperature","physical_specimen") and candidates.get(s,{}).get("kind")=="value" and
               ((r=="measurement_temperature" and candidates.get(t,{}).get("kind")=="temperature") or
                (r=="measured_material" and body["nodes"].get(t,[])[:1]==["MaterialIdentity"]) or
                (r=="physical_specimen" and body["nodes"].get(t,[])[:1]==["MaterialRun"]))) or (
               r in ("process_input","process_product") and body["nodes"].get(t,[])[:1]==["MaterialIdentity"])
        if valid and d.verdict=="supported" and (typed or (k in graph["edges"] and s in known and t in known)):
            for endpoint in (s,t):
                if endpoint in candidates:
                    graph["nodes"].setdefault(endpoint,[candidates[endpoint]["kind"],candidates[endpoint]["quote"]])
                elif endpoint in graph["processes"]:
                    graph["nodes"].setdefault(endpoint,["ProcessRun","reduction"])
            edge=graph["edges"].setdefault(k,dict(source=s,relationship=r,target=t,evidence_ids=[]))
            edge["evidence_ids"]=sorted(set(edge["evidence_ids"])|ids)
            action="confirmed" if k in body["proposals"] else "supported_link"
            if d.replaces_proposal_id:
                graph["edges"].pop(d.replaces_proposal_id, None)
                graph.setdefault("superseded", {})[d.replaces_proposal_id] = k
                action="replaced"
        elif valid and d.verdict=="contradicted" and k in graph["edges"]:
            action="flagged"
        graph["reviews"][digest(response.get("id"),d.model_dump())]=dict(proposal_id=k,verdict=d.verdict,
            action=action,citations=[c.model_dump() for c in d.citations],reason=d.reason)
    return graph
