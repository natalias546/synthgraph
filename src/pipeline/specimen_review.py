"""Retrieve specimen definitions, group descriptions and preparation evidence."""
import re
from typing import Literal
from pydantic import Field
from .paper_review import Citation, StrictModel
from .paper_inspection import digest


class PendingRecord(StrictModel):
    local_id: str
    kind: Literal["specimen", "sample_group", "process"]
    label: str
    aliases: list[str]
    citations: list[Citation]


class PendingLink(StrictModel):
    source: str
    relationship: Literal["physical_specimen", "reported_for", "prepared_by", "member_of"]
    target: str
    citations: list[Citation]


def retrieve(body, paper):
    anchors = {c["evidence_id"] for c in body["candidates"] if c["kind"]=="value"}
    seed = " ".join(body["evidence"][k] for k in sorted(anchors))
    labels = set(re.findall(r"\b[A-Z]{1,6}[-_]?\d{1,4}\b",seed))
    local = " ".join(body["evidence"].values())
    terms = set(re.findall(r"\b(?:[A-Z][a-z]?){3,}[a-zA-Z0-9]*|\b[A-Z][a-z]+\d{3,}\b",local))
    group = bool(re.search(r"samples|series|underdoped|overdoped",seed,re.I))
    rows = [(k,t) for k,t in paper["evidence"].items() if k not in paper["context_only"]]
    chosen = {}
    def add(role, items, limit):
        chosen[role] = [k for k,t in items[:limit]]
        body["evidence"].update(items[:limit])
    alias = [(k,t) for k,t in rows if any(re.search(r"\b"+re.escape(a)+r"\b",t) for a in labels)]
    alias.sort(key=lambda row: ("thickness" not in row[1].lower(), "respectively" not in row[1].lower()))
    add("specimen_definitions",alias,5)
    groups = [(k,t) for k,t in rows if group and any(a in t for a in terms) and re.search(r"series|samples|bulks|polycrystalline",t,re.I)]
    groups.sort(key=lambda row:("series" not in row[1].lower(), "synthesi" not in row[1].lower()))
    add("sample_groups",groups,5)
    methods = [(k,t) for k,t in rows if any(a in t for a in terms) and re.search(r"prepared using|synthesized by|grown by|annealed at",t,re.I)]
    paras = {k.split(":")[0] for k,t in methods}
    details = [(k,t) for k,t in rows if k.split(":")[0] in paras and re.search(r"identical conditions|\d\s*(?:GPa|°C).{0,80}\d\s*h\b",t,re.I)]
    add("preparation",details+methods,7)
    body["identity_evidence"]=chosen


def stage_labelled_values(graph, body):
    """Bind an explicit parenthetical specimen label to the value inside it."""
    for c in body["candidates"]:
        if c["kind"] != "value" or c["evidence_id"] in body["context_only"]:
            continue
        sentence = body["evidence"][c["evidence_id"]]
        if sentence[c["start"]:c["end"]] != c["quote"]:
            continue
        local = re.search(r"\(([A-Z]{1,6}[-_]?\d+)\s*;[^();]*=\s*$", sentence[:c["start"]])
        if not local:
            continue
        alias = local[1]
        definitions = []
        for eid in body.get("identity_evidence", {}).get("specimen_definitions", []):
            text = body["evidence"][eid]
            for match in re.finditer(r"\b\d+(?:\.\d+)?\s*(?:nm|µm|mm)\s*\("+re.escape(alias)+r"\)", text):
                definitions.append((eid,match[0]))
        if len({quote for _,quote in definitions}) != 1:
            continue
        eid, quote = definitions[0]
        target = "PENDING_"+digest(body["paper_id"],"specimen",alias,quote)[:24]
        citation = dict(evidence_id=eid,quote=quote)
        graph.setdefault("pending_records", {})[target] = dict(kind="specimen", label=alias, aliases=[alias],
            citations=[citation], status="pending", origin="explicit_specimen_definition")
        key = digest(body["paper_id"],c["id"],"physical_specimen",target)
        graph.setdefault("pending_links", {})[key] = dict(source=c["id"],relationship="physical_specimen",
            target=target,status="pending",citations=[citation,dict(evidence_id=c["evidence_id"],
            quote=sentence[local.start():c["end"]])])


def stage(graph,body,review):
    def checked(cites):
        # Keep the archived response intact; stage the exact ingested spelling.
        for cite in cites:
            text = body["evidence"].get(cite.evidence_id, "")
            if cite.quote and cite.quote not in text:
                recovered = re.sub(r"\bsingle-step\b", "singlestep", cite.quote)
                if recovered != cite.quote and text.count(recovered) == 1:
                    cite.quote = recovered
        return bool(cites) and any(c.evidence_id not in body["context_only"] for c in cites) and all(
            c.quote and c.quote in body["evidence"].get(c.evidence_id,"") for c in cites)
    stage_labelled_values(graph, body)
    staged={}
    kinds={c["id"]:"value" for c in body["candidates"] if c["kind"]=="value"}
    allowed={"physical_specimen":("value","specimen"),"reported_for":("value","sample_group"),
             "prepared_by":("sample_group","process"),"member_of":("specimen","sample_group")}
    for rec in review.pending_records:
        if not checked(rec.citations) or not rec.local_id.startswith("proposed:") or rec.local_id in kinds:
            continue
        key="PENDING_"+digest(body["paper_id"],rec.kind,rec.label,sorted((c.evidence_id,c.quote) for c in rec.citations))[:24]
        graph.setdefault("pending_records",{})[key]=dict(rec.model_dump(),status="pending")
        staged[rec.local_id]=key
        kinds[rec.local_id]=rec.kind
    for link in review.pending_links:
        if checked(link.citations) and (kinds.get(link.source),kinds.get(link.target))==allowed[link.relationship]:
            s=staged.get(link.source,link.source)
            t=staged[link.target]
            key=digest(body["paper_id"],s,link.relationship,t)
            graph.setdefault("pending_links",{})[key]=dict(link.model_dump(),source=s,target=t,status="pending")
