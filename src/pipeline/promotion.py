"""Versioned, evidence-checked promotion into a full paper export snapshot."""
import copy
import json
import re
from .paper_inspection import digest

VERSION = "paper-promotion.v1"
# Scientific roles refine the graph's existing relationship types.
REGISTRY = {
    "MEASURED_DOWN_TO": ("MeasurementRun", "HAS_CONDITION", "Condition", "lower_measurement_temperature_limit"),
    "measurement_temperature": ("value", "measurement_temperature", "temperature", "measurement_temperature"),
    "measured_material": ("value", "measured_material", "MaterialIdentity", "measured_material"),
}


def plan(package):
    nodes = {n["id"]: n for n in package["nodes"]}
    edges = {e["id"]: e for e in package["edges"]}
    revision = digest(package)
    rows = []
    for audit in (n for n in nodes.values() if n["kind"] == "AuditPacket"):
        packet = json.loads(audit["data"])
        entities = {e["id"]:e for e in packet["entities"]}
        for index,f in enumerate(packet["findings"]):
            finding = "passage_audits/"+audit["id"][6:]+"/"+str(index)
            key = digest(VERSION,package["paper_id"],finding,f)
            row = dict(id=key,finding=finding,action=f["action"],revision=revision,
                       registry=VERSION,source=f["source"],target=f["target"],relationship=f["relationship"],
                       citations=f["citations"],explanation=f["explanation"],state="held",reason="Unmapped relationship or ambiguous endpoints")
            rows.append(row)
            if f["action"] in ("conflict","request_evidence") or f["status"]!="pending_mapping":
                row["reason"]="Conflict or unresolved source review"
                continue
            if not f["citations"] or not all(c["quote"] and c["quote"] in nodes.get("evidence/"+c["evidence_id"],{}).get("label","") for c in f["citations"]):
                row["reason"]="Citation missing from full snapshot"
                continue
            s,t=f["source"],f["target"]
            rel=f["relationship"]
            mapping=REGISTRY.get(rel)
            if rel=="MEASURED_DOWN_TO":
                # Bind the specimen name and bound in the same clause. A later anomaly is a different role.
                label=entities.get(s,{}).get("label","").removesuffix(" specimen")
                if not label:
                    continue
                intervals=[]
                for c in f["citations"]:
                    for clause in re.split(r"[,;]|\bwhereas\b",c["quote"]):
                        hit=re.search(r"\b(?:measured down|extended) to (approximately )?(\d+(?:\.\d+)?)\s*K\b",clause)
                        if hit and re.search(r"(?<!\w)"+re.escape(label)+r"(?!\w)",clause[:hit.start()]):
                            intervals.append((float(hit[2]),bool(hit[1]),c["evidence_id"].split(":")[0]))
                if len(set(intervals))!=1:
                    continue
                val,approx,para=intervals[0]
                context=[n for n in nodes.values() if n["id"].startswith("evidence/"+para+":") and
                         re.search(r"specific[- ]heat measurements were performed",n["label"],re.I)]
                target_label=entities.get(t,{}).get("label","")
                if len(context)!=1 or not re.search(r"(?<![\d.])"+re.escape(str(val))+r"\s*K\b",target_label):
                    continue
                context_id=context[0]["id"][9:]
                if all(c["evidence_id"]!=context_id for c in row["citations"]):
                    row["citations"]=row["citations"]+[dict(evidence_id=context_id,quote=context[0]["label"])]
                sample="sample/"+digest(package["paper_id"],para,label)
                s="measurement/"+digest(sample,"specific heat")
                t="condition/"+digest(s,mapping[3],val,"K",approx)
                row.update(sample=sample,specimen=label,method="specific heat",value=val,unit="K",approximate=approx)
            elif mapping:
                if nodes.get(s,{}).get("kind")!=mapping[0] or nodes.get(t,{}).get("kind")!=mapping[2]:
                    continue
            else:
                matches=[e for e in edges.values() if (e["source"],e["type"],e["target"])==(s,rel,t)]
                if f["action"]!="confirm" or len(matches)!=1:
                    continue
                mapping=(nodes[s]["kind"],rel,nodes[t]["kind"],rel)
            if f["action"]=="replace":
                old=next((e for e in edges.values() if e["id"]==f.get("replaces")),None)
                if not old or (old["source"],old["type"])!=(s,mapping[1]) or old["target"]==t:
                    row["reason"]="Replacement does not identify an existing compatible edge"
                    continue
                row["supersedes"]=old["id"]
            row.update(source=s,target=t,relationship=mapping[1],role=mapping[3],state="ready",reason="Mapped; requires recorded acceptance")
    return rows


def apply(package, proposals, decisions):
    """Apply decisions to their exact base snapshot; repeated calls from that base are identical."""
    current={p["id"]:p for p in plan(package)}
    if proposals!=list(current.values()):
        raise ValueError("Stale or modified promotion preview")
    result=copy.deepcopy(package)
    nodes={n["id"]:n for n in result["nodes"]}
    edges={e["id"]:e for e in result["edges"]}
    def node(k,kind,label,data):
        nodes.setdefault(k,dict(id=k,kind=kind,label=label,data=json.dumps(data,ensure_ascii=False)))
    def link(s,r,t,status,data):
        same=[e for e in edges.values() if (e["source"],e["type"],e["target"])==(s,r,t)]
        if len(same)>1:
            raise ValueError("Ambiguous existing relationship")
        k=same[0]["id"] if same else digest(package["paper_id"],s,r,t)
        payload=json.loads(same[0]["data"]) if same else {}
        payload.update(data)
        edges[k]=dict(id=k,source=s,type=r,target=t,status=status,data=json.dumps(payload,ensure_ascii=False))
        return k
    for d in decisions:
        p=current[d["proposal_id"]]
        if d["revision"]!=p["revision"] or not d.get("reviewer") or d["decision"] not in ("accept","hold"):
            raise ValueError("Invalid promotion decision")
        did="promotion/"+digest(p["id"],d)
        node(did,"PromotionDecision",d["decision"],dict(proposal=p,decision=d))
        link(did,"REVIEWS",p["finding"],"provenance",{})
        if d["decision"]=="hold":
            continue
        if p["state"]!="ready":
            raise ValueError("Cannot promote held proposal")
        if "sample" in p:
            node(p["sample"],"MaterialRun",p["specimen"],{"scope":"paper specimen designation"})
            node(p["source"],"MeasurementRun",p["method"],{"specimen":p["specimen"]})
            node(p["target"],"Condition",str(p["value"])+" K",{k:p[k] for k in ("value","unit","approximate","role")})
            nodes[p["target"]].update(value=p["value"],unit=p["unit"],role=p["role"],approximate=p["approximate"])
            link(p["source"],"physical_specimen",p["sample"],"accepted",{})
        if "supersedes" in p:
            old=edges.pop(p["supersedes"])
            node("retired/"+old["id"],"SupersededAssertion",old["type"],old)
            link(did,"SUPERSEDES","retired/"+old["id"],"provenance",{})
        assertion=link(p["source"],p["relationship"],p["target"],"accepted",{"role":p["role"]})
        link(did,"ABOUT_SOURCE",p["source"],"provenance",{"assertion":assertion})
        link(did,"ABOUT_TARGET",p["target"],"provenance",{"assertion":assertion})
        for c in p["citations"]:
            link(did,"CITES","evidence/"+c["evidence_id"],"provenance",{})
    result.update(nodes=list(nodes.values()),edges=list(edges.values()))
    return result
