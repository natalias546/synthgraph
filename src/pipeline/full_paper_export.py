"""Publish an entire paper and its review overlay in one Neo4j transaction."""
import json
import re
from collections import defaultdict
from .paper_inspection import digest


def snapshot(experiment, review):
    paper = experiment["paper_id"]
    if review["paper_id"] != paper or not experiment.get("validation", {}).get("structurally_valid"):
        raise ValueError("A structurally validated full experiment and matching review are required")
    nodes, edges = {}, {}
    def node(key, kind, label, data):
        nodes[key] = dict(id=key,kind=kind,label=label,data=json.dumps(data,ensure_ascii=False))
    def link(key,source,rel,target,status,data):
        if source not in nodes or target not in nodes:
            raise ValueError(f"Missing endpoint for {key}")
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*",rel):
            raise ValueError(f"Invalid relationship type: {rel}")
        edges[key]=dict(id=key,source=source,type=rel,target=target,status=status,data=json.dumps(data,ensure_ascii=False))
    node("@paper","Paper",paper,{k:v for k,v in experiment.items() if k not in ("records","relationships","evidence","concepts")})
    for r in experiment["records"]:
        node(r["id"],r["type"],r["label"],r)
    for eid,e in experiment["evidence"].items():
        node("evidence/"+eid,"EvidencePassage",e.get("sentence",eid),e)
    for c in experiment["concepts"]:
        node("concept/"+c["id"],"Concept",c.get("label",c["id"]),c)
    for r in experiment["records"]:
        if r.get("concept_id"):
            link("concept/"+r["id"],r["id"],"ALIGNED_TO","concept/"+r["concept_id"],"algorithmic",{})
        for eid in r["evidence_ids"]:
            if "evidence/"+eid in nodes:
                link(digest(r["id"],eid),r["id"],"CITES","evidence/"+eid,"source",{})
    for key,(kind,label) in review["nodes"].items():
        if key not in nodes:
            node(key,kind,label,review.get("processes",{}).get(key,{}))
    for key,r in review.get("pending_records",{}).items():
        node(key,r["kind"],r["label"],r)
    for r in experiment["relationships"]:
        k="base/"+r["id"]
        if "REL_"+digest(paper,r["source"],r["type"],r["target"])[:24] in review.get("superseded",{}):
            continue
        link(k,r["source"],r["type"],r["target"],r.get("verification","algorithmic"),r)
    originals={(r["source"],r["type"],r["target"]):"base/"+r["id"] for r in experiment["relationships"]}
    for key,r in review["edges"].items():
        triple=(r["source"],r["relationship"],r["target"])
        if triple not in originals:
            link(key,*triple,"source_supported",r)
    for key,r in review.get("pending_links",{}).items():
        if r["source"] not in nodes:
            span=re.fullmatch(r"(.+):(\d+)-(\d+):value",r["source"])
            if span:
                eid,start,end=span.groups()
                text=experiment["evidence"].get(eid,{}).get("sentence","")
                if 0<=int(start)<int(end)<=len(text):
                    node(r["source"],"value",text[int(start):int(end)],dict(evidence_id=eid,start=int(start),end=int(end)))
        link(key,r["source"],r["relationship"],r["target"],"pending",r)
    for bucket in ("reviews","passage_audits","superseded"):
        entries = review.get("passage_audit_history") if bucket=="passage_audits" else None
        for key,r in (entries or review.get(bucket,{})).items():
            items=r["findings"] if bucket=="passage_audits" else [r]
            for i,item in enumerate(items):
                rid=f"{bucket}/{key}/{i}"
                node(rid,"ReviewFinding",item.get("explanation",key) if isinstance(item,dict) else key,item)
                link("audit/"+rid,"@paper","HAS_FINDING",rid,"review",{})
                if isinstance(item,dict):
                    for field in ("source","target"):
                        if item.get(field) in nodes:
                            link(rid+field,rid,"ABOUT_"+field.upper(),item[field],"review",{})
            if bucket=="passage_audits":
                node("audit/"+key,"AuditPacket",key,r)
    return dict(paper_id=paper,nodes=list(nodes.values()),edges=list(edges.values()),format="synthgraph.full-paper.v1")


def publish(driver, package, database="neo4j"):
    if package.get("format")!="synthgraph.full-paper.v1" or not any(n["id"]=="@paper" for n in package["nodes"]):
        raise ValueError("Full paper package required")
    pid=package["paper_id"]
    generation=digest(package)
    groups=defaultdict(list)
    ids={n["id"] for n in package["nodes"]}
    for e in package["edges"]:
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*",e["type"]) or not {e["source"],e["target"]}<=ids:
            raise ValueError("Invalid edge")
        groups[e["type"]].append(e)
    def write(tx):
        def run(q,**args):tx.run(q,p=pid,g=generation,**args).consume()
        run("MERGE (p:SGPaper {paper:$p,id:'@paper'}) SET p.generation=$g")
        run("UNWIND $rows AS row MERGE (n:SGPaper {paper:$p,id:row.id}) SET n += row,n.generation=$g",rows=[n for n in package["nodes"] if n["kind"]!="ChemicalElement"])
        run("UNWIND $rows AS row MERGE (n:SGElement {iri:row.iri}) SET n += row",rows=[n for n in package["nodes"] if n["kind"]=="ChemicalElement"])
        for typ,rows in groups.items():
            endpoint="(b:SGElement {iri:row.target})" if typ=="HAS_ELEMENT" else "(b:SGPaper {paper:$p,id:row.target})"
            run("UNWIND $rows AS row MATCH (a:SGPaper {paper:$p,id:row.source}),"+endpoint+" "
                f"MERGE (a)-[r:{typ} {{id:row.id}}]->(b) SET r.paper=$p,r.generation=$g,r.status=row.status,r.data=row.data,r.coefficient=row.coefficient",rows=rows)
        run("MATCH (:SGPaper {paper:$p})-[r]->() WHERE r.paper=$p AND r.generation<>$g DELETE r")
        run("MATCH (n:SGPaper {paper:$p}) WHERE n.generation<>$g AND NOT (n)--() DELETE n")
    with driver.session(database=database) as session:
        session.run("CREATE CONSTRAINT sg_paper_identity IF NOT EXISTS FOR (n:SGPaper) REQUIRE (n.paper,n.id) IS UNIQUE").consume()
        session.run("CREATE CONSTRAINT sg_element_iri IF NOT EXISTS FOR (n:SGElement) REQUIRE n.iri IS UNIQUE").consume()
        session.execute_write(write)
