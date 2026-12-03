"""Compact process inputs and formula-derived ontology element links."""
from collections import defaultdict
from decimal import Decimal
import json
from xml.etree import ElementTree as ET
from .paper_inspection import digest
from .scientific_formula import parse_formula

COMPACT_QUERY = """MATCH p=(a:SGPaper)-[r:HAS_INPUT|HAS_ELEMENT]->(b)
WHERE a.paper = $paper RETURN p"""


def expand(package, owl):
    rdf = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
    elements = {}
    for el in ET.parse(owl).getroot():
        iri=el.get(rdf+"about","")
        if "/chemistry/element/Z" not in iri:
            continue
        symbol=el.findtext("{*}elementSymbol")
        if symbol:
            elements[symbol]=(iri,el.findtext("{http://www.w3.org/2000/01/rdf-schema#}label"))
    if not elements:
        raise ValueError("Ontology contains no symbol-indexed element classes")
    nodes={n["id"]:n for n in package["nodes"]}
    edges={e["id"]:e for e in package["edges"]}
    refs=defaultdict(list)
    existing={(e["source"],e["target"]) for e in edges.values() if e["type"]=="HAS_INPUT"}
    for e in package["edges"]:
        if e["type"]=="REFERS_TO_MATERIAL":
            refs[e["source"]].append(e)
    inputs=defaultdict(list)
    for e in package["edges"]:
        if e["type"]=="HAS_INGREDIENT":
            for ref in refs[e["target"]]:
                inputs[e["source"],ref["target"]].append([e["id"],ref["id"]])
    for (source,target),paths in inputs.items():
        if (source,target) not in existing and source!=target:
            key=digest(package["paper_id"],source,"HAS_INPUT",target)
            edges[key]=dict(id=key,source=source,target=target,type="HAS_INPUT",status="derived",
                            data=json.dumps({"ingredient_paths":paths}))
    def count(terms,scale,totals):
        for term in terms:
            factor=scale*Decimal(term["coefficient"])
            if term["kind"]=="group":
                count(term["members"],factor,totals)
            else:
                totals[term["symbol"]]+=factor
    for n in package["nodes"]:
        if n["kind"]!="MaterialIdentity":
            continue
        record=json.loads(n["data"])
        attrs=record.get("data",{}).get("native_attributes",{})
        formula=attrs.get("formula") or n["label"]
        comp=parse_formula(formula)
        if not comp or comp["symbolic"] or not set(comp["elements"])<=elements.keys():
            continue
        totals=defaultdict(Decimal)
        for terms in comp["terms"]:
            count(terms,Decimal(1),totals)
        for symbol,q in totals.items():
            iri,label=elements[symbol]
            nodes[iri]=dict(id=iri,kind="ChemicalElement",label=symbol,iri=iri,element_name=label)
            key=digest(package["paper_id"],n["id"],"HAS_ELEMENT",iri)
            edges[key]=dict(id=key,source=n["id"],target=iri,type="HAS_ELEMENT",status="formula_derived",
                coefficient=int(q) if q==int(q) else float(q),
                data=json.dumps(dict(formula=formula,evidence_ids=record.get("evidence_ids",[]))))
    return dict(package,nodes=list(nodes.values()),edges=list(edges.values()))
