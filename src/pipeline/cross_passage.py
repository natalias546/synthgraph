"""Find transport values repeated across passages, without assuming they're the same thing."""
import re
from .scientific_context import quantities
from .organization.organizer import value_from_quote

SAMPLE = re.compile(r"\b(?:sample|specimen|device|film)\s+([A-Z](?:\d+)?|\d+)\b")
QUALITATIVE = re.compile(r"\b(?:room|base)[ -]temperature\b", re.I)


def enrich(body, paper):
    evidence = body["evidence"]
    candidates = {c["id"]: c for c in body["candidates"]}
    references = {}
    for group in body["questions"]:
        for question in group:
            v = candidates[question["value_id"]]
            anchor = v["evidence_id"]
            original = evidence[anchor]
            units = {q["unit_iri"] for q in quantities(v["quote"]) if q.get("unit_iri")}
            labels = set(SAMPLE.findall(original))
            materials = {node[1] for node in paper["nodes"].values() if node[0]=="MaterialIdentity"}
            def names(text):
                return {name for name in materials if re.search(r"(?<!\w)"+re.escape(name)+r"(?!\w)",text)}
            found = []
            for eid,text in paper["evidence"].items():
                if eid==anchor or eid in paper["context_only"]:
                    continue
                if not re.search(r"conductivity|\bAHC\b" if question["property"]=="conductivity" else "resistivity",text,re.I):
                    continue
                if not any(q.get("unit_iri") in units and value_from_quote(q["text"]).get("value")==v["value"] for q in quantities(text)):
                    continue
                other = set(SAMPLE.findall(text))
                conflict = bool(labels and other and labels.isdisjoint(other) or
                                names(original) and names(text) and names(original).isdisjoint(names(text)))
                ranked = (conflict, not bool(re.search(r"\d\s*K\b|base temperature|room temperature",text,re.I)), eid)
                found.append((ranked,eid,text,conflict))
            refs = []
            for _,eid,text,conflict in sorted(found)[:4]:
                evidence[eid]=text
                refs.append(dict(evidence_id=eid,conflicting_specimen=conflict))
            references[v["id"]]=refs
            for eid in [anchor]+[r["evidence_id"] for r in refs if not r["conflicting_specimen"]]:
                text=evidence[eid]
                spans=[(q["span_start"],q["span_end"]) for q in quantities(text) if q.get("quantity_kind")=="temperature"]
                spans += [m.span() for m in QUALITATIVE.finditer(text)]
                for start,end in spans:
                    key=f"{eid}:{start}-{end}:temperature"
                    candidates.setdefault(key,dict(id=key,kind="temperature",evidence_id=eid,start=start,end=end,quote=text[start:end]))
    body["retrieved"]=references
    body["candidates"]=list(candidates.values())
