"""Source-aware scientific text parsing, terminology, and quantity candidates.

This module makes no LLM calls and never rewrites source quotations. Inferred
axes, acronyms, and units remain candidates until independently checked.
"""
from __future__ import annotations

from .numeric_value import DECIMAL, POWER, NUMBER, SPELLED_OR_NUMBER, magnitude
from .unit_parser import UNIT, unit_metadata

import hashlib
import re
from collections import defaultdict

# Protect common journal abbreviations, initials, figure/equation references,
# Latin abbreviations, and scientific notation during sentence boundary detection.
_PROTECTED = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Prof|Dr|Mr|Ms|vs|et al|e\.g|i\.e|"
    r"Sci|Mater|Phys|Chem|Comput|Nat|Commun|Appl|Rev|Lett|Proc|J|Adv|Npj|"
    r"Inc|Ltd|No|Vol|Co)\.$", re.I)
_ABBREVIATION = re.compile(r"(?:\b[A-Z]\.){1,5}$")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[\"'\(\[A-Z0-9αβγΔ𝛥])")
_QUANTITY = re.compile(
    rf"(?<!\w)[±~≈<>]?\s*(?:{SPELLED_OR_NUMBER})(?:\s*\(\s*\d+\s*\))?\s*(?P<unit>{UNIT})")
_PRESSURE_POWER = re.compile(r"(?<!\w)\d+\s*[-−]\s*\d+\s*Torr\b", re.I)
_SIMPLE_VALUE = re.compile(r"(?<!\w)(?:α|L\s*[_φϕ]|Lφ|Lϕ|R\s*wp|R\s*p|a|b|c)\s*=\s*[-+]?\d+(?:\.\d+)?(?:\s*\(\d+\))?",re.I)
_ACRONYM_DEF = re.compile(r"(?P<expanded>[A-Za-z][\w-]*(?:\s+[A-Za-z][\w-]*){0,7})\s*\((?P<short>[A-Z][A-Z0-9-]{1,8})\)")
_ACRONYM_LEAD = re.compile(r"\b(?P<short>[A-Z]{2,8})\s*\((?P<expanded>[A-Za-z][A-Za-z -]{5,75})\)")
_STOP_ACRONYMS = {"NI", "IN", "SI", "TI", "FM", "MC", "FC", "WL", "MR"}  # context needed, not globally forced


def split_source(text: str, kind: str = "text", role: str = "") -> list[tuple[int,int,str]]:
    """Retain bibliography/figure/table/formula as a single source object.

    Outputs exact Python character offsets into the provided source string.
    This is a conservative boundary detector, not a grammar-proof segmenter.
    """
    if not text or not text.strip():
        return []
    if kind in {"reference", "list_item", "formula", "equation", "figure", "table", "caption", "code"} or role == "references":
        a=len(text)-len(text.lstrip()); b=len(text.rstrip())
        return [(a,b,text[a:b])] if b>a else []
    positions=[0]
    for m in _SENTENCE_BREAK.finditer(text):
        prefix=text[positions[-1]:m.start()].rstrip()
        last=prefix.split()[-1] if prefix.split() else ""
        numeric_unit_ending=bool(re.search(r"\d+(?:\.\d+)?\s*(?:K|T|h|s)\.$",prefix))
        if _PROTECTED.search(prefix) or ((_ABBREVIATION.search(prefix) or re.fullmatch(r"(?:[A-Z]\.)+",last)) and not numeric_unit_ending):
            continue
        # Citation strings like (K. Kumar ...) and chained initials should not split.
        tail=prefix[-35:]
        if not numeric_unit_ending and re.search(r"\b(?:[A-Z]\.\s*){1,4}$", tail):
            continue
        positions.append(m.end())
    positions.append(len(text))
    spans=[]
    for a,b in zip(positions,positions[1:]):
        frag=text[a:b]; l=len(frag)-len(frag.lstrip()); r=len(frag.rstrip())
        if r>l: spans.append((a+l,a+r,text[a+l:a+r]))
    return spans


_REFERENCE_ID = re.compile(
    r"\b(?:(?i:fig(?:ure)?s?)\.?\s+(?:S?\d+[a-z]?(?:\s*[,–-]\s*(?:S?\d+)?[a-z])?))"
    r"|\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*-\d+[A-Z]\b")

# Try repeated-unit and trailing-unit expressions before the scalar grammar.
_JOIN = r"(?P<join>\s+(?:to|and)\s+|\s*[–—]\s*|\s+-\s+|(?<!\s)-)"
_PAIR_START = rf"(?<![\w.^{{])(?P<first>{NUMBER})"
_LEFT_UNIT = UNIT.replace(r"|[-−]\d", "")
_REPEATED_PAIR = re.compile(_PAIR_START + rf"\s*(?P<unit>{_LEFT_UNIT})" + _JOIN +
                            rf"(?P<last>{NUMBER})\s*(?P=unit)(?!\w)")
_SHARED_PAIR = re.compile(_PAIR_START + _JOIN + rf"(?P<last>{NUMBER})\s*(?P<unit>{UNIT})")
_NON_QUANTITY = re.compile(
    r"\bApreo\s+\d+[A-Z]\b|\b\dd(?=\s*(?:[-,]|electrons?\b|orbitals?\b|flat bands?\b|bands?\b))"
    r"|\borbital\s+\dd\b", re.I)
_K_CITATION = re.compile(r"(?<=K)\^\{\d{2,3}\}(?=\s*(?:[.,;)]|$))")


_MULTIPLIER = rf"\s*[×x]\s*10\s*(?P<power>{POWER}|[+−-]\d+)"
_UNCERTAIN = re.compile(rf"(?<![\w.])(?P<center>{DECIMAL})(?:\s*±\s*(?P<error>\d+(?:\.\d+)?)|"
                        rf"\((?P<digits>\d+)\))(?:{_MULTIPLIER})?\s*(?P<unit>{UNIT})")
_SCALED = re.compile(rf"(?<![\w.])(?P<center>{DECIMAL}){_MULTIPLIER}\s*(?P<unit>{UNIT})")


def explicit_value(match):
    groups = match.groupdict()
    power = (groups.get("power") or "0").translate(str.maketrans("⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹−", "+-0123456789-")).strip("^{} ")
    center = groups["center"].replace("−", "-")
    result = {"value": magnitude(center + "e" + power), "unit": groups["unit"], **unit_metadata(groups["unit"])}
    if groups.get("digits"):
        decimals = len(center.partition(".")[2])
        result["uncertainty"] = magnitude(groups["digits"] + "e" + str(int(power) - decimals))
    elif groups.get("error"):
        result["uncertainty"] = magnitude(groups["error"] + "e" + power)
    return result


def paired_value(match):
    return {"values": [magnitude(match["first"]), magnitude(match["last"])],
            "relation": "listed" if match["join"].strip() == "and" else "range",
            "unit": match["unit"], **unit_metadata(match["unit"])}


def quantities(sentence: str) -> list[dict]:
    excluded = [m.span() for m in _REFERENCE_ID.finditer(sentence)]
    excluded.extend(m.span() for m in _NON_QUANTITY.finditer(sentence))
    # Mask the citation in scanner input only. Source quotes and offsets stay exact.
    scan = _K_CITATION.sub(lambda m: " " * len(m[0]), sentence)
    found=[]; seen=set()
    for pattern, interpret in ((_UNCERTAIN, explicit_value), (_SCALED, explicit_value),
                               (_REPEATED_PAIR, paired_value), (_SHARED_PAIR, paired_value)):
        for m in pattern.finditer(scan):
            if any(a < m.end() and m.start() < b for a,b in excluded):
                continue
            excluded.append(m.span())
            found.append({**interpret(m), "text": sentence[m.start():m.end()],
                          "span_start": m.start(), "span_end": m.end(), "kind": "quantity",
                          "quantity_kind": "scientific_quantity", "normalization_status": "raw_unverified"})

    for rx,kind in ((_PRESSURE_POWER,"scientific_notation_pressure"),(_QUANTITY,"quantity"),(_SIMPLE_VALUE,"parameter_assignment")):
        for m in rx.finditer(scan):
            if any(a < m.end() and m.start() < b for a,b in excluded):
                continue
            raw=m.group(0).strip(); key=(m.start(),m.end())
            if key in seen or (kind=="quantity" and any(m.start()>=a and m.end()<=b for a,b in seen)): continue
            seen.add(key)
            # Source form stays unchanged: '10 -5 Torr' is pressure, never '-5 T'.
            category=("pressure" if re.search(r"Torr|\bPa\b", raw, re.I) else
                      "magnetic_field" if re.search(r"(?:\bT\b|Tesla|\bOe\b)",raw,re.I) else
                      "temperature_ramp_rate" if re.search(r"(?:°C\s*/\s*h|K\s*/\s*h)",raw) else
                      "temperature" if re.search(r"(?:°C|\bK\b)",raw) else
                      "time_or_rate" if re.search(r"(?:\bh\b|hours?|days?|°C/h|K/h)",raw,re.I) else
                      "scientific_quantity")
            metadata = {"unit": m["unit"], **unit_metadata(m["unit"])} if kind == "quantity" else {}
            if metadata.get("unit_iri") in {"urn:synthgraph:unit:" + name for name in ("Hour", "Day", "Minute", "Second", "Week")}:
                category = "time_or_rate"
            found.append({**metadata, "text":raw,"span_start":m.end()-len(raw),"span_end":m.end(),
                          "kind":kind,"quantity_kind":category,"normalization_status":"raw_unverified"})
    return sorted(found,key=lambda x:x["span_start"])


def local_acronyms(evidence: list[dict]) -> list[dict]:
    """Extract abbreviation evidence from definitions, do not hallucinate expansions."""
    entries={}
    for e in evidence:
        sentence=e.get("sentence", "")
        if e.get("source_kind") in {"reference","list_item"} or e.get("section_role")=="references":
            continue
        for rx in (_ACRONYM_DEF,_ACRONYM_LEAD):
            for m in rx.finditer(sentence):
                short=m.group("short").upper(); expansion=m.group("expanded").strip()
                if len(short)<2 or len(expansion)<5:continue
                # Avoid greedy word capture from the full preceding clause using acronym initial letters.
                parts=re.findall(r"[A-Za-z]+",expansion)
                # Search a suffix matching acronym's letters, tolerating fillers.
                chosen=None
                for n in range(1,min(len(parts),len(short)+4)+1):
                    tail=parts[-n:]
                    initials="".join(x[0].upper() for x in tail if x.lower() not in {"of","the","and","in","for","on"})
                    if initials==short:
                        chosen=" ".join(tail);break
                if chosen is None:
                    # Common materials-science expansions may encode internal letters
                    # (MR=magnetoresistance) or omit fillers (WAL=weak antilocalization).
                    fragment=expansion.lower()
                    recognized={"MR":r"magneto[ -]?resistan\w*", "WAL":r"weak\s+anti[ -]?locali\w*",
                                "RRR":r"residual\s+resistivity\s+ratio",
                                "TSS":r"topological\s+surface\s+states?",
                                "HLN":r"hikami[ -]larkin[ -]nagaoka"}
                    rule=recognized.get(short)
                    if rule and (hit:=re.search(rule,fragment)):
                        chosen=expansion[hit.start():hit.end()]
                    else:
                        if rx is _ACRONYM_DEF: continue
                        chosen=expansion
                # Collapse orthographic variants of the same term into a single definition.
                canonical=re.sub(r"[\s-]+", " ", chosen.lower())
                canonical=canonical.replace("anti localization", "antilocalization")
                key=(short,canonical)
                entries.setdefault(key,{"acronym":short,"expansion":chosen,"definition_evidence_ids":[],
                                        "status":"document_defined_unreviewed"})["definition_evidence_ids"].append(e["id"])
    result=list(entries.values())
    for item in result:
        item["definition_evidence_ids"]=list(dict.fromkeys(item["definition_evidence_ids"]))
        item["mentions"]= [e["id"] for e in evidence if
                           e.get("source_kind") not in {"reference","list_item"} and
                           re.search(r"(?<!\w)"+re.escape(item["acronym"])+r"(?!\w)",e.get("sentence",""))]
    return sorted(result,key=lambda x:(x["acronym"],x["expansion"]))


def safe_context(term: str, group: str, sentence: str) -> dict:
    """Reject lexical homonyms before accepting OWL surface matches."""
    t=term.strip().lower(); s=sentence.lower()
    if t=="potential" and re.search(r"\bpotential\s+(?:for\s+)?applications?\b",s):
        return {"allowed":False,"reason":"potential applications is not electric potential"}
    if t=="transport" and group=="process" and re.search(r"(?:electrical|magneto|charge|electron)\s*[- ]?transport",s):
        return {"allowed":False,"reason":"electrical transport is a response/domain, not a transport process"}
    if t=="growth" and group=="property" and re.search(r"\b(?:crystal|film|sample)\s+growth\b",s):
        return {"allowed":False,"reason":"growth describes a synthesis process"}
    if t in {"mr","rrr","wal","tss","hln"}:
        return {"allowed":True,"reason":"technical acronym: use document-local expansion to resolve"}
    return {"allowed":True,"reason":"no deterministic homonym conflict"}


def evidence_blocks(evidence: list[dict]) -> list[dict]:
    """Group source-provenance-consistent evidence for hierarchical review."""
    groups=defaultdict(list)
    for e in evidence:
        # A paragraph is the default block; table, figure, and bibliographic items remain separate.
        groups[(e.get("section_id"),e.get("paragraph_id"))].append(e)
    blocks=[]
    for (sec,pid),items in groups.items():
        if not items:continue
        roles=sorted({r for e in items for r in e.get("scientific_roles",[])})
        blocks.append({"id":"EB_"+pid,"section_id":sec,"section_role":items[0].get("section_role"),
                       "paragraph_id":pid,"source_kind":items[0].get("source_kind"),
                       "evidence_ids":[e["id"] for e in items],"page":items[0].get("page"),
                       "scientific_roles":roles,"review_status":"pending"})
    return blocks
