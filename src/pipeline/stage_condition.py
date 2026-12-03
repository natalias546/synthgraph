"""Map explicit process clauses and apparatus settings to a paper-scoped graph."""
import json
import re
from .paper_inspection import digest

# Accept Docling's degree glyph on either side of C; retain the original match.
DEG = r"(?:\^\{[°◦o]\}|[°◦])"
CELSIUS = rf"(?:{DEG}\s*C|C\s*{DEG}|°C)"
TEMP = rf"(?P<value>-?\d+(?:\.\d+)?)\s*(?P<unit>{CELSIUS}|K)\b"
# A closing brace after C is also a valid unit boundary.
TEMP = TEMP.removesuffix(r"\b") + r"(?![A-Za-z])"
TEMP_RE = re.compile(TEMP)
RATE = re.compile(TEMP+r"\s*/\s*(?P<time>hours?|hrs?|h|min(?:utes?)?|s)\b",re.I)
TIME = re.compile(r"\bfor\s+(\d+(?:\.\d+)?)\s*(hours?|h|minutes?|min|seconds?|s)\b",re.I)
ACTION = re.compile(r"\b(heated|chilled|cooled|sustained|homogeni[sz]ed|held|dwelled)\b",re.I)
COMPONENT = re.compile(r"\b(?P<owner>(?:hot|cold) (?:end|zone)|(?:water |gas )?flask)\b"
                       r"(?:\s+that)?(?:\s+(?:was|is))?(?:\s+(?:kept|held|maintained))?\s+at\s+"+TEMP,re.I)


def map_stages(package, evidence):
    """Augment a full snapshot using ordered, selected primary evidence rows."""
    nodes={n["id"]:n for n in package["nodes"]}
    edges={e["id"]:e for e in package["edges"]}
    paper=package["paper_id"]

    def node(kind,label,eid,start,role,**props):
        key="stage-map/"+digest(paper,kind,eid,start,role)[:24]
        data=dict(evidence_id=eid,offset=start,role=role,**props)
        nodes[key]=dict(id=key,kind=kind,label=label,data=json.dumps(data,ensure_ascii=False),**data)
        return key

    def link(source,relation,target,eid):
        key=digest(paper,source,relation,target)
        edges[key]=dict(id=key,source=source,type=relation,target=target,status="algorithmic",
                        data=json.dumps(dict(evidence_id=eid,mapper="stage-condition.v1")))

    def condition(owner,eid,start,quote,role,value,unit):
        key=node("Condition",quote,eid,start,role,value=value,unit=unit)
        link(owner,"HAS_CONDITION",key,eid)
        link(key,"CITES","evidence/"+eid,eid)

    last=None
    previous_id=None
    last_target=None
    for row in evidence:
        eid,text=row["id"],row["sentence"]
        paragraph,_,number=eid.rpartition(":s")
        adjacent=number.isdigit() and previous_id==paragraph+":s"+str(int(number)-1)
        if not adjacent or not re.search(r"\b(?:subsequently|then|thereafter|afterwards)\b",text[:70],re.I):
            last=last_target=None
        previous_id=eid
        components=list(COMPONENT.finditer(text))
        actions=[m for m in ACTION.finditer(text) if not any(c.start()<=m.start()<c.end() for c in components)]
        if not components and not actions:
            continue
        if "evidence/"+eid not in nodes:
            nodes["evidence/"+eid]=dict(id="evidence/"+eid,kind="EvidencePassage",label=text,data=json.dumps(row,ensure_ascii=False))
        for c in components:
            owner=node("ApparatusComponent",c["owner"],eid,c.start(),"apparatus")
            link("@paper","DESCRIBES_COMPONENT",owner,eid)
            condition(owner,eid,c.start("value"),text[c.start("value"):c.end()],"component_temperature",
                      float(c["value"]),"K" if c["unit"]=="K" else "°C")
        for i,m in enumerate(actions):
            stop=actions[i+1].start() if i+1<len(actions) else len(text)
            stop=min([stop]+[c.start() for c in components if c.start()>m.start()])
            clause=text[m.end():stop]
            next_temp=TEMP_RE.search(clause)
            rate=RATE.search(clause)
            duration=TIME.search(clause)
            ambient=re.search(r"room temperature",clause,re.I)
            if not (next_temp or duration or ambient):
                continue
            verb=m[0].lower()
            stage=("heating" if verb=="heated" else "natural cooling" if verb=="cooled" and
                   re.search(r"naturally\s+$",text[:m.start()],re.I) else "cooling" if verb in ("cooled","chilled")
                   else "homogenization" if verb.startswith("homogen") else "hold")
            owner=node("ProcessRun",stage,eid,m.start(),"experimental_stage",clause=text[m.start():stop])
            link("@paper","HAS_PROCESS",owner,eid)
            link(owner,"CITES","evidence/"+eid,eid)
            prefix=text[actions[i-1].end() if i else 0:m.start()]
            sequential=re.search(r"\b(?:then|subsequently|thereafter|afterwards)\b",prefix,re.I)
            same_target=stage=="hold" and "at this temperature" in clause.lower()
            if last and (sequential or same_target):
                link(last,"PRECEDES",owner,eid)
            target=None
            if next_temp and not (rate and rate.start()==next_temp.start()) and re.search(r"(?:\bto|\bat)\s*$",clause[:next_temp.start()],re.I):
                target=(next_temp[0],float(next_temp["value"]),"K" if next_temp["unit"]=="K" else "°C")
                condition(owner,eid,m.end()+next_temp.start(),*target[:1],"target_temperature",*target[1:])
            elif ambient and re.search(r"\bto\s*$",clause[:ambient.start()],re.I):
                condition(owner,eid,m.end()+ambient.start(),ambient[0],"target_temperature","room temperature","qualitative")
            elif same_target and last_target:
                condition(owner,eid,m.end()+clause.lower().index("at this temperature"),"at this temperature",
                          "hold_temperature",last_target[1],last_target[2])
                target=last_target
            if rate and stage in ("heating","cooling","natural cooling"):
                unit="K" if rate["unit"]=="K" else "°C"
                time=rate["time"].lower()
                condition(owner,eid,m.end()+rate.start(),rate[0],"ramp_rate",float(rate["value"]),
                          unit+"/"+("h" if time.startswith("h") else "min" if time.startswith("min") else "s"))
            if duration:
                condition(owner,eid,m.end()+duration.start(1),clause[duration.start(1):duration.end()],
                          "duration",float(duration[1]),duration[2])
            last,last_target=owner,target
    return dict(package,nodes=list(nodes.values()),edges=list(edges.values()))
