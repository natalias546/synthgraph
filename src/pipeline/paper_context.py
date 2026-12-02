"""Build evidence-scoped review packets and enrich a single Profile A paper object."""
import hashlib
import json
import re
from collections import defaultdict

from .organization.material_history import material_history
from .organization.organizer import validate


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(raw).hexdigest()


def norm(text):
    return re.sub(r"[\W_]+", "", text.casefold())


def unique(rows):
    return rows[0] if len(rows) == 1 else None


def attach_context(model, structure, selection):
    """Use reviewed primary evidence for targets and eligible context for supporting roles."""
    primary = {e["id"] for e in selection["extract"]}
    allowed = primary | {e["id"] for e in selection["context_only"]}
    rows = {e["id"]: e for e in structure["semantic_evidence"] if e["id"] in allowed}
    by_para = defaultdict(list)
    for e in rows.values():
        by_para[e["paragraph_id"]].append(e)
    nodes = {r["id"]: r for r in model["records"]}
    refs = defaultdict(list)
    for ref in structure.get("document_references", []):
        if ref["evidence_id"] in allowed:
            refs[ref["evidence_id"]].append(ref)
    cited = {r["id"]: r for r in structure.get("bibliographic_entries", [])}
    packets, schedules, results = [], [], []
    events = [r["data"]["event"] for r in nodes.values() if r["data"].get("event")]

    def connect(a, kind, b, ids):
        ids = sorted(set(ids))
        key = fingerprint([a, kind, b, ids])[:20]
        model["relationships"].append(dict(id="CTX_"+key, source=a, type=kind, target=b,
            evidence_ids=ids, verification="source_linked", data={}))
        for eid in ids:
            e = rows[eid]
            model["evidence"].setdefault(eid, {k: e.get(k) for k in ("id","sentence","paragraph_id","page")})

    def source_record(kind, label, eid):
        key = "CTX_" + fingerprint([model["paper_id"],kind,eid,label])[:20]
        if key not in nodes:
            node = dict(id=key,type=kind,label=label,evidence_ids=[eid],data={},
                        verification="source_linked",completeness="partial")
            nodes[key] = node
            model["records"].append(node)
        return key

    def packet(question, targets, roles, missing, binding=None):
        included = {k: set(v) for k, v in roles.items()}
        for eid in list(included):
            for ref in refs[eid]:
                if ref["kind"] not in ("figure", "table"):
                    continue
                number = re.match(r"\d+", ref["target_label"])
                if not number:
                    continue
                for asset in structure.get(ref["kind"]+"s", []):
                    if re.fullmatch(r"(?:fig(?:ure)?\.?|table)\s*"+number.group()+r"[a-z]?", asset["label"], re.I):
                        for row in by_para[asset["paragraph_id"]]:
                            included.setdefault(row["id"], set()).add("referenced_"+ref["kind"])
        # Resolve explicit acronym uses to a preceding local definition.
        original = set(included)
        terms = set(re.findall(r"\b[A-Z]{2,6}\b"," ".join(rows[k]["sentence"] for k in original)))
        for term in sorted(terms):
            uses = [k for k in original if re.search(r"\b"+term+r"\b",rows[k]["sentence"])]
            prior = []
            for k,e in rows.items():
                if k in uses:
                    break
                if "("+term+")" in e["sentence"]:
                    prior.append(k)
            if len(prior)==1:
                included.setdefault(prior[0],set()).add("defines_alias")
        sources = [dict(id=eid, paragraph_id=e["paragraph_id"], page=e.get("page"),
                        roles=sorted(included[eid]), text=e["sentence"])
                   for eid,e in rows.items() if eid in included]
        candidates = {node_id: {"type":nodes[node_id]["type"],"label":nodes[node_id]["label"]}
                      for node_id in targets if node_id in nodes}
        for node in nodes.values():
            if node["type"] in ("MaterialRun","MaterialIdentity") and included.keys() & set(node["evidence_ids"]):
                candidates[node["id"]] = {"type":node["type"],"label":node["label"]}
        payload = dict(candidate_records=candidates, paper_id=model["paper_id"], question=question, target_ids=targets,
                       unresolved=missing, evidence=sources,
                       instruction="Return proposed links between supplied IDs with exact supporting quotes. Abstain if ambiguous.")
        for eid in included:
            e = rows[eid]
            model["evidence"].setdefault(eid,{k:e.get(k) for k in ("id","page","paragraph_id","sentence")})
        if binding:
            payload["measurement_binding"] = binding
        key = fingerprint(payload)
        packets.append(dict(packet_id=key, disposition="review_candidate" if missing else "resolved_locally",
                            input_bytes=len(json.dumps(payload, ensure_ascii=False).encode()), payload=payload))
        return key

    # A source event can describe several physical steps. Preserve each distinct run ID.
    families = defaultdict(list)
    for e in events:
        if e["event_type"] == "Heating" and e.get("step_index") and e.get("parent_event_id"):
            families[e["parent_event_id"]].append(e)
    covered = set()
    for parent, steps in families.items():
        roles = defaultdict(set)
        steps.sort(key=lambda e:e["step_index"])
        children = {s["id"] for s in steps}
        targets = [parent] + [s["id"] for s in steps]
        schedule = []
        missing = []
        for step in steps:
            eid = step["trigger"]["evidence_id"]
            roles[eid].add("paired_heating_conditions")
            for participant in step["participants"]:
                prev = (participant.get("antecedent") or {}).get("evidence_id")
                if prev in rows:
                    roles[prev].add("candidate_specimen")
            by_kind = {c["kind"]:c["span"]["quote"] for c in step["conditions"]}
            row = dict(step=step["step_index"], process_id=step["id"], heat_to=by_kind.get("temperature"),
                       hold=by_kind.get("duration"), cool_to=None, cooling_rate=None, finish=None, evidence_ids=[eid])
            if not row["heat_to"] or not row["hold"]:
                missing.append("unpaired temperature or hold")
            schedule.append(row)
        # Scope a shared cooling clause to explicitly named stages in this list.
        for e in events:
            eid = e["trigger"]["evidence_id"]
            text = rows[eid]["sentence"]
            if e["event_type"] not in ("Cooling", "Quenching"):
                continue
            targets_for_event = [r for r in schedule if r["process_id"] == e.get("parent_event_id")]
            if not targets_for_event and parent in e.get("preceding_event_ids", []):
                scope = re.search(r"\bfirst\s+(two|three|four|\d+)\s+(?:steps|stages)\b", text, re.I)
                if scope:
                    count = {"two":2,"three":3,"four":4}.get(scope[1].lower()) or int(scope[1])
                    if count <= len(schedule):
                        targets_for_event = schedule[:count]
            if not targets_for_event:
                continue
            targets.append(e["id"])
            roles[eid].add("cooling_scope" if e["event_type"]=="Cooling" else "finish")
            values = {c["kind"]:c["span"]["quote"] for c in e["conditions"]}
            for row in targets_for_event:
                if eid not in row["evidence_ids"]:
                    row["evidence_ids"].append(eid)
                if e["event_type"] == "Cooling":
                    row["cooling_rate"] = values.get("temperature_ramp_rate")
                    row["cool_to"] = values.get("temperature")
                    if not row["cool_to"] and re.search(r"cool(?:ed|ing) to room temperature",text,re.I):
                        row["cool_to"] = "room temperature"
                    row["cooling_process_id"] = e["id"]
                    connect(row["process_id"],"HAS_COOLING_PHASE",e["id"],row["evidence_ids"])
                else:
                    phrase = re.search(r"\b(?:air|water|oil)[ -]quench(?:ed|ing)?\b",text,re.I)
                    row["finish"] = phrase[0] if phrase else e["trigger"]["quote"]
                    row["finish_process_id"] = e["id"]
                    connect(row["process_id"],"HAS_FINISHING_PHASE",e["id"],row["evidence_ids"])
        paragraph = by_para[steps[0]["trigger"]["paragraph_id"]]
        first_eid = steps[0]["trigger"]["evidence_id"]
        position = next(i for i,e in enumerate(paragraph) if e["id"]==first_eid)
        intro = paragraph[position-1] if position else None
        if intro and re.search(r"\b(?:steps|stages)\b",intro["sentence"],re.I):
            roles[intro["id"]].add("schedule_introduction")
        before = [e for e in events if e["event_type"]=="Heat treatment" and
                  e["trigger"]["paragraph_id"]==steps[0]["trigger"]["paragraph_id"] and
                  intro and e["trigger"]["evidence_id"]==intro["id"]]
        if len(before)==1:
            roles[before[0]["trigger"]["evidence_id"]].add("schedule_introduction")
            targets.append(before[0]["id"])
        covered.update(targets)
        key = packet("Which conditions and finishing operations apply to each numbered heating step?",
                     targets, roles, missing)
        schedules.append(dict(parent_id=parent, packet_id=key, steps=schedule))

    for run in list(nodes.values()):
        if run["type"] != "MeasurementRun":
            continue
        target = rows[run["evidence_ids"][0]]
        prop = run["label"].removeprefix("Measurement of ")
        roles = defaultdict(set)
        roles[target["id"]].add("reported_measurement")
        methods = [e for e in rows.values() if e["section_role"]=="methods" and
                   norm(prop) in norm(e["sentence"]) and "method" in e.get("scientific_roles",[])]
        method = unique(methods)
        for e in methods:
            roles[e["id"]].add("candidate_method")
        specimens = []
        derivations = []
        for e in by_para[target["paragraph_id"]]:
            text = e["sentence"]
            if e["id"] == target["id"]:
                continue
            if re.search(r"\b(?:plotting|extrapolating|fitting)\b",text,re.I) and any(
                    word in text.lower() for word in prop.lower().split() if len(word)>2):
                roles[e["id"]].add("derivation")
                derivations.append(e)
            elif method and re.search(r"\bsample\b|\bspecimen\b",text,re.I) and any(
                    norm(m[0]) in norm(method["sentence"]) for m in re.finditer(r"\b[A-Z]{2,}(?:[-–][A-Z]{2,})+\b",text)):
                roles[e["id"]].add("specimen_and_method")
                specimens.extend(r for r in nodes.values() if r["type"]=="MaterialRun" and e["id"] in r["evidence_ids"])
            elif e.get("scientific_roles") and norm(prop) in norm(text):
                roles[e["id"]].add("property_context")
        # Follow existing typed edges; reuse the original observation and value.
        def linked(source, kind):
            return [nodes[l["target"]] for l in model["relationships"] if l["source"]==source and l["type"]==kind]
        observations = linked(run["id"], "HAS_OBSERVATION")
        values = [v for obs in observations for v in linked(obs["id"],"HAS_VALUE")]
        possible_specimens = {r["id"]:r for r in specimens}
        material_labels = [r["label"] for r in nodes.values() if r["type"]=="MaterialIdentity"
                           and len(r["label"])>2 and norm(r["label"]) in norm(target["sentence"])]
        if material_labels:
            possible_specimens = {i:r for i,r in possible_specimens.items() if any(
                norm(label) in norm(rows[eid]["sentence"]) for label in material_labels
                for eid in r["evidence_ids"] if eid in roles and "specimen_and_method" in roles[eid])}
        specimen = unique(list(possible_specimens.values()))
        # A named batch in a mixed process/result clause identifies the specimen for both.
        batch = re.search(r"\b(?:crystal|sample|batch)\s+(#[A-Za-z0-9_]+)\s+annealed\b",target["sentence"],re.I)
        if batch and not specimen and "susceptibility" in prop.lower():
            sid = source_record("MaterialRun",batch[1],target["id"])
            specimen = nodes[sid]
            roles[target["id"]].add("named_specimen")
            for event in events:
                if event["event_type"]=="Annealing" and event["trigger"]["evidence_id"]==target["id"]:
                    connect(event["id"],"PROCESSED_SPECIMEN",sid,[target["id"]])
        value = unique(values)
        missing = [label for label,item in (("method",method),("physical specimen",specimen),("reported value",value)) if not item]
        claim = dict(measurement_id=run["id"],property=prop,method_evidence_ids=[e["id"] for e in methods],
                     specimen_id=specimen["id"] if specimen else None, value_id=value["id"] if value else None,
                     evidence_id=target["id"], derivation_references=[])
        if method:
            method_id = source_record("Method", method["sentence"], method["id"])
            connect(run["id"],"USES_METHOD",method_id,[target["id"],method["id"]])
            claim["method_evidence_id"] = method["id"]
            claim["method_description"] = method["sentence"]
        if specimen:
            ids = [eid for eid in roles if "specimen_and_method" in roles[eid] and eid in specimen["evidence_ids"]]
            connect(run["id"],"MEASURED_SPECIMEN",specimen["id"],ids+[target["id"]])
        if value:
            text = target["sentence"]
            match = re.search(r"(?:[~≈]\s*|(?:approximately|about|around|near)\s+)?"+re.escape(value["label"]),text,re.I)
            if match:
                claim["reported_value"] = match[0]
                value["data"]["reported_expression"] = match[0]
        if value and unique(observations):
            observation = observations[0]
            observation["data"]["attribution"] = "this_paper" if "literature_comparison" not in target.get("scientific_roles",[]) else "uncertain"
            observation["data"]["method_evidence_ids"] = [method["id"]] if method else []
            observation["data"]["derivation_evidence_ids"] = [e["id"] for e in derivations]
        for e in derivations:
            derivation = source_record("AnalysisRecord",e["sentence"],e["id"])
            if unique(observations):
                connect(observations[0]["id"],"DERIVED_USING",derivation,[target["id"],e["id"]])
            for ref in refs[e["id"]]:
                if ref["kind"] == "bibliography":
                    citation = source_record("Citation",ref["surface"],e["id"])
                    nodes[citation]["data"]["source_reference"] = ref
                    connect(derivation,"CITES_METHOD",citation,[e["id"]])
                    claim["derivation_references"].append(ref)
        claim["packet_id"] = packet("Which method, specimen and derivation support the reported "+prop+"?",
                                    [run["id"]]+[v["id"] for v in values], roles, missing)
        results.append(claim)

    groups = defaultdict(list)
    for e in events:
        if e["id"] not in covered:
            groups[e["trigger"]["evidence_id"]].append(e)
    for eid, group in groups.items():
        roles = defaultdict(set)
        roles[eid].add("process_description")
        missing = []
        for e in group:
            for p in e["participants"]:
                prev = (p.get("antecedent") or {}).get("evidence_id")
                if prev in rows:
                    roles[prev].add("candidate_antecedent")
            if not e["participants"] or e.get("resolution_status")=="context_candidate":
                missing.append("participant of "+e["id"])
        packet("Which materials participate in these operations, and in which roles?",
               [e["id"] for e in group],roles,missing)

    from .measurement_binding import missing_observation
    for eid,e in rows.items():
        if eid not in primary:
            continue
        binding = missing_observation(e, nodes, results)
        if binding:
            roles = {eid: {"measurement_clause"}}
            para = by_para[e["paragraph_id"]]
            position = para.index(e)
            if position:
                roles[para[position-1]["id"]] = {"preceding_context"}
            packet("Which specimen and temperature belong to each reported measurement?",
                   [], roles, ["missing_observation"], binding)

    # Specimen descriptions remain local entities. Only domain identities, processes
    # and bound properties contribute reusable concepts.
    for r in nodes.values():
        if r["type"] in ("MaterialRun","IngredientRun","Condition","MeasurementRun") or r["label"]=="scientific_quantity":
            r.pop("concept_id",None)
    used = {r["concept_id"] for r in nodes.values() if r.get("concept_id")}
    model["concepts"] = [c for c in model["concepts"] if c["id"] in used]
    model["contextual_results"] = results
    model["packet_ids"] = [p["packet_id"] for p in packets]
    model["thermal_schedules"] = schedules
    citations = [r for eid in rows for r in refs[eid] if r["kind"]=="bibliography"]
    model["literature_references"] = dict(mentions=citations,entries=[
        cited[k] for k in sorted({r.get("bibliography_entry_id") for r in citations if r.get("bibliography_entry_id") in cited})])
    model["material_history"] = material_history(model)
    model["validation"] = validate(model)
    if not model["validation"]["structurally_valid"]:
        raise ValueError(model["validation"]["errors"])
    return packets


def review_plan(packets, *, max_calls=0, budget_usd=0, rates=None, output_tokens=500):
    """Offline preview. Rates are user-supplied USD per million input/output tokens."""
    from .cost import TokenCounter
    from math import ceil, isfinite
    if max_calls < 0 or budget_usd < 0 or output_tokens <= 0:
        raise ValueError("Invalid review limits")
    if rates is not None and (len(rates)!=2 or not all(isfinite(v) and v>0 for v in rates)):
        raise ValueError("Supply positive input and output rates per million tokens")
    count = TokenCounter()
    selected = []
    estimated_total = 0.0
    rows = []
    for packet in packets:
        if packet["disposition"] != "review_candidate":
            continue
        tokens = ceil(count(json.dumps(packet["payload"],ensure_ascii=False))*1.35)+256
        cost = (tokens*rates[0]+output_tokens*rates[1])/1e6 if rates else None
        eligible = (cost is not None and len(selected)<max_calls and estimated_total+cost<=budget_usd)
        if eligible:
            selected.append(packet["packet_id"])
            estimated_total += cost
        rows.append(dict(packet_id=packet["packet_id"], estimated_input_tokens=tokens,
                         max_output_tokens=output_tokens, estimated_usd=cost, selected=eligible))
    return dict(selected=selected, estimated_total_usd=estimated_total, packets=rows)
