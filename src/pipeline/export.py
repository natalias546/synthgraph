"""Stage 7 — Export: nodes/relationships JSONL (APOC JSON-lines format, like feder-graph/),
RDF Turtle, review queue and ontology-gap report. Loading into Neo4j: src/load_graph.py.

Every node and edge keeps provenance: paper_id, status, confidence and the evidence
quotes (paragraph, page, quote, anchor result). Nothing is marked verified.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from ..ontology_loader import OTHER, Profile
from .resolve import global_material_id

INCLUDE_STATUSES = ("auto_accepted",)


def _ev(it: dict) -> str:
    """Evidence as readable text: 'p.3: "quote" | p.5: "quote"' (Neo4j can't store nested records)."""
    return " | ".join(f'p.{a.get("page", "?")}: "{a.get("quote", "")}"' for a in it.get("evidence_anchors", []))


def _named(label: str | None, value: str | None, limit: int = 60) -> str | None:
    """A short readable node name such as 'lattice parameter a = 5.375(1) Å'.
    Long names are cut at `limit` characters; the full text stays in the node's other fields."""
    name = f"{label} = {value}" if label and value else label or value
    return name if not name or len(name) <= limit else name[:limit - 1].rstrip() + "…"


def _readable(records: list | None) -> list[str]:
    """Conditions/settings as plain text, e.g. ['temperature = 50 K'], instead of a JSON string."""
    return [_named(r.get("name") or r.get("symbol"), r.get("value_text"), limit=200) or "" for r in records or []
            if isinstance(r, dict)]


class GraphBuilder:
    def __init__(self, profile: Profile, include_statuses=INCLUDE_STATUSES):
        self.profile = profile
        self.include = set(include_statuses)
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self._edge_index: dict[tuple, dict] = {}
        self._add_ontology()

    # -- primitives ------------------------------------------------------------
    def node(self, nid: str, label: str, **props):
        n = self.nodes.setdefault(nid, {"id": nid, "label": label})
        for k, v in props.items():
            if v is not None and v != [] and k not in n:
                n[k] = v
        return n

    def edge(self, src: str, typ: str, dst: str, **props):
        """Add an edge once per (source, type, target, paper); a repeat only adds its evidence."""
        if src not in self.nodes or dst not in self.nodes:
            return
        key = (src, typ.upper(), dst, props.get("paper_id"))
        old = self._edge_index.get(key)
        if old is not None:
            ev = props.get("evidence")
            if ev and ev not in (old.get("evidence") or ""):
                old["evidence"] = " | ".join(x for x in (old.get("evidence"), ev) if x)
            return
        rel = self.profile.relations.get(typ.lower())
        e = {"source": src, "type": typ.upper(), "target": dst,
             "ontology_property": rel.ontology_iri if rel else None, **props}
        self._edge_index[key] = e
        self.edges.append(e)

    def _add_ontology(self):
        o = self.profile.ontology
        for c in o.classes.values():
            self.node(c.iri, "OntologyClass", name=c.label, definition=c.definition)
        for c in o.classes.values():
            for p in c.parents:
                if p in self.nodes:
                    self.edge(c.iri, "SUBCLASS_OF", p)

    def _class_edge(self, nid, group, label, proposed=None):
        iri = self.profile.iri_for(group, label)
        if iri:
            self.edge(nid, "INSTANCE_OF", iri)
        elif label == OTHER:
            self.nodes[nid]["proposed_class"] = proposed

    def _add_mp_link(self, gid: str, paper_id: str, link: dict, db_version: str | None):
        """Materials Project data hangs off the Material node as COMPUTED reference data.

        CORRESPONDS_TO is drawn only for an unambiguous link; otherwise the candidates are listed on
        the Material node for review. MP entries are never merged into samples or measurements."""
        m = self.nodes[gid]
        if link.get("reduced_formula"):
            m.setdefault("reduced_formula", link["reduced_formula"])
        statuses = set(m.get("mp_link_status", [])) | {link["status"]}
        m["mp_link_status"] = sorted(statuses)
        if link["status"] != "linked":
            cands = sorted(set(m.get("mp_candidates", [])) | {c["material_id"] for c in link.get("candidates", [])})
            if cands:
                m["mp_candidates"] = cands
            return
        entry = next(c for c in link["candidates"] if c["material_id"] == link["mp_id"])
        nid = "MP:" + entry["material_id"]
        self.node(nid, "MPEntry", name=entry["material_id"], mp_id=entry["material_id"],
                  formula=entry.get("formula"), space_group=entry.get("space_group_symbol"),
                  space_group_number=entry.get("space_group_number"), crystal_system=entry.get("crystal_system"),
                  energy_above_hull_ev=entry.get("energy_above_hull_ev"), is_stable=entry.get("is_stable"),
                  theoretical=entry.get("theoretical"), band_gap_ev=entry.get("band_gap_ev"),
                  icsd_ids=entry.get("icsd_ids"), url=entry.get("url"), db_version=db_version,
                  source="Materials Project", data_origin="computed")
        self.edge(gid, "CORRESPONDS_TO", nid, paper_id=paper_id, match_basis=link.get("match_basis"),
                  paper_space_groups=link.get("paper_space_groups") or None, db_version=db_version,
                  status="automatic_unverified")

    # -- one paper --------------------------------------------------------------
    def add_paper(self, paper_id: str, meta: dict, resolved: dict, links: dict | None = None):
        self.node(paper_id, "Paper", name=meta.get("title") or meta.get("pdf"), title=meta.get("title"),
                  pdf=meta.get("pdf"), sha256=meta.get("sha256"))
        items = [it for it in resolved["items"] if it["status"] in self.include]
        local = {}  # local ID -> graph node ID
        mp_links = {r["local_id"]: r for r in (links or {}).get("links", [])}

        def base(it):
            d = it["data"]
            return {"paper_id": paper_id, "local_id": d.get("id"), "status": it["status"],
                    "confidence": d.get("confidence"), "evidence": _ev(it),
                    "mapping_status": it.get('mapping_status', it['status']),
                    "verified": False}

        for it in items:
            d = it["data"]
            if it["kind"] == "material":
                link = mp_links.get(d.get("id"))
                # A checked formula merges spelling variants across papers (Se3Bi2 = Bi2Se3).
                key_formula = (link or {}).get("reduced_formula") or d.get("formula")
                gid = global_material_id(self.profile, d["ontology_class"], d["name"], key_formula)
                self.node(gid, "Material", name=d["name"], formula=d.get("formula"),
                          ontology_class=d["ontology_class"])
                self.nodes[gid].setdefault("aliases", [])
                self.nodes[gid]["aliases"] = sorted(set(self.nodes[gid]["aliases"]) | set(d.get("aliases", [])) | {d["name"]})
                self._class_edge(gid, "material", d["ontology_class"], d.get("proposed_class_label"))
                if link:
                    self._add_mp_link(gid, paper_id, link, (links or {}).get("db_version"))
                local[d["id"]] = gid
                self.edge(gid, "MENTIONED_IN", paper_id, **base(it))
            elif it["kind"] == "sample":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Sample", name=d["name_in_paper"], description=d["description"],
                          aliases=d.get("aliases"), is_simulated_only=d.get("is_simulated_only"),
                          ontology_class=d["ontology_class"], **base(it))
                self._class_edge(nid, "sample", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "process_step":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "ProcessStep", name=d["name_in_text"], step_order=d.get("step_order"),
                          equipment=d.get("equipment"), polarity=d.get("polarity"),
                          ontology_class=d["ontology_class"], **base(it))
                self._class_edge(nid, "process", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "measurement":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Measurement", name=_named(d["property_name_in_text"], d.get("value_text")),
                          property=d["property_class"], technique=d["technique_class"],
                          property_in_text=d["property_name_in_text"], technique_in_text=d["technique_name_in_text"],
                          value=d.get("value"), value_max=d.get("value_max"), value_text=d.get("value_text"),
                          unit=d.get("unit"), value_si=d.get("value_si"), unit_si=d.get("unit_si"),
                          uncertainty=d.get("uncertainty_text"), data_origin=d.get("data_origin"),
                          attributed_reference=d.get('attributed_reference'),
                          cited_reference_ids=d.get('cited_reference_ids'),
                          polarity=d.get("polarity"), source_location=d.get("source_location"),
                          conditions=_readable(d.get("conditions")), settings=_readable(d.get("settings")),
                          instrument=d.get("instrument"), merged_ids=it.get("merged_ids"),
                          proposed_property=d.get("proposed_property_label"),
                          proposed_technique=d.get("proposed_technique_label"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
                if d.get('data_origin') == 'cited_from_other_work':
                    # A citation mention is NOT a verified prior-publication fact.
                    for ref in d.get('cited_reference_ids', []):
                        ref_label=str(ref).strip()
                        if not re.fullmatch(r'\d+[a-z]?',ref_label,re.I):
                            continue
                        cid=f"{paper_id}::citation::{ref_label}"
                        self.node(cid,'BibliographicCitation',name=ref_label,
                                  paper_id=paper_id,verified_source=False,
                                  attribution_status='cited_by_current_paper_unverified')
                        self.edge(nid,'ATTRIBUTED_TO_CITATION',cid,
                                  status='source_citation_unverified',paper_id=paper_id)
            elif it["kind"] == "application":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Application", name=d["name"], ontology_class=d["ontology_class"],
                          application_status=d.get("application_status"), aliases=d.get("aliases"), **base(it))
                self._class_edge(nid, "application", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "unresolved_term":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "UnresolvedTerm", name=d["raw_term"],
                          proposed_parent_iri=d.get("proposed_parent_iri"),
                          possible_definition=d.get("possible_definition"),
                          review_reason=d.get("reason_unresolved"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "comparison":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Comparison",
                          name=_named(d.get("property_name"), " ".join(x for x in (d.get("trend"), d.get("target_value_text")) if x)),
                          property_in_text=d.get("property_name"),
                          baseline_value_text=d.get("baseline_value_text"),
                          target_value_text=d.get("target_value_text"), conditions=_readable(d.get("conditions")),
                          trend=d.get("trend"), causal_status=d.get("causal_status"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "entity":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Entity", name=d["name"], aliases=d.get("aliases"),
                          ontology_class=d["ontology_class"],
                          entity_group=d.get("entity_group"), **base(it))
                # v11 scientific context groups (phenomenon, mechanism, software,
                # phase, etc.) must retain their actual OWL type on export.
                g = d.get("entity_group") or "other"
                if g not in self.profile.groups or not self.profile.iri_for(g, d["ontology_class"]):
                    g = "application" if self.profile.iri_for("application", d["ontology_class"]) else "other"
                self._class_edge(nid, g, d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)

        # parameters (need their parent step to exist)
        for it in items:
            if it["kind"] == "parameter" and it.get("parent_id") in local:
                d = it["data"]
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Parameter", name=_named(d["name_in_text"], d.get("value_text")),
                          name_in_text=d["name_in_text"], attribute=d["attribute_class"],
                          value=d.get("value"), value_max=d.get("value_max"), value_text=d.get("value_text"),
                          unit=d.get("unit"), value_si=d.get("value_si"), unit_si=d.get("unit_si"), **base(it))
                self._class_edge(nid, "process_attribute", d["attribute_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(local[it["parent_id"]], "HAS_PARAMETER", nid, paper_id=paper_id)

        # structural edges from passes 1-2
        sample_materials = {it["data"]["id"]: set(it["data"].get("material_ids", []))
                            for it in items if it["kind"] == "sample"}
        for it in items:
            d, k = it["data"], it["kind"]
            me = local.get(d.get("id"))
            if me is None:
                continue
            prov = {"paper_id": paper_id, "status": it["status"], "evidence": _ev(it)}
            if k == "sample":
                for mid in d.get("material_ids", []):
                    if mid in local:
                        self.edge(me, "COMPOSED_OF", local[mid], **prov)
            elif k == "process_step":
                for x in d.get("input_ids", []) + d.get("precursor_material_ids", []):
                    if x in local:
                        self.edge(me, "HAS_INPUT", local[x], **prov)
                for x in d.get("output_sample_ids", []):
                    if x in local:
                        self.edge(me, "HAS_OUTPUT", local[x], **prov)
                if d.get("follows_step_id") in local:
                    self.edge(local[d["follows_step_id"]], "PRECEDES", me, **prov)
            elif k == "application":
                for field, edge_type in (("material_ids", "INTENDED_FOR"), ("sample_ids", "INTENDED_FOR")):
                    for x in d.get(field, []):
                        if x in local:
                            self.edge(local[x], edge_type, me, **prov)
            elif k == "comparison":
                for field, edge_type in (("subject_id", "COMPARISON_SUBJECT"),
                                         ("comparator_id", "COMPARISON_COMPARATOR")):
                    if d.get(field) in local:
                        self.edge(me, edge_type, local[d[field]], **prov)
            elif k == "measurement":
                for x in d.get("sample_ids", []):
                    if x in local:
                        self.edge(me, "MEASURED_ON", local[x], **prov)
                # A direct link to the material only when no measured sample already gives it
                # (Measurement -MEASURED_ON-> Sample -COMPOSED_OF-> Material).
                via_sample = set().union(*(sample_materials.get(s, set()) for s in d.get("sample_ids", [])
                                           if s in local)) if d.get("sample_ids") else set()
                for x in d.get("material_ids", []):
                    if x in local and x not in via_sample:
                        self.edge(me, "OF_MATERIAL", local[x], **prov)
                t = self.profile.iri_for("technique", d["technique_class"])
                p = self.profile.iri_for("property", d["property_class"])
                if t:
                    self.edge(me, "USES_TECHNIQUE", t, paper_id=paper_id)
                if p:
                    self.edge(me, "MEASURES", p, paper_id=paper_id)

        # pass-3 relations
        for it in items:
            if it["kind"] != "relation":
                continue
            d = it["data"]
            s = local.get(d["subject_id"])
            o = local.get(d["object_id"])
            if d["object_id"].startswith("PROP:"):
                o = self.profile.iri_for("property", d["object_id"][5:])
            if s and o:
                self.edge(s, d["predicate"], o, paper_id=paper_id, status=it["status"], confidence=d.get("confidence"),
                          trend=d.get("trend"), scope=d.get("scope"), polarity=d.get("polarity"),
                          support_type=d.get("support_type"), evidence=_ev(it), verified=False)

    # -- writers ------------------------------------------------------------------
    def prune_unused_classes(self):
        """Keep only ontology classes that are used (plus their ancestors), for a lighter graph."""
        used = {e["target"] for e in self.edges if e["type"] in ("INSTANCE_OF", "USES_TECHNIQUE", "MEASURES")}
        used |= {e["target"] for e in self.edges if self.nodes.get(e["target"], {}).get("label") == "OntologyClass"}
        keep = set(used)
        for c in list(used):
            keep |= self.profile.ontology.ancestors(c)
        self.nodes = {k: v for k, v in self.nodes.items() if v["label"] != "OntologyClass" or k in keep}
        self.edges = [e for e in self.edges if e["source"] in self.nodes and e["target"] in self.nodes]

    def write(self, out_dir: Path) -> dict:
        """Write nodes.jsonl and relationships.jsonl in Neo4j APOC JSON-lines export format.

        Node record:  {"type": "node", "id": <kg_key>, "labels": [...], "properties": {...}}
        Rel record:   {"type": "relationship", "id": "...", "label": TYPE, "start": {"id": ...},
                       "end": {"id": ...}, "properties": {...}}
        Every node carries the KGNode label and a unique kg_key property.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def props(d, drop=()):
            out = {}
            for k, v in d.items():
                if k in drop or v is None:
                    continue
                if isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            return out

        with open(out_dir / "nodes.jsonl", "w", encoding="utf-8") as f:
            for n in self.nodes.values():
                p = props(n, drop=("label",))
                p["kg_key"] = n["id"]
                rec = {"type": "node", "id": n["id"], "labels": ["KGNode", n["label"]], "properties": p}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(out_dir / "relationships.jsonl", "w", encoding="utf-8") as f:
            for e in self.edges:
                # Stable id from the edge itself, so reloading updates edges instead of duplicating them.
                eid = hashlib.sha1("|".join(str(e.get(k)) for k in ("source", "type", "target", "paper_id"))
                                   .encode("utf-8")).hexdigest()[:20]
                rec = {"type": "relationship", "id": eid, "label": e["type"],
                       "start": {"id": e["source"], "labels": ["KGNode", self.nodes[e["source"]]["label"]]},
                       "end": {"id": e["target"], "labels": ["KGNode", self.nodes[e["target"]]["label"]]},
                       "properties": props(e, drop=("source", "target", "type"))}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"nodes": len(self.nodes), "relationships": len(self.edges), "dir": str(out_dir)}

    def write_turtle(self, path: Path, base="http://example.org/matsci-kg/"):
        """RDF export typed by your ontology's class IRIs (importable with Neo4j neosemantics too)."""
        import rdflib
        from rdflib import Literal, Namespace, URIRef
        from rdflib.namespace import RDF, RDFS, XSD
        KG = Namespace(base)
        g = rdflib.Graph()
        g.bind("kg", KG)

        def ref(nid):
            return URIRef(nid) if nid.startswith("http") else KG[nid.replace("::", "/").replace(" ", "_")]

        for n in self.nodes.values():
            if n["label"] == "OntologyClass":
                continue
            s = ref(n["id"])
            g.add((s, RDF.type, KG[n["label"]]))
            if n.get("name"):
                g.add((s, RDFS.label, Literal(n["name"])))
            for k in ("value", "value_max", "value_si"):
                if isinstance(n.get(k), (int, float)):
                    g.add((s, KG[k], Literal(n[k], datatype=XSD.double)))
            for k in ("value_text", "unit", "unit_si", "data_origin", "status", "paper_id", "evidence", "proposed_class", "property_in_text", "name", "application_status", "causal_status", "baseline_value_text", "target_value_text", "proposed_parent_iri", "review_reason"):
                if n.get(k):
                    g.add((s, KG[k], Literal(n[k])))
            for k in ("mp_id", "formula", "reduced_formula", "space_group", "crystal_system", "db_version", "source"):
                if n.get(k):
                    g.add((s, KG[k], Literal(n[k])))
            for k in ("energy_above_hull_ev", "band_gap_ev"):
                if isinstance(n.get(k), (int, float)):
                    g.add((s, KG[k], Literal(n[k], datatype=XSD.double)))
            if n["label"] == "MPEntry" and n.get("url"):
                g.add((s, RDFS.seeAlso, URIRef(n["url"])))
        for e in self.edges:
            s, o = ref(e["source"]), ref(e["target"])
            if e["type"] == "INSTANCE_OF":
                g.add((s, RDF.type, o))
            elif e["type"] == "SUBCLASS_OF":
                continue
            else:
                p = URIRef(e["ontology_property"]) if e.get("ontology_property") else KG[e["type"].lower()]
                g.add((s, p, o))
                # Keep edge-level source evidence and review status in RDF, not
                # just the JSONL export. Standard RDF reification is queryable by n10s.
                if any(e.get(k) is not None for k in ("evidence", "status", "paper_id", "confidence")):
                    import hashlib
                    sig = json.dumps({"s": e["source"], "p": str(p), "o": e["target"],
                                      "paper": e.get("paper_id"), "evidence": e.get("evidence")},
                                     sort_keys=True, ensure_ascii=False)
                    assertion = KG["assertion/" + hashlib.sha256(sig.encode()).hexdigest()[:24]]
                    g.add((assertion, RDF.type, RDF.Statement))
                    g.add((assertion, RDF.subject, s))
                    g.add((assertion, RDF.predicate, p))
                    g.add((assertion, RDF.object, o))
                    for key in ("paper_id", "status", "evidence", "polarity", "support_type", "scope", "trend"):
                        if e.get(key) is not None:
                            g.add((assertion, KG[key], Literal(str(e[key]))))
                    if isinstance(e.get("confidence"), (float, int)):
                        g.add((assertion, KG.confidence, Literal(float(e["confidence"]), datatype=XSD.double)))
        g.serialize(path, format="turtle")
        return len(g)


def write_review_queue(resolved_by_paper: dict, path: Path, links: dict | None = None):
    rows = []
    for pid, res in (links or {}).items():
        for r in res.get("links", []):
            if not r.get("requires_review"):
                continue
            cands = ", ".join(f"{c['material_id']} ({c['space_group_symbol']})" for c in r.get("candidates", [])[:6])
            rows.append({
                "paper_id": pid, "kind": "mp_link", "id": r["local_id"], "status": r["status"],
                "summary": f"{r.get('name')} [{r.get('reduced_formula') or r.get('formula')}]"
                           + (f" -> candidates: {cands}" if cands else ""),
                "issues": r.get("reason") or "", "confidence": None,
                "page": None, "quote": None, "anchor": None,
                "reviewer_decision": "", "reviewer_comment": "",
            })
    for pid, res in resolved_by_paper.items():
        for it in res["items"]:
            if it["status"] == "auto_accepted":
                continue
            d = it["data"]
            ev = it["evidence_anchors"][0] if it["evidence_anchors"] else {}
            if it["kind"] == "measurement":
                summary = f"{d.get('property_class')} = {d.get('value_text')} ({d.get('technique_class')}) on {d.get('sample_ids')}"
            elif it["kind"] == "relation":
                summary = f"{d.get('subject_id')} {d.get('predicate')} {d.get('object_id')} [{d.get('trend')}]"
            elif it["kind"] == "parameter":
                summary = f"{it.get('parent_id')}: {d.get('attribute_class')} = {d.get('value_text')}"
            else:
                summary = f"{d.get('name') or d.get('name_in_paper') or d.get('name_in_text')} [{d.get('ontology_class')}]"
            rows.append({
                "paper_id": pid, "kind": it["kind"], "id": it["id"], "status": it["status"],
                "summary": summary,
                "issues": "; ".join(it["issues"] + it["notes"]), "confidence": d.get("confidence"),
                "page": ev.get("page"), "quote": ev.get("quote"), "anchor": ev.get("anchor"),
                "reviewer_decision": "", "reviewer_comment": "",
            })
        for rejected in res.get("rejected_candidates", []):
            rows.append({
                "paper_id": pid, "kind": "rejected_candidate", "id": "", "status": "rejected",
                "summary": f"{rejected.get('subject_id')} {rejected.get('predicate')} {rejected.get('object_id')}",
                "issues": rejected.get("reason", ""), "confidence": None,
                "page": None, "quote": None, "anchor": None,
                "reviewer_decision": "", "reviewer_comment": "",
            })
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["paper_id"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_ontology_gaps(resolved_by_paper: dict, path: Path):
    from collections import defaultdict
    agg = defaultdict(lambda: {"count": 0, "papers": set(), "examples": set()})
    for pid, res in resolved_by_paper.items():
        for gap in res["ontology_gaps"]:
            key = (gap["group"], (gap.get("proposed_label") or "(none given)").strip().lower())
            agg[key]["count"] += 1
            agg[key]["papers"].add(pid)
            if gap.get("text"):
                agg[key]["examples"].add(gap["text"])
    rows = [{"group": g, "proposed_class": lab, "count": v["count"], "papers": len(v["papers"]),
             "examples_in_text": "; ".join(sorted(v["examples"])[:5])} for (g, lab), v in agg.items()]
    rows.sort(key=lambda r: (-r["count"], r["group"]))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["group", "proposed_class", "count", "papers", "examples_in_text"])
        w.writeheader()
        w.writerows(rows)
    return rows
