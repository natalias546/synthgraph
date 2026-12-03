"""Query functions over the full-paper graph packages (format "synthgraph.full-paper.v1").

This is the graph the master notebook builds: one GEMD-aligned "experiment" per paper, written to
data/extractions/<paper>/organization/neo4j_full_paper.json and optionally published to Neo4j
(SGPaper nodes). PaperGraph reads either source and answers the same questions as the legacy
KnowledgeGraph in src/queries.py, so the chatbot and API work unchanged:

    from src.paper_graph import PaperGraph
    g = PaperGraph.from_files()                 # every organization/neo4j_full_paper.json
    g = PaperGraph.from_neo4j()                 # NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD

Node kinds used: MaterialIdentity (a compound), MaterialRun (a specimen), ProcessRun (+ IngredientRun,
Attribute, Parameter, Condition), MeasurementRun -> PropertyKind, Observation -> Value, Method,
ScientificClaim -> Citation, Evidence/EvidencePassage (verbatim sentences), Concept (ontology
alignment candidates), ChemicalElement. Every node keeps its `verification` and every edge its
`status` (verified, source_linked, candidate, algorithmic, derived, ...): these are automatic
extraction states, not human review.

Where the package has no explicit edge between a measurement or process and a material, the link is
made from the evidence sentence (the sentence names the material) or, failing that, from the paper's
main material; each result says which (`material_basis`) so answers can be honest about it.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "neo4j_full_paper.json"
PACKAGE_FORMAT = "synthgraph.full-paper.v1"
_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
UNREVIEWED = ("Automatic extraction (verification/status fields are algorithmic states such as candidate, "
              "source_linked or verified-against-the-sentence); nothing here has been reviewed by a person.")


def plain(text) -> str:
    """'Ni_{3}In_{2}S_{2}' / 'Ni₃In₂S₂' -> 'Ni3In2S2' so formulas match across spellings."""
    s = unicodedata.normalize("NFKC", str(text or "")).translate(_SUBSCRIPTS)
    s = re.sub(r"[_^]\{([^{}]*)\}", r"\1", s)
    return re.sub(r"_(?=\d)", "", s)


def _norm(text) -> str:
    return re.sub(r"\s+", " ", plain(text)).strip().casefold()


def _mentions(text: str, forms) -> bool:
    t = plain(text)
    return any(re.search(r"(?<![A-Za-z0-9])" + re.escape(f) + r"(?![a-z0-9])", t) for f in forms if f and len(f) > 1)


def _decode(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _value_of(d: dict) -> dict | None:
    """The parsed quantity of a Value/Condition/Attribute/Parameter record, if any."""
    for cand in ((d.get("data") or {}).get("value"), d.get("value")):
        if isinstance(cand, dict) and ("raw" in cand or "value" in cand):
            return cand
    native = ((d.get("data") or {}).get("native_attributes") or {})
    if native.get("value") is not None or native.get("value_text"):
        return {"raw": native.get("value_text") or f"{native.get('value')} {native.get('unit') or ''}".strip(),
                "value": native.get("value"), "unit": native.get("unit")}
    return None


def _short(rec: dict, keys) -> dict:
    """A record cut down for overviews: chosen keys, one evidence quote of at most 300 characters."""
    out = {k: rec[k] for k in keys if rec.get(k) not in (None, "", [])}
    if out.get("evidence"):
        e = out["evidence"][0]
        out["evidence"] = [{**e, "quote": (e.get("quote") or "")[:300]}]
    return out


class PaperGraph:
    """In-memory, read-only view of one or more full-paper packages."""

    def __init__(self, packages: dict[str, dict], project_root: Path = ROOT, source: str = "files"):
        self.project_root = Path(project_root)
        self.source = source
        self.graph_dir = source                      # shown in stats and chat logs
        self.nodes: dict[str, dict] = {}             # key -> {key, id, kind, label, paper_id, data}
        self.by_kind: dict[str, list[str]] = defaultdict(list)
        self.out: dict[str, list[tuple[str, str, str, dict]]] = defaultdict(list)
        self.inc: dict[str, list[tuple[str, str, str, dict]]] = defaultdict(list)
        self.passages: dict[tuple[str, str], dict] = {}
        self.papers: list[str] = sorted(packages)
        for pid, pkg in packages.items():
            for n in pkg.get("nodes", []):
                kind = n.get("kind")
                key = n.get("iri") or n["id"] if kind == "ChemicalElement" else f"{pid}::{n['id']}"
                data = _decode(n.get("data"))
                rec = {"key": key, "id": n["id"], "kind": kind, "label": n.get("label"), "paper_id": pid,
                       "data": data if isinstance(data, dict) else {}}
                if kind == "ChemicalElement":
                    rec.update({"paper_id": None, "iri": n.get("iri"), "element_name": n.get("element_name")})
                    if key in self.nodes:
                        continue
                self.nodes[key] = rec
                self.by_kind[kind].append(key)
                if kind == "EvidencePassage":
                    self.passages[(pid, rec["data"].get("id") or n["id"].split("/", 1)[-1])] = rec["data"]
            for e in pkg.get("edges", []):
                s = f"{pid}::{e['source']}"
                t = f"{pid}::{e['target']}"
                if t not in self.nodes and e["target"] in self.nodes:      # element nodes are global
                    t = e["target"]
                if s not in self.nodes or t not in self.nodes:
                    continue
                d = _decode(e.get("data"))
                self.out[s].append((e["type"], t, e.get("status"), d if isinstance(d, dict) else {}))
                self.inc[t].append((e["type"], s, e.get("status"), d if isinstance(d, dict) else {}))

    # -- loading ------------------------------------------------------------------
    @staticmethod
    def package_paths(project_root: Path = ROOT) -> list[Path]:
        return sorted((Path(project_root) / "data" / "extractions").glob(f"*/organization/{PACKAGE_NAME}"))

    @classmethod
    def from_files(cls, paths: list[Path] | None = None, project_root: Path = ROOT) -> "PaperGraph":
        paths = paths if paths is not None else cls.package_paths(project_root)
        if not paths:
            raise FileNotFoundError(
                f"No {PACKAGE_NAME} under {Path(project_root) / 'data' / 'extractions'}/*/organization/. "
                "Run the master notebook for a paper through its last cell (it writes this file), "
                "or use the Neo4j source.")
        packages = {}
        for p in paths:
            pkg = json.loads(Path(p).read_text(encoding="utf-8"))
            if pkg.get("format") != PACKAGE_FORMAT:
                continue
            packages[pkg["paper_id"]] = pkg
        return cls(packages, project_root, source=f"files: {len(packages)} full-paper package(s)")

    @classmethod
    def from_neo4j(cls, uri: str | None = None, user: str | None = None, password: str | None = None,
                   database: str | None = None, driver=None, project_root: Path = ROOT) -> "PaperGraph":
        """Read every published paper (SGPaper/SGElement nodes) back into packages. Read-only."""
        from .pipeline.config import load_env
        load_env(Path(project_root))
        own = driver is None
        if own:
            from neo4j import GraphDatabase
            uri = uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687")
            auth = (user or os.environ.get("NEO4J_USER", "neo4j"), password or os.environ.get("NEO4J_PASSWORD", ""))
            driver = GraphDatabase.driver(uri, auth=auth)
        database = database or os.environ.get("NEO4J_DATABASE", "neo4j")
        packages: dict[str, dict] = defaultdict(lambda: {"nodes": [], "edges": []})
        try:
            with driver.session(database=database, default_access_mode="READ") as session:
                for r in session.run("MATCH (n:SGPaper) RETURN n.paper AS paper, n.id AS id, n.kind AS kind, "
                                     "n.label AS label, n.data AS data"):
                    packages[r["paper"]]["nodes"].append({"id": r["id"], "kind": r["kind"], "label": r["label"],
                                                          "data": r["data"]})
                elements = [{"id": r["iri"], "iri": r["iri"], "kind": "ChemicalElement", "label": r["label"],
                             "element_name": r["element_name"]}
                            for r in session.run("MATCH (n:SGElement) RETURN n.iri AS iri, n.label AS label, "
                                                 "n.element_name AS element_name")]
                for r in session.run("MATCH (a:SGPaper)-[r]->(b) RETURN a.paper AS paper, a.id AS source, "
                                     "type(r) AS type, coalesce(b.iri, b.id) AS target, r.status AS status, "
                                     "r.data AS data"):
                    packages[r["paper"]]["edges"].append({"source": r["source"], "type": r["type"], "target": r["target"],
                                                          "status": r["status"], "data": r["data"]})
        finally:
            if own:
                driver.close()
        if not packages:
            raise FileNotFoundError("No published papers (SGPaper nodes) in Neo4j. Publish one from the notebook's "
                                    "last cell (PUBLISH_FULL_PAPER = True) or use the file source.")
        for pid, pkg in packages.items():
            pkg["paper_id"] = pid
            pkg["nodes"] += elements
        return cls(dict(packages), project_root, source=f"neo4j: {len(packages)} published paper(s)")

    # -- basic helpers ------------------------------------------------------------
    def _rec(self, key) -> dict:
        return self.nodes[key]

    def _inner(self, key) -> dict:
        return self.nodes[key]["data"].get("data") or {}

    def _native(self, key) -> dict:
        return self._inner(key).get("native_attributes") or {}

    def _nbrs(self, key, types=None, direction="out", kinds=None):
        edges = self.out[key] if direction == "out" else self.inc[key]
        return [(o, st) for t, o, st, _ in edges
                if (types is None or t in types) and (kinds is None or self.nodes[o]["kind"] in kinds)]

    def _evidence_ids(self, key) -> list[str]:
        d = self.nodes[key]["data"]
        ids = list(d.get("evidence_ids") or [])
        ids += [self.nodes[o]["id"].split("/", 1)[-1] for o, _ in self._nbrs(key, ("CITES",), kinds=("EvidencePassage",))]
        return list(dict.fromkeys(ids))

    def evidence(self, key, limit: int = 4) -> list[dict]:
        pid = self.nodes[key]["paper_id"]
        out = []
        for eid in self._evidence_ids(key)[:limit]:
            p = self.passages.get((pid, eid))
            if p:
                out.append({"evidence_id": eid, "page": p.get("page"), "section": p.get("section_role"),
                            "quote": p.get("sentence")})
        return out

    def _sentences(self, key) -> list[str]:
        pid = self.nodes[key]["paper_id"]
        return [p.get("sentence") or "" for eid in self._evidence_ids(key) if (p := self.passages.get((pid, eid)))]

    @cached_property
    def _titles(self) -> dict[str, str]:
        out = {}
        for pid in self.papers:
            st = self._structures.get(pid) or {}
            out[pid] = st.get("title") or pid
        return out

    def fact(self, key, evidence_limit: int = 3) -> dict:
        r = self.nodes[key]
        d = r["data"]
        f = {"id": r["id"], "type": r["kind"], "name": r["label"], "paper_id": r["paper_id"],
             "paper_title": self._titles.get(r["paper_id"]) if r["paper_id"] else None,
             "verification": d.get("verification")}
        v = _value_of(d)
        if v:
            f.update({"value_text": v.get("raw"), "value": v.get("value"), "unit": v.get("unit")})
        ev = self.evidence(key, evidence_limit)
        if ev:
            f["evidence"] = ev
        return {k: v for k, v in f.items() if v not in (None, "", [])}

    # -- materials ----------------------------------------------------------------
    @cached_property
    def _materials(self) -> dict[str, dict]:
        """Material groups across papers, keyed by reduced formula (or normalized name)."""
        from .pipeline.materials_link import normalize_formula
        groups: dict[str, dict] = {}
        for key in self.by_kind["MaterialIdentity"]:
            r = self.nodes[key]
            formula = self._native(key).get("formula") or r["label"]
            n = normalize_formula(plain(formula))
            gid = n["reduced_formula"] if n["status"] == "ok" else "name:" + _norm(r["label"])
            g = groups.setdefault(gid, {"gid": gid, "name": r["label"], "formula": plain(formula),
                                        "reduced_formula": n.get("reduced_formula"), "elements": set(n.get("elements") or []),
                                        "nodes": [], "forms": set()})
            g["nodes"].append(key)
            g["forms"] |= {x for x in (r["label"], plain(formula), n.get("reduced_formula")) if x}
        for g in groups.values():
            for key in g["nodes"]:
                g["elements"] |= {self.nodes[o]["label"] for o, _ in self._nbrs(key, ("HAS_ELEMENT",))}
        return groups

    @cached_property
    def _paper_mentions(self) -> dict[str, Counter]:
        """Per paper: how many evidence sentences name each material group."""
        out = {pid: Counter() for pid in self.papers}
        for (pid, _), p in self.passages.items():
            s = p.get("sentence") or ""
            for gid, g in self._materials.items():
                if any(self.nodes[k]["paper_id"] == pid for k in g["nodes"]) and _mentions(s, g["forms"]):
                    out[pid][gid] += 1
        return out

    def main_material(self, pid) -> str | None:
        """The compound a paper is about: the most-mentioned multi-element material, if clearly ahead."""
        ranked = [(gid, n) for gid, n in self._paper_mentions.get(pid, Counter()).most_common()
                  if len(self._materials[gid]["elements"]) >= 2]
        if not ranked or (len(ranked) > 1 and ranked[1][1] * 2 > ranked[0][1]):
            return None
        return ranked[0][0]

    def resolve_material(self, query: str) -> list[str]:
        from .pipeline.materials_link import normalize_formula
        q = _norm(query)
        reduced = normalize_formula(plain(query)).get("reduced_formula")
        exact = [gid for gid, g in self._materials.items()
                 if (reduced and g["reduced_formula"] == reduced) or q in {_norm(f) for f in g["forms"]}]
        if exact:
            return exact
        return [gid for gid, g in self._materials.items() if len(q) >= 3 and any(q in _norm(f) for f in g["forms"])]

    def _group_papers(self, gid) -> list[str]:
        return sorted({self.nodes[k]["paper_id"] for k in self._materials[gid]["nodes"]})

    def _material_basis(self, key, gid) -> str | None:
        """How a process/measurement record relates to material group gid (None = not related)."""
        g = self._materials[gid]
        pid = self.nodes[key]["paper_id"]
        linked = set(g["nodes"])
        for o, _ in self._nbrs(key, ("HAS_INPUT", "HAS_OUTPUT", "MEASURED_SPECIMEN", "ABOUT")):
            if o in linked or _mentions(self.nodes[o]["label"], g["forms"]) \
                    or any(m in linked for m, _ in self._nbrs(o, ("HAS_COMPOSITION",))):
                return "linked in the graph"
        for ing, _ in self._nbrs(key, ("HAS_INGREDIENT",)):
            if any(o in linked for o, _ in self._nbrs(ing, ("REFERS_TO_MATERIAL",))) or _mentions(self.nodes[ing]["label"], g["forms"]):
                return "linked in the graph"
        if any(_mentions(s, g["forms"]) for s in self._sentences(key)):
            return "named in the evidence sentence"
        if self.main_material(pid) == gid:
            return "paper's main material (the sentence does not name it)"
        return None

    def find_materials(self, query: str | None = None, elements: list[str] | None = None, limit: int = 25) -> dict:
        gids = self.resolve_material(query) if query else list(self._materials)
        if elements:
            want = {e.strip().capitalize() for e in elements if e.strip()}
            gids = [g for g in gids if want <= self._materials[g]["elements"]]
        rows = []
        for gid in gids:
            g = self._materials[gid]
            papers = self._group_papers(gid)
            rows.append({"id": gid, "name": g["name"], "formula": g["formula"], "reduced_formula": g["reduced_formula"],
                         "elements": sorted(g["elements"]),
                         "papers": [{"paper_id": p, "title": self._titles.get(p),
                                     "main_material_of_paper": self.main_material(p) == gid,
                                     "sentences_naming_it": self._paper_mentions[p][gid]} for p in papers]})
        rows.sort(key=lambda r: (-sum(p["sentences_naming_it"] for p in r["papers"]), r["name"] or ""))
        return {"count": len(rows), "materials": rows[:limit], "truncated": len(rows) > limit}

    def _pick_group(self, material):
        gids = self.resolve_material(material)
        if not gids:
            return None, {"found": False, "message": f"No material matching '{material}' in the graph."}
        exact = [g for g in gids if _norm(self._materials[g]["name"]) == _norm(material)
                 or self._materials[g]["reduced_formula"] == material]
        if len(gids) > 1 and not exact:
            return None, {"found": False, "ambiguous": True,
                          "matches": [{"id": g, "name": self._materials[g]["name"]} for g in gids[:15]],
                          "message": "Several materials match; ask again with one of these."}
        return (exact or gids)[0], None

    def material_profile(self, material: str, limit: int = 10, include_mp: bool = True) -> dict:
        """Overview of one material (counts plus the first `limit` items of each kind, shortened). The
        detail tools (synthesis_routes, find_measurements, find_claims) return the full records."""
        gid, err = self._pick_group(material)
        if err:
            return err
        g = self._materials[gid]
        papers = self._group_papers(gid)
        specimens = []
        linked_runs = {o for k in g["nodes"] for o, _ in self._nbrs(k, ("HAS_SPECIMEN",))} | \
                      {k for k in self.by_kind["MaterialRun"] if any(o in g["nodes"] for o, _ in self._nbrs(k, ("HAS_COMPOSITION",)))}
        for key in self.by_kind["MaterialRun"]:
            if key in linked_runs:
                specimens.append(self.fact(key, 1))
            elif self.nodes[key]["paper_id"] in papers:
                comp = self._native(key).get("composition") or {}
                if (isinstance(comp, dict) and _mentions(comp.get("normalized") or comp.get("original") or "", g["forms"])) \
                        or _mentions(self.nodes[key]["label"], g["forms"]) or self.main_material(self.nodes[key]["paper_id"]) == gid:
                    specimens.append(self.fact(key, 1))
        claims = self.find_claims(material=gid, limit=limit)
        synth = self.synthesis_routes(gid, limit=limit)
        meas = self.find_measurements(material=gid, limit=limit)
        unbound = [r for k, r in self._unbound_rows("").items()
                   if r["paper_id"] in papers and self._material_basis(k, gid) is not None]
        concepts = []
        for key in g["nodes"]:
            cid = self.nodes[key]["data"].get("concept_id")
            ck = f"{self.nodes[key]['paper_id']}::concept/{cid}" if cid else None
            if ck in self.nodes:
                for a in (self.nodes[ck]["data"].get("alignments") or [])[:6]:
                    concepts.append({"iri": a.get("iri"), "labels": a.get("labels"), "relation": a.get("relation"),
                                     "purpose": a.get("purpose"), "status": a.get("status")})
        return {"found": True, "material": {"id": gid, "name": g["name"], "formula": g["formula"],
                                            "reduced_formula": g["reduced_formula"], "elements": sorted(g["elements"])},
                "papers": [{"paper_id": p, "title": self._titles.get(p), "main_material_of_paper": self.main_material(p) == gid,
                            "sentences_naming_it": self._paper_mentions[p][gid]} for p in papers],
                "specimens": {"count": len(specimens), "names": dict(Counter(x["name"] for x in specimens).most_common(limit))},
                "synthesis": {"count": synth["count"], "steps": [_short(r, ("name", "material_basis", "conditions", "evidence", "id"))
                                                                  for r in synth["routes"]]},
                "measurements": meas["measurements"],
                "unbound_quantities": [_short(r, ("values", "evidence", "id")) for r in unbound[:limit]],
                "claims": {"count": claims["count"], "first": [_short(c, ("statement", "claim_kind", "author_stance", "hedge_cues", "id"))
                                                               for c in claims["claims"]]},
                "ontology_alignment_candidates": concepts[:6],
                "materials_project": self._mp_link_for(gid, max_candidates=5) if include_mp else None,
                "more": "synthesis_routes, find_measurements and find_claims (with this material) give the full records.",
                "note": UNREVIEWED}

    # -- processes ------------------------------------------------------------------
    def _route(self, key) -> dict:
        step = self.fact(key, 2)
        frame = self._native(key).get("event_frame") or {}
        step.update({"trigger": (frame.get("trigger") or {}).get("quote"), "attribution": frame.get("attribution"),
                     "resolution_status": frame.get("resolution_status")})
        step["ingredients"] = []
        for ing, st in self._nbrs(key, ("HAS_INGREDIENT",)):
            refs = [self.nodes[o]["label"] for o, _ in self._nbrs(ing, ("REFERS_TO_MATERIAL",))]
            step["ingredients"].append({"name": self.nodes[ing]["label"], "role": self.nodes[ing]["data"].get("data", {}).get("role"),
                                        "refers_to": refs, "status": st})
        step["inputs"] = [{"name": self.nodes[o]["label"], "type": self.nodes[o]["kind"], "status": st}
                          for o, st in self._nbrs(key, ("HAS_INPUT",))]
        step["outputs"] = [{"name": self.nodes[o]["label"], "type": self.nodes[o]["kind"], "status": st}
                           for o, st in self._nbrs(key, ("HAS_OUTPUT",))]
        step["conditions"] = []
        for o, st in self._nbrs(key, ("HAS_CONDITION", "HAS_ATTRIBUTE")):
            v = _value_of(self.nodes[o]["data"]) or {}
            step["conditions"].append({"name": self.nodes[o]["label"], "value_text": v.get("raw"), "status": st})
        step["conditions"] = list({(c["name"], c["value_text"]): c for c in step["conditions"]}.values())
        order = {}
        for typ, name in (("PRECEDES", "followed_by"), ("HAS_STEP", "steps"), ("HAS_COOLING_PHASE", "cooling_phase"),
                          ("HAS_FINISHING_PHASE", "finishing_phase")):
            order[name] = [self.nodes[o]["label"] for o, _ in self._nbrs(key, (typ,))]
        order["follows"] = [self.nodes[o]["label"] for o, _ in self._nbrs(key, ("PRECEDES",), "in")]
        step.update({k: v for k, v in order.items() if v})
        return {k: v for k, v in step.items() if v not in (None, "", [])}

    def synthesis_routes(self, material: str | None = None, process: str | None = None, limit: int = 20) -> dict:
        keys = list(self.by_kind["ProcessRun"])
        basis = {}
        if material:
            gid = material if material in self._materials else self._pick_group(material)[0]
            if not gid:
                return {"found": False, "routes": [], "message": f"No material matching '{material}'."}
            for k in keys:
                b = self._material_basis(k, gid)
                if b:
                    basis[k] = b
            keys = list(basis)
        if process:
            q = _norm(process)
            keys = [k for k in keys if q in _norm(self.nodes[k]["label"]) or any(q in _norm(s) for s in self._sentences(k))]
        def section(k):
            ids = self._evidence_ids(k)
            role = (self.passages.get((self.nodes[k]["paper_id"], ids[0])) or {}).get("section_role") if ids else None
            return 0 if role in ("methods", "experimental", "synthesis") else 1
        keys.sort(key=lambda k: (self.nodes[k]["paper_id"], section(k), self._evidence_ids(k)[:1]))
        routes = []
        for k in keys[:limit]:
            r = self._route(k)
            if k in basis:
                r["material_basis"] = basis[k]
            routes.append(r)
        return {"found": bool(keys), "count": len(keys), "routes": routes, "truncated": len(keys) > limit, "note": UNREVIEWED}

    # -- measurements ---------------------------------------------------------------
    def _measurement(self, key) -> dict:
        m = self.fact(key, 2)
        props = [self.nodes[o]["label"] for o, _ in self._nbrs(key, ("MEASURES_PROPERTY",))]
        m["property"] = props[0] if props else re.sub(r"^Measurement of\s+", "", self.nodes[key]["label"] or "")
        values, attribution = [], None
        for obs, _ in self._nbrs(key, ("HAS_OBSERVATION",)):
            attribution = attribution or self.nodes[obs]["data"].get("data", {}).get("attribution")
            for val, st in self._nbrs(obs, ("HAS_VALUE",)):
                v = _value_of(self.nodes[val]["data"]) or {}
                values.append({"value_text": v.get("raw") or self.nodes[val]["label"], "value": v.get("value"),
                               "unit": v.get("unit"), "status": st})
        m["values"] = values
        m["attribution"] = attribution
        m["conditions"] = [{"name": self.nodes[o]["label"], "value_text": (_value_of(self.nodes[o]["data"]) or {}).get("raw")}
                           for o, _ in self._nbrs(key, ("HAS_CONDITION",))]
        m["method"] = [self.nodes[o]["label"] for o, _ in self._nbrs(key, ("USES_METHOD",))]
        m["specimens"] = [self.nodes[o]["label"] for o, _ in self._nbrs(key, ("MEASURED_SPECIMEN",))]
        return {k: v for k, v in m.items() if v not in (None, "", [])}

    def _unbound_rows(self, q: str, paper_id: str | None = None) -> dict[str, dict]:
        """Numbers the pipeline found but could not bind to a property (UnboundAttribute), grouped per
        sentence, for sentences that contain the requested property words."""
        by_sentence: dict[tuple, list[str]] = defaultdict(list)
        for k in self.by_kind["UnboundAttribute"]:
            pid = self.nodes[k]["paper_id"]
            if paper_id and paper_id.casefold() not in pid.casefold():
                continue
            ids = self._evidence_ids(k)
            if ids and q in _norm((self.passages.get((pid, ids[0])) or {}).get("sentence")):
                by_sentence[(pid, ids[0])].append(k)
        out = {}
        for (pid, eid), ks in by_sentence.items():
            values = []
            for k in ks:
                v = _value_of(self.nodes[k]["data"]) or {}
                values.append({"value_text": v.get("raw"), "value": v.get("value"), "unit": v.get("unit"),
                               "quantity_kind": self.nodes[k]["label"]})
            out[ks[0]] = {"id": self.nodes[ks[0]]["id"], "type": "UnboundQuantities", "property": q or None,
                          "paper_id": pid, "paper_title": self._titles.get(pid), "verification": "candidate",
                          "values": values, "evidence": self.evidence(ks[0], 1),
                          "binding": "not bound by the pipeline: the numbers come from a sentence that contains the "
                                     "property words; read the quote to see which number is the property and which "
                                     "are conditions"}
        return out

    def find_measurements(self, property: str | None = None, material: str | None = None,
                          min_value: float | None = None, max_value: float | None = None, unit: str | None = None,
                          data_origin: str | None = None, paper_id: str | None = None, limit: int = 40) -> dict:
        keys = list(self.by_kind["MeasurementRun"])
        if paper_id:
            keys = [k for k in keys if paper_id.casefold() in self.nodes[k]["paper_id"].casefold()]
        rows = {k: self._measurement(k) for k in keys}
        if property:
            q = _norm(property)
            rows = {k: r for k, r in rows.items() if q in _norm(r.get("property")) or q in _norm(self.nodes[k]["label"])}
            rows.update(self._unbound_rows(q, paper_id))
        if material:
            gid = material if material in self._materials else self._pick_group(material)[0]
            if not gid:
                return {"count": 0, "measurements": [], "message": f"No material matching '{material}'."}
            kept = {}
            for k, r in rows.items():
                b = self._material_basis(k, gid)
                if b:
                    kept[k] = {**r, "material": self._materials[gid]["name"], "material_basis": b}
            rows = kept
        if data_origin:
            want = data_origin.casefold()
            rows = {k: r for k, r in rows.items()
                    if (want in ("experimental", "this_paper") and r.get("attribution") == "this_paper")
                    or (want in ("cited", "uncertain") and r.get("attribution") not in (None, "this_paper"))}
        notes = []
        if min_value is not None or max_value is not None:
            from .pipeline.validate import normalize_quantity
            def si(v, u):
                return normalize_quantity(v, u)[:2] if u else (float(v), None)
            lo = si(min_value, unit) if min_value is not None else (None, None)
            hi = si(max_value, unit) if max_value is not None else (None, None)
            ref = lo[1] if lo[0] is not None else hi[1]
            def ok(r):
                for v in r.get("values", []):
                    if v.get("value") is None:
                        continue
                    val, u = si(v["value"], v.get("unit")) if unit else (v["value"], None)
                    if unit and (val is None or _norm(u) != _norm(ref)):
                        continue
                    if (lo[0] is None or val >= lo[0]) and (hi[0] is None or val <= hi[0]):
                        return True
                return False
            before = len(rows)
            rows = {k: r for k, r in rows.items() if ok(r)}
            if before - len(rows):
                notes.append(f"{before - len(rows)} measurement(s) excluded by the value filter or a missing/incompatible value.")
        out = sorted(rows.values(), key=lambda r: (r.get("paper_id") or "", r.get("id")))
        return {"count": len(out), "measurements": out[:limit], "truncated": len(out) > limit, "notes": notes,
                "note": UNREVIEWED}

    def compare_property(self, property: str, materials: list[str] | None = None, limit: int = 60) -> dict:
        groups: dict[str, list] = defaultdict(list)
        targets = materials or [None]
        for mat in targets:
            res = self.find_measurements(property=property, material=mat, limit=10_000)["measurements"]
            for m in res:
                name = m.get("material") or (self._materials[self.main_material(m["paper_id"])]["name"]
                                             if self.main_material(m["paper_id"]) else "(material not identified)")
                groups[name].append({k: m.get(k) for k in ("property", "values", "conditions", "attribution", "paper_id",
                                                           "paper_title", "evidence", "material_basis", "id")})
        return {"property": property, "count": sum(len(v) for v in groups.values()),
                "by_material": {k: v[:limit] for k, v in sorted(groups.items())}, "note": UNREVIEWED}

    # -- claims -----------------------------------------------------------------------
    def find_claims(self, query: str | None = None, material: str | None = None, paper_id: str | None = None,
                    limit: int = 20) -> dict:
        """Author statements (ScientificClaim): stance, polarity, hedging, citations, attribution."""
        keys = list(self.by_kind["ScientificClaim"])
        if paper_id:
            keys = [k for k in keys if paper_id.casefold() in self.nodes[k]["paper_id"].casefold()]
        if material:
            gid = material if material in self._materials else self._pick_group(material)[0]
            if not gid:
                return {"count": 0, "claims": [], "message": f"No material matching '{material}'."}
            forms = self._materials[gid]["forms"]
            keys = [k for k in keys if _mentions(self.nodes[k]["label"], forms)
                    or any(o in self._materials[gid]["nodes"] for o, _ in self._nbrs(k, ("ABOUT",)))]
        scored = []
        words = [w for w in re.findall(r"[a-z0-9]{3,}", _norm(query))] if query else []
        for k in keys:
            text = _norm(self.nodes[k]["label"])
            score = sum(w in text for w in words)
            if words and score < max(1, (len(words) + 1) // 2):
                continue
            scored.append((score, k))
        scored.sort(key=lambda x: (-x[0], self.nodes[x[1]]["paper_id"]))
        rows = []
        for _, k in scored[:limit]:
            native = self._native(k)
            rows.append({k2: v for k2, v in {
                "id": self.nodes[k]["id"], "paper_id": self.nodes[k]["paper_id"],
                "paper_title": self._titles.get(self.nodes[k]["paper_id"]), "statement": self.nodes[k]["label"],
                "claim_kind": native.get("claim_kind"), "author_stance": native.get("author_stance"),
                "polarity": native.get("polarity"), "hedge_cues": native.get("hedge_cues"),
                "attribution": native.get("attribution"),
                "citations": [self.nodes[o]["label"] for o, _ in self._nbrs(k, ("CITES",), kinds=("Citation",))],
                "about": [self.nodes[o]["label"] for o, _ in self._nbrs(k, ("ABOUT",))],
                "evidence": self.evidence(k, 1), "verification": self.nodes[k]["data"].get("verification"),
            }.items() if v not in (None, "", [])})
        return {"count": len(scored), "claims": rows, "truncated": len(scored) > limit,
                "note": "Author-attributed statements, not established facts. " + UNREVIEWED}

    # -- papers -----------------------------------------------------------------------
    def list_papers(self) -> dict:
        rows = []
        for pid in self.papers:
            counts = Counter(self.nodes[k]["kind"] for k in self.nodes if self.nodes[k]["paper_id"] == pid)
            main = self.main_material(pid)
            rows.append({"paper_id": pid, "title": self._titles.get(pid),
                         "main_material": self._materials[main]["name"] if main else None,
                         "counts": {k: counts[k] for k in ("MaterialIdentity", "MaterialRun", "ProcessRun", "MeasurementRun",
                                                           "Observation", "ScientificClaim", "Citation") if counts[k]}})
        return {"count": len(rows), "papers": rows}

    def paper_summary(self, paper_id: str, limit: int = 20) -> dict:
        pids = [p for p in self.papers if paper_id == p or paper_id.casefold() in p.casefold()]
        if len(pids) != 1:
            return {"found": False, "matches": pids[:20], "message": "Give one paper ID (or a unique part, e.g. QM012)."}
        pid = pids[0]
        main = self.main_material(pid)
        mats = [{"id": gid, "name": g["name"], "formula": g["formula"], "sentences_naming_it": self._paper_mentions[pid][gid]}
                for gid, g in self._materials.items() if pid in self._group_papers(gid)]
        mats.sort(key=lambda m: -m["sentences_naming_it"])
        procs = [_short(self._route(k), ("name", "conditions", "evidence", "id"))
                 for k in self.by_kind["ProcessRun"] if self.nodes[k]["paper_id"] == pid]
        meas = [self._measurement(k) for k in self.by_kind["MeasurementRun"] if self.nodes[k]["paper_id"] == pid]
        return {"found": True, "paper_id": pid, "title": self._titles.get(pid),
                "main_material": self._materials[main]["name"] if main else None,
                "materials": mats[:limit], "n_processes": len(procs), "processes": procs[:limit], "measurements": meas[:limit],
                "n_claims": sum(1 for k in self.by_kind["ScientificClaim"] if self.nodes[k]["paper_id"] == pid),
                "note": UNREVIEWED}

    # -- paper text ---------------------------------------------------------------------
    @cached_property
    def _structures(self) -> dict[str, dict]:
        out = {}
        base = self.project_root / "data" / "extractions"
        for pid in self.papers:
            p = base / pid / "structure.json"
            if p.exists():
                try:
                    out[pid] = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
        return out

    @cached_property
    def _text_index(self):
        from .pipeline.triage import ParagraphSearch
        structures = dict(self._structures)
        base = self.project_root / "data" / "extractions"
        if base.exists():                         # also papers parsed but not yet organized
            for p in sorted(base.glob("*/structure.json")):
                if p.parent.name not in structures:
                    try:
                        structures[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
        return ParagraphSearch(structures), structures

    def search_text(self, query: str, paper_id: str | None = None, k: int = 8) -> dict:
        index, structures = self._text_index
        if not structures:
            # Fall back to the packages' own evidence sentences (e.g. a Neo4j source on another machine).
            words = re.findall(r"[a-z0-9]{3,}", _norm(query))
            hits = sorted(((sum(w in _norm(p.get("sentence")) for w in words), pid, eid, p) for (pid, eid), p in self.passages.items()
                           if not paper_id or paper_id.casefold() in pid.casefold()), key=lambda x: -x[0])
            return {"count": 0, "results": [{"paper_id": pid, "paragraph_id": p.get("paragraph_id"), "page": p.get("page"),
                                             "text": p.get("sentence")} for s, pid, eid, p in hits[:k] if s]}
        hits = index.search(query, k=k * 4 if paper_id else k)
        if paper_id:
            hits = [h for h in hits if paper_id.casefold() in h["paper_id"].casefold()]
        hits = hits[:k]
        for h in hits:
            st = structures.get(h["paper_id"], {})
            full = next((p.get("text") for p in st.get("paragraphs", []) if p.get("id") == h["paragraph_id"]), None)
            h["text"] = (full or h["text"])[:1200]
            h["paper_title"] = st.get("title")
        return {"count": len(hits), "results": hits}

    # -- Materials Project ----------------------------------------------------------------
    @cached_property
    def _mp(self):
        from .pipeline.config import load_env
        from .pipeline.materials_link import MPLookup
        for root in dict.fromkeys((ROOT, self.project_root)):
            load_env(root)
        return MPLookup(self.project_root / "data" / "cache" / "mp")

    _MP_NOTE = ("Materials Project: computed (DFT) reference data for idealized crystals, not measurements. "
                "Several entries for one formula are different polymorphs; the lowest energy_above_hull_ev is the "
                "most stable computed one.")

    def _mp_link_for(self, gid: str, max_candidates: int = 10) -> dict:
        from .pipeline.materials_link import decide_link, material_space_groups
        g = self._materials[gid]
        if not g["reduced_formula"]:
            return {"status": "invalid_formula", "reason": f"'{g['name']}' is not a fixed-stoichiometry formula"}
        cues = []
        _, structures = self._text_index
        for pid in self._group_papers(gid):
            paragraphs = (structures.get(pid) or {}).get("paragraphs") or \
                         [{"id": eid, "text": p.get("sentence")} for (ppid, eid), p in self.passages.items() if ppid == pid]
            cues += [{**c, "paper_id": pid} for c in material_space_groups(paragraphs, {gid: g["forms"]})[gid]]
        results, missing, error = self._mp.search([g["reduced_formula"]])
        if missing:
            return {"status": "not_looked_up" if error and ("not set" in error or "disabled" in error) else "lookup_error",
                    "reduced_formula": g["reduced_formula"], "reason": error}
        entries = results.get(g["reduced_formula"], [])
        decision = decide_link(entries, cues)
        return {**decision, "source": "Materials Project API (cached), matched at query time",
                "reduced_formula": g["reduced_formula"],
                "space_group_evidence": [{k: c.get(k) for k in ("paper_id", "paragraph_id", "symbol", "sentence")} for c in cues][:6],
                "candidates": entries[:max_candidates], "n_candidates": len(entries), "note": self._MP_NOTE}

    def mp_link(self, material: str) -> dict:
        gid, err = self._pick_group(material)
        if err:
            err["message"] = err.get("message", "") + " Use mp_lookup for an arbitrary formula."
            return err
        out = self._mp_link_for(gid)
        return {"found": out.get("status") in ("linked", "ambiguous", "space_group_conflict"),
                "material": self._materials[gid]["name"], "material_id": gid, **out}

    def mp_lookup(self, formula: str) -> dict:
        from .pipeline.materials_link import normalize_formula
        norm = normalize_formula(plain(formula))
        if norm["status"] != "ok":
            return {"found": False, "formula": formula, "message": f"Not a searchable formula: {norm['reason']}"}
        results, missing, error = self._mp.search([norm["reduced_formula"]])
        if missing:
            return {"found": False, "formula": norm["reduced_formula"], "message": f"Materials Project lookup unavailable: {error}"}
        entries = results.get(norm["reduced_formula"], [])
        return {"found": bool(entries), "source": "Materials Project API (cached)", "formula": norm["reduced_formula"],
                "entries": entries[:12], "n_entries": len(entries), "note": self._MP_NOTE}

    def mp_details(self, mp_id: str) -> dict:
        rec, error = self._mp.details(mp_id)
        if rec is None:
            return {"found": False, "mp_id": mp_id, "message": error}
        return {"found": True, **rec, "note": self._MP_NOTE}

    # -- overview -------------------------------------------------------------------------
    def stats(self) -> dict:
        kinds = Counter(r["kind"] for r in self.nodes.values())
        ver = Counter(r["data"].get("verification") for r in self.nodes.values() if r["data"].get("verification"))
        edge_status = Counter(st for edges in self.out.values() for _, _, st, _ in edges)
        return {"source": self.source, "format": PACKAGE_FORMAT, "papers": len(self.papers),
                "counts": {k: kinds[k] for k in ("MaterialIdentity", "MaterialRun", "ProcessRun", "MeasurementRun",
                                                  "Observation", "Value", "ScientificClaim", "Citation", "EvidencePassage") if kinds[k]},
                "materials_across_papers": len(self._materials),
                "node_verification": dict(ver), "edge_status": dict(edge_status), "note": UNREVIEWED}
