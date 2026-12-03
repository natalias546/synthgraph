"""Query functions over the knowledge graph (used by src/api.py and src/chatbot.py).

Two graph formats exist; load_graph() picks one:
  full-paper packages  what the master notebook builds now: data/extractions/<paper>/organization/
                       neo4j_full_paper.json, or the same data published to Neo4j (SGPaper nodes).
                       Queried by src/paper_graph.py (PaperGraph).
  legacy JSONL export  runner.export() -> data/graph/[candidates/]: queried by KnowledgeGraph below.

    from src.queries import load_graph
    kg = load_graph()                 # "auto": full-paper packages if any, else the legacy export
    kg = load_graph("neo4j")          # read the published papers back from Neo4j

KnowledgeGraph: the legacy graph is read from the export files (data/graph/[candidates/]nodes.jsonl + relationships.jsonl),
so nothing else needs to run: no Neo4j, no Claude, no network. Every fact returned carries its
paper, page, verbatim quote, confidence and review status, so answers can cite their source.

Which graph:
  data/graph/candidates/  auto-accepted + needs-review items (default; algorithmic mode marks every
                          extracted item needs_review, so the main graph holds no facts until review)
  data/graph/             auto-accepted items only (KnowledgeGraph.load(..., reviewed_only=True))

Materials Project (MP_API_KEY in .env; responses cached in data/cache/mp/):
  mp_link(material)   a graph material's MP entry: the link made during processing (MPEntry node, when
                      the pipeline ran with mp_link=True), else matched now with the same rule — one entry
                      for the formula, or the polymorph whose space group the paper states near the formula
  mp_lookup(formula)  all MP entries for any formula
  mp_details(mp_id)   one entry in more detail (magnetism, formation energy, density, moduli, ...)
MP values are computed (DFT) reference data, never the paper's measurements.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FACT_LABELS = ("Material", "Sample", "ProcessStep", "Parameter", "Measurement", "Application",
               "Comparison", "Entity", "UnresolvedTerm", "UnresolvedRelation", "BibliographicCitation", "MPEntry")
_JSON_FIELDS = ("evidence", "conditions", "settings")
STRUCTURAL = {"SUBCLASS_OF", "INSTANCE_OF", "MEASURES", "USES_TECHNIQUE", "REPORTED_IN", "MENTIONED_IN",
              "CANDIDATE_REPORTED_IN"}


def _norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def _decode(props: dict) -> dict:
    out = dict(props)
    for k in _JSON_FIELDS:
        if isinstance(out.get(k), str):
            try:
                out[k] = json.loads(out[k])
            except ValueError:
                pass
    return out


class KnowledgeGraph:
    """In-memory, read-only view of one exported graph directory."""

    def __init__(self, nodes: list[dict], rels: list[dict], graph_dir: Path | None = None,
                 project_root: Path = ROOT):
        self.graph_dir = graph_dir
        self.project_root = Path(project_root)
        self.nodes: dict[str, dict] = {}
        self.by_label: dict[str, list[str]] = defaultdict(list)
        for n in nodes:
            label = n["labels"][-1]
            self.nodes[n["id"]] = {"id": n["id"], "label": label, **_decode(n.get("properties", {}))}
            self.by_label[label].append(n["id"])
        self.out: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
        self.inc: dict[str, list[tuple[str, str, dict]]] = defaultdict(list)
        self.parents: dict[str, set[str]] = defaultdict(set)
        for r in rels:
            s, e, t, p = r["start"]["id"], r["end"]["id"], r["label"], _decode(r.get("properties", {}))
            if s not in self.nodes or e not in self.nodes:
                continue
            self.out[s].append((t, e, p))
            self.inc[e].append((t, s, p))
            if t == "SUBCLASS_OF":
                self.parents[s].add(e)

    # -- loading ------------------------------------------------------------------
    @classmethod
    def load(cls, graph_dir: Path | str | None = None, reviewed_only: bool = False,
             project_root: Path = ROOT) -> "KnowledgeGraph":
        root = Path(project_root)
        if graph_dir is None:
            base = root / "data" / "graph"
            graph_dir = base if reviewed_only or not (base / "candidates" / "nodes.jsonl").exists() else base / "candidates"
        graph_dir = Path(graph_dir).resolve()
        # Paper text lives in <project>/data/extractions/: take the project from the graph's location
        # (<project>/data/graph[/candidates|/test_run]) so GRAPH_DIR can point at any run.
        root = next((p.parent for p in graph_dir.parents if p.name == "data"), root)
        if not (graph_dir / "nodes.jsonl").exists():
            raise FileNotFoundError(f"No exported graph in {graph_dir}. Run the pipeline and its export first "
                                    "(notebook section 6, or python -m src.extract).")
        def read(name):
            with open(graph_dir / name, encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        return cls(read("nodes.jsonl"), read("relationships.jsonl"), graph_dir, root)

    # -- helpers ------------------------------------------------------------------
    def _paper_title(self, pid):
        return (self.nodes.get(pid) or {}).get("title")

    def _evidence(self, d: dict) -> list[dict]:
        ev = d.get("evidence") or []
        if not isinstance(ev, list):
            return []
        return [{k: e.get(k) for k in ("page", "quote") if e.get(k) is not None} for e in ev if isinstance(e, dict)]

    def fact(self, nid: str) -> dict:
        """Compact, citable view of one node."""
        d = self.nodes[nid]
        keep = ("name", "formula", "reduced_formula", "description", "property", "property_in_text", "technique",
                "technique_in_text", "value", "value_max", "value_text", "unit", "value_si", "unit_si",
                "conditions", "data_origin", "polarity", "source_location", "attribute", "ontology_class",
                "proposed_class", "application_status", "trend", "causal_status", "baseline_value_text",
                "target_value_text", "entity_group", "is_simulated_only", "status", "confidence", "verified",
                "mp_id", "space_group", "energy_above_hull_ev", "band_gap_ev", "is_stable", "url", "db_version")
        out = {"id": nid, "type": d["label"]}
        out.update({k: d[k] for k in keep if d.get(k) not in (None, "", [], "OTHER")})
        if d.get("paper_id"):
            out["paper_id"] = d["paper_id"]
            out["paper_title"] = self._paper_title(d["paper_id"])
        ev = self._evidence(d)
        if ev:
            out["evidence"] = ev
        if d["label"] == "MPEntry":
            out["note"] = "Materials Project: computed (DFT) reference data for an idealized crystal, not a measurement."
        return out

    def _neighbors(self, nid, edge_type, direction="out", label=None):
        edges = self.out[nid] if direction == "out" else self.inc[nid]
        return [(other, p) for t, other, p in edges if t == edge_type and (label is None or self.nodes[other]["label"] == label)]

    def class_names(self, nid) -> set[str]:
        """Ontology class names of an instance or class, including all ancestors."""
        start = {nid} if self.nodes.get(nid, {}).get("label") == "OntologyClass" else \
                {o for t, o, _ in self.out[nid] if t in ("INSTANCE_OF", "MEASURES", "USES_TECHNIQUE")}
        seen, stack = set(), list(start)
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            stack.extend(self.parents.get(c, ()))
        return {_norm(self.nodes[c].get("name")) for c in seen if c in self.nodes}

    # -- materials ----------------------------------------------------------------
    @cached_property
    def _material_formulas(self) -> dict[str, dict]:
        from .pipeline.materials_link import normalize_formula
        out = {}
        for mid in self.by_label["Material"]:
            m = self.nodes[mid]
            n = normalize_formula(m.get("formula"), m.get("name"))
            out[mid] = {"reduced": m.get("reduced_formula") or n.get("reduced_formula"), "elements": set(n.get("elements") or [])}
        return out

    def _material_papers(self, mid) -> list[str]:
        papers = {o for o, _ in self._neighbors(mid, "MENTIONED_IN")}
        for sid, _ in self._neighbors(mid, "COMPOSED_OF", "in"):
            if self.nodes[sid].get("paper_id"):
                papers.add(self.nodes[sid]["paper_id"])
        for meid, _ in self._neighbors(mid, "OF_MATERIAL", "in"):
            if self.nodes[meid].get("paper_id"):
                papers.add(self.nodes[meid]["paper_id"])
        return sorted(papers)

    def resolve_material(self, query: str) -> list[str]:
        """Material node IDs matching a name, formula (any spelling: Se3Bi2 = Bi2Se3), alias or ID."""
        from .pipeline.materials_link import normalize_formula
        if query in self.nodes and self.nodes[query]["label"] == "Material":
            return [query]
        q = _norm(query)
        reduced = normalize_formula(query).get("reduced_formula")
        exact, partial = [], []
        for mid in self.by_label["Material"]:
            m = self.nodes[mid]
            names = {_norm(m.get("name")), _norm(m.get("formula")), *(_norm(a) for a in m.get("aliases") or [])}
            if q in names or (reduced and self._material_formulas[mid]["reduced"] == reduced):
                exact.append(mid)
            elif q and len(q) >= 3 and any(q in n for n in names if n):
                partial.append(mid)
        return exact or partial

    def find_materials(self, query: str | None = None, elements: list[str] | None = None, limit: int = 25) -> dict:
        """Materials by name/formula/alias (partial match) and/or containing all given elements."""
        ids = self.resolve_material(query) if query else list(self.by_label["Material"])
        if elements:
            want = {e.strip().capitalize() for e in elements if e.strip()}
            ids = [m for m in ids if want <= self._material_formulas[m]["elements"]]
        rows = []
        for mid in ids:
            m = self.nodes[mid]
            papers = self._material_papers(mid)
            rows.append({"id": mid, "name": m.get("name"), "formula": m.get("formula"),
                         "reduced_formula": self._material_formulas[mid]["reduced"],
                         "papers": [{"paper_id": p, "title": self._paper_title(p)} for p in papers],
                         "n_samples": len(self._neighbors(mid, "COMPOSED_OF", "in")),
                         "n_measurements": len(self._neighbors(mid, "OF_MATERIAL", "in")),
                         "mp_ids": [self.nodes[o].get("mp_id") for o, _ in self._neighbors(mid, "CORRESPONDS_TO")]})
        rows.sort(key=lambda r: (-len(r["papers"]), r["name"] or ""))
        return {"count": len(rows), "materials": rows[:limit], "truncated": len(rows) > limit}

    def material_profile(self, material: str, limit: int = 40, include_mp: bool = True) -> dict:
        """Everything the graph holds about one material: papers, samples, synthesis, measurements, MP link."""
        ids = self.resolve_material(material)
        if not ids:
            return {"found": False, "message": f"No material matching '{material}' in the graph."}
        if len(ids) > 1 and not any(_norm(self.nodes[i].get("name")) == _norm(material) for i in ids):
            return {"found": False, "ambiguous": True,
                    "matches": [{"id": i, "name": self.nodes[i].get("name"), "formula": self.nodes[i].get("formula")} for i in ids[:15]],
                    "message": "Several materials match; ask again with one of these names or IDs."}
        mid = next((i for i in ids if _norm(self.nodes[i].get("name")) == _norm(material)), ids[0])
        samples = [sid for sid, _ in self._neighbors(mid, "COMPOSED_OF", "in")]
        measurements = {meid for meid, _ in self._neighbors(mid, "OF_MATERIAL", "in")}
        for sid in samples:
            measurements |= {meid for meid, _ in self._neighbors(sid, "MEASURED_ON", "in")}
        mentions = [{"paper_id": p.get("paper_id"), "paper_title": self._paper_title(p.get("paper_id")),
                     "status": p.get("status"), "evidence": self._evidence(p)} for _, p in self._neighbors(mid, "MENTIONED_IN")]
        return {"found": True, "material": self.fact(mid),
                "reduced_formula": self._material_formulas[mid]["reduced"],
                "papers": [{"paper_id": p, "title": self._paper_title(p)} for p in self._material_papers(mid)],
                "mentions": mentions[:limit],
                "samples": [self.fact(s) for s in samples[:limit]],
                "synthesis": self.synthesis_routes(mid)["routes"][:limit],
                "measurements": [self.fact(m) for m in sorted(measurements)[:limit]],
                "materials_project": self._mp_link_for(mid, max_candidates=5) if include_mp else None,
                "truncated": max(len(samples), len(measurements)) > limit}

    # -- synthesis ------------------------------------------------------------------
    def _route(self, pid) -> dict:
        step = self.fact(pid)
        step["parameters"] = [self.fact(x) for x, _ in self._neighbors(pid, "HAS_PARAMETER")]
        step["inputs"] = [self.nodes[x].get("name") for x, _ in self._neighbors(pid, "HAS_INPUT")]
        step["outputs"] = [self.nodes[x].get("name") for x, _ in self._neighbors(pid, "HAS_OUTPUT")]
        step["follows"] = [self.nodes[x].get("name") for x, _ in self._neighbors(pid, "PRECEDES", "in")]
        step["followed_by"] = [self.nodes[x].get("name") for x, _ in self._neighbors(pid, "PRECEDES")]
        return step

    def synthesis_routes(self, material: str | None = None, process: str | None = None, limit: int = 40) -> dict:
        """Process steps (with parameters, inputs, outputs, order) for a material and/or a process name/class."""
        steps: set[str] = set()
        if material:
            mids = self.resolve_material(material)
            if not mids:
                return {"found": False, "routes": [], "message": f"No material matching '{material}'."}
            for mid in mids:
                steps |= {s for s, _ in self._neighbors(mid, "HAS_INPUT", "in")}
                for sid, _ in self._neighbors(mid, "COMPOSED_OF", "in"):
                    steps |= {s for s, _ in self._neighbors(sid, "HAS_OUTPUT", "in")}
                    steps |= {s for s, _ in self._neighbors(sid, "HAS_INPUT", "in")}
        else:
            steps = set(self.by_label["ProcessStep"])
        if process:
            q = _norm(process)
            steps = {s for s in steps if q in _norm(self.nodes[s].get("name")) or q in _norm(self.nodes[s].get("proposed_class"))
                     or any(q in c for c in self.class_names(s)) or any(q in _norm(e.get("quote")) for e in self._evidence(self.nodes[s]))}
        ordered = sorted(steps, key=lambda s: (self.nodes[s].get("paper_id") or "", self.nodes[s].get("local_id") or ""))
        return {"found": bool(ordered), "count": len(ordered), "routes": [self._route(s) for s in ordered[:limit]],
                "truncated": len(ordered) > limit}

    # -- measurements -------------------------------------------------------------
    def _bound_si(self, value, unit):
        from .pipeline.validate import normalize_quantity
        if value is None:
            return None, None
        if not unit:
            return float(value), None
        si, unit_si, _ = normalize_quantity(value, unit)
        return si, unit_si

    def find_measurements(self, property: str | None = None, material: str | None = None,
                          min_value: float | None = None, max_value: float | None = None, unit: str | None = None,
                          data_origin: str | None = None, paper_id: str | None = None, limit: int = 40) -> dict:
        """Measurements filtered by property (text or ontology class, incl. subclasses), material, value range
        (in `unit`, converted to SI so 5 K / 0.2 mOhm cm compare correctly), data origin and paper."""
        ids = list(self.by_label["Measurement"])
        if material:
            mids = set(self.resolve_material(material))
            keep = set()
            for meid in ids:
                linked = {o for o, _ in self._neighbors(meid, "OF_MATERIAL")}
                for sid, _ in self._neighbors(meid, "MEASURED_ON"):
                    linked |= {o for o, _ in self._neighbors(sid, "COMPOSED_OF")}
                if linked & mids:
                    keep.add(meid)
            ids = [i for i in ids if i in keep]
        if property:
            q = _norm(property)
            ids = [i for i in ids if q in _norm(self.nodes[i].get("property")) or q in _norm(self.nodes[i].get("property_in_text"))
                   or any(q == c or q in c for c in self.class_names(i))]
        if data_origin:
            ids = [i for i in ids if _norm(self.nodes[i].get("data_origin")) == _norm(data_origin)]
        if paper_id:
            ids = [i for i in ids if paper_id in (self.nodes[i].get("paper_id") or "")]
        notes = []
        if min_value is not None or max_value is not None:
            lo, lo_u = self._bound_si(min_value, unit)
            hi, hi_u = self._bound_si(max_value, unit)
            ref_unit = lo_u if lo is not None else hi_u
            if unit and ref_unit is None and (lo is None and hi is None):
                notes.append(f"Could not interpret unit '{unit}'; value filter not applied.")
            else:
                def ok(i):
                    d = self.nodes[i]
                    v = d.get("value_si") if unit else d.get("value")
                    if v is None or (unit and _norm(d.get("unit_si")) != _norm(ref_unit)):
                        return False
                    return (lo is None or v >= lo) and (hi is None or v <= hi)
                skipped = [i for i in ids if not ok(i)]
                ids = [i for i in ids if ok(i)]
                if skipped:
                    notes.append(f"{len(skipped)} measurement(s) excluded by the value filter or a missing/incompatible unit.")
        rows = []
        for i in ids:
            f = self.fact(i)
            f["materials"] = sorted({self.nodes[o].get("name") for o, _ in self._neighbors(i, "OF_MATERIAL")} |
                                    {self.nodes[m].get("name") for s, _ in self._neighbors(i, "MEASURED_ON")
                                     for m, _ in self._neighbors(s, "COMPOSED_OF")})
            f["samples"] = [self.nodes[s].get("name") for s, _ in self._neighbors(i, "MEASURED_ON")]
            rows.append(f)
        rows.sort(key=lambda r: (r.get("paper_id") or "", r["id"]))
        return {"count": len(rows), "measurements": rows[:limit], "truncated": len(rows) > limit, "notes": notes}

    def compare_property(self, property: str, materials: list[str] | None = None, limit: int = 60) -> dict:
        """One property across materials and papers, grouped by material."""
        groups: dict[str, list] = defaultdict(list)
        for mat in materials or [None]:
            for m in self.find_measurements(property=property, material=mat, limit=10_000)["measurements"]:
                for name in m.get("materials") or ["(material not linked)"]:
                    if mat is None or name in {self.nodes[i].get("name") for i in self.resolve_material(mat)}:
                        groups[name].append({k: m.get(k) for k in ("value_text", "value", "unit", "conditions", "data_origin",
                                                                  "status", "paper_id", "paper_title", "evidence", "id")})
        total = sum(len(v) for v in groups.values())
        return {"property": property, "count": total, "by_material": {k: v[:limit] for k, v in sorted(groups.items())}}

    # -- papers -------------------------------------------------------------------
    def list_papers(self) -> dict:
        rows = []
        for pid in sorted(self.by_label["Paper"]):
            counts = defaultdict(int)
            for lab in FACT_LABELS:
                for nid in self.by_label[lab]:
                    if self.nodes[nid].get("paper_id") == pid:
                        counts[lab] += 1
            rows.append({"paper_id": pid, "title": self._paper_title(pid), "pdf": self.nodes[pid].get("pdf"), "counts": dict(counts)})
        return {"count": len(rows), "papers": rows}

    def paper_summary(self, paper_id: str, limit: int = 60) -> dict:
        pids = [p for p in self.by_label["Paper"] if paper_id == p or paper_id.casefold() in p.casefold()]
        if len(pids) != 1:
            return {"found": False, "matches": pids[:20], "message": "Give one paper ID (or a unique part, e.g. QM039)."}
        pid = pids[0]
        facts = defaultdict(list)
        for lab in ("Sample", "ProcessStep", "Measurement", "Application", "Comparison", "Entity"):
            for nid in self.by_label[lab]:
                if self.nodes[nid].get("paper_id") == pid:
                    facts[lab].append(self.fact(nid))
        materials = [self.nodes[m] for m in self.by_label["Material"] if pid in self._material_papers(m)]
        return {"found": True, "paper_id": pid, "title": self._paper_title(pid),
                "materials": [{"id": m["id"], "name": m.get("name"), "formula": m.get("formula")} for m in materials],
                **{k.lower() + "s": v[:limit] for k, v in facts.items()}}

    # -- paper text ---------------------------------------------------------------
    @cached_property
    def _text_index(self):
        from .pipeline.triage import ParagraphSearch
        structures = {}
        out = self.project_root / "data" / "extractions"
        if out.exists():
            for p in sorted(out.glob("*/structure.json")):
                try:
                    structures[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
        return ParagraphSearch(structures), structures

    def search_text(self, query: str, paper_id: str | None = None, k: int = 8) -> dict:
        """BM25 search over the papers' parsed paragraphs (data/extractions/*/structure.json)."""
        index, structures = self._text_index
        if not structures:
            return {"count": 0, "results": [], "message": "No parsed papers found in data/extractions/."}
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

    # -- Materials Project ----------------------------------------------------------
    @cached_property
    def _mp(self):
        from .pipeline.config import load_env
        from .pipeline.materials_link import MPLookup
        for root in dict.fromkeys((ROOT, self.project_root)):
            load_env(root)                      # MP_API_KEY from .env
        return MPLookup(self.project_root / "data" / "cache" / "mp")

    _MP_NOTE = ("Materials Project: computed (DFT) reference data for idealized crystals, not measurements. "
                "Several entries for one formula are different polymorphs; the lowest energy_above_hull_ev is the "
                "most stable computed one.")

    def _mp_link_for(self, mid: str, max_candidates: int = 10) -> dict:
        from .pipeline.materials_link import decide_link, material_space_groups, normalize_formula
        m = self.nodes[mid]
        linked = [{**self.fact(o), "match_basis": p.get("match_basis"), "linked_in_paper": p.get("paper_id"),
                   "paper_space_groups": p.get("paper_space_groups")} for o, p in self._neighbors(mid, "CORRESPONDS_TO")]
        if linked:
            return {"status": "linked", "source": "graph (linked during processing)", "entries": linked,
                    "note": self._MP_NOTE}
        norm = normalize_formula(m.get("formula"), m.get("name"))
        if norm["status"] != "ok":
            return {"status": norm["status"], "reason": norm["reason"], "note": "No Materials Project lookup possible."}
        reduced = norm["reduced_formula"]
        forms = {x for x in (m.get("name"), m.get("formula"), reduced, *(m.get("aliases") or []))
                 if isinstance(x, str) and len(x) > 1}
        _, structures = self._text_index
        cues = []
        for pid in self._material_papers(mid):
            st = structures.get(pid)
            if st:
                cues += [{**c, "paper_id": pid} for c in material_space_groups(st.get("paragraphs", []), {mid: forms})[mid]]
        results, missing, error = self._mp.search([reduced])
        if missing:
            return {"status": "not_looked_up" if error and ("not set" in error or "disabled" in error) else "lookup_error",
                    "reduced_formula": reduced, "reason": error}
        entries = results.get(reduced, [])
        decision = decide_link(entries, cues)
        return {**decision, "source": "Materials Project API (cached), matched at query time",
                "reduced_formula": reduced,
                "space_group_evidence": [{k: c.get(k) for k in ("paper_id", "paragraph_id", "symbol", "sentence")} for c in cues][:6],
                "candidates": entries[:max_candidates], "n_candidates": len(entries), "note": self._MP_NOTE}

    def mp_link(self, material: str) -> dict:
        """The Materials Project entry for a material in the graph (see module docstring for the rule)."""
        ids = self.resolve_material(material)
        if not ids:
            return {"found": False, "message": f"No material matching '{material}' in the graph; "
                                               "use mp_lookup for an arbitrary formula."}
        exact = [i for i in ids if _norm(self.nodes[i].get("name")) == _norm(material)]
        if len(ids) > 1 and not exact:
            return {"found": False, "ambiguous": True,
                    "matches": [{"id": i, "name": self.nodes[i].get("name")} for i in ids[:15]]}
        mid = (exact or ids)[0]
        out = self._mp_link_for(mid)
        return {"found": out.get("status") in ("linked", "ambiguous", "space_group_conflict"),
                "material": self.nodes[mid].get("name"), "material_id": mid, **out}

    def mp_lookup(self, formula: str) -> dict:
        """All Materials Project entries for a formula: linked entries from the graph first, else a (cached) search."""
        from .pipeline.materials_link import normalize_formula
        norm = normalize_formula(formula)
        if norm["status"] != "ok":
            return {"found": False, "formula": formula, "message": f"Not a searchable formula: {norm['reason']}"}
        linked = [self.fact(n) for n in self.by_label["MPEntry"]
                  if self._safe_reduced(self.nodes[n].get("formula")) == norm["reduced_formula"]]
        results, missing, error = self._mp.search([norm["reduced_formula"]])
        if missing:
            if linked:
                return {"found": True, "source": "graph (linked during processing)", "formula": norm["reduced_formula"],
                        "entries": linked, "note": self._MP_NOTE}
            return {"found": False, "formula": norm["reduced_formula"], "message": f"Materials Project lookup unavailable: {error}"}
        entries = results.get(norm["reduced_formula"], [])
        return {"found": bool(entries), "source": "Materials Project API (cached)", "formula": norm["reduced_formula"],
                "entries": entries[:12], "n_entries": len(entries),
                "linked_in_graph": [e["mp_id"] for e in linked], "note": self._MP_NOTE}

    def mp_details(self, mp_id: str) -> dict:
        """One Materials Project entry in detail: structure, stability, formation energy, band gap, magnetism,
        density, elastic moduli (when computed)."""
        rec, error = self._mp.details(mp_id)
        if rec is None:
            return {"found": False, "mp_id": mp_id, "message": error}
        return {"found": True, **rec, "note": self._MP_NOTE}

    @staticmethod
    def _safe_reduced(formula):
        from .pipeline.materials_link import normalize_formula
        return normalize_formula(formula).get("reduced_formula") if formula else None

    def find_claims(self, query=None, material=None, paper_id=None, limit: int = 20) -> dict:
        return {"count": 0, "claims": [], "message": "Author claims are only in the full-paper graph format "
                                                     "(organization/neo4j_full_paper.json); this is the legacy export."}

    # -- overview -----------------------------------------------------------------
    def stats(self) -> dict:
        counts = {lab: len(self.by_label[lab]) for lab in ("Paper", *FACT_LABELS) if self.by_label[lab]}
        status = defaultdict(int)
        for lab in FACT_LABELS:
            for nid in self.by_label[lab]:
                if self.nodes[nid].get("status"):
                    status[self.nodes[nid]["status"]] += 1
        return {"source": f"legacy export: {self.graph_dir}", "graph_dir": str(self.graph_dir), "counts": counts, "review_status": dict(status),
                "ontology_classes": len(self.by_label["OntologyClass"])}


GRAPH_SOURCES = ("auto", "files", "neo4j", "legacy")


def load_graph(source: str = "auto", graph_dir: Path | str | None = None, project_root: Path = ROOT,
               reviewed_only: bool = False):
    """The graph the chatbot and API query.

    source  "files"  : every data/extractions/*/organization/neo4j_full_paper.json (the notebook's last cell)
            "neo4j"  : papers published to Neo4j (NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD / NEO4J_DATABASE)
            "legacy" : the old JSONL export in graph_dir (default data/graph/candidates, or data/graph)
            "auto"   : graph_dir given -> legacy; else full-paper packages if any exist, else legacy.
    """
    from .paper_graph import PaperGraph
    source = (source or "auto").lower()
    if source not in GRAPH_SOURCES:
        raise ValueError(f"source must be one of {GRAPH_SOURCES}, not {source!r}")
    root = Path(project_root)
    if source == "auto":
        if graph_dir is not None:
            source = "legacy"
        elif PaperGraph.package_paths(root):
            source = "files"
        else:
            base = root / "data" / "graph"
            if (base / "nodes.jsonl").exists() or (base / "candidates" / "nodes.jsonl").exists():
                source = "legacy"
            else:
                raise FileNotFoundError(
                    "No knowledge graph found. Run the master notebook for at least one paper through its last cell "
                    "(it writes data/extractions/<paper>/organization/neo4j_full_paper.json), or use source='neo4j' "
                    "for papers published to Neo4j.")
    if source == "files":
        return PaperGraph.from_files(project_root=root)
    if source == "neo4j":
        return PaperGraph.from_neo4j(project_root=root)
    return KnowledgeGraph.load(graph_dir, reviewed_only=reviewed_only, project_root=root)
