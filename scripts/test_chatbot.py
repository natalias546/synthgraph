"""Offline test for the graph queries, the chatbot loop and the API.

Run from the project root:
    python scripts/test_chatbot.py

Builds full-paper graph packages (organization/neo4j_full_paper.json) from two generated PDFs with the
same steps as the master notebook (pdfplumber parser, algorithmic mode, no model calls), then tests
src/paper_graph.py from the files and from a fake Neo4j driver loaded the way full_paper_export.publish
writes it, src/queries.load_graph, src/chatbot.py with a scripted fake Claude client, and src/api.py
with FastAPI's test client. Needs ontology/matsci-v11-evidence-context-enriched.owl and
ontology/v6/scientific_review_index.json. No API key, network, Neo4j or paid calls.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PAPERS = {
    "2026_QM900_Kagome_CsV3Sb5_growth": [
        "Superconductivity in kagome CsV3Sb5 single crystals", "Methods",
        "Single crystals of CsV3Sb5 were grown using a self-flux method at 1123 K for 24 h.",
        "Results", "Magnetoresistance of CsV3Sb5 was 45% at 2 K and 9 T.",
        "We conclude that CsV3Sb5 is a kagome superconductor."],
    "2026_QM901_Ni3In2S2_transport": [
        "Weak antilocalization in Ni3In2S2", "Methods",
        "Single crystals of Ni3In2S2 were grown by chemical vapor transport at 1073 K.",
        "Ni3In2S2 crystallizes in the space group R-3m.",
        "Results", "Magnetoresistance of Ni3In2S2 was 120% at 2 K and 9 T.",
        "The optical band gap of Ni3In2S2 is 2.58 eV.",
        "These results suggest that Ni3In2S2 is a topological semimetal."],
}
QM900, QM901 = PAPERS


def build_packages(root: Path, owl: Path, index_path: Path):
    """The master notebook's cells for each paper, without the optional LLM review or Neo4j publish."""
    from reportlab.pdfgen import canvas
    from src.pipeline.config import Config
    from src.pipeline.io_utils import write_json
    from src.pipeline.ontology_hierarchy import HierarchyIndex
    from src.pipeline.runner import Pipeline
    from src.pipeline.pre_llm_review import read_or_create_review, reviewed_selection
    from src.pipeline.graph_first import build_native_graph, load_graph_schema, validate_native_graph
    from src.pipeline.paragraph_parser import parse_paragraphs
    from src.pipeline.organization.organizer import organize
    from src.pipeline.paper_context import attach_context
    from src.pipeline.paper_review import paper_review
    from src.pipeline.relationship_review import graph_snapshot
    from src.pipeline.full_paper_export import snapshot
    from src.pipeline.promotion import apply, plan
    from src.pipeline.stage_condition import map_stages
    from src.pipeline.compact_graph import expand

    for name, lines in PAPERS.items():
        pdf = root / "data" / "publications" / f"{name}.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        c = canvas.Canvas(str(pdf), pagesize=(612, 792))
        for i, t in enumerate(lines):
            c.setFont("Helvetica-Bold" if i == 0 or t in ("Methods", "Results") else "Helvetica", 13 if i == 0 else 11)
            c.drawString(46, 740 - 24 * i, t)
        c.save()
    index = HierarchyIndex.load(index_path)
    cfg = Config(project_root=root, parser="pdfplumber", ontology_file=owl, profile_file=ROOT / "ontology" / "slice_manifest.json",
                 extraction_mode="algorithmic", table_vision="never", figure_vision=False, allow_live_calls=False)
    pl = Pipeline(cfg)
    schema = load_graph_schema(ROOT / "config" / "graph_schema_v4.yaml")
    for paper_path in pl.papers():
        run = pl.run_all(papers=[paper_path], until="structure")
        assert not run["errors"], run["errors"]
        paper = next(iter(run["results"]))
        out = cfg.outputs_dir / paper
        pre = pl.run_paper(paper_path, until="algorithmic_registry")
        st, cand = pre["structure"], pre["pre_llm_candidates"]
        selection = reviewed_selection(st, cand, read_or_create_review(out / "pre_llm_review.json", st, cand), pl.ontology_resolver)
        ids = {e["id"] for e in selection["extract"]}
        evidence = [e for e in st["semantic_evidence"] if e["id"] in ids]
        structure = {"title": st.get("title"), "semantic_evidence": evidence, "paragraphs": [{"id": p["id"]} for p in st["paragraphs"]]}
        report = parse_paragraphs(paper, structure, ontology=index)
        graph = validate_native_graph(build_native_graph(paper, structure, paragraph_report=report, schema=schema), schema)
        experiment = organize(report, graph, evidence, index)
        packets = attach_context(experiment, st, selection)
        assert experiment["validation"]["structurally_valid"], experiment["validation"]["errors"]
        review_graph = graph_snapshot(json.loads(paper_review(experiment, st, selection, packets)["request"]["messages"][0]["content"]))
        base = map_stages(snapshot(experiment, review_graph), evidence)
        package = expand(apply(base, plan(base), []), owl)
        write_json(out / "organization" / "neo4j_full_paper.json", package)


# -- fake Neo4j: holds what full_paper_export.publish writes, answers the read queries PaperGraph sends ----------
class _Session:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        nodes, elements, rels = self.store
        if query.startswith("MATCH (n:SGPaper) RETURN"):
            return [{"paper": n["paper"], "id": n["id"], "kind": n.get("kind"), "label": n.get("label"), "data": n.get("data")} for n in nodes]
        if query.startswith("MATCH (n:SGElement)"):
            return [{"iri": e["iri"], "label": e.get("label"), "element_name": e.get("element_name")} for e in elements]
        if query.startswith("MATCH (a:SGPaper)-[r]->(b)"):
            return [dict(r) for r in rels]
        raise AssertionError("unexpected query " + query)


class FakeNeo4j:
    def __init__(self, packages):
        nodes, elements, rels = [], {}, []
        for pkg in packages:
            p = pkg["paper_id"]
            for n in pkg["nodes"]:
                if n["kind"] == "ChemicalElement":
                    elements[n["iri"]] = n
                else:
                    nodes.append({**n, "paper": p, "generation": "g1"})
            for e in pkg["edges"]:
                rels.append({"paper": p, "source": e["source"], "type": e["type"], "target": e["target"],
                             "status": e.get("status"), "data": e.get("data")})
        self.store = (nodes, list(elements.values()), rels)
        self.read_modes = []

    def session(self, database=None, default_access_mode=None):
        self.read_modes.append(default_access_mode)
        return _Session(self.store)


# -- fake Materials Project: CsV3Sb5 has one entry; Ni3In2S2 has two polymorphs (the paper states R-3m) ---------
def _mp_doc(mid, formula, sg, number, ehull):
    return {"material_id": mid, "formula_pretty": formula, "energy_above_hull": ehull, "is_stable": ehull == 0,
            "theoretical": False, "deprecated": False, "band_gap": 0.0, "database_IDs": {},
            "symmetry": {"symbol": sg, "number": number, "crystal_system": "Hexagonal"}}


FAKE_MP = {"CsV3Sb5": [_mp_doc("mp-1001", "CsV3Sb5", "P6/mmm", 191, 0.0)],
           "Ni3In2S2": [_mp_doc("mp-2002", "Ni3In2S2", "R-3m", 166, 0.0), _mp_doc("mp-2003", "Ni3In2S2", "P-1", 2, 0.04)]}


def fake_mp_search(formulas):
    from pymatgen.core import Composition
    want = {Composition(f).reduced_formula for f in formulas}
    return [d for k, v in FAKE_MP.items() if Composition(k).reduced_formula in want for d in v]


def fake_mp_details(mp_id):
    doc = next((d for v in FAKE_MP.values() for d in v if d["material_id"] == mp_id), None)
    return doc and {**doc, "ordering": "FM", "is_magnetic": True, "total_magnetization": 0.9, "density": 6.1,
                    "formation_energy_per_atom": -0.35, "is_metal": True}


def fake_lookup(root: Path):
    from src.pipeline.materials_link import MPLookup
    return MPLookup(root / "data" / "cache" / "mp", api_key="", search_fn=fake_mp_search, details_fn=fake_mp_details)


# -- tests ---------------------------------------------------------------------------------------------------------
def test_queries(g, root: Path):
    s = g.stats()
    assert s["papers"] == 2 and s["counts"]["MaterialIdentity"] == 2, s
    papers = g.list_papers()["papers"]
    assert {p["main_material"] for p in papers} == {"CsV3Sb5", "Ni3In2S2"}
    assert papers[0]["title"].startswith("Superconductivity in kagome"), "titles come from structure.json"

    # Materials: any formula spelling, element filter
    for q in ("Ni3In2S2", "In2Ni3S2", "Ni_{3}In_{2}S_{2}", "Ni₃In₂S₂"):
        assert [m["name"] for m in g.find_materials(q)["materials"]] == ["Ni3In2S2"], q
    assert [m["name"] for m in g.find_materials(elements=["Sb"])["materials"]] == ["CsV3Sb5"]
    assert g.material_profile("Fe2O3")["found"] is False

    # Synthesis: process with its temperature and the sentence it came from
    routes = g.synthesis_routes(material="Ni3In2S2")["routes"]
    growth = next(r for r in routes if r["name"] == "Crystal growth")
    assert any(c.get("value_text") == "1073 K" for c in growth["conditions"]), growth
    assert "chemical vapor transport" in growth["evidence"][0]["quote"] and growth["evidence"][0]["page"] == 1
    assert growth["material_basis"] in ("linked in the graph", "named in the evidence sentence")
    assert all(r["paper_id"] == QM901 for r in routes), "CsV3Sb5's growth step must not show up for Ni3In2S2"
    flux = g.synthesis_routes(process="self-flux")["routes"]
    assert len(flux) == 1 and flux[0]["paper_id"] == QM900

    # Measurements: values the pipeline left unbound are found through their sentence, unit-aware filter
    mr = g.find_measurements(property="magnetoresistance")
    assert mr["count"] == 2 and all(m["type"] == "UnboundQuantities" for m in mr["measurements"])
    big = g.find_measurements(property="magnetoresistance", min_value=100, unit="%")
    assert big["count"] == 1 and "120%" in big["measurements"][0]["evidence"][0]["quote"], big
    assert g.find_measurements(property="magnetoresistance", material="CsV3Sb5")["measurements"][0]["material_basis"] \
        == "named in the evidence sentence"
    cmp_ = g.compare_property("magnetoresistance")["by_material"]
    assert set(cmp_) == {"CsV3Sb5", "Ni3In2S2"}, cmp_

    prof = g.material_profile("CsV3Sb5")
    assert prof["found"] and prof["specimens"] and prof["synthesis"]
    assert any(v["value_text"] == "45%" for r in prof["unbound_quantities"] for v in r["values"])
    assert not any("120%" in json.dumps(r) for r in prof["unbound_quantities"])

    # Claims, with hedging
    cl = g.find_claims("topological semimetal")["claims"]
    assert cl and cl[0]["paper_id"] == QM901 and "suggest" in cl[0]["statement"]
    assert g.find_claims(material="CsV3Sb5")["count"] >= 0

    # Text search over the parsed papers
    hits = g.search_text("chemical vapor transport")["results"]
    assert hits and hits[0]["paper_id"] == QM901 and "1073 K" in hits[0]["text"]
    assert g.paper_summary("QM901")["found"] and not g.paper_summary("QM9")["found"]

    # Materials Project: on-demand link uses the paper's space group (R-3m) to pick between polymorphs
    g.__dict__["_mp"] = fake_lookup(root)
    link = g.mp_link("Ni3In2S2")
    assert link["status"] == "linked" and link["mp_id"] == "mp-2002", link
    assert g.mp_link("CsV3Sb5")["mp_id"] == "mp-1001"
    assert g.mp_lookup("Ni_{3}In_{2}S_{2}")["n_entries"] == 2
    assert g.mp_details("mp-2002")["found"]
    assert g.material_profile("Ni3In2S2")["materials_project"]["mp_id"] == "mp-2002"
    print("PASS — queries: materials, synthesis, measurements (incl. unbound values), claims, text, MP link")


def test_neo4j_and_loader(g_files, root: Path):
    from src.paper_graph import PaperGraph
    from src.queries import load_graph
    pkgs = [json.loads(p.read_text(encoding="utf-8")) for p in PaperGraph.package_paths(root)]
    drv = FakeNeo4j(pkgs)
    g = PaperGraph.from_neo4j(driver=drv, project_root=root)
    assert set(drv.read_modes) == {"READ"}, "Neo4j source must only read"
    assert g.source.startswith("neo4j") and g.stats()["counts"] == g_files.stats()["counts"]
    for q in (lambda x: x.find_materials(), lambda x: x.synthesis_routes(material="Ni3In2S2"),
              lambda x: x.find_measurements(property="magnetoresistance"), lambda x: x.find_claims("topological")):
        assert json.dumps(q(g), sort_keys=True, default=str) == json.dumps(q(g_files), sort_keys=True, default=str)
    assert sorted(g.find_materials("Ni3In2S2")["materials"][0]["elements"]) == ["In", "Ni", "S"], "HAS_ELEMENT via SGElement"
    try:
        PaperGraph.from_neo4j(driver=FakeNeo4j([]), project_root=root)
        raise AssertionError("empty Neo4j should raise")
    except FileNotFoundError:
        pass

    assert load_graph(project_root=root).source.startswith("files")
    empty = root / "empty"
    empty.mkdir()
    try:
        load_graph(project_root=empty)
        raise AssertionError("no graph should raise")
    except FileNotFoundError as exc:
        assert "neo4j_full_paper.json" in str(exc)
    try:
        load_graph("nonsense", project_root=root)
        raise AssertionError("bad source should raise")
    except ValueError:
        pass
    print("PASS — Neo4j source (read-only, same answers as the files), load_graph auto/errors")


class _Block(types.SimpleNamespace):
    pass


class FakeClaude:
    """Scripted stand-in for anthropic.Anthropic: replays tool calls, then a final answer."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.messages = self

    def create(self, **kw):
        self.requests.append(json.loads(json.dumps(kw, default=str)))
        step = self.script.pop(0)
        usage = types.SimpleNamespace(input_tokens=100, output_tokens=20, cache_read_input_tokens=80)
        if step[0] == "tool":
            blocks = [_Block(type="text", text="Let me look that up."),
                      *[_Block(type="tool_use", id=f"tu_{len(self.requests)}_{i}", name=n, input=a) for i, (n, a) in enumerate(step[1])]]
            return types.SimpleNamespace(content=blocks, stop_reason="tool_use", usage=usage)
        return types.SimpleNamespace(content=[_Block(type="text", text=step[1])], stop_reason="end_turn", usage=usage)


def test_chat(g, root: Path):
    from src.chatbot import TOOLS, GraphChat, run_tool
    minimal = {"paper_summary": {"paper_id": "QM900"}, "material_profile": {"material": "CsV3Sb5"},
               "compare_property": {"property": "magnetoresistance"}, "search_paper_text": {"query": "flux"},
               "materials_project_lookup": {"formula": "CsV3Sb5"}, "materials_project_link": {"material": "Ni3In2S2"},
               "materials_project_details": {"mp_id": "mp-2002"}}
    for t in TOOLS:
        r = run_tool(g, t["name"], minimal.get(t["name"], {}))
        assert "error" not in r, (t["name"], r)
    assert "error" in run_tool(g, "material_profile", {})

    fake = FakeClaude([
        ("tool", [("find_measurements", {"property": "magnetoresistance", "min_value": 100, "unit": "%"}),
                  ("find_claims", {"material": "Ni3In2S2"})]),
        ("final", "Ni3In2S2 shows 120% MR at 2 K and 9 T [2026_QM901_Ni3In2S2_transport, p. 1] (unreviewed)."),
        ("final", "The authors only suggest it is a topological semimetal."),
    ])
    chat = GraphChat(g, client=fake, log_dir=root / "logs")
    r = chat.ask("Which materials exceed 100% MR, and what do the authors claim about them?")
    assert "120%" in r["answer"] and [c["name"] for c in r["tool_calls"]] == ["find_measurements", "find_claims"]
    results = fake.requests[1]["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["tu_1_0", "tu_1_1"]
    assert "Magnetoresistance of Ni3In2S2 was 120%" in results[0]["content"], "results carry the verbatim sentence"
    assert "topological semimetal" in results[1]["content"] and "suggest" in results[1]["content"]
    second = fake.requests[1]
    assert second["system"][0]["cache_control"] and second["tools"][-1]["cache_control"]
    assert "UnboundQuantities" in second["system"][0]["text"] and any(t["name"] == "find_claims" for t in second["tools"])
    r2 = chat.ask("Is that established?")
    assert "suggest" in r2["answer"] and len(fake.requests[2]["messages"]) == 5
    chat.reset()
    assert chat.messages == []
    log = (next((root / "logs").glob("*.jsonl"))).read_text(encoding="utf-8").splitlines()
    assert len(log) == 2 and json.loads(log[0])["graph"].startswith("files")
    loop = FakeClaude([("tool", [("graph_stats", {})])] * 20)
    assert "maximum number of tool calls" in GraphChat(g, client=loop, log_dir=root / "logs").ask("loop")["answer"]
    # GraphChat loads the graph itself when none is given
    assert GraphChat(client=FakeClaude([]), project_root=root, log_dir=root / "logs").kg.source.startswith("files")
    print("PASS — chatbot: every tool dispatches, tool loop, sentences in results, caching, multi-turn, logging")


def test_api(root: Path):
    if importlib.util.find_spec("httpx") is None or importlib.util.find_spec("fastapi") is None:
        print("SKIP API test: fastapi/httpx not installed")
        return
    import src.api as api
    from fastapi.testclient import TestClient
    os.environ.pop("GRAPH_DIR", None)
    os.environ["GRAPH_SOURCE"] = "files"
    real_load = api.load_graph
    api.load_graph = lambda source, graph_dir=None: real_load(source, graph_dir, project_root=root)
    try:
        api.kg.cache_clear()
        c = TestClient(api.app)
        assert c.get("/stats").json()["papers"] == 2
        assert c.get("/materials", params={"elements": ["Ni", "S"]}).json()["materials"][0]["name"] == "Ni3In2S2"
        assert c.get("/materials/CsV3Sb5").json()["found"]
        assert c.get("/measurements", params={"property": "magnetoresistance", "min_value": 100, "unit": "%"}).json()["count"] == 1
        assert c.get("/claims", params={"q": "topological"}).json()["count"] == 1
        assert c.get("/synthesis", params={"process": "flux"}).json()["count"] == 1
        assert c.get("/search", params={"q": "self-flux"}).json()["count"] >= 1
        assert c.get("/papers/QM900").json()["found"]
        from src.chatbot import GraphChat
        api._sessions["s1"] = GraphChat(api.kg(), client=FakeClaude([("final", "Two papers.")]), log_dir=root / "logs")
        r = c.post("/chat", json={"question": "How many papers?", "session_id": "s1"}).json()
        assert r["answer"] == "Two papers." and r["session_id"] == "s1"
    finally:
        api.load_graph = real_load
        api.kg.cache_clear()
        os.environ.pop("GRAPH_SOURCE", None)
    print("PASS — API: stats, materials, measurements, claims, synthesis, search, papers, chat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owl", type=Path, default=ROOT / "ontology" / "matsci-v11-evidence-context-enriched.owl")
    ap.add_argument("--index", type=Path, default=ROOT / "ontology" / "v6" / "scientific_review_index.json")
    args = ap.parse_args()
    for p in (args.owl, args.index):
        if not p.exists():
            raise SystemExit(f"{p} not found (unzip 'compressed neo4j and ontology.zip' into the project root).")
    from src.paper_graph import PaperGraph
    with tempfile.TemporaryDirectory(prefix="synthgraph-chat-test-") as tmp:
        root = Path(tmp)
        build_packages(root, args.owl.resolve(), args.index.resolve())
        g = PaperGraph.from_files(project_root=root)
        test_queries(g, root)
        test_neo4j_and_loader(PaperGraph.from_files(project_root=root), root)
        test_chat(g, root)
        test_api(root)
    print("PASS — no API key, network, Neo4j or paid calls")


if __name__ == "__main__":
    main()
