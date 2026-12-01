"""Offline test for the graph queries, the chatbot loop and the API.

Run from the project root:
    python scripts/test_chatbot.py --owl ontology/matsci-v11-provenance-enriched.owl

Builds a real exported graph from two generated PDFs with the offline pipeline (algorithmic mode, a
fake Claude for the context calls), then tests src/queries.py, src/chatbot.py with a scripted fake
Claude client, and src/api.py with FastAPI's test client. No API key, network or Neo4j needed.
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
        "Results", "Magnetoresistance of CsV3Sb5 was 45% at 2 K and 9 T."],
    "2026_QM901_Ni3In2S2_transport": [
        "Weak antilocalization in Ni3In2S2", "Methods",
        "Single crystals of Ni3In2S2 were grown by chemical vapor transport at 1073 K.",
        "Ni3In2S2 crystallizes in the space group R-3m.",
        "Results", "Magnetoresistance of Ni3In2S2 was 120% at 2 K and 9 T.",
        "The residual resistivity ratio of Ni3In2S2 was 35."],
}


def build_graph(root: Path, owl: Path):
    from reportlab.pdfgen import canvas
    if importlib.util.find_spec("anthropic") is None:
        sys.modules["anthropic"] = types.SimpleNamespace(transform_schema=lambda s: s.model_json_schema())
    from src.pipeline.config import Config
    from src.pipeline.runner import Pipeline
    for name, lines in PAPERS.items():
        pdf = root / "data" / "publications" / f"{name}.pdf"
        pdf.parent.mkdir(parents=True, exist_ok=True)
        c = canvas.Canvas(str(pdf), pagesize=(612, 792))
        for i, t in enumerate(lines):
            c.setFont("Helvetica-Bold" if i == 0 or t in ("Methods", "Results") else "Helvetica", 13 if i == 0 else 11)
            c.drawString(46, 740 - 24 * i, t)
        c.save()

    def mock(label, schema, task, document):
        if label.startswith("alg_context3a"):
            return {"entities": [], "contextual_links": [], "assessments": []}
        if label.startswith("alg_context3b"):
            return {"applications": [], "comparisons": [], "assessments": []}
        raise AssertionError("unexpected model call " + label)
    cfg = Config(project_root=root, ontology_file=owl, profile_file=ROOT / "ontology" / "slice_manifest.json",
                 parser="pdfplumber", table_vision="never", allow_live_calls=False, extraction_mode="algorithmic")
    pl = Pipeline(cfg, mock_responder=mock)
    run = pl.run_all(until="resolve")
    assert not run["errors"], run["errors"]
    pl.export(run["results"])
    return cfg, pl


# Fake Materials Project: CsV3Sb5 has one entry; Ni3In2S2 has two polymorphs (the paper states R-3m).
def _mp_doc(mid, formula, sg, number, ehull):
    return {"material_id": mid, "formula_pretty": formula, "energy_above_hull": ehull, "is_stable": ehull == 0,
            "theoretical": False, "deprecated": False, "band_gap": 0.0, "database_IDs": {},
            "symmetry": {"symbol": sg, "number": number, "crystal_system": "Hexagonal"}}


FAKE_MP = {"CsV3Sb5": [_mp_doc("mp-1001", "CsV3Sb5", "P6/mmm", 191, 0.0)],
           "Ni3In2S2": [_mp_doc("mp-2002", "Ni3In2S2", "R-3m", 166, 0.0), _mp_doc("mp-2003", "Ni3In2S2", "P-1", 2, 0.04)]}
MP_CALLS = []


def fake_mp_search(formulas):
    """Like the real MP formula search, match by composition (In2Ni3S2 == Ni3In2S2)."""
    from pymatgen.core import Composition
    MP_CALLS.append(list(formulas))
    want = {Composition(f).reduced_formula for f in formulas}
    return [d for k, v in FAKE_MP.items() if Composition(k).reduced_formula in want for d in v]


def fake_mp_details(mp_id):
    MP_CALLS.append(["details", mp_id])
    doc = next((d for v in FAKE_MP.values() for d in v if d["material_id"] == mp_id), None)
    return doc and {**doc, "ordering": "FM", "is_magnetic": True, "total_magnetization": 0.9, "density": 6.1,
                    "formation_energy_per_atom": -0.35, "is_metal": True, "bulk_modulus": {"vrh": 61.0}}


def fake_lookup(root: Path):
    from src.pipeline.materials_link import MPLookup
    return MPLookup(root / "data" / "cache" / "mp", api_key="", search_fn=fake_mp_search, details_fn=fake_mp_details)


def test_queries(root: Path):
    from src.queries import KnowledgeGraph
    kg = KnowledgeGraph.load(project_root=root)
    assert kg.graph_dir.name == "candidates", "default must be the candidates graph (unreviewed facts included)"
    s = kg.stats()
    assert s["counts"]["Paper"] == 2 and s["counts"]["Material"] >= 2 and s["counts"]["Measurement"] >= 2, s
    # Formula in any spelling; element filter
    assert [m["name"] for m in kg.find_materials("Sb5V3Cs")["materials"]] == ["CsV3Sb5"]
    assert {m["name"] for m in kg.find_materials(elements=["Ni", "S"])["materials"]} == {"Ni3In2S2"}
    prof = kg.material_profile("csv3sb5")
    assert prof["found"] and prof["measurements"] and prof["synthesis"]
    me = prof["measurements"][0]
    assert me["status"] == "needs_review" and me["evidence"][0]["quote"].startswith("Magnetoresistance of CsV3Sb5")
    assert me["paper_title"] == "Superconductivity in kagome CsV3Sb5 single crystals"
    assert {p["value_text"] for p in prof["synthesis"][0]["parameters"]} >= {"1123 K"}
    # Unit-converted value filter (percent -> fraction) and property match
    hi = kg.find_measurements(property="magnetoresistance", min_value=100, unit="%")
    assert [m["materials"] for m in hi["measurements"]] == [["Ni3In2S2"]], hi
    assert kg.find_measurements(property="magnetoresistance", max_value=1, unit="")["count"] in (0, 1, 2)
    cmp_ = kg.compare_property("magnetoresistance")
    assert set(cmp_["by_material"]) == {"CsV3Sb5", "Ni3In2S2"}
    assert kg.synthesis_routes(process="chemical vapor transport")["count"] >= 1
    hits = kg.search_text("chemical vapor transport")["results"]
    assert hits and hits[0]["paper_id"] == "2026_QM901_Ni3In2S2_transport" and hits[0]["page"] == 1
    assert kg.paper_summary("QM901")["found"] and not kg.paper_summary("QM9")["found"]
    assert not kg.material_profile("unobtainium")["found"]
    # Materials Project, before any pipeline linking: matched at query time
    assert not kg.mp_lookup("XRD2")["found"]
    kg.__dict__["_mp"] = fake_lookup(root)
    mp = kg.mp_lookup("CsV3Sb5")
    assert mp["found"] and mp["entries"][0]["material_id"] == "mp-1001" and "computed" in mp["note"]
    n = len(MP_CALLS)
    assert kg.mp_lookup("CsV3Sb5")["found"] and len(MP_CALLS) == n, "MP responses must be cached"
    link = kg.mp_link("Ni3In2S2")
    assert link["status"] == "linked" and link["mp_id"] == "mp-2002" and link["match_basis"] == "space_group", link
    assert link["source"].endswith("matched at query time") and link["space_group_evidence"][0]["symbol"] == "R-3m"
    assert link["space_group_evidence"][0]["paper_id"] == "2026_QM901_Ni3In2S2_transport"
    assert kg.mp_link("CsV3Sb5")["match_basis"] == "unique_formula"
    prof_mp = kg.material_profile("Ni3In2S2")["materials_project"]
    assert prof_mp["mp_id"] == "mp-2002" and len(prof_mp["candidates"]) <= 5
    det = kg.mp_details("mp-2002")
    assert det["found"] and det["ordering"] == "FM" and det["bulk_modulus_vrh_gpa"] == 61.0 and det["units"]["density"] == "g/cm^3"
    n = len(MP_CALLS)
    assert kg.mp_details("mp-2002")["found"] and len(MP_CALLS) == n, "details must be cached"
    assert not kg.mp_details("not-an-id")["found"]
    print("PASS — queries: materials, profile, unit-aware measurements, compare, synthesis, text search, MP")
    return kg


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


def test_pipeline_linking(root: Path, pl):
    """The pipeline's materials_link stage puts MPEntry nodes in the export; queries then use them."""
    from src.queries import KnowledgeGraph
    from src.pipeline.runner import load_results
    pl.__dict__["mp_lookup"] = fake_lookup(root)
    results = pl.link_materials(load_results(pl.cfg.outputs_dir))
    statuses = {r["reduced_formula"]: (r["status"], r["mp_id"]) for res in results.values()
                for r in res.get("materials_link", {}).get("links", [])}
    assert statuses == {"CsV3Sb5": ("linked", "mp-1001"), "In2Ni3S2": ("linked", "mp-2002")}, statuses
    info = pl.export(results)
    assert info["materials_link_rows"] == 2
    kg = KnowledgeGraph.load(project_root=root)
    assert kg.stats()["counts"]["MPEntry"] == 2
    link = kg.mp_link("CsV3Sb5")
    assert link["source"] == "graph (linked during processing)" and link["entries"][0]["mp_id"] == "mp-1001"
    assert link["entries"][0]["match_basis"] == "unique_formula" and "computed" in link["note"]
    assert kg.material_profile("Ni3In2S2")["materials_project"]["entries"][0]["mp_id"] == "mp-2002"
    print("PASS — pipeline linking: materials_link stage -> MPEntry nodes -> chatbot queries use the graph link")
    return kg


def test_chat(kg, root: Path):
    from src.chatbot import TOOLS, GraphChat, run_tool
    # Every advertised tool dispatches without error on minimal arguments.
    minimal = {"paper_summary": {"paper_id": "QM900"}, "material_profile": {"material": "CsV3Sb5"},
               "compare_property": {"property": "magnetoresistance"}, "search_paper_text": {"query": "flux"},
               "materials_project_lookup": {"formula": "CsV3Sb5"}, "materials_project_link": {"material": "Ni3In2S2"},
               "materials_project_details": {"mp_id": "mp-2002"}}
    for t in TOOLS:
        r = run_tool(kg, t["name"], minimal.get(t["name"], {}))
        assert "error" not in r, (t["name"], r)
    assert "error" in run_tool(kg, "material_profile", {})  # bad call comes back as data, not an exception

    kg.__dict__["_mp"] = fake_lookup(root)
    mp_chat = FakeClaude([("tool", [("materials_project_link", {"material": "Ni3In2S2"}),
                                    ("materials_project_details", {"mp_id": "mp-2002"})]),
                          ("final", "Ni3In2S2 corresponds to mp-2002 (R-3m, computed).")])
    rmp = GraphChat(kg, client=mp_chat, log_dir=root / "logs").ask("Is Ni3In2S2 in Materials Project?")
    sent = mp_chat.requests[1]["messages"][-1]["content"]
    assert '"mp-2002"' in sent[0]["content"] and "linked" in sent[0]["content"] and '"FM"' in sent[1]["content"]
    assert [c["name"] for c in rmp["tool_calls"]] == ["materials_project_link", "materials_project_details"]
    fake = FakeClaude([
        ("tool", [("material_profile", {"material": "CsV3Sb5"}),
                  ("find_measurements", {"property": "magnetoresistance", "min_value": 100, "unit": "%"})]),
        ("final", "CsV3Sb5 shows 45% MR at 2 K and 9 T [2026_QM900_Kagome_CsV3Sb5_growth, p. 1] (unreviewed)."),
        ("final", "Ni3In2S2 has the larger value, 120% [2026_QM901_Ni3In2S2_transport, p. 1]."),
    ])
    chat = GraphChat(kg, client=fake, log_dir=root / "logs")
    r = chat.ask("What do we know about CsV3Sb5, and which materials exceed 100% MR?")
    assert "45%" in r["answer"] and [c["name"] for c in r["tool_calls"]] == ["material_profile", "find_measurements"]
    second = fake.requests[1]
    results = second["messages"][-1]["content"]
    assert [x["tool_use_id"] for x in results] == ["tu_1_0", "tu_1_1"], "tool results must answer each tool_use id"
    assert "Magnetoresistance of CsV3Sb5 was 45%" in results[0]["content"], "results carry the verbatim quote"
    assert "Ni3In2S2" in results[1]["content"]
    assert second["system"][0]["cache_control"] and second["tools"][-1]["cache_control"], "prompt caching on"
    assert all(set(b) <= {"type", "text", "id", "name", "input"} for b in second["messages"][1]["content"])
    # Multi-turn: history kept; reset clears it
    r2 = chat.ask("Which one is larger?")
    assert "120%" in r2["answer"] and len(fake.requests[2]["messages"]) == 5
    chat.reset()
    assert chat.messages == []
    logs = list((root / "logs").glob("*.jsonl"))
    assert logs and len(logs[0].read_text(encoding="utf-8").splitlines()) == 3
    # Runaway tool loops stop
    loop = FakeClaude([("tool", [("graph_stats", {})])] * 20)
    stopped = GraphChat(kg, client=loop, log_dir=root / "logs").ask("loop")
    assert "maximum number of tool calls" in stopped["answer"]
    print("PASS — chatbot: tool loop, tool_result ids, quotes in results, caching, multi-turn, logging, loop limit")


def test_api(root: Path):
    if importlib.util.find_spec("httpx") is None:
        print("SKIP API test: httpx not installed")
        return
    os.environ["GRAPH_DIR"] = str(root / "data" / "graph" / "candidates")
    from fastapi.testclient import TestClient
    import src.api as api
    api.kg.cache_clear()
    c = TestClient(api.app)
    assert c.get("/health").json() == {"status": "ok"}
    assert c.get("/stats").json()["counts"]["Paper"] == 2
    assert c.get("/materials", params={"elements": ["Ni", "S"]}).json()["materials"][0]["name"] == "Ni3In2S2"
    assert c.get("/materials/CsV3Sb5").json()["found"]
    assert c.get("/measurements", params={"property": "magnetoresistance", "min_value": 100, "unit": "%"}).json()["count"] == 1
    assert c.get("/search", params={"q": "self-flux"}).json()["count"] >= 1
    assert c.get("/papers/QM900").json()["found"]
    assert c.get("/materials/Ni3In2S2/materials-project").json()["entries"][0]["mp_id"] == "mp-2002"
    from src.chatbot import GraphChat
    api._sessions["s1"] = GraphChat(api.kg(), client=FakeClaude([("final", "Two papers.")]), log_dir=root / "logs")
    r = c.post("/chat", json={"question": "How many papers?", "session_id": "s1"}).json()
    assert r["answer"] == "Two papers." and r["session_id"] == "s1"
    print("PASS — API: stats, materials, profile, measurements, search, papers, chat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owl", type=Path, default=ROOT / "ontology" / "matsci-v11-provenance-enriched.owl")
    args = ap.parse_args()
    if not args.owl.exists():
        raise SystemExit(f"{args.owl} not found: build it with scripts/build_evidence_ontology.py and "
                         "scripts/build_claim_provenance_owl.py")
    with tempfile.TemporaryDirectory(prefix="synthgraph-chat-test-") as tmp:
        root = Path(tmp)
        _, pl = build_graph(root, args.owl.resolve())
        test_queries(root)
        kg = test_pipeline_linking(root, pl)
        test_chat(kg, root)
        test_api(root)
    print("PASS — no API key, network, Neo4j or paid calls")


if __name__ == "__main__":
    main()
