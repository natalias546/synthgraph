"""Offline regression test for Materials Project linking (src/pipeline/materials_link.py).

Run from the project root:
    python scripts/test_materials_link.py --owl ontology/matsci-v11-provenance-enriched.owl

No MP API key, network, Claude call or Neo4j is needed: a fake MP search stands in for MPRester.
The unit part runs without an ontology; the end-to-end part (generated PDF -> algorithmic mode ->
materials_link -> export) runs when the OWL file exists.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.materials_link import (MPLookup, link_paper, normalize_formula, parse_space_group,
                                         space_group_cues, write_links_csv)

# Fake MP database: reduced formula -> summary docs (the fields MPRester returns).
def _doc(mid, formula, sg, number, ehull, theoretical=False):
    return {"material_id": mid, "formula_pretty": formula, "energy_above_hull": ehull, "is_stable": ehull == 0,
            "theoretical": theoretical, "deprecated": False, "band_gap": 0.0,
            "symmetry": {"symbol": sg, "number": number, "crystal_system": "Hexagonal"},
            "database_IDs": {"icsd": ["icsd-1"]}}

FAKE_MP = {
    "CsV3Sb5": [_doc("mp-1001", "CsV3Sb5", "P6/mmm", 191, 0.0)],
    "Bi2Se3": [_doc("mp-541837", "Bi2Se3", "R-3m", 166, 0.0), _doc("mp-1002", "Bi2Se3", "Pnma", 62, 0.03)],
    "KV3Sb5": [_doc("mp-1003", "KV3Sb5", "P6/mmm", 191, 0.0), _doc("mp-1004", "KV3Sb5", "Cmcm", 63, 0.05)],
    "Te": [_doc("mp-19", "Te", "P3_121", 152, 0.0)],
    "CoSn": [_doc("mp-1005", "CoSn", "P6/mmm", 191, 0.0)],
}


class FakeSearch:
    def __init__(self):
        self.calls = []

    def __call__(self, formulas):
        self.calls.append(list(formulas))
        return [d for f in formulas for d in FAKE_MP.get(f, [])]


def _material(mid, name, formula=None, status="needs_review"):
    return {"kind": "material", "id": mid, "status": status, "issues": [], "notes": [], "evidence_anchors": [],
            "data": {"id": mid, "name": name, "formula": formula, "aliases": []}}


def test_formulas_and_space_groups():
    ok = {f: normalize_formula(f)["reduced_formula"] for f in ("CsV3Sb5", "Se3Bi2", "Bi₂Se₃", "Fe4O6")}
    assert ok == {"CsV3Sb5": "CsV3Sb5", "Se3Bi2": "Bi2Se3", "Bi₂Se₃": "Bi2Se3", "Fe4O6": "Fe2O3"}, ok
    # pymatgen alone accepts placeholder species X/R/L: these must be rejected as non-formulas.
    for f in ("XRD2", "PR1", "HLN2", "CN2010"):
        assert normalize_formula(f)["status"] == "invalid_formula", f
    for f in ("Bi2-xSbxTe3", "La0.7Sr0.3MnO3", "(Bi,Sb)2Te3", "Bi2Te3-δ"):
        assert normalize_formula(f)["status"] == "variable_composition", f
    assert normalize_formula(None, "tellurium")["reduced_formula"] == "Te"
    assert normalize_formula(None, "silicon nitride")["status"] == "no_formula"
    assert parse_space_group("P63/mmc") == (194, "P6_3/mmc")
    assert parse_space_group("P6₃/mmc") == (194, "P6_3/mmc")
    assert parse_space_group("R3̄m") == (166, "R-3m")
    assert parse_space_group("Fm3m") == (225, "Fm-3m")
    assert parse_space_group("P21/c") == (14, "P2_1/c")
    assert parse_space_group("XRD") is None
    text = ("CsV3Sb5 crystallizes in the hexagonal space group P6/mmm (No. 191). Sample P1 was annealed. "
            "We used XRD and PR1.")
    assert {c["symbol"] for c in space_group_cues(text)} == {"P6/mmm"}, space_group_cues(text)
    print("PASS — formula check (incl. placeholder-species rejection) and space-group cues")


def test_link_policy():
    structure = {"paragraphs": [
        {"id": "P1", "text": "Single crystals of CsV3Sb5 adopt the space group P6/mmm."},
        {"id": "P2", "text": "Bi2Se3 crystallizes in R-3m. KV3Sb5 was also studied."},
        {"id": "P3", "text": "The CoSn crystals have space group P6_3/mmc."},
        {"id": "P4", "text": "Tellurium flux was used."}]}
    resolved = {"items": [
        _material("M1", "CsV3Sb5", "CsV3Sb5"), _material("M2", "Bi2Se3", "Se3Bi2"),
        _material("M3", "KV3Sb5", "KV3Sb5"), _material("M4", "tellurium"),
        _material("M5", "CoSn", "CoSn"), _material("M6", "TaAs", "TaAs"),
        _material("M7", "La0.7Sr0.3MnO3", "La0.7Sr0.3MnO3"), _material("M8", "CN2010", "CN2010"),
        _material("M9", "rejected one", "SiO2", status="rejected")]}
    with tempfile.TemporaryDirectory() as tmp:
        fake = FakeSearch()
        lookup = MPLookup(Path(tmp), api_key="", search_fn=fake)
        out = link_paper(resolved, structure, lookup)
        by = {r["local_id"]: r for r in out["links"]}
        assert "M9" not in by, "rejected items are not linked"
        assert len(fake.calls) == 1, "one batched request per paper"
        assert sorted(fake.calls[0]) == ["Bi2Se3", "CoSn", "CsV3Sb5", "KV3Sb5", "TaAs", "Te"], fake.calls
        assert (by["M1"]["status"], by["M1"]["mp_id"], by["M1"]["match_basis"]) == ("linked", "mp-1001", "unique_formula")
        assert (by["M2"]["status"], by["M2"]["mp_id"], by["M2"]["match_basis"]) == ("linked", "mp-541837", "space_group")
        assert by["M3"]["status"] == "ambiguous" and by["M3"]["mp_id"] is None and len(by["M3"]["candidates"]) == 2
        assert (by["M4"]["status"], by["M4"]["mp_id"]) == ("linked", "mp-19")
        assert by["M5"]["status"] == "space_group_conflict" and by["M5"]["requires_review"]
        assert by["M6"]["status"] == "not_in_mp" and not by["M6"]["requires_review"]
        assert by["M7"]["status"] == "variable_composition" and by["M7"]["requires_review"]
        assert by["M8"]["status"] == "invalid_formula"
        assert all(c["url"].startswith("https://") for r in out["links"] for c in r["candidates"])

        # Cached: the same formulas never trigger a second request (a failing search proves it).
        def boom(_):
            raise AssertionError("cache miss: MP was called again")
        again = link_paper(resolved, structure, MPLookup(Path(tmp), api_key="", search_fn=boom))
        assert [r["status"] for r in again["links"]] == [r["status"] for r in out["links"]]

        rows = write_links_csv({"paperA": out}, Path(tmp) / "links.csv")
        assert rows == 8 and "mp-541837" in (Path(tmp) / "links.csv").read_text(encoding="utf-8-sig")

    # No key, no injected search: never raises; materials are marked for a later lookup.
    with tempfile.TemporaryDirectory() as tmp:
        no_key = link_paper(resolved, structure, MPLookup(Path(tmp), api_key=""))
        statuses = {r["local_id"]: r["status"] for r in no_key["links"]}
        assert statuses["M1"] == "not_looked_up" and statuses["M7"] == "variable_composition", statuses
        assert "MP_API_KEY" in no_key["lookup_error"]
        assert not MPLookup(Path(tmp), api_key="").fingerprint()["can_query"]
    # A failing request is recorded, not raised.
    with tempfile.TemporaryDirectory() as tmp:
        def down(_):
            raise ConnectionError("MP unreachable")
        err = link_paper(resolved, structure, MPLookup(Path(tmp), api_key="x", search_fn=down))
        assert {r["status"] for r in err["links"] if r["formula_check"] == "ok"} == {"lookup_error"}
        assert not list(Path(tmp).rglob("*.json")), "failed lookups must not be cached"
    print("PASS — link policy: unique, space-group pick, ambiguous, conflict, not in MP, cache, no key, errors")


def test_pipeline(owl: Path):
    try:
        from reportlab.pdfgen import canvas
    except ImportError:
        print("SKIP end-to-end: reportlab not installed")
        return
    import importlib.util
    if importlib.util.find_spec("anthropic") is None:
        sys.modules["anthropic"] = types.SimpleNamespace(transform_schema=lambda schema: schema.model_json_schema())
    from src.pipeline.config import Config
    from src.pipeline.runner import Pipeline

    with tempfile.TemporaryDirectory(prefix="synthgraph-mp-test-") as tmp:
        root = Path(tmp)
        pdf = root / "data" / "publications" / "mp_test.pdf"
        pdf.parent.mkdir(parents=True)
        c = canvas.Canvas(str(pdf))
        c.setFont("Helvetica-Bold", 15)
        c.drawString(50, 760, "Kagome metals CsV3Sb5 and KV3Sb5")
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, 725, "Methods")
        c.setFont("Helvetica", 11)
        c.drawString(50, 700, "Single crystals of CsV3Sb5 were grown using a self-flux method at 1123 K.")
        c.drawString(50, 680, "Single crystals of Bi2Se3 with space group R-3m were grown at 1073 K.")
        c.drawString(50, 660, "Single crystals of KV3Sb5 were grown using the same method.")
        c.setFont("Helvetica-Bold", 12)
        c.drawString(50, 625, "Results")
        c.setFont("Helvetica", 11)
        c.drawString(50, 600, "The resistivity of CsV3Sb5 was measured as 0.2 mOhm cm at 3 K.")
        c.save()
        cfg = Config(project_root=root, ontology_file=owl, profile_file=ROOT / "ontology" / "slice_manifest.json",
                     parser="pdfplumber", table_vision="never", figure_vision=False, allow_live_calls=False,
                     extraction_mode="algorithmic", mp_link=True)

        def responder(label, schema, task, document):
            if label.startswith("alg_context3a"):
                return {"entities": [], "contextual_links": [], "assessments": []}
            if label.startswith("alg_context3b"):
                return {"applications": [], "comparisons": [], "assessments": []}
            raise AssertionError("unexpected model stage: " + label)

        pipe = Pipeline(cfg, mock_responder=responder)
        fake = FakeSearch()
        pipe.__dict__["mp_lookup"] = MPLookup(cfg.cache_dir / "mp", api_key="", search_fn=fake)
        out = pipe.run_paper(pdf, until="resolve")
        assert "materials_link" in out, "mp_link=True must run the stage after resolve"
        by = {r["reduced_formula"]: r for r in out["materials_link"]["links"]}
        assert by["CsV3Sb5"]["status"] == "linked" and by["CsV3Sb5"]["mp_id"] == "mp-1001", by.get("CsV3Sb5")
        assert by["Bi2Se3"]["status"] == "linked" and by["Bi2Se3"]["match_basis"] == "space_group", by.get("Bi2Se3")
        assert by["KV3Sb5"]["status"] == "ambiguous", by.get("KV3Sb5")
        n_calls = len(fake.calls)
        assert n_calls == 1, fake.calls
        again = pipe.run_paper(pdf, until="resolve")
        assert len(fake.calls) == n_calls and again["materials_link"] == out["materials_link"], "stage must be cached"

        # The notebook helper reuses the very same saved stage (same fingerprint, no new request).
        linked = pipe.link_materials({out["paper_id"]: dict(out)})
        assert linked[out["paper_id"]]["materials_link"] == out["materials_link"] and len(fake.calls) == n_calls
        from src.pipeline.runner import load_results
        reloaded = load_results(cfg.outputs_dir)
        assert reloaded[out["paper_id"]]["materials_link"] == out["materials_link"]

        info = pipe.export({out["paper_id"]: out})
        graph = cfg.graph_dir / "candidates"
        nodes = [json.loads(line) for line in open(graph / "nodes.jsonl", encoding="utf-8")]
        edges = [json.loads(line) for line in open(graph / "relationships.jsonl", encoding="utf-8")]
        # APOC JSON-lines: nodes carry "labels"/"properties"; relationships carry their type in "label".
        mp_nodes = {n["properties"]["mp_id"]: n for n in nodes if "MPEntry" in n["labels"]}
        assert set(mp_nodes) == {"mp-1001", "mp-541837"}, mp_nodes.keys()
        corr = [e for e in edges if e["label"] == "CORRESPONDS_TO"]
        assert all(e["properties"]["status"] == "automatic_unverified" for e in corr)
        assert all(n["properties"]["data_origin"] == "computed" for n in mp_nodes.values())
        assert len(corr) == 2, corr
        ttl = (graph / "graph.ttl").read_text(encoding="utf-8")
        assert "next-gen.materialsproject.org/materials/mp-1001" in ttl and "seeAlso" in ttl
        review = list(csv.DictReader(open(cfg.graph_dir / "review_queue.csv", encoding="utf-8-sig")))
        mp_rows = [r for r in review if r["kind"] == "mp_link"]
        assert any("KV3Sb5" in r["summary"] and r["status"] == "ambiguous" for r in mp_rows), mp_rows
        assert info["materials_link_rows"] >= 3 and (cfg.graph_dir / "materials_links.csv").exists()

        # Switching linking off leaves extraction and export untouched by MP.
        cfg_off = Config(project_root=root, ontology_file=owl, profile_file=ROOT / "ontology" / "slice_manifest.json",
                         parser="pdfplumber", table_vision="never", figure_vision=False, allow_live_calls=False,
                         extraction_mode="algorithmic", mp_link=False)
        off = Pipeline(cfg_off, mock_responder=responder).run_paper(pdf, until="resolve")
        assert "materials_link" not in off
    print("PASS — end to end: stage after resolve, cached, MPEntry + CORRESPONDS_TO, rdfs:seeAlso, review rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owl", type=Path, default=ROOT / "ontology" / "matsci-v11-provenance-enriched.owl")
    args = ap.parse_args()
    test_formulas_and_space_groups()
    test_link_policy()
    if args.owl.exists():
        test_pipeline(args.owl.resolve())
    else:
        print(f"SKIP end-to-end: {args.owl} not found")
    print("PASS — no MP key, no network, no Claude calls")


if __name__ == "__main__":
    main()
