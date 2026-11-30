"""Independent, paper-specific acceptance checks on the generated Profile A object."""
from pathlib import Path
import json


def verify(experiment, packets, pdf_path=None):
    by_id = {p["packet_id"]:p["payload"] for p in packets}
    nodes = {r["id"]:r for r in experiment["records"]}
    schedules = experiment["thermal_schedules"]
    assert len(schedules)==1
    schedule = schedules[0]
    steps = schedule["steps"]
    observed = [(s["step"],s["heat_to"],s["hold"],s["cool_to"],s["cooling_rate"],s["finish"]) for s in steps]
    assert observed == [
        (1,"500 °C","48 h","room temperature","60 °C/h",None),
        (2,"700 °C","48 h","room temperature","60 °C/h",None),
        (3,"950 °C","24 h","800 °C","1 °C/h","air quenched")], observed
    assert steps[0]["cooling_process_id"]==steps[1]["cooling_process_id"]!=steps[2]["cooling_process_id"]
    edges = {(e["source"],e["type"],e["target"]) for e in experiment["relationships"]}
    for s in steps:
        assert (s["process_id"],"HAS_COOLING_PHASE",s["cooling_process_id"]) in edges
    assert (steps[2]["cooling_process_id"],"PRECEDES",steps[2]["finish_process_id"]) in edges
    source = experiment["evidence"]
    for s in steps:
        text = " ".join(source[i]["sentence"] for i in s["evidence_ids"])
        assert all(x in text for x in (s["heat_to"],s["hold"],s["cool_to"],s["cooling_rate"]))
    results = [r for r in experiment["contextual_results"] if r["property"]=="optical band gap"]
    assert len(results)==1
    r = results[0]
    assert r["reported_value"]=="~ 2.58 eV"
    assert nodes[r["value_id"]]["data"]["value"]["value"]==2.58
    assert nodes[r["value_id"]]["data"]["value"]["unit"]=="eV"
    assert r["reported_value"] in source[r["evidence_id"]]["sentence"]
    assert "Ni3In2S2" in source[r["evidence_id"]]["sentence"]
    assert (r["measurement_id"],"MEASURED_SPECIMEN",r["specimen_id"]) in edges
    assert "synthesized sample" in nodes[r["specimen_id"]]["label"]
    assert "UV-VIS" in source[r["method_evidence_id"]]["sentence"]
    observations = [b for a,k,b in edges if a==r["measurement_id"] and k=="HAS_OBSERVATION"]
    assert len(observations)==1 and (observations[0],"HAS_VALUE",r["value_id"]) in edges
    assert nodes[observations[0]]["data"]["attribution"]=="this_paper"
    mentions = r["derivation_references"]
    assert any(ref["surface"]=="[22]" and ref["evidence_id"]=="P0022:s4" for ref in mentions)
    sources = {e["id"]:e for e in by_id[r["packet_id"]]["evidence"]}
    assert {"P0013:s11","P0022:s1","P0022:s4","P0022:s5"} <= sources.keys()
    assert "Fig. 3b" in sources["P0022:s4"]["text"]
    assert "P0022:s2" not in sources
    assert not any(c["label"]=="the resulting mixture" for c in experiment["concepts"])
    for p in packets:
        for e in p["payload"]["evidence"]:
            assert e["text"]==source[e["id"]]["sentence"]
    assert experiment["validation"]["structurally_valid"]
    if pdf_path:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            page = pdf.pages[1]
            methods = " ".join(page.crop((page.width*.5,0,page.width,page.height)).extract_text().split())
            page = pdf.pages[4]
            results_text = " ".join(page.crop((0,0,page.width*.51,page.height)).extract_text().split())
        for clause in ("500 °C, 700 °C, and 950 °C", "48 h, 48 h and 24 h, respectively",
                       "cooling to room temperature", "60 °C/h in first two steps", "cooled down to 800 °C",
                       "1 °C/h and thereafter, the sample is air quenched"):
            assert clause in methods, clause
        assert "gap is ~ 2.58 eV" in results_text and "direct band gap [22]" in results_text
    return {"heating_steps":observed,"band_gap":r["reported_value"],"method":r["method_description"],
            "derivation_reference":"[22]","packet_count":len(packets)}


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]/"data/extractions"
    output,=root.glob("*QM012*Ni3In2S2*")
    print(verify(json.loads((output/"organization/experiment.json").read_bytes()),
                 json.loads((output/"question_packets.json").read_bytes())))
