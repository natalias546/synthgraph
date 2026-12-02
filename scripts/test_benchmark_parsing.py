"""Integration regressions over the four notebook benchmark exports."""
import json
from pathlib import Path
import unittest
import os


class ParserRules(unittest.TestCase):
    def test_mixed_clause(self):
        from src.pipeline.graph_first import _seed_registry
        from src.pipeline.paragraph_parser import parse_paragraphs
        text = "Crystal #B_3 annealed under 600 K exhibited a magnetic susceptibility drop near 105 K."
        source = {"semantic_evidence":[dict(id="P1:s1",paragraph_id="P1",section_id="R",section_role="results",source_kind="text",sentence=text)]}
        events = parse_paragraphs("example", source)["events"]
        anneal, = [e for e in events if e["event_type"]=="Annealing"]
        self.assertEqual([c["span"]["quote"].strip() for c in anneal["conditions"]],["600 K"])
        result, = _seed_registry("example",source)["pass2"]["measurements"]
        self.assertEqual((result["property_name_in_text"],result["value_text"],result["unit"]),
                         ("magnetic susceptibility drop","105","K"))

    def test_compound_unit_spellings(self):
        from src.pipeline.result_clauses import UNIT
        from src.pipeline.organization.organizer import value_from_quote
        import re
        for unit in ("J mol^{-1} K^{-1}", "J mol⁻¹ K⁻¹", "J mol-1 K-1"):
            with self.subTest(unit=unit):
                self.assertIsNotNone(re.fullmatch(UNIT,unit))
                parsed=value_from_quote("0.41 "+unit)
                self.assertEqual((parsed["value"],parsed["unit"]),(0.41,unit))

    def test_shared_unit_registry(self):
        from src.pipeline.scientific_context import quantities
        from src.pipeline.organization.organizer import value_from_quote
        for raw, name in (("1.85mmol/L", "MillimolePerLitre"), ("6.5 µΩ cm", "MicroohmCentimetre"),
                          ("6.5 μΩ cm", "MicroohmCentimetre"), ("0.41 J mol⁻¹ K⁻¹", "JoulePerMoleKelvin"),
                          ("0.41 J mol^{-1} K^{-1}", "JoulePerMoleKelvin")):
            with self.subTest(raw=raw):
                q, = quantities(raw)
                self.assertEqual(q["text"], raw)
                self.assertEqual(q["unit_iri"], "urn:synthgraph:unit:" + name)
                self.assertEqual(value_from_quote(raw)["unit_iri"], q["unit_iri"])
        self.assertEqual(quantities("1.85 mmol/unknown")[0]["unit_status"], "unresolved")
        self.assertNotEqual(value_from_quote("1 mK")["unit_iri"], value_from_quote("1 MK")["unit_iri"])

    def test_scientific_magnitudes_and_durations(self):
        from src.pipeline.docling_ingest import _restore_unit_powers
        from src.pipeline.scientific_context import quantities
        from src.pipeline.organization.organizer import value_from_quote
        flat = "conductivity reaching 10 3 S/cm at 300 K"
        glyphs = "conductivity reaching 10^{3}S/cm at 300K"
        fixed = _restore_unit_powers(flat, glyphs)
        self.assertIn("10^{3}", fixed)
        self.assertEqual(_restore_unit_powers(flat, flat), flat)
        for text, expected in [(fixed, 1000), (flat, None), ("10⁴ S/cm", 10000),
                               ("2×10^{-2}mol/L", 0.02), ("1.5e-3 s", 0.0015),
                               ("one week", 1), ("2 days", 2), ("3 seconds", 3), ("4 minutes", 4)]:
            with self.subTest(text=text):
                quote = quantities(text)[0]["text"]
                self.assertEqual(value_from_quote(quote)["value"], expected)
                if text == flat:
                    self.assertEqual(quote, "10 3 S/cm")

    def test_unresolved_unit_review(self):
        from src.pipeline.organization.organizer import value_from_quote
        from src.pipeline.paper_inspection import unresolved_units
        from src.pipeline.scientific_context import quantities
        for unit in ("J kg⁻¹", "J kg^{-1}", "mmol/mL", "J/(kg K)", "J·kg⁻¹", "dyn"):
            sentence = f"The value was 5 {unit} after processing."
            q, = quantities(sentence)
            self.assertEqual(sentence[q["span_start"]:q["span_end"]], "5 " + unit)
            self.assertEqual(q["unit"], unit)
            value = value_from_quote(q["text"])
            self.assertEqual((value["value"], value["unit"], value["unit_iri"]), (5, unit, None))
            review, = unresolved_units({"s1": {"id": "s1", "sentence": sentence}})
            self.assertEqual(review["occurrences"][0]["quote"], q["text"])
        q, = quantities("5 J was released.")
        self.assertEqual(q["unit_iri"], "urn:synthgraph:unit:Joule")

    def test_prefix_separator_and_exponent(self):
        from src.pipeline.organization.organizer import value_from_quote
        from src.pipeline.scientific_context import quantities
        for raw, name, scale in (("kV","Kilovolt",3), ("mV","Millivolt",-3),
                                 ("MV","Megavolt",6), ("fs","Femtosecond",-15),
                                 ("S cm⁻¹","SiemensPerCentimetre",2),
                                 ("S·cm^{-1}","SiemensPerCentimetre",2),
                                 ("S/cm","SiemensPerCentimetre",2)):
            with self.subTest(unit=raw):
                sentence = f"The reported value was 5 {raw}."
                q, = quantities(sentence)
                self.assertEqual(q["unit"], raw)
                v = value_from_quote(sentence[q["span_start"]:q["span_end"]])
                self.assertEqual((v["unit"], v["unit_iri"], v["unit_prefix_power10"]),
                                 (raw, "urn:synthgraph:unit:" + name, scale))
                self.assertEqual(v["unit_factors"], q["unit_factors"])
        factor = value_from_quote("5 S cm⁻¹")["unit_factors"][1]
        self.assertEqual((factor["separator"],factor["prefix_name"],factor["base_symbol"],
                          factor["power_text"],factor["exponent"]), (" ","centi","m","⁻¹",-1))

    def test_reference_ids_and_flattened_fluence(self):
        from src.pipeline.scientific_context import quantities
        text = "Figure 1g, Fig. 2g,h, HB-3A and S-XV-ST-6370A used 2g, 3A and 3.12 J cm -2."
        rows = quantities(text)
        self.assertEqual([q["text"] for q in rows], ["2g","3A","3.12 J cm -2"])
        self.assertEqual(rows[-1]["unit_factors"][-1]["exponent"], -2)

    def test_shared_values_and_context_exclusions(self):
        from src.pipeline.scientific_context import quantities
        from src.pipeline.organization.organizer import value_from_quote
        for raw, numbers, relation in [("-500 to -300 ppm", [-500,-300], "range"),
                                       ("−12 and −3 ppm", [-12,-3], "listed"),
                                       ("1.6 K-100 K", [1.6,100], "range")]:
            q, = quantities(raw)
            self.assertEqual(q["text"], raw)
            self.assertEqual(q["values"], numbers)
            self.assertEqual(value_from_quote(raw)["relation"], relation)
        pressures = quantities("at 40.2 GPa and -0.88 at 49.5 GPa")
        self.assertEqual([q["text"] for q in pressures], ["40.2 GPa", "49.5 GPa"])
        rows = quantities("Apreo 2S measured orbital 3d electrons at 8 K^{24}. Fluence was 5 J cm⁻².")
        self.assertEqual([q["text"] for q in rows], ["8 K","5 J cm⁻²"])
        self.assertEqual(rows[-1]["unit_factors"][-1]["exponent"], -2)
        self.assertEqual(quantities("aged for 3d at room temperature")[0]["unit"], "d")

    def test_five_paper_unit_alignments(self):
        from src.pipeline.organization.organizer import value_from_quote
        from src.pipeline.scientific_context import quantities
        cases = {"K/min":"KelvinPerMinute", "µV/K":"MicrovoltPerKelvin", "μV K⁻¹":"MicrovoltPerKelvin",
                 "mm/h":"MillimetrePerHour", "mmh -1":"MillimetrePerHour", "kW":"Kilowatt",
                 "mA":"Milliampere", "μA":"Microampere", "mPa":"Millipascal", "mm^{2}":"SquareMillimetre",
                 "K/mm":"KelvinPerMillimetre", "kΩ":"Kiloohm", "Ω-1 cm-1":"SiemensPerCentimetre",
                 "e^{2}/h":"ElementaryChargeSquaredPerPlanckConstant"}
        for unit, name in cases.items():
            with self.subTest(unit=unit):
                q, = quantities("5 " + unit)
                self.assertEqual(q["unit"], unit)
                self.assertEqual(q["unit_iri"], "urn:synthgraph:unit:" + name)
                self.assertEqual(value_from_quote(q["text"])["unit_iri"], q["unit_iri"])
        self.assertIsNone(value_from_quote("1 µVK^{-1} T")["unit_iri"])

    def test_uncertain_coefficient(self):
        from src.pipeline.scientific_context import quantities
        from src.pipeline.organization.organizer import value_from_quote
        for raw in ("3.24±0.08×10-6 µΩcmK-3", "3.24 ± 0.08 × 10⁻⁶ µΩ cm K⁻³"):
            q, = quantities("α = " + raw + ".")
            self.assertEqual(q["text"], raw)
            v = value_from_quote(q["text"])
            self.assertEqual((v["value"],v["uncertainty"]), (3.24e-6,8e-8))
            self.assertEqual([t["exponent"] for t in v["unit_factors"]], [1,1,-3])
            self.assertEqual(v["unit_status"], "resolved")
        self.assertEqual(value_from_quote("5.99(5) mJ mol^{-1} K^{-2}")["uncertainty"], 0.05)
        self.assertEqual(quantities("2×10-6 s")[0]["value"],2e-6)
        self.assertEqual(quantities("10–6 s")[0]["values"],[10,6])
        for unit in ("mJ mol^{-1} K^{-4}", "mm^{-1}", "Å^{3}", "μm^{3}", "MHz", "eV/Å", "pA"):
            self.assertEqual(value_from_quote("1 "+unit)["unit_status"], "resolved")

    def test_pdf_scripts(self):
        from src.pipeline.docling_ingest import _restore_unit_powers, _native_scripts
        from types import SimpleNamespace as Obj
        def ref(obj):
            return Obj(resolve=lambda doc: obj)
        runs = [ref(Obj(text=t, formatting=Obj(script=k))) for t,k in
                [("J","baseline"),("c","sub"),(" = 10","baseline"),("-12","super")]]
        item = Obj(children=[ref(Obj(label="inline", children=runs))])
        self.assertEqual(_native_scripts(item,None), "J_{c} = 10^{-12}")
        flat = "density J c was 10 6 A/cm 2 at low temperatures"
        glyph = "density J_{c} was 10^{6} A/cm^{2} at low temperatures"
        self.assertEqual(_restore_unit_powers(flat,glyph),glyph)
        self.assertEqual(_restore_unit_powers(flat,flat),flat)
        from src.pipeline.organization.organizer import value_from_quote
        self.assertEqual(value_from_quote("10^{6} A/cm^{2}")["value"],1000000)
        self.assertEqual(value_from_quote("~ 10^{6} A/cm^{2}")["value"],1000000)

    def test_missing_transport_bindings(self):
        from src.pipeline.measurement_binding import missing_observation, binding_request
        examples = [
            ("The conductivity of Cu3BHT was 10^{3} S/cm at 300K, increasing to 10^{4} S/cm at 2 K.",
             [(1000, "Cu3BHT", "300K"), (10000, "Cu3BHT", "2 K")]),
            ("The room-temperature resistivity of Ni3Sn along the c axis was 6.5 µΩ cm.",
             [(6.5, "Ni3Sn", "room-temperature")])]
        for sentence, expected in examples:
            binding = missing_observation({"id":"s1","sentence":sentence},{},[])
            candidates = {c["id"]:c for c in binding["candidates"]}
            self.assertEqual([(candidates[r["value_id"]]["value"], candidates[r["specimen_id"]]["quote"],
                               candidates[r["temperature_id"]]["quote"]) for r in binding["proposed"]], expected)
            for c in candidates.values():
                self.assertEqual(sentence[c["start"]:c["end"]],c["quote"])
            request = binding_request({"measurement_binding":binding},300)
            self.assertIn("observations",request["tools"][0]["input_schema"]["properties"])
        self.assertIsNone(missing_observation({"id":"s1","sentence":"The conductivity was discussed."},{},[]))

    def test_ground_state_vs_grinding(self):
        from src.pipeline.event_classifier import classify
        self.assertFalse(any(h["type"]=="Grinding" for h in classify("A magnetic ground state was observed.")))
        self.assertTrue(any(h["type"]=="Grinding" for h in classify("The crystals were ground into powder.")))


@unittest.skipUnless(os.environ.get("SYNTHGRAPH_BENCHMARK"), "Set SYNTHGRAPH_BENCHMARK to the four-paper output directory")
class BenchmarkResults(unittest.TestCase):
    def paper(self, code):
        root = Path(os.environ["SYNTHGRAPH_BENCHMARK"])
        path, = root.glob(f"extractions/*{code}*/organization/experiment.json")
        return json.loads(path.read_bytes())

    def test_fege(self):
        x = self.paper("QM050")
        nodes = {r["id"]:r for r in x["records"]}
        r, = [r for r in x["contextual_results"] if r["evidence_id"]=="P0025:s3" and "susceptibility" in r["property"]]
        self.assertEqual(r["reported_value"],"around 112 K")
        self.assertEqual(nodes[r["specimen_id"]]["label"],"#A_2")
        anneal, = [n for n in nodes.values() if n["label"]=="Annealing" and r["evidence_id"] in n["evidence_ids"]]
        self.assertEqual([q["span"]["quote"].strip() for q in anneal["data"]["event"]["conditions"]],["573 K"])
        self.assertTrue(any(l["source"]==anneal["id"] and l["target"]==r["specimen_id"] for l in x["relationships"]))
        self.assertFalse(any(r.get("reported_value")=="around 96 K" and r["property"]=="anomaly" for r in x["contextual_results"]))
        self.assertTrue(x["reported_methods"])
        growth, = [n for n in nodes.values() if n["label"]=="Crystal growth" and "P0016:s7" in n["evidence_ids"]]
        self.assertIn("12 days",[q["span"]["quote"] for q in growth["data"]["event"]["conditions"]])

    def test_entropy(self):
        x = self.paper("QM093")
        r, = [r for r in x["contextual_results"] if "entropy change" in r["property"] and r.get("value_id")]
        v = next(n["data"]["value"] for n in x["records"] if n["id"]==r["value_id"])
        self.assertEqual(v["value"],0.41)
        self.assertEqual(v["unit"],"J mol^{-1} K^{-1}")
        panels={l["panel"] for l in x["visual_references"]["links"] if l["evidence_id"]==r["evidence_id"] and l["number"]=="4"}
        self.assertEqual(panels,{"c","d"})

    def test_ground_state(self):
        x=self.paper("QM110")
        self.assertFalse(any(n["type"]=="ProcessRun" and n["label"]=="Grinding" and
                             "P0010:s3" in n["evidence_ids"] for n in x["records"]))
        self.assertFalse(any(r["property"]=="curves" and r.get("reported_value") for r in x["contextual_results"]))
        mix, = [n for n in x["records"] if n["label"]=="Mixing" and "P0012:s2" in n["evidence_ids"]]
        self.assertEqual([(p["element"],p["parts"]) for p in mix["data"]["charge_ratio"]["parts"]],
                         [("Tb",40),("Ti",3),("Al",1000)])
        self.assertTrue(any(r["property"]=="antiferromagnetic ordering" and "19 K" in (r.get("reported_value") or "") for r in x["contextual_results"]))
        from src.pipeline.event_classifier import classify
        self.assertFalse(any(h["type"]=="Grinding" for h in classify("The magnetic ground-state ordering was observed.")))
        self.assertTrue(any(h["type"]=="Grinding" for h in classify("The crystals were ground into powder.")))

if __name__=="__main__":
    unittest.main()
