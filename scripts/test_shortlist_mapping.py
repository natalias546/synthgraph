"""Offline test for shortlist mapping (src/ontology_resolver/shortlist.py): no API calls.

Run: python scripts/test_shortlist_mapping.py [--owl ontology/<file>.owl]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ontology_loader import Ontology, Profile  # noqa: E402
from src.ontology_resolver import OntologyResolver  # noqa: E402
from src.ontology_resolver.shortlist import ShortlistMapper  # noqa: E402


class FakeLLM:
    """Answers by looking up each term in a table: term -> (candidate label wanted, relation, confidence)."""
    model = "fake"

    def __init__(self, table):
        self.table, self.calls = table, 0

    def ask(self, label, *, system, task, schema, paper_id="_", max_tokens=None):
        self.calls += 1
        picks = []
        for block in task.split("\n\n")[1:]:
            tid, term = re.match(r'TERM (t\d+): "([^"]+)"', block).groups()
            want, relation, conf = self.table.get(term, (None, "none", 0.9))
            labels = re.findall(r"^\s+(\d+)\. (.+?) \[", block, re.M)
            choice = next((int(i) for i, lab in labels if lab == want), 0)
            picks.append({"term_id": tid, "choice": choice, "relation": relation if choice else "none",
                          "confidence": conf, "reason": "test"})
        return schema.model_validate({"picks": picks}).model_dump()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owl", default=str(ROOT / "ontology/matsci-v11-provenance-enriched.owl"))
    owl = Path(ap.parse_args().owl)
    resolver = OntologyResolver(Profile(Ontology(owl), ROOT / "ontology/slice_manifest.json"))
    passes = {"pass1": {"materials": [], "samples": [], "process_steps": [
                  {"id": "PR1", "name_in_text": "annealing in sealed ampoule", "type_term": "annealing (sealed)",
                   "parameters": []},
                  {"id": "PR2", "name_in_text": "zone refining step", "type_term": "zone refining",
                   "parameters": []}]},
              "pass2": {"measurements": [
                  {"id": "ME1", "property_name_in_text": "electrical resistance at 2 K",
                   "property_term": "electrical resistance at low temperature",
                   "technique_name_in_text": "lab-built cryostat measurement", "technique_term": "cryostat measurement"}]},
              "pass3": {"entities": [], "applications": [], "relations": [], "unresolved_terms": []}}
    resolved = resolver.resolve_extraction(passes)
    unresolved = {(r["id"], r["role"]) for r in resolved["ontology_resolution"]
                  if r["status"] in ("missing_class", "ambiguous", "out_of_group")}
    assert ("PR2", "process") in unresolved and ("ME1", "measurement_property") in unresolved, unresolved

    mapper = ShortlistMapper(resolver, None, min_confidence=0.8)
    cands = {e.label for e in mapper.candidates("property", "electrical resistance at low temperature")}
    assert cands, "retrieval should return candidates"
    resistance = next(iter(sorted(c for c in cands if "resist" in c.lower())), None)
    assert resistance, cands

    llm = FakeLLM({"electrical resistance at 2 K": (resistance, "broader", 0.95),        # applied
                   "lab-built cryostat measurement": (None, "none", 0.9),                 # nothing fits
                   "zone refining step": ("annealing", "broader", 0.5)})                  # below threshold
    mapper.llm = llm
    out = mapper.apply(resolved, paper_id="test")
    rows = {(r["id"], r["role"]): r for r in out["ontology_resolution"]}

    prop = rows["ME1", "measurement_property"]
    assert prop["status"] == "shortlist_match" and prop["matched_label"] == resistance, prop
    assert prop["requires_review"] is False and prop["match_relation"] == "broader"
    me1 = out["pass2"]["measurements"][0]
    assert me1["property_class"] == resistance and me1["property_iri"] == prop["matched_iri"], "class written to record"

    tech = rows["ME1", "measurement_technique"]
    assert tech["status"] != "shortlist_match" and tech.get("shortlist_reason") == "no candidate fits", tech
    pr2 = rows["PR2", "process"]
    assert pr2["status"] != "shortlist_match" and pr2.get("shortlist_status") in (None, "needs_review"), pr2
    assert resolved["ontology_resolution"] != out["ontology_resolution"], "input is not mutated"
    assert all("shortlist" not in r for r in resolved["ontology_resolution"]), "input is not mutated"

    # Only cands from the own group can be applied; a related-group pick goes to review.
    other = next(e for g in ("phenomenon",) for e in mapper.index.get(g, ([], None))[0][:1])
    mapper.llm = FakeLLM({"electrical resistance at 2 K": (other.label, "exact", 0.99)})
    mapper.candidates = lambda group, q, _orig=mapper.candidates: _orig(group, q) + [other]
    row = {(r["id"], r["role"]): r for r in mapper.apply(resolved)["ontology_resolution"]}["ME1", "measurement_property"]
    assert row["status"] != "shortlist_match" and row["shortlist_reason"] == "candidate is in another group", row

    print(f"PASS shortlist mapping: applied above threshold, none/low-confidence/other-group sent to review "
          f"({llm.calls} fake call(s))")


if __name__ == "__main__":
    main()
