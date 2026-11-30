"""Add reviewed aliases for the CHMO/QUDT imports and local extensions to scientific_aliases.json.

Source of each alias:
  - CHMO exact synonyms and QUDT alternative labels (chmo-import.ttl, qudt-import.ttl)
  - wordings seen in the papers (skos:altLabel in synthesis-technique-extension.ttl, property-extension.ttl)
Team rule kept: approve full scientific phrases only, never an abbreviation on its own
(anything with an all-caps or mixed-caps token such as XPS, UV-vis, MicroED stays unapproved,
so the resolver keeps sending it to review). A few phrases that are too loose are skipped.
Entries this script added before are replaced, so it can be rerun after the import changes.

Run after building the ontology:  python scripts/approve_import_aliases.py
(uses ONTOLOGY_FILE from .env to know which slice group each term is in)
"""
import json
import re
import sys
from pathlib import Path

from rdflib import Graph, URIRef
from rdflib.namespace import SKOS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline.config import Config  # noqa: E402
from src.pipeline.runner import Pipeline  # noqa: E402

TAG = "added by approve_import_aliases.py"
EXACT = URIRef("http://www.geneontology.org/formats/oboInOwl#hasExactSynonym")
TOO_LOOSE = {"raman", "quench", "density functional theory", "magnetic measurement"}


def has_abbreviation(text: str) -> bool:
    return any(re.fullmatch(r"[A-Z][A-Za-z]*[A-Z][A-Za-z0-9]*|[A-Z][A-Z0-9]+", w)
               for w in re.split(r"[\s\-/]+", text))


def main():
    groups = Pipeline(Config(project_root=ROOT)).profile.groups
    pairs = []
    for name, why in (("chmo-import.ttl", "CHMO exact synonym"), ("qudt-import.ttl", "QUDT alternative label"),
                      ("synthesis-technique-extension.ttl", "wording seen in extracted papers"),
                      ("property-extension.ttl", "wording seen in extracted papers")):
        g = Graph().parse(str(ROOT / "ontology" / name), format="turtle")
        for pred in (EXACT, SKOS.altLabel):
            pairs += [(s, str(o), why) for s, o in g.subject_objects(pred)]

    path = ROOT / "src/ontology_resolver/scientific_aliases.json"
    data = json.loads(path.read_text())
    data["aliases"] = [a for a in data["aliases"]
                       if TAG not in a.get("review_note", "") and "(2026-11-29)" not in a.get("review_note", "")]
    kept = len(data["aliases"])
    seen = {(a["group"], a["alias"].casefold()) for a in data["aliases"]}
    added, skipped = 0, set()
    for subject, text, why in pairs:
        if has_abbreviation(text) or text.casefold() in TOO_LOOSE:
            skipped.add(text)
            continue
        for grp in ("process", "technique", "property", "process_attribute"):
            if str(subject) not in groups[grp].class_iris or (grp, text.casefold()) in seen:
                continue
            data["aliases"].append({"group": grp, "alias": text, "target_iri": str(subject), "approved": True,
                                    "requires_extension": "chmo-import + synthesis-technique-extension",
                                    "review_note": f"{why}; full phrase, not an abbreviation ({TAG})"})
            seen.add((grp, text.casefold()))
            added += 1
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"kept {kept} existing aliases, added {added}; left for review: {len(skipped)} abbreviations/loose phrases")


if __name__ == "__main__":
    main()
