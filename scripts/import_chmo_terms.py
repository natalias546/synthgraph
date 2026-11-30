"""Import CHMO (Chemical Methods Ontology) terms from the EBI Ontology Lookup Service.

Reads the CHMO IDs listed in ontology/chmo_import_terms.txt and writes ontology/chmo-import.ttl
with, for each term AND each of its CHMO ancestors:
  - CHMO's label, definition and exact synonyms (nothing hand-written)
  - CHMO's own parents (rdfs:subClassOf)
Ancestors are followed up to the first non-CHMO parent (BFO / OBI / COB terms that the v11
ontology already uses), so imported terms connect to the existing hierarchy with CHMO's own
placement. Non-CHMO parents missing from the base OWL are reported.

OLS responses are cached in data/cache/ols/, so reruns need no network.
Run:  python scripts/import_chmo_terms.py [--base-owl ontology/matsci-v11-provenance-enriched.owl]
The output is generated; edit chmo_import_terms.txt and rerun instead of editing it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLS = "https://www.ebi.ac.uk/ols4/api/ontologies/{}/terms/{}"
CHMO_PREFIX = "http://purl.obolibrary.org/obo/CHMO_"
OBO_PREFIX = "http://purl.obolibrary.org/obo/"
CACHE = ROOT / "data/cache/ols"


def _get(url: str) -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha256(url.encode()).hexdigest()[:24] + ".json")
    if path.exists():
        return json.loads(path.read_text())
    req = urllib.request.Request(url, headers={"User-Agent": "feder-kg-ontology-import"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
    path.write_text(json.dumps(data))
    time.sleep(0.2)
    return data


def _ontology_of(iri: str) -> str:
    """'http://purl.obolibrary.org/obo/OBI_0000185' -> 'obi'."""
    return iri.rsplit("/", 1)[1].split("_", 1)[0].lower()


def _term_url(iri: str, suffix: str = "") -> str:
    enc = urllib.parse.quote(urllib.parse.quote(iri, safe=""), safe="")
    return OLS.format(_ontology_of(iri), enc) + suffix


def fetch(iri: str) -> dict:
    d = _get(_term_url(iri))
    parents = _get(_term_url(iri, "/parents?size=100")).get("_embedded", {}).get("terms", [])
    return {"iri": iri, "id": d.get("obo_id"), "label": d["label"],
            "definition": (d.get("description") or [None])[0],
            "synonyms": sorted(set(d.get("synonyms") or [])), "obsolete": d.get("is_obsolete", False),
            "parents": [{"iri": p["iri"], "label": p["label"]} for p in parents]}


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terms", default=str(ROOT / "ontology/chmo_import_terms.txt"))
    ap.add_argument("--out", default=str(ROOT / "ontology/chmo-import.ttl"))
    ap.add_argument("--base-owl", default=str(ROOT / "ontology/matsci-v11-provenance-enriched.owl"))
    args = ap.parse_args()

    wanted = []
    for line in Path(args.terms).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            wanted.append(CHMO_PREFIX + line.replace("CHMO:", "").replace("CHMO_", ""))

    base = Path(args.base_owl).read_bytes() if Path(args.base_owl).exists() else b""
    in_base = lambda i: f'"{i}"'.encode() in base or f"<{i}>".encode() in base  # noqa: E731

    # Existing classes by label: an imported ANCESTOR whose label equals an existing class label is
    # not imported as a duplicate; its children attach to the existing class instead.
    import sys
    sys.path.insert(0, str(ROOT))
    from src.ontology_loader import Ontology
    from src.ontology_resolver.resolver import normalize
    existing_by_label: dict[str, list[str]] = {}
    for c in Ontology(Path(args.base_owl)).classes.values():
        if not c.deprecated:
            existing_by_label.setdefault(normalize(c.label), []).append(c.iri)
    reused: dict[str, list[str]] = {}      # CHMO/OBI ancestor IRI -> existing class IRIs used instead

    # Walk up from each requested term. CHMO parents are always imported; a non-CHMO OBO parent
    # (e.g. OBI) is imported too when the base ontology lacks it, until the chain reaches a class
    # the base ontology already has. Obsolete or unreachable parents are reported as dead ends.
    terms, queue, external, dead_ends = {}, list(wanted), {}, {}
    while queue:
        iri = queue.pop(0)
        if iri in terms:
            continue
        t = fetch(iri)
        terms[iri] = t
        for p in t["parents"]:
            same = existing_by_label.get(normalize(p["label"]))
            if same and p["iri"] not in wanted and p["iri"] not in same:
                reused[p["iri"]] = same
                for s in same:
                    external[s] = p["label"]
            elif in_base(p["iri"]) and not p["iri"].startswith(CHMO_PREFIX):
                external[p["iri"]] = p["label"]
            elif p["iri"].startswith(OBO_PREFIX):
                if "obsolete" in p["label"].lower():
                    dead_ends[p["iri"]] = p["label"]
                else:
                    queue.append(p["iri"])
            else:
                dead_ends[p["iri"]] = p["label"]
    for iri, t in terms.items():   # a retired parent is not written; a reused one points at the existing class
        new_parents = []
        for p in t["parents"]:
            if p["iri"] in dead_ends:
                continue
            new_parents += [{"iri": s, "label": p["label"]} for s in reused.get(p["iri"], [p["iri"]])]
        t["parents"] = new_parents

    lines = ["@prefix obo: <http://purl.obolibrary.org/obo/> .",
             "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
             "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
             "@prefix oboInOwl: <http://www.geneontology.org/formats/oboInOwl#> .",
             "@prefix dcterms: <http://purl.org/dc/terms/> .", "",
             "# GENERATED by scripts/import_chmo_terms.py from the EBI Ontology Lookup Service (CHMO).",
             "# Do not edit: change ontology/chmo_import_terms.txt and rerun the script.",
             f"# {len(wanted)} requested terms, {len(terms) - len(wanted)} ancestors, "
             f"{len(external)} links to existing classes.",
             "# Links to retired (obsolete) parents are dropped; synthesis-technique-extension.ttl"
             " attaches those branches.", ""]
    for iri, t in sorted(terms.items(), key=lambda x: x[1]["id"] or ""):
        local = iri.rsplit("/", 1)[1]
        role = "requested" if iri in wanted else "ancestor"
        source = local.split("_", 1)[0]
        lines.append(f"# {t['id']} ({role})")
        lines.append(f'obo:{local} a owl:Class ; rdfs:label "{esc(t["label"])}"@en ;')
        if t["definition"]:
            lines.append(f'  obo:IAO_0000115 "{esc(t["definition"])}"@en ;')
        for s in t["synonyms"]:
            lines.append(f'  oboInOwl:hasExactSynonym "{esc(s)}"@en ;')
        if t["obsolete"]:
            lines.append("  owl:deprecated true ;")
        for p in t["parents"]:
            lines.append(f"  rdfs:subClassOf <{p['iri']}> ;")
        lines.append(f'  dcterms:source "{source}" ; rdfs:isDefinedBy obo:{source.lower()}.owl .')
        lines.append("")
    if reused:
        lines.append("# Existing v11 classes with the same name as a CHMO/OBI ancestor: reused, not duplicated.")
        for ext_iri, mine in sorted(reused.items()):
            for m in mine:
                lines.append(f"<{m}> skos:exactMatch <{ext_iri}> .")
        lines.append("")
    lines.insert(5, "@prefix skos: <http://www.w3.org/2004/02/skos/core#> .")
    Path(args.out).write_text("\n".join(lines))

    print(f"wrote {args.out}: {len(wanted)} requested, {len(terms) - len(wanted)} ancestors "
          f"({', '.join(sorted({t['id'] for i, t in terms.items() if not i.startswith(CHMO_PREFIX)}))} from outside CHMO)")
    print("links to existing classes:", ", ".join(f"{l} ({i.rsplit('/', 1)[1]})" for i, l in external.items()))
    print("reused instead of duplicating:", ", ".join(
        f"{ext.rsplit('/', 1)[1]} -> {[m.rsplit('/', 1)[1] for m in mine]}" for ext, mine in reused.items()) or "none")
    for iri, label in dead_ends.items():
        kids = [t["label"] for t in terms.values() if any(p["iri"] == iri for p in fetch(t["iri"])["parents"])]
        print(f"NEEDS A LINK: {kids} had parent '{label}' ({iri.rsplit('/', 1)[1]}), which is retired or unreachable")
    obsolete = [t["id"] for t in terms.values() if t["obsolete"]]
    if obsolete:
        print("WARNING, obsolete in CHMO:", obsolete)


if __name__ == "__main__":
    main()
