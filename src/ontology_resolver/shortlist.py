"""Shortlist mapping: Claude picks an ontology class for terms the exact matcher left unresolved.

For each unresolved term (status missing_class, ambiguous or out_of_group):
  1. Local retrieval (BM25 over class labels, synonyms and definitions) builds a shortlist: the best
     classes in the term's own group plus a few from closely related groups.
  2. A small model sees the term, its generic type and the numbered shortlist, and returns one choice
     per term: a candidate number or 0 (none), whether the class is the same concept ("exact") or a
     broader class that correctly contains it ("broader"), a confidence and a one-line reason.
     It can only choose from the list, so it never invents a class or IRI.
  3. A choice is applied automatically only when it is in the term's own group, the relation is exact
     or broader, and confidence >= min_confidence. Everything else is recorded for review.

Every decision is kept in the audit row (status, relation, confidence, reason, candidates).
Calls go through ClaudeExtractor.ask, so answers are cached and reruns cost nothing.
"""
from __future__ import annotations

import copy
import re
from typing import Literal

from pydantic import BaseModel, Field

from .resolver import generic_type, normalize

SHORTLIST_VERSION = "1.0.0"
UNRESOLVED = ("missing_class", "ambiguous", "out_of_group")
RELATED_GROUPS = {"property": ["phenomenon"], "phenomenon": ["property"], "technique": ["process"],
                  "process": ["technique"], "process_attribute": ["property"]}
# Which fields hold the class for each audit role (same as OntologyResolver._apply).
ROLE_FIELDS = {
    "material": ("ontology_class", "ontology_iri"), "sample": ("ontology_class", "ontology_iri"),
    "process": ("ontology_class", "ontology_iri"), "parameter": ("attribute_class", "ontology_iri"),
    "measurement_property": ("property_class", "property_iri"),
    "measurement_technique": ("technique_class", "technique_iri"),
    "application": ("ontology_class", "ontology_iri"), "scientific_entity": ("ontology_class", "ontology_iri"),
}
TYPE_FIELD = {"measurement_property": "property_term", "measurement_technique": "technique_term"}

SYSTEM = """You map terms extracted from materials-science papers to classes of an ontology.
For each term you get a numbered shortlist of candidate classes (label, group, short definition).
Choose the single best candidate:
- "exact": the candidate is the same concept as the term.
- "broader": the candidate is a more general class that the term is correctly a kind of
  (e.g. "77Se NMR spectroscopy" -> "nuclear magnetic resonance spectroscopy"). Prefer the most
  specific candidate that is still correct.
- choice 0 with relation "none": no candidate is the term or correctly contains it.
Do not choose a class only because it shares words with the term (e.g. "potential applications" is
not "electric potential"; "heat flux" is not "flux growth"). A measured quantity is not the technique
used to measure it. Confidence: 0.9+ only when the match is unambiguous from the label and definition.
Keep each reason under 20 words."""


class Pick(BaseModel):
    term_id: str = Field(description="The id given for the term")
    choice: int = Field(description="Candidate number, or 0 if none fits")
    relation: Literal["exact", "broader", "none"]
    confidence: float = Field(description="0 to 1")
    reason: str


class Picks(BaseModel):
    picks: list[Pick]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9α-ω]+", normalize(text))


class ShortlistMapper:
    def __init__(self, resolver, llm, *, min_confidence: float = 0.8, own_group: int = 8,
                 related: int = 3, batch_size: int = 20):
        from rank_bm25 import BM25Okapi
        self.resolver, self.llm = resolver, llm
        self.min_confidence, self.own_group, self.related, self.batch_size = min_confidence, own_group, related, batch_size
        self.index = {}
        for group, entries in resolver.entries.items():
            entries = [e for e in entries if e.label != "OTHER"]
            docs = [_tokens(" ".join([e.label, *e.synonyms[:6], (e.definition or "")[:200]])) for e in entries]
            if entries and any(docs):
                self.index[group] = (entries, BM25Okapi(docs))

    @property
    def fingerprint(self) -> dict:
        return {"v": SHORTLIST_VERSION, "model": self.llm.model, "min_confidence": self.min_confidence,
                "own_group": self.own_group, "related": self.related, "resolver": self.resolver.fingerprint}

    def _top(self, group: str, query: list[str], k: int) -> list:
        if group not in self.index or not query or k <= 0:
            return []
        entries, bm25 = self.index[group]
        scores = bm25.get_scores(query)
        best = sorted(range(len(entries)), key=lambda i: -scores[i])[:k]
        return [entries[i] for i in best if scores[i] > 0]

    def candidates(self, group: str, query_text: str) -> list:
        q = _tokens(query_text)
        out = self._top(group, q, self.own_group)
        for other in RELATED_GROUPS.get(group, []):
            out += self._top(other, q, self.related)
        seen, unique = set(), []
        for e in out:
            if (e.group, e.iri) not in seen:
                seen.add((e.group, e.iri))
                unique.append(e)
        return unique

    @staticmethod
    def _objects(passes: dict) -> dict:
        """(audit id, role) -> the extracted object, mirroring OntologyResolver.resolve_extraction."""
        p1, p2, p3 = passes["pass1"], passes["pass2"], passes["pass3"]
        out = {}
        for m in p1.get("materials", []):
            out[m["id"], "material"] = m
        for s in p1.get("samples", []):
            out[s["id"], "sample"] = s
        for proc in p1.get("process_steps", []):
            out[proc["id"], "process"] = proc
            for j, param in enumerate(proc.get("parameters", []), 1):
                out[param.get("id", f"{proc['id']}:parameter:{j}"), "parameter"] = param
        for m in p2.get("measurements", []):
            out[m["id"], "measurement_property"] = m
            out[m["id"], "measurement_technique"] = m
        for a in p3.get("applications", []):
            out[a["id"], "application"] = a
        for e in p3.get("entities", []):
            out[e["id"], "scientific_entity"] = e
        return out

    def apply(self, resolved: dict, paper_id: str = "_") -> dict:
        """Return a copy of resolve_extraction() output with shortlist picks applied and audited."""
        result = copy.deepcopy(resolved)
        objects = self._objects(result)
        todo = []
        for n, row in enumerate(result["ontology_resolution"]):
            if row.get("status") not in UNRESOLVED or row.get("role") not in ROLE_FIELDS:
                continue
            obj = objects.get((row["id"], row["role"]))
            if obj is None:
                continue
            gtype = generic_type(obj.get(TYPE_FIELD.get(row["role"], "type_term")))
            cands = self.candidates(row["group"], " ".join(x for x in (row["term"], gtype or "") if x))
            if cands:
                todo.append((n, row, obj, gtype, cands))

        for start in range(0, len(todo), self.batch_size):
            batch = todo[start:start + self.batch_size]
            blocks = []
            for k, (n, row, obj, gtype, cands) in enumerate(batch):
                lines = [f'TERM t{k}: "{row["term"]}" (group: {row["group"]}'
                         + (f'; generic type: "{gtype}"' if gtype else "") + ")"]
                definition = obj.get("term_definition") or obj.get("description")
                if definition:
                    lines.append(f"  note from paper: {str(definition)[:200]}")
                for i, e in enumerate(cands, 1):
                    syn = f"; also: {', '.join(e.synonyms[:3])}" if e.synonyms else ""
                    lines.append(f"  {i}. {e.label} [{e.group}] - {(e.definition or 'no definition')[:160]}{syn}")
                blocks.append("\n".join(lines))
            task = ("Map each term below. Return one pick per term, using the term ids.\n\n"
                    + "\n\n".join(blocks))
            data = self.llm.ask(f"shortlist_{start // self.batch_size}", system=SYSTEM, task=task,
                                schema=Picks, paper_id=paper_id, max_tokens=8000)
            picks = {p["term_id"]: p for p in data["picks"]}
            for k, (n, row, obj, gtype, cands) in enumerate(batch):
                p = picks.get(f"t{k}")
                audit = {"shortlist": {"candidates": [{"iri": e.iri, "label": e.label, "group": e.group}
                                                      for e in cands],
                                       "pick": p, "model": self.llm.model, "version": SHORTLIST_VERSION}}
                chosen = cands[p["choice"] - 1] if p and 1 <= p["choice"] <= len(cands) else None
                ok = (chosen is not None and p["relation"] in ("exact", "broader")
                      and p["confidence"] >= self.min_confidence and chosen.group == row["group"])
                if ok:
                    field, iri_field = ROLE_FIELDS[row["role"]]
                    obj[field], obj[iri_field] = chosen.label, chosen.iri
                    row.update({"status": "shortlist_match", "matched_iri": chosen.iri,
                                "matched_label": chosen.label, "match_relation": p["relation"],
                                "requires_review": False,
                                "reason": f"Chosen by {self.llm.model} from a shortlist ({p['relation']}, "
                                          f"confidence {p['confidence']:.2f}): {p['reason']}", **audit})
                else:
                    why = ("no candidate fits" if chosen is None or p["relation"] == "none" else
                           "candidate is in another group" if chosen.group != row["group"] else
                           f"confidence {p['confidence']:.2f} below {self.min_confidence}")
                    row.update({"shortlist_status": "needs_review", "shortlist_reason": why,
                                "suggested_iri": chosen.iri if chosen else None,
                                "suggested_label": chosen.label if chosen else None, **audit})
        result.setdefault("ontology_resolution_summary", {})["shortlist_match"] = sum(
            r.get("status") == "shortlist_match" for r in result["ontology_resolution"])
        return result
