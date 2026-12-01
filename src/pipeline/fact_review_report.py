"""Obsidian-compatible Markdown, generated from the authoritative fact store."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def _safe(value):
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def _rdf_preview(paper_id: str, st: dict) -> str:
    """Show the exact ontology edge only if it is a valid mapped assertion."""
    from urllib.parse import quote
    base = "https://w3id.org/matsci/instances/preflight/" + quote(paper_id, safe="")
    snode = f"<{base}/statement/{quote(st['statement_id'], safe='')}>"
    pred = st.get("predicate", {}).get("ontology_iri")
    su, ob = st["subject"].get("id"), st["object"].get("id")
    if (st["validation"].get("graph_status") == "auto_accepted" and pred and su and ob):
        return (f"<{base}/entity/{quote(su, safe='')}> <{pred}> "
                f"<{base}/entity/{quote(ob, safe='')}> .")
    return (f"# {snode} is a reified source claim; no direct OWL predicate "
            "triple is asserted until its semantics and endpoints are validated.")


def render_fact_review(store: dict) -> str:
    pid = store.get("paper_id", "Unknown paper")
    s = store.get("summary", {})
    lines = [f"# SynthGraph scientific fact review — {_safe(pid)}", "",
             "> Generated deterministically from `scientific_fact_store.json`. It includes validated facts and unresolved candidates; source-reported claims are not independently verified.", "",
             f"**Statements:** {s.get('statements', 0)} | **Validated:** {s.get('validated', 0)} | **Candidates:** {s.get('candidates', 0)}", "",
             f"**Mapping proposals:** {s.get('ontology_proposal_count', 0)} | **Excluded:** {s.get('excluded', 0)}", "",
             f"**Automatically verified mappings:** {s.get('automatic_mapping_resolutions',0)} · **Unresolved mappings remain provisional; no human approval required for publishing candidate records.**", "",
             "## Universal ontology-guided semantic graph (all materials, methods and values)", "",
             "These rows are rendered FROM the source-grounded RDF-oriented graph, not a fixed list of scientific statement templates. OWL-mapped candidate edges are not asserted as canonical claims.", "",
             "| Source-grounded relation | Ontology mapping | Tier | Evidence |",
             "|---|---|---|---|",
             *[f"| {_safe(row.get('statement'))} | {_safe(row.get('ontology_iri') or 'Unmapped — candidate')} | {_safe(row.get('publication_status'))} | {_safe(', '.join(row.get('evidence_ids',[])))} |"
               for row in store.get('semantic_statements',[])],
             "", "### Unmapped semantic roles (not necessarily missing OWL vocabulary)", "",
             "| Relation | Subject category | Object category | Count | Proposed ontology category |",
             "|---|---|---|---:|---|",
             *[f"| {_safe(row.get('source_relation'))} | {_safe(row.get('subject_category'))} | {_safe(row.get('object_category'))} | {row.get('occurrences',0)} | {_safe(row.get('proposed_ontology_category'))} |"
               for row in (store.get('semantic_graph_diagnostics') or {}).get('unmapped_graph_roles',[])],
             "", "## Post-merge ontology resolution (all extraction methods)", "",
             "Every algorithmic, hybrid and LLM-derived statement receives a NEW local ontology alignment attempt after the merge. An accepted candidate is not automatically a canonical claim.", "",
             "| Extraction method | Outcome | Statements |", "|---|---|---:|",
             *[f"| {_safe(method)} | {_safe(outcome)} | {count} |" for method, outcomes in sorted((store.get('postmerge_ontology_resolution') or {}).get('summary', {}).get('by_resolution_method', {}).items()) for outcome,count in sorted(outcomes.items())],
             "", "## Reused existing OWL typed scientific records", "",
             "The following links reuse source RDF record identities and existing ontology properties; no OWL axioms were added.", "",
             "| Fact | Extraction | Record | Ontology property | Links | Tier | Blocker |",
             "|---|---|---|---|---:|---|---|",
             *[f"| {_safe(st.get('display_id'))} | {_safe((st.get('resolution') or {}).get('method'))} | {_safe((st.get('typed_record') or {}).get('kind'))} | {_safe((st.get('predicate') or {}).get('ontology_iri') or 'unresolved')} | {len((st.get('typed_record') or {}).get('required_links') or [])} | {_safe((st.get('publication') or {}).get('tier'))} | {_safe('; '.join((st.get('validation') or {}).get('ontology_resolution_blockers') or []))} |"
               for st in store.get('statements',[]) if st.get('typed_record')],
             "", "## Scientific interpretation / publication safety", "",
             "Each canonical fact has passed the local scientific-role and ontology checks; candidates remain source-grounded but not canonical scientific edges.", "",
             "| Fact | Scientific issue | Original sentence |", "|---|---|---|",
             *[f"| {_safe(st.get('display_id'))} | {_safe('; '.join(st.get('validation',{}).get('scientific_role_issues',[])))} | {_safe(st.get('source_sentence'))} |" for st in store.get('statements',[]) if st.get('validation',{}).get('scientific_role_issues')],
             "", "## Missing ontology vocabulary and proposed categories", "",
             "| Source term | Current group | Proposed ontology category | Suggested parent | Reason | Occurrences |",
             "|---|---|---|---|---|---:|",
             *[f"| {_safe(g.get('source_term'))} | {_safe(g.get('group'))} | {_safe(g.get('proposed_ontology_category'))} | {_safe(g.get('proposed_parent_label') or '—')} | {_safe(g.get('gap_reason'))} | {g.get('occurrences', 0)} |" for g in store.get('missing_ontology', [])],
             "", "## Non-vocabulary extraction and endpoint diagnostics", "",
             "| Source relation / field | Diagnosis | Occurrences |",
             "|---|---|---:|",
             *[f"| {_safe(g.get('source_term'))} | {_safe(g.get('gap_reason'))} | {g.get('occurrences',0)} |" for g in store.get('ontology_diagnostics', [])],
             "", "## Ontology resolution decisions and provisional proposals", "",
             "| Gap | Source term | Proposed mapping | Decision |", "|---|---|---|---|",
             *[f"| `{_safe(p.get('gap_id'))}` | {_safe(p.get('source_term'))} | {_safe(p.get('target_label') or p.get('proposed_label') or p.get('target_iri') or '—')} | `{_safe(p.get('status'))}` |" for p in store.get('ontology_mapping_proposals', [])],
             "", "## Interpretation guide", "",
             "The original sentence is verbatim. The normalized statement and subject–predicate–object labels are deterministic interpretations. An ontology IRI is asserted only when validated; a candidate is not a proven relationship.", ""]
    grouping = defaultdict(list)
    for st in store.get("statements", []):
        group = st.get("kind", "other")
        grouping[group].append(st)
    for group, items in sorted(grouping.items()):
        lines += [f"## {_safe(group.replace('_', ' ').title())}", ""]
        for st in items:
            val = st.get("validation", {})
            res = st.get("resolution", {})
            title = st.get("title") or st.get("display_id")
            lines += [f"### {_safe(title)}", "",
                      f"**Publication tier:** `{_safe(st.get('publication',{}).get('tier','candidate'))}` · **Status:** `{_safe(val.get('graph_status'))}` · **Resolution:** `{_safe(res.get('method'))}` · **Ontology:** `{_safe(val.get('ontology_status'))}`", "",
                      "**Original sentence(s)**", ""]
            for ev in st.get("evidence", []):
                full = str(ev.get("full_sentence") or "").replace("\n", " ")
                lines += [f"> {full}", "", f"Source: page {ev.get('page', '?')}, paragraph `{_safe(ev.get('paragraph_id'))}`, evidence `{_safe(ev.get('evidence_id'))}`", ""]
            lines += ["**Normalized scientific statement**", "", st.get("human_statement", ""), "",
                      "| Component | Interpretation |", "|---|---|",
                      f"| Subject | {_safe(st['subject'].get('label'))} |",
                      f"| Predicate | {_safe(st['predicate'].get('label'))} |",
                      f"| Object | {_safe(st['object'].get('label'))} |",
                      f"| Qualifiers | {_safe(json.dumps(st.get('qualifiers', {}), ensure_ascii=False))} |",
                      f"| Scientific role parser | {_safe(json.dumps(st.get('relation_parsing', {}), ensure_ascii=False)[:300])} |",
                      f"| Assertion origin | {_safe(st.get('assertion', {}).get('origin'))} |",
                      f"| Modality | {_safe(st.get('assertion', {}).get('modality'))} |",
                      f"| OWL predicate IRI | {_safe(st['predicate'].get('ontology_iri') or 'Unresolved — not asserted')} |", "",
                      f"| Associated ontology gaps | {_safe(', '.join(st.get('ontology_gap_ids', [])) or 'None')} |",
                      f"| Mapping proof | {_safe('; '.join(str(p.get('verification',{}).get('rule','')) for p in st.get('ontology_proposals',[]) if p.get('auto_validated')) or 'No automatic equivalence proof')} |",
                      f"| Scientific-role checks | {_safe('; '.join(val.get('scientific_role_issues', [])) or 'No identified rule conflict')} |",
                      f"| Entity identity / role | {_safe(st.get('source_record',{}).get('entity_role','—'))} |",
                      f"| Duplicate source records merged | {_safe(', '.join(str(x) for x in st.get('duplicate_record_ids', [])) or 'None')} |",
                      f"| Post-merge ontology decision | {_safe(val.get('ontology_resolution_status') or 'not_attempted')} |",
                      f"| Why it remains a candidate | {_safe('; '.join(val.get('ontology_resolution_blockers', [])) or 'No blocking issue identified')} |",
                      f"| Typed record source RDF identity | {_safe((st.get('typed_record') or {}).get('source_rdf_iri') or 'Not a typed record')} |",
                      f"| Existing OWL typed links | {_safe('; '.join(str(l.get('relation'))+' = '+str(l.get('predicate_iri')) for l in (st.get('typed_record') or {}).get('required_links',[])) or 'None')} |",
                      f"| Typed record evidence check | {_safe((st.get('typed_record') or {}).get('numeric_value_in_source'))} |",
                      f"| Review issues | {_safe('; '.join(val.get('issues', [])) or 'None')} |", "",
                      "**RDF verification preview**", "", "```turtle",
                      _rdf_preview(pid, st), "```", "",
                      "<details><summary>Technical provenance and validation</summary>", "",
                      "```json", json.dumps({"statement_id": st.get("statement_id"),
                                              "resolution_history": res.get("history", []),
                                              "validation": val,
                                              "subject_id": st['subject'].get('id'),
                                              "object_id": st['object'].get('id')},
                                             indent=2, ensure_ascii=False), "```", "", "</details>", ""]
    return "\n".join(lines).rstrip() + "\n"


def write_fact_review(store: dict, path: Path) -> Path:
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_fact_review(store), encoding="utf-8")
    return path
