"""Stage 7 — Export: nodes/relationships JSONL (APOC JSON-lines format, like feder-graph/),
RDF Turtle, review queue and ontology-gap report. Loading into Neo4j: src/load_graph.py.

Every node and edge keeps provenance: paper_id, status, confidence and the evidence
quotes (paragraph, page, quote, anchor result). Nothing is marked verified.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from ..ontology_loader import OTHER, Profile
from .resolve import global_material_id

INCLUDE_STATUSES = ("auto_accepted",)


def _ev(it: dict) -> str:
    return json.dumps([{k: a.get(k) for k in ("paragraph_id", "page", "quote", "anchor")}
                       for a in it.get("evidence_anchors", [])], ensure_ascii=False)


class GraphBuilder:
    def __init__(self, profile: Profile, include_statuses=INCLUDE_STATUSES):
        self.profile = profile
        self.include = set(include_statuses)
        # Backward compatibility: callers requesting a candidate graph via the
        # older 'needs_review' filter should also receive grounded candidates.
        if "needs_review" in self.include:
            self.include.add("candidate_accepted")
        self.nodes: dict[str, dict] = {}
        self.edges: list[dict] = []
        self._add_ontology()

    # -- primitives ------------------------------------------------------------
    def node(self, nid: str, label: str, **props):
        n = self.nodes.setdefault(nid, {"id": nid, "label": label})
        for k, v in props.items():
            if v is not None and v != [] and k not in n:
                n[k] = v
        return n

    def edge(self, src: str, typ: str, dst: str, **props):
        if src in self.nodes and dst in self.nodes:
            rel = self.profile.relations.get(typ.lower())
            self.edges.append({"source": src, "type": typ.upper(), "target": dst,
                               "ontology_property": rel.ontology_iri if rel else None, **props})

    def _add_ontology(self):
        o = self.profile.ontology
        for c in o.classes.values():
            self.node(c.iri, "OntologyClass", name=c.label, definition=c.definition)
        for c in o.classes.values():
            for p in c.parents:
                if p in self.nodes:
                    self.edges.append({"source": c.iri, "type": "SUBCLASS_OF", "target": p})

    def _class_edge(self, nid, group, label, proposed=None):
        iri = self.profile.iri_for(group, label)
        if iri:
            self.edge(nid, "INSTANCE_OF", iri)
        elif label == OTHER:
            self.nodes[nid]["proposed_class"] = proposed

    # -- authoritative v2 fact-store projection -------------------------------
    def add_fact_store(self, paper_id: str, meta: dict, fact_store: dict):
        """Export one validated fact store, not parallel legacy extraction passes.

        Graphs are tier-filtered. Canonical contains only approved mapped edges
        and accepted record nodes. Unknown predicates and source-only claims
        are represented as candidate statement nodes, never invented OWL edges.
        """
        self.node(paper_id, "Paper", title=meta.get("title"), pdf=meta.get("pdf"),
                  sha256=meta.get("sha256"))
        # Provisional mapping suggestions are visible only in candidate output,
        # never transformed into asserted ontology edges.
        if 'auto_accepted' not in self.include:
            for proposal in fact_store.get('ontology_mapping_proposals', []):
                nid = f"{paper_id}::ontology_gap::{proposal['gap_id']}"
                self.node(nid, 'OntologyMappingProposal', paper_id=paper_id,
                          gap_id=proposal['gap_id'], source_term=proposal.get('source_term'),
                          group=proposal.get('group'), target_iri=proposal.get('target_iri'),
                          proposed_label=proposal.get('proposed_label'),
                          proposed_definition=proposal.get('proposed_definition'),
                          status=proposal.get('status'), approved=proposal.get('approved',False))
                self.edge(nid, 'PROPOSED_IN', paper_id, paper_id=paper_id)
        included = [s for s in fact_store.get('statements', [])
                    if s.get('validation', {}).get('graph_status') in self.include and
                    s.get('publication', {}).get('eligible', True)]
        references = set()
        for s in included:
            for side in ('subject', 'object'):
                if s.get(side, {}).get('id'):
                    references.add(s[side]['id'])
            for link in (s.get('typed_record') or {}).get('required_links', []):
                if link.get('subject_id'): references.add(link['subject_id'])
                if link.get('object_id'): references.add(link['object_id'])
        # Entities are projected directly from the unified fact store.
        entity_nodes = {}
        for entity in fact_store.get('entities', []):
            if entity.get('entity_id') not in references:
                continue
            kind = entity.get('kind', 'entity')
            label = {'material': 'Material', 'sample': 'Sample',
                     'process_step': 'ProcessStep', 'measurement': 'Measurement',
                     'fit_result_record':'ModelFittingResultRecord',
                     'fitted_parameter_record':'FittedParameterDescription',
                     'scientific_value_record':'ScientificValueRecord',
                     'measurement_record':'ScientificMeasurementRecord',
                     'material_mention_record':'MaterialMention',
                     'condition_record':'ExperimentalConditionRecord',
                     'model_record':'ScientificModel'}.get(kind, 'ScientificEntity')
            iri = (entity.get('ontology_alignment') or {}).get('iri')
            if kind == 'material':
                # Chemical identity should be shared across publications, not
                # limited to paper-local M1/M2 IDs.
                d = entity.get('source_record') or {}
                nodeid = global_material_id(self.profile, d.get('ontology_class') or 'OTHER',
                                            entity['label'], d.get('formula'))
            else:
                nodeid = f"{paper_id}::{entity['entity_id']}"
            entity_nodes[entity['entity_id']] = nodeid
            raw = entity.get('source_record') or {}
            self.node(nodeid, label, name=entity['label'],
                      ontology_class_iri=iri, record_id=entity['entity_id'],
                      source_rdf_iri=entity.get('source_rdf_iri'),
                      value=raw.get('value'), unit=raw.get('unit'),
                      uncertainty=raw.get('uncertainty_notation') or raw.get('uncertainty'),
                      verification_status='source_reported_not_independently_verified')
            if iri in self.nodes:
                self.edge(nodeid, 'INSTANCE_OF', iri, paper_id=paper_id)
            self.edge(nodeid, 'MENTIONED_IN' if kind == 'material' else 'REPORTED_IN',
                      paper_id, paper_id=paper_id)
        for st in included:
            kind = st.get('kind', 'statement')
            status = st['validation'].get('graph_status', 'needs_review')
            candidate = status != 'auto_accepted'
            label = ('SourceAssertionCandidate' if kind in ('source_claim', 'source_assertion')
                     else 'ScientificStatementCandidate' if candidate else 'ScientificStatement')
            nodeid = f"{paper_id}::fact::{st['statement_id']}"
            ev = st.get('evidence', [])
            self.node(nodeid, label, name=st.get('title'), paper_id=paper_id,
                      display_id=st.get('display_id'), statement_id=st['statement_id'],
                      subject_label=st['subject'].get('label'),
                      predicate_label=st['predicate'].get('label'),
                      object_label=st['object'].get('label'),
                      semantic_relation=st['predicate'].get('semantic_relation'),
                      ontology_predicate_iri=st['predicate'].get('ontology_iri'),
                      full_source_sentence=st.get('source_sentence'),
                      source_evidence=ev, qualifiers=st.get('qualifiers'),
                      resolution_method=st.get('resolution', {}).get('method'),
                      resolution_history=st.get('resolution', {}).get('history', []),
                      evidence_status=st['validation'].get('evidence_status'),
                      assertion_modality=st.get('assertion', {}).get('modality'),
                      claim_origin=st.get('assertion', {}).get('origin'),
                      status=status, verified=False,
                      publication_tier=st.get('publication', {}).get('tier'),
                      ontology_gap_ids=st.get('ontology_gap_ids', []),
                      ontology_proposals=st.get('ontology_proposals', []))
            if 'auto_accepted' not in self.include:
                for gid in st.get('ontology_gap_ids', []):
                    target=f'{paper_id}::ontology_gap::{gid}'
                    if target in self.nodes:
                        self.edge(nodeid,'HAS_ONTOLOGY_PROPOSAL',target,
                                  paper_id=paper_id,status=status)
            self.edge(nodeid, 'CANDIDATE_REPORTED_IN' if candidate else 'REPORTED_IN',
                      paper_id, paper_id=paper_id, status=status)
            for side, rel in (('subject','HAS_SUBJECT'), ('object','HAS_OBJECT')):
                eid = st.get(side, {}).get('id')
                if eid in entity_nodes:
                    self.edge(nodeid, rel, entity_nodes[eid], paper_id=paper_id, status=status)
            # Candidate record links are provenance annotations only. This
            # NEVER asserts a provisional OWL object property in Neo4j.
            if candidate:
                for part in (st.get('typed_record') or {}).get('required_links', []):
                    target=entity_nodes.get(part.get('object_id'))
                    if target:
                        self.edge(nodeid,'HAS_PROVISIONAL_RECORD_PART',target,
                                  candidate_owl_property=part.get('predicate_iri'),
                                  candidate_relation=part.get('relation'),paper_id=paper_id,
                                  status=status, statement_id=st['statement_id'])
            # Never assert unknown ontology predicates, even if LLM confidence
            # is high. A mapped domain/range-compatible direct edge is allowed
            # only after the deterministic validator approved it.
            pred = st.get('predicate', {}).get('ontology_iri')
            su, ob = st.get('subject', {}).get('id'), st.get('object', {}).get('id')
            if not candidate and pred and su in entity_nodes and ob in entity_nodes:
                self.edge(entity_nodes[su], st['predicate']['semantic_relation'].upper(),
                          entity_nodes[ob], ontology_property=pred, paper_id=paper_id,
                          status=status, evidence=json.dumps(ev, ensure_ascii=False),
                          statement_id=st['statement_id'], verified=False)
            # Reuse the existing OWL record ontology, including additional
            # fitting/measurement value and condition links. Never assert a
            # provisional link or an unregistered/incompatible OWL property.
            if not candidate:
                from .ontology_semantic_index import OntologySemanticIndex
                from types import SimpleNamespace
                index = OntologySemanticIndex(SimpleNamespace(profile=self.profile))
                known = {(su, pred, ob)}
                typed_by_id = {e['entity_id']:e for e in fact_store.get('entities',[])}
                for link in (st.get('typed_record') or {}).get('required_links', []):
                    si, oi = link.get('subject_id'), link.get('object_id')
                    pi = link.get('predicate_iri')
                    lhs, rhs = typed_by_id.get(si, {}), typed_by_id.get(oi, {})
                    proof = index.verify_record_relation(link.get('relation',''),
                        lhs.get('record_class_iri'),rhs.get('record_class_iri'))
                    if not proof or pi != proof['property_iri']:
                        continue
                    if si not in entity_nodes or oi not in entity_nodes or (si,pi,oi) in known:
                        continue
                    known.add((si,pi,oi))
                    self.edge(entity_nodes[si], link['relation'].upper(), entity_nodes[oi],
                              ontology_property=pi, paper_id=paper_id, status=status,
                              statement_id=st['statement_id'], verified=False)

        # Project the SAME evidence-first semantic graph, not a second set of
        # invented ontology assertions. Provisional roles are reified nodes.
        self._add_semantic_graph(paper_id, fact_store, entity_nodes)

    def _add_semantic_graph(self, paper_id: str, fact_store: dict, known_entities: dict):
        sg=fact_store.get('semantic_graph') or {}
        if not sg:return
        canonical_only='auto_accepted' in self.include and 'candidate_accepted' not in self.include
        selected=[e for e in sg.get('edges', [])
                  if (e.get('status')=='canonical') == canonical_only]
        # A candidate projection includes only non-canonical relationships.
        # The canonical graph must contain only verified OWL links.
        if not selected:return
        refs={key for edge in selected for key in (edge['subject_id'],edge['object_id'])}
        node_ids={}
        for item in sg.get('nodes',[]):
            key=item['id']
            if key not in refs:continue
            node_id=known_entities.get(key) or f'{paper_id}::semantic::{key}'
            node_ids[key]=node_id
            if node_id in self.nodes:continue
            role=str(item.get('role') or 'scientific_entity')
            label=''.join(word.capitalize() for word in role.replace('_',' ').split())
            self.node(node_id,label or 'ScientificEntity',name=item.get('label'),
                      paper_id=paper_id,semantic_role=role,
                      ontology_class_iri=item.get('ontology_class_iri'),
                      source_rdf_iri=item.get('source_rdf_iri'),
                      evidence_ids=item.get('evidence_ids',[]),
                      attributes=item.get('attributes'),
                      verification_status='source_reported_not_independently_verified')
            ontology_iri=item.get('ontology_class_iri')
            if ontology_iri in self.nodes:
                self.edge(node_id,'INSTANCE_OF',ontology_iri,paper_id=paper_id)
        for edge in selected:
            subj,obj=node_ids.get(edge['subject_id']),node_ids.get(edge['object_id'])
            if not subj or not obj:continue
            role=edge['predicate_role']
            iri=edge.get('ontology_iri')
            if canonical_only:
                if not iri:continue
                typ=role.upper()
                # Do not duplicate a record-level edge already emitted from a
                # verified scientific statement in this same export run.
                if any(x.get('source')==subj and x.get('target')==obj and
                       x.get('type')==typ and x.get('ontology_property')==iri for x in self.edges):
                    continue
                self.edge(subj,typ,obj,ontology_property=iri,paper_id=paper_id,
                          status='auto_accepted',source_evidence=edge.get('evidence_ids',[]),
                          semantic_graph_edge_id=edge['id'],verified=False)
            else:
                fact_id=f'{paper_id}::semantic_edge::{edge["id"]}'
                self.node(fact_id,'ScientificRelationCandidate',paper_id=paper_id,
                          semantic_role=role,original_source_evidence=edge.get('evidence_ids',[]),
                          ontology_candidate_iri=iri,reason=edge.get('parsing_proof'),
                          ontology_proof=edge.get('ontology_proof'),
                          extraction_origin=edge.get('source_origin'),
                          status=edge.get('status','candidate'))
                self.edge(fact_id,'HAS_SUBJECT',subj,paper_id=paper_id)
                self.edge(fact_id,'HAS_OBJECT',obj,paper_id=paper_id)
                self.edge(fact_id,'CANDIDATE_REPORTED_IN',paper_id,paper_id=paper_id)

    # -- one paper --------------------------------------------------------------
    def _add_mp_link(self, gid: str, paper_id: str, link: dict, db_version: str | None):
        """Materials Project data hangs off the Material node as COMPUTED reference data.

        CORRESPONDS_TO is drawn only for an unambiguous link; otherwise the candidates are listed on
        the Material node for review. MP entries are never merged into samples or measurements."""
        m = self.nodes[gid]
        if link.get("reduced_formula"):
            m.setdefault("reduced_formula", link["reduced_formula"])
        m["mp_link_status"] = sorted(set(m.get("mp_link_status", [])) | {link["status"]})
        if link["status"] != "linked":
            cands = sorted(set(m.get("mp_candidates", [])) | {c["material_id"] for c in link.get("candidates", [])})
            if cands:
                m["mp_candidates"] = cands
            return
        entry = next(c for c in link["candidates"] if c["material_id"] == link["mp_id"])
        nid = "MP:" + entry["material_id"]
        self.node(nid, "MPEntry", name=entry["material_id"], mp_id=entry["material_id"],
                  formula=entry.get("formula"), space_group=entry.get("space_group_symbol"),
                  space_group_number=entry.get("space_group_number"), crystal_system=entry.get("crystal_system"),
                  energy_above_hull_ev=entry.get("energy_above_hull_ev"), is_stable=entry.get("is_stable"),
                  theoretical=entry.get("theoretical"), band_gap_ev=entry.get("band_gap_ev"),
                  icsd_ids=entry.get("icsd_ids"), url=entry.get("url"), db_version=db_version,
                  source="Materials Project", data_origin="computed")
        self.edge(gid, "CORRESPONDS_TO", nid, paper_id=paper_id, match_basis=link.get("match_basis"),
                  paper_space_groups=link.get("paper_space_groups") or None, db_version=db_version,
                  status="automatic_unverified")

    def add_paper(self, paper_id: str, meta: dict, resolved: dict, links: dict | None = None):
        self.node(paper_id, "Paper", title=meta.get("title"), pdf=meta.get("pdf"), sha256=meta.get("sha256"))
        items = [it for it in resolved["items"] if it["status"] in self.include]
        local = {}  # local ID -> graph node ID
        mp_links = {r["local_id"]: r for r in (links or {}).get("links", [])}

        def base(it):
            d = it["data"]
            return {"paper_id": paper_id, "local_id": d.get("id"), "status": it["status"],
                    "confidence": d.get("confidence"), "evidence": _ev(it),
                    "mapping_status": it.get('mapping_status', it['status']),
                    "verified": False}

        for it in items:
            d = it["data"]
            if it["kind"] == "material":
                link = mp_links.get(d.get("id"))
                # A checked formula merges spelling variants across papers (Se3Bi2 = Bi2Se3).
                key_formula = (link or {}).get("reduced_formula") or d.get("formula")
                gid = global_material_id(self.profile, d["ontology_class"], d["name"], key_formula)
                self.node(gid, "Material", name=d["name"], formula=d.get("formula"),
                          ontology_class=d["ontology_class"])
                self.nodes[gid].setdefault("aliases", [])
                self.nodes[gid]["aliases"] = sorted(set(self.nodes[gid]["aliases"]) | set(d.get("aliases", [])) | {d["name"]})
                self._class_edge(gid, "material", d["ontology_class"], d.get("proposed_class_label"))
                if link:
                    self._add_mp_link(gid, paper_id, link, (links or {}).get("db_version"))
                local[d["id"]] = gid
                self.edge(gid, "MENTIONED_IN", paper_id, **base(it))
            elif it["kind"] == "sample":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Sample", name=d["name_in_paper"], description=d["description"],
                          aliases=d.get("aliases"), is_simulated_only=d.get("is_simulated_only"),
                          ontology_class=d["ontology_class"], **base(it))
                self._class_edge(nid, "sample", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "process_step":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "ProcessStep", name=d["name_in_text"], step_order=d.get("step_order"),
                          equipment=d.get("equipment"), polarity=d.get("polarity"),
                          ontology_class=d["ontology_class"], **base(it))
                self._class_edge(nid, "process", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "measurement":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Measurement", property=d["property_class"], technique=d["technique_class"],
                          property_in_text=d["property_name_in_text"], technique_in_text=d["technique_name_in_text"],
                          value=d.get("value"), value_max=d.get("value_max"), value_text=d.get("value_text"),
                          unit=d.get("unit"), value_si=d.get("value_si"), unit_si=d.get("unit_si"),
                          uncertainty=d.get("uncertainty_text"), data_origin=d.get("data_origin"),
                          attributed_reference=d.get('attributed_reference'),
                          cited_reference_ids=d.get('cited_reference_ids'),
                          polarity=d.get("polarity"), source_location=d.get("source_location"),
                          conditions=json.dumps(d.get("conditions", []), ensure_ascii=False),
                          settings=json.dumps(d.get("settings", []), ensure_ascii=False),
                          instrument=d.get("instrument"), merged_ids=it.get("merged_ids"),
                          proposed_property=d.get("proposed_property_label"),
                          proposed_technique=d.get("proposed_technique_label"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
                if d.get('data_origin') == 'cited_from_other_work':
                    # A citation mention is NOT a verified prior-publication fact.
                    for ref in d.get('cited_reference_ids', []):
                        ref_label=str(ref).strip()
                        if not re.fullmatch(r'\d+[a-z]?',ref_label,re.I):
                            continue
                        cid=f"{paper_id}::citation::{ref_label}"
                        self.node(cid,'BibliographicCitation',name=ref_label,
                                  paper_id=paper_id,verified_source=False,
                                  attribution_status='cited_by_current_paper_unverified')
                        self.edge(nid,'ATTRIBUTED_TO_CITATION',cid,
                                  status='source_citation_unverified',paper_id=paper_id)
            elif it["kind"] == "application":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Application", name=d["name"], ontology_class=d["ontology_class"],
                          application_status=d.get("application_status"), aliases=d.get("aliases"), **base(it))
                self._class_edge(nid, "application", d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "unresolved_term":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "UnresolvedTerm", name=d["raw_term"],
                          proposed_parent_iri=d.get("proposed_parent_iri"),
                          possible_definition=d.get("possible_definition"),
                          review_reason=d.get("reason_unresolved"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] == "comparison":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Comparison", property_in_text=d.get("property_name"),
                          baseline_value_text=d.get("baseline_value_text"),
                          target_value_text=d.get("target_value_text"),
                          conditions=json.dumps(d.get("conditions", []), ensure_ascii=False),
                          trend=d.get("trend"), causal_status=d.get("causal_status"), **base(it))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)
            elif it["kind"] in ("context_relation_candidate", "qualified_claim"):
                # This claim node is always in the candidate-only output. Never
                # assert a fabricated OWL object property from free-text prose.
                nid = f"{paper_id}::{d['id']}"
                semantic = d.get('semantic_relation', 'unclassified_relation')
                label = "ScientificClaim" if semantic != 'unclassified_relation' else "UnresolvedRelation"
                self.node(nid, label, subject_text=d.get('subject_text'),
                          object_text=d.get('object_text'), relation_phrase=d.get('relation_phrase'),
                          semantic_relation=semantic, assertion_type=d.get('assertion_type'),
                          claim_polarity=d.get('polarity'), claim_origin=d.get('origin'),
                          source_record_type=d.get('source_record_type'),
                          ontology_predicate_iri=None, graph_tier='candidate',
                          review_reason=d.get('reason') or 'OWL predicate or endpoints unresolved',
                          **base(it))
                local[d['id']] = nid
                self.edge(nid, "CANDIDATE_REPORTED_IN", paper_id,
                          paper_id=paper_id, status=it['status'], evidence=_ev(it))
            elif it["kind"] == "entity":
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Entity", name=d["name"], aliases=d.get("aliases"),
                          ontology_class=d["ontology_class"],
                          entity_group=d.get("entity_group"), **base(it))
                # v11 scientific context groups (phenomenon, mechanism, software,
                # phase, etc.) must retain their actual OWL type on export.
                g = d.get("entity_group") or "other"
                if g not in self.profile.groups or not self.profile.iri_for(g, d["ontology_class"]):
                    g = "application" if self.profile.iri_for("application", d["ontology_class"]) else "other"
                self._class_edge(nid, g, d["ontology_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(nid, "REPORTED_IN", paper_id)

        # Provisional source assertions from the unified fact store are
        # exported as claim *nodes* only in the candidate graph. This is an
        # administrative citation edge, never a fabricated OWL predicate.
        for fact in resolved.get('fact_store', {}).get('facts', []):
            if fact.get('fact_type') != 'source_assertion':
                continue
            validation = fact.get('validation', {})
            if validation.get('graph_status') not in self.include:
                continue
            ev = fact.get('provenance', {}).get('evidence', [])
            if not ev or not all(a.get('literal_match') for a in ev):
                continue
            nid = fact['fact_id']
            data = fact.get('data', {})
            self.node(nid, 'SourceAssertionCandidate', paper_id=paper_id,
                      source_record_id=fact.get('source_record_id'),
                      claim_text=fact.get('object'),
                      claim_kind=data.get('claim_kind'),
                      claim_origin=data.get('claim_origin'),
                      epistemic_status=data.get('epistemic_status'),
                      status=validation['graph_status'], graph_tier='candidate',
                      evidence=json.dumps(ev, ensure_ascii=False), verified=False)
            self.edge(nid, 'CANDIDATE_REPORTED_IN', paper_id, paper_id=paper_id,
                      status=validation['graph_status'], verified=False)

        # parameters (need their parent step to exist)
        for it in items:
            if it["kind"] == "parameter" and it.get("parent_id") in local:
                d = it["data"]
                nid = f"{paper_id}::{d['id']}"
                self.node(nid, "Parameter", name=d["name_in_text"], attribute=d["attribute_class"],
                          value=d.get("value"), value_max=d.get("value_max"), value_text=d.get("value_text"),
                          unit=d.get("unit"), value_si=d.get("value_si"), unit_si=d.get("unit_si"), **base(it))
                self._class_edge(nid, "process_attribute", d["attribute_class"], d.get("proposed_class_label"))
                local[d["id"]] = nid
                self.edge(local[it["parent_id"]], "HAS_PARAMETER", nid, paper_id=paper_id)

        # structural edges from passes 1-2
        for it in items:
            d, k = it["data"], it["kind"]
            me = local.get(d.get("id"))
            if me is None:
                continue
            prov = {"paper_id": paper_id, "status": it["status"], "evidence": _ev(it)}
            if k == "sample":
                for mid in d.get("material_ids", []):
                    if mid in local:
                        self.edge(me, "COMPOSED_OF", local[mid], **prov)
            elif k == "process_step":
                for x in d.get("input_ids", []) + d.get("precursor_material_ids", []):
                    if x in local:
                        self.edge(me, "HAS_INPUT", local[x], **prov)
                for x in d.get("output_sample_ids", []):
                    if x in local:
                        self.edge(me, "HAS_OUTPUT", local[x], **prov)
                if d.get("follows_step_id") in local:
                    self.edge(local[d["follows_step_id"]], "PRECEDES", me, **prov)
            elif k == "application":
                for field, edge_type in (("material_ids", "INTENDED_FOR"), ("sample_ids", "INTENDED_FOR")):
                    for x in d.get(field, []):
                        if x in local:
                            self.edge(local[x], edge_type, me, **prov)
            elif k in ("context_relation_candidate", "qualified_claim"):
                for field, edge_type in (("subject_id", "CLAIM_SUBJECT_CANDIDATE"),
                                         ("object_id", "CLAIM_OBJECT_CANDIDATE")):
                    if d.get(field) in local:
                        self.edge(me, edge_type, local[d[field]], **prov)
            elif k == "comparison":
                for field, edge_type in (("subject_id", "COMPARISON_SUBJECT"),
                                         ("comparator_id", "COMPARISON_COMPARATOR")):
                    if d.get(field) in local:
                        self.edge(me, edge_type, local[d[field]], **prov)
            elif k == "measurement":
                for x in d.get("sample_ids", []):
                    if x in local:
                        self.edge(me, "MEASURED_ON", local[x], **prov)
                for x in d.get("material_ids", []):
                    if x in local:
                        self.edge(me, "OF_MATERIAL", local[x], **prov)
                t = self.profile.iri_for("technique", d["technique_class"])
                p = self.profile.iri_for("property", d["property_class"])
                if t:
                    self.edge(me, "USES_TECHNIQUE", t, paper_id=paper_id)
                if p:
                    self.edge(me, "MEASURES", p, paper_id=paper_id)

        # pass-3 relations
        for it in items:
            if it["kind"] != "relation":
                continue
            d = it["data"]
            s = local.get(d["subject_id"])
            o = local.get(d["object_id"])
            if d["object_id"].startswith("PROP:"):
                o = self.profile.iri_for("property", d["object_id"][5:])
            if s and o:
                self.edge(s, d["predicate"], o, paper_id=paper_id, status=it["status"], confidence=d.get("confidence"),
                          trend=d.get("trend"), scope=d.get("scope"), polarity=d.get("polarity"),
                          support_type=d.get("support_type"), evidence=_ev(it), verified=False)

    # -- writers ------------------------------------------------------------------
    def prune_unused_classes(self):
        """Keep only ontology classes that are used (plus their ancestors), for a lighter graph."""
        used = {e["target"] for e in self.edges if e["type"] in ("INSTANCE_OF", "USES_TECHNIQUE", "MEASURES")}
        used |= {e["target"] for e in self.edges if self.nodes.get(e["target"], {}).get("label") == "OntologyClass"}
        keep = set(used)
        for c in list(used):
            keep |= self.profile.ontology.ancestors(c)
        self.nodes = {k: v for k, v in self.nodes.items() if v["label"] != "OntologyClass" or k in keep}
        self.edges = [e for e in self.edges if e["source"] in self.nodes and e["target"] in self.nodes]

    def write(self, out_dir: Path) -> dict:
        """Write nodes.jsonl and relationships.jsonl in Neo4j APOC JSON-lines export format.

        Node record:  {"type": "node", "id": <kg_key>, "labels": [...], "properties": {...}}
        Rel record:   {"type": "relationship", "id": "...", "label": TYPE, "start": {"id": ...},
                       "end": {"id": ...}, "properties": {...}}
        Every node carries the KGNode label and a unique kg_key property.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        def props(d, drop=()):
            out = {}
            for k, v in d.items():
                if k in drop or v is None:
                    continue
                if isinstance(v, dict) or (isinstance(v, list) and any(isinstance(x, (dict, list)) for x in v)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            return out

        with open(out_dir / "nodes.jsonl", "w", encoding="utf-8") as f:
            for n in self.nodes.values():
                p = props(n, drop=("label",))
                p["kg_key"] = n["id"]
                rec = {"type": "node", "id": n["id"], "labels": ["KGNode", n["label"]], "properties": p}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with open(out_dir / "relationships.jsonl", "w", encoding="utf-8") as f:
            for i, e in enumerate(self.edges):
                rec = {"type": "relationship", "id": f"e{i}", "label": e["type"],
                       "start": {"id": e["source"], "labels": ["KGNode", self.nodes[e["source"]]["label"]]},
                       "end": {"id": e["target"], "labels": ["KGNode", self.nodes[e["target"]]["label"]]},
                       "properties": props(e, drop=("source", "target", "type"))}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return {"nodes": len(self.nodes), "relationships": len(self.edges), "dir": str(out_dir)}

    def write_turtle(self, path: Path, base="http://example.org/matsci-kg/"):
        """RDF export typed by your ontology's class IRIs (importable with Neo4j neosemantics too)."""
        import rdflib
        from rdflib import Literal, Namespace, URIRef
        from rdflib.namespace import RDF, RDFS, XSD
        KG = Namespace(base)
        g = rdflib.Graph()
        g.bind("kg", KG)

        def ref(nid):
            return URIRef(nid) if nid.startswith("http") else KG[nid.replace("::", "/").replace(" ", "_")]

        for n in self.nodes.values():
            if n["label"] == "OntologyClass":
                continue
            s = ref(n["id"])
            g.add((s, RDF.type, KG[n["label"]]))
            if n.get("name"):
                g.add((s, RDFS.label, Literal(n["name"])))
            for k in ("value", "value_max", "value_si"):
                if isinstance(n.get(k), (int, float)):
                    g.add((s, KG[k], Literal(n[k], datatype=XSD.double)))
            for k in ("value_text", "unit", "unit_si", "data_origin", "status", "paper_id", "evidence", "proposed_class", "property_in_text", "name", "application_status", "causal_status", "baseline_value_text", "target_value_text", "proposed_parent_iri", "review_reason"):
                if n.get(k):
                    g.add((s, KG[k], Literal(n[k])))
            for k in ("mp_id", "formula", "reduced_formula", "space_group", "crystal_system", "db_version", "source"):
                if n.get(k):
                    g.add((s, KG[k], Literal(n[k])))
            for k in ("energy_above_hull_ev", "band_gap_ev"):
                if isinstance(n.get(k), (int, float)):
                    g.add((s, KG[k], Literal(n[k], datatype=XSD.double)))
            if n["label"] == "MPEntry" and n.get("url"):
                g.add((s, RDFS.seeAlso, URIRef(n["url"])))
        for e in self.edges:
            s, o = ref(e["source"]), ref(e["target"])
            if e["type"] == "INSTANCE_OF":
                g.add((s, RDF.type, o))
            elif e["type"] == "SUBCLASS_OF":
                continue
            else:
                p = URIRef(e["ontology_property"]) if e.get("ontology_property") else KG[e["type"].lower()]
                g.add((s, p, o))
                # Keep edge-level source evidence and review status in RDF, not
                # just the JSONL export. Standard RDF reification is queryable by n10s.
                if any(e.get(k) is not None for k in ("evidence", "status", "paper_id", "confidence")):
                    import hashlib
                    sig = json.dumps({"s": e["source"], "p": str(p), "o": e["target"],
                                      "paper": e.get("paper_id"), "evidence": e.get("evidence")},
                                     sort_keys=True, ensure_ascii=False)
                    assertion = KG["assertion/" + hashlib.sha256(sig.encode()).hexdigest()[:24]]
                    g.add((assertion, RDF.type, RDF.Statement))
                    g.add((assertion, RDF.subject, s))
                    g.add((assertion, RDF.predicate, p))
                    g.add((assertion, RDF.object, o))
                    for key in ("paper_id", "status", "evidence", "polarity", "support_type", "scope", "trend"):
                        if e.get(key) is not None:
                            g.add((assertion, KG[key], Literal(str(e[key]))))
                    if isinstance(e.get("confidence"), (float, int)):
                        g.add((assertion, KG.confidence, Literal(float(e["confidence"]), datatype=XSD.double)))
        g.serialize(path, format="turtle")
        return len(g)


def write_review_queue(resolved_by_paper: dict, path: Path, links: dict | None = None):
    rows = []
    for pid, res in (links or {}).items():
        for r in res.get("links", []):
            if not r.get("requires_review"):
                continue
            cands = ", ".join(f"{c['material_id']} ({c['space_group_symbol']})" for c in r.get("candidates", [])[:6])
            rows.append({
                "paper_id": pid, "kind": "mp_link", "id": r["local_id"], "status": r["status"],
                "summary": f"{r.get('name')} [{r.get('reduced_formula') or r.get('formula')}]"
                           + (f" -> candidates: {cands}" if cands else ""),
                "issues": r.get("reason") or "", "confidence": None,
                "page": None, "quote": None, "anchor": None,
                "reviewer_decision": "", "reviewer_comment": "",
            })
    for pid, res in resolved_by_paper.items():
        for it in res["items"]:
            if it["status"] in ("auto_accepted", "candidate_accepted"):
                continue
            d = it["data"]
            ev = it["evidence_anchors"][0] if it["evidence_anchors"] else {}
            if it["kind"] == "measurement":
                summary = f"{d.get('property_class')} = {d.get('value_text')} ({d.get('technique_class')}) on {d.get('sample_ids')}"
            elif it["kind"] == "relation":
                summary = f"{d.get('subject_id')} {d.get('predicate')} {d.get('object_id')} [{d.get('trend')}]"
            elif it["kind"] == "parameter":
                summary = f"{it.get('parent_id')}: {d.get('attribute_class')} = {d.get('value_text')}"
            else:
                summary = f"{d.get('name') or d.get('name_in_paper') or d.get('name_in_text')} [{d.get('ontology_class')}]"
            rows.append({
                "paper_id": pid, "kind": it["kind"], "id": it["id"], "status": it["status"],
                "summary": summary,
                "issues": "; ".join(it["issues"] + it["notes"]), "confidence": d.get("confidence"),
                "evidence_status": it.get("evidence_status"),
                "alignment_status": it.get("alignment_status"),
                "assertion_status": it.get("assertion_status"),
                "graph_tier": it.get("graph_tier"),
                "page": ev.get("page"), "quote": ev.get("quote"), "anchor": ev.get("anchor"),
                "reviewer_decision": "", "reviewer_comment": "",
            })
        for rejected in res.get("rejected_candidates", []):
            rows.append({
                "paper_id": pid, "kind": "rejected_candidate", "id": "", "status": "rejected",
                "summary": f"{rejected.get('subject_id')} {rejected.get('predicate')} {rejected.get('object_id')}",
                "issues": rejected.get("reason", ""), "confidence": None,
                "evidence_status": None, "alignment_status": None,
                "assertion_status": None, "graph_tier": "excluded",
                "page": None, "quote": None, "anchor": None,
                "reviewer_decision": "", "reviewer_comment": "",
            })
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["paper_id"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def write_ontology_gaps(resolved_by_paper: dict, path: Path):
    from collections import defaultdict
    agg = defaultdict(lambda: {"count": 0, "papers": set(), "examples": set()})
    for pid, res in resolved_by_paper.items():
        for gap in res["ontology_gaps"]:
            key = (gap["group"], (gap.get("proposed_label") or "(none given)").strip().lower())
            agg[key]["count"] += 1
            agg[key]["papers"].add(pid)
            if gap.get("text"):
                agg[key]["examples"].add(gap["text"])
    rows = [{"group": g, "proposed_class": lab, "count": v["count"], "papers": len(v["papers"]),
             "examples_in_text": "; ".join(sorted(v["examples"])[:5])} for (g, lab), v in agg.items()]
    rows.sort(key=lambda r: (-r["count"], r["group"]))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["group", "proposed_class", "count", "papers", "examples_in_text"])
        w.writeheader()
        w.writerows(rows)
    return rows
