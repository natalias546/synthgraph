"""Orchestrator: runs the stages for each paper, saving data/extractions/<paper_id>/<stage>.json.

A stage is skipped when its saved output was produced from the same inputs
(fingerprint). Claude responses are additionally cached by exact request, so a
re-run never pays twice for the same call.
"""
from __future__ import annotations

import traceback
from functools import cached_property
from pathlib import Path

from .. import extract as X
from .config import Config, load_api_key, load_env, software_versions
from .export import GraphBuilder, write_ontology_gaps, write_review_queue
from .ingest import ingest_pdf
from .io_utils import StageStore, paper_id_from_filename, read_json, sha256_file, sha256_json, write_json
from .observations import write_observations
from .materials_link import MPLookup, link_paper, write_links_csv
from .llm import ClaudeExtractor
from ..ontology_loader import Ontology, Profile
from ..ontology_resolver import OntologyResolver, annotate_validation
from .resolve import resolve_paper
from .schemas import build_schemas
from .structure import build_structure
from .evidence_context import enrich_structure
from .source_rdf import write_source_rdf
from .pre_llm_review import (make_candidates, read_or_create_review, reviewed_selection,
                             review_summary, approved_documents, apply_reviewed_mappings, refresh_review, ReviewRequired)
from .validate import validate_paper

PIPELINE_VERSION = "0.9.4"  # legacy stage keys retained; avoid re-paying for cached requests
RDF_FIRST_VERSION = "1.6.0"  # source-grounded reconciliation, optional overrides, selective escalation
# The Docling conversion is unchanged; reuse the v0.8.1 ingest cache.
INGEST_CACHE_VERSION = "0.8.1"
STAGES = ["ingest", "structure", "pre_llm_candidates", "human_review", "algorithmic_registry", "visuals", "pass1", "pass2", "preflight", "pass3", "context_reconcile", "semantic_escalation", "ontology_resolve", "validate", "post_llm_review", "resolve"]


class Pipeline:
    def __init__(self, cfg: Config, mock_responder=None):
        self.cfg = cfg
        self._mock_responder = mock_responder
        self._docling = None
        if cfg.parser not in ("docling", "pdfplumber"):
            raise ValueError(f"parser must be 'docling' or 'pdfplumber', not {cfg.parser!r}")

    # The ontology and Claude client load on first use, so parsing (until="structure")
    # runs without an ontology file or API key.
    @cached_property
    def ontology(self):
        if self.cfg.ontology_file is None:
            raise FileNotFoundError(f"No ontology for the LLM stages: {'; '.join(self.cfg.notes)}. Put the .owl in "
                                    "ontology/ or set ONTOLOGY_FILE; parsing alone needs neither (until='structure').")
        return Ontology(self.cfg.ontology_file)

    @cached_property
    def profile(self):
        return Profile(self.ontology, self.cfg.profile_file)

    @cached_property
    def schemas(self):
        return build_schemas(self.profile)

    @cached_property
    def ontology_resolver(self):
        """Local vocabulary matcher: no API calls, no changes to the OWL ontology."""
        return OntologyResolver(self.profile)

    @cached_property
    def system(self):
        return X.system_prompt(self.profile)

    @cached_property
    def fewshot(self):
        return X.load_fewshot(self.cfg.fewshot_file)

    @cached_property
    def llm(self):
        cfg = self.cfg
        return ClaudeExtractor(cfg.model, cfg.cache_dir, load_api_key(cfg.project_root),
                               max_output_tokens=cfg.max_output_tokens, allow_live_calls=cfg.allow_live_calls,
                               use_prompt_caching=cfg.use_prompt_caching, system_cache_ttl=cfg.system_cache_ttl,
                               mock_responder=self._mock_responder, response_dir=cfg.response_dir,
                               max_chars_per_call=cfg.max_chars_per_call,
                               auto_split_on_max_tokens=cfg.auto_split_on_max_tokens,
                               max_split_attempts=cfg.max_split_attempts)

    @property
    def docling(self):
        """One Docling converter per Pipeline (its models load once, on first use)."""
        if self._docling is None:
            from .docling_ingest import DoclingParser
            self._docling = DoclingParser(self.cfg.docling)
        return self._docling

    # ------------------------------------------------------------------
    @cached_property
    def mp_lookup(self) -> MPLookup:
        """Materials Project formula search (cached under data/cache/mp/). Key: MP_API_KEY in .env."""
        load_env(self.cfg.project_root)
        return MPLookup(self.cfg.cache_dir / "mp", db_version=self.cfg.mp_db_version,
                        allow_live=self.cfg.mp_allow_live)

    def papers(self) -> list[Path]:
        """All PDFs under data/publications/, including subfolders."""
        return sorted((p for p in self.cfg.papers_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
                      key=lambda p: p.name.lower())

    def find_papers(self, names) -> list[Path]:
        """Resolve file names (or stems / paper IDs) to PDFs anywhere under data/publications/."""
        all_pdfs = self.papers()
        out, missing = [], []
        for n in names:
            hits = [p for p in all_pdfs if n in (p.name, p.stem, paper_id_from_filename(p))]
            (out.extend(hits) if hits else missing.append(n))
        if missing:
            raise FileNotFoundError(f"Not found under {self.cfg.papers_dir}: {missing}")
        return out

    def update_checksums(self) -> dict:
        """Record SHA-256 of every file in data/publications/ in checksums.json (relative paths as keys)."""
        path = self.cfg.checksums_file
        current = read_json(path) if path.exists() and path.read_text(encoding="utf-8").strip() else {}
        for f in sorted(self.cfg.papers_dir.rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                current[f.relative_to(self.cfg.project_root).as_posix()] = sha256_file(f)
        write_json(path, dict(sorted(current.items())))
        return current

    def manifest(self) -> dict:
        papers = self.papers()
        return {
            "pipeline_version": PIPELINE_VERSION,
            "config": self.cfg.as_dict(),
            "software": software_versions(),
            "ontology": self.profile.summary(),
            "llm": self.llm.status,
            "system_prompt_sha256": sha256_json(self.system),
            "ontology_notes": self.cfg.notes,
            "papers": [{"paper_id": paper_id_from_filename(p), "file": p.name, "sha256": sha256_file(p)} for p in papers],
        }

    # ------------------------------------------------------------------
    def run_paper(self, pdf: Path, until: str = "resolve", force: tuple = ()) -> dict:
        pid = paper_id_from_filename(pdf)
        store = StageStore(self.cfg.outputs_dir, pid)
        out = {"paper_id": pid}
        stop_at = STAGES.index(until)

        def stage(name, fp_inputs, fn):
            stage_version = INGEST_CACHE_VERSION if name == "ingest" else (
                RDF_FIRST_VERSION if name == "preflight" else PIPELINE_VERSION)
            fp = sha256_json({"v": stage_version, "stage": name, **fp_inputs})
            cached = None if name in force else store.load(name, fp)
            if cached is not None:
                out[name] = cached
                return cached, fp
            res = store.save(name, fn(), fp)
            out[name] = res
            return res, fp

        pdf_hash = sha256_file(pdf)
        if self.cfg.parser == "docling":
            from .docling_ingest import load_docling_document, structure_from_docling
            ing, fp_ing = stage("ingest", {"pdf": pdf_hash, "parser": "docling", "docling": self.docling.fingerprint()},
                                lambda: self.docling.convert(pdf, store.dir))
            if stop_at < 1:
                return out
            st, fp_st = stage("structure", {"up": fp_ing},
                              lambda: enrich_structure(structure_from_docling(load_docling_document(store.dir / "docling.json"), ing, pdf)))
        else:
            ing, fp_ing = stage("ingest", {"pdf": pdf_hash, "parser": "pdfplumber"}, lambda: ingest_pdf(pdf))
            if stop_at < 1:
                return out
            st, fp_st = stage("structure", {"up": fp_ing}, lambda: enrich_structure(build_structure(ing)))
        # Flat reading-order list for the LLM notebooks (same shape as the old text pass).
        write_observations(st, store.dir / "observations.json")
        # Source-level RDF is provisional: never add unverified axis/fit guesses
        # to the curated Neo4j graph by mistake.
        write_source_rdf(st, store.dir / "source_records.ttl", pid)
        if stop_at < STAGES.index("pre_llm_candidates"):
            return out
        candidates, fp_candidates = stage(
            "pre_llm_candidates", {"up": fp_st, "resolver": self.ontology_resolver.fingerprint},
            lambda: make_candidates(st, self.ontology_resolver))
        if stop_at < STAGES.index("human_review"):
            return out
        review_path = store.dir / "pre_llm_review.json"
        if self.cfg.pre_llm_review:
            try:
                review = read_or_create_review(review_path, st, candidates)
            except ReviewRequired:
                # Safe preflight repair: preserve the old file, generate a new
                # pending manifest and candidate proposals. NO old approvals
                # can reach a paid stage without explicit confirmation.
                refresh = refresh_review(review_path, st, candidates, self.ontology_resolver)
                review = refresh["review"]
            out["human_review"] = {"path": str(review_path), "summary": review_summary(review, candidates)}
        else:
            out["human_review"] = {"skipped": True, "reason": "Config.pre_llm_review is False (full paper sent)"}
        if stop_at < STAGES.index("algorithmic_registry"):
            return out
        # Prepare deterministic, evidence-only Pass 1/2 records before paid calls.
        # This stage is part of preflight and is available in the notebook.
        selection = self._selection(st, candidates, review_path)
        if self.cfg.extraction_mode == "algorithmic":
            from .algorithmic_extraction import build_algorithmic_registry
            registry, fp_registry = stage(
                "algorithmic_registry",
                {"up": fp_candidates, "review": selection["review_fingerprint"],
                 "mode": self.cfg.extraction_mode, "role_parser": "hybrid_semantic_roles_v2"},
                lambda: build_algorithmic_registry(st, candidates, selection, self.ontology_resolver))
        else:
            registry, fp_registry = stage(
                "algorithmic_registry", {"up": fp_candidates, "mode": "four_pass"},
                lambda: {"skipped": True, "mode": "four_pass"})
        if stop_at < STAGES.index("visuals"):
            return out
        # Select primary source text automatically (with explicit exclusions); paid vision stays opt-in.
        full_paper = selection.get("full_paper", False)
        approved_visuals = set(selection["approved_visuals"])
        if self.cfg.extraction_mode == "algorithmic":
            from .algorithmic_context import CONTEXT_SYSTEM
            vision_system = CONTEXT_SYSTEM
        else:
            vision_system = self.system
        # A visual crop must be opted in by its source paragraph ID.
        relevant_tables = [t for t in st.get("tables", []) if t.get("paragraph_id") in approved_visuals]
        relevant_figures = [f for f in st.get("figures", []) if f.get("paragraph_id") in approved_visuals]

        def do_visuals():
            if self.cfg.parser == "docling":
                if not relevant_tables and not relevant_figures:
                    return {"overrides": {}, "added": [], "skipped": True}
                chosen = {**st, "tables": relevant_tables, "figures": relevant_figures}
                return X.run_visuals_docling(self.llm, self.schemas, chosen, store.dir, pid, vision_system,
                                             self.cfg.table_vision, self.cfg.figure_vision)
            if self.cfg.table_vision == "never":
                return {"overrides": {}, "added": [], "skipped": True}
            filtered = st if full_paper else {
                **st, "paragraphs": [p for p in st["paragraphs"] if p["id"] in approved_visuals]}
            if not filtered["paragraphs"] or not X.table_pages(filtered):
                return {"overrides": {}, "added": [], "skipped": True}
            return {"overrides": {}, "added": X.run_table_vision(self.llm, self.schemas, pdf, filtered, pid, vision_system),
                    "pages": X.table_pages(filtered)}
        vis, fp_vis = stage("visuals", {"up": fp_candidates, "review": selection["review_fingerprint"],
                                        "approved_visuals": sorted(approved_visuals),
                                        "model": self.cfg.model, "table_vision": self.cfg.table_vision,
                                        "figure_vision": self.cfg.figure_vision}, do_visuals)
        if stop_at < STAGES.index("pass1"):
            return out

        paragraphs, docs, llm_fp = self._llm_inputs(st, vis, selection)
        if self.cfg.extraction_mode == "algorithmic":
            p1, fp1 = stage("pass1", {"up": fp_registry, "mode": "algorithmic"},
                             lambda: registry["pass1"])
        else:
            p1, fp1 = stage("pass1", llm_fp,
                             lambda: X.run_pass1(self.llm, self.schemas, self.system,
                                                 docs, self.fewshot, pid, self.profile))
        from .claim_provenance import link_specimen_mentions
        specimen_links = link_specimen_mentions(st, p1)
        write_json(store.dir / "specimen_link_candidates.json", specimen_links)
        out["specimen_links"] = {"path": str(store.dir / "specimen_link_candidates.json"),
                                  "unique_formula_candidates": sum(bool(s['matched_sample_id']) for s in specimen_links),
                                  "unresolved": sum(not s['matched_sample_id'] for s in specimen_links)}
        if stop_at < STAGES.index("pass2"):
            return out
        if self.cfg.extraction_mode == "algorithmic":
            p2, fp2 = stage("pass2", {"up": fp1, "registry": fp_registry, "mode": "algorithmic"},
                            lambda: registry["pass2"])
        else:
            p2, fp2 = stage("pass2", {**llm_fp, "up": fp1},
                            lambda: X.run_pass2(self.llm, self.schemas, self.system,
                                                docs, self.fewshot, p1, pid, self.profile))
        if stop_at < STAGES.index("preflight"):
            return out
        gap_proposals = None
        gap_report = None
        if self.cfg.extraction_mode == "algorithmic" and self.cfg.rdf_first_preflight:
            from .context_triples import build_preflight_statements
            from .ontology_gap_miner import (align_preflight, cluster_gaps, write_proposed_vocabulary,
                                             resolution_audit, list_missing_ontology)
            from .graph_semantic_validator import (validate_statements, write_preflight_rdf,
                                                   optional_shacl_check)
            def preflight_builder():
                record = build_preflight_statements(
                    pid, st, registry,
                    allowed_evidence_ids=(None if full_paper else
                                          {e['id'] for e in selection['extract']}),
                    resolver=self.ontology_resolver)
                return validate_statements(align_preflight(record, self.ontology_resolver))
            preflight, fp_preflight = stage(
                "preflight", {"up": fp2, "source": fp_st,
                              "resolver": self.ontology_resolver.fingerprint,
                              "selection": selection['review_fingerprint']}, preflight_builder)
            preflight_dir = store.dir / 'preflight'
            write_json(preflight_dir / 'statements.json', preflight)
            write_json(preflight_dir / 'ambiguity_queue.json',
                       {'paper_id': pid, 'questions': preflight['ambiguity_queue']})
            initial_gaps = cluster_gaps(preflight, self.ontology_resolver)
            write_json(preflight_dir / 'ontology_gaps_initial.json', initial_gaps)
            gaps = initial_gaps
            from .ontology_gap_llm import propose_gap_mappings
            gap_proposals = propose_gap_mappings(
                gaps, self.ontology_resolver, st,
                self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                llm=self.llm if self.cfg.enable_ontology_gap_llm else None,
                enable_llm=self.cfg.enable_ontology_gap_llm,
                max_gaps=self.cfg.max_ontology_gaps_per_paper,
                batch_size=self.cfg.ontology_gap_batch_size, paper_id=pid,
                auto_resolve=self.cfg.auto_ontology_resolution)
            write_json(preflight_dir / 'ontology_mapping_proposals.json', gap_proposals)
            from .ontology_gap_llm import apply_approved_registry
            preflight = validate_statements(apply_approved_registry(
                preflight, gap_proposals, self.ontology_resolver))
            gaps = cluster_gaps(preflight, self.ontology_resolver)
            gap_report = gaps
            write_json(preflight_dir / 'ontology_gaps.json', gaps)
            write_json(preflight_dir / 'ontology_resolution_audit.json',
                       resolution_audit(initial_gaps, gaps, gap_proposals))
            write_json(preflight_dir / 'missing_ontology_categories.json', {
                'paper_id': pid, 'missing_ontology': list_missing_ontology(gaps)})
            write_json(preflight_dir / 'statements.json', preflight)
            write_preflight_rdf(preflight, preflight_dir / 'graph.ttl')
            from .scientific_semantic_graph import write_semantic_graph_rdf
            write_semantic_graph_rdf(preflight['semantic_graph'],
                                     preflight_dir / 'scientific_semantic_graph.ttl')
            write_proposed_vocabulary(gaps, preflight_dir / 'proposed_vocabulary.ttl', gap_proposals)
            if self.cfg.preflight_shacl:
                write_json(preflight_dir / 'shacl_report.json', optional_shacl_check(
                    preflight_dir / 'graph.ttl',
                    self.cfg.project_root / 'ontology' / 'preflight_statement_shapes.ttl'))
        else:
            preflight, fp_preflight = stage("preflight", {"up": fp2, "enabled": False},
                                             lambda: {"skipped": True})
        if stop_at < STAGES.index("pass3"):
            return out
        if self.cfg.extraction_mode == "algorithmic":
            from .algorithmic_context import run_algorithmic_context
            p3, fp3 = stage("pass3", {**llm_fp, "up": fp2, "registry": fp_registry,
                                     "preflight_snapshot": sha256_json(preflight)},
                            lambda: run_algorithmic_context(
                                self.llm, docs, registry, st, pid,
                                mode=self.cfg.context_call_mode,
                                max_questions=self.cfg.max_ambiguity_questions_per_call,
                                preflight=preflight if not preflight.get("skipped") else None))
        else:
            p3, fp3 = stage("pass3", {**llm_fp, "up": fp2},
                            lambda: X.run_pass3(self.llm, self.schemas, self.system,
                                                docs, self.fewshot, self.profile, p1, p2, pid))
        if self.cfg.extraction_mode == "algorithmic":
            from .payload_manifest import save_immutable_snapshot
            preflight_snapshot = save_immutable_snapshot(store.dir, "preflight_package", {
                "documents": docs, "algorithmic_registry": registry,
                "preflight_statement_fingerprint": fp_preflight,
                "selected_primary_sentence_ids": [e["id"] for e in selection.get("extract", [])],
                "ontology_profile": self.ontology_resolver.fingerprint,
            })
            pass3_snapshot = save_immutable_snapshot(store.dir, "original_pass3", p3)
            write_json(store.dir / "preflight_package_manifest.json", {
                "paper_id": pid, "source_snapshot": preflight_snapshot,
                "original_llm_output_snapshot": pass3_snapshot,
                "immutable_snapshots": True,
            })
        if stop_at < STAGES.index("context_reconcile"):
            return out
        if self.cfg.extraction_mode == "algorithmic":
            from .context_reconcile import reconcile_context
            reconciliation, fp_reconcile = stage("context_reconcile",
                {"up": fp3, "registry": fp_registry},
                lambda: reconcile_context(registry, p3, st))
        else:
            reconciliation, fp_reconcile = stage("context_reconcile", {"up": fp3, "mode": "four_pass"},
                lambda: {"extraction": p3, "skipped": True})
        if stop_at < STAGES.index("semantic_escalation"):
            return out
        # Additional paid semantic clarification is OFF by default. Even when
        # enabled it is bounded and does not rewrite the original provider reply.
        if self.cfg.extraction_mode == "algorithmic" and self.cfg.allow_semantic_escalation:
            from .semantic_escalation import run_semantic_escalation
            from .context_reconcile import reconcile_context
            answered = {a.get('ambiguity_id') for a in reconciliation.get('audit', [])
                        if a.get('status') in ('context_supported', 'already_represented')}
            unresolved = [a['id'] for a in registry.get('ambiguities', [])
                          if a.get('id') not in answered]
            escalation, fp_esc = stage("semantic_escalation",
                {"up": fp_reconcile, "unresolved": sha256_json(unresolved),
                 "budget": self.cfg.semantic_escalation_max_usd,
                 "limit": self.cfg.semantic_escalation_max_questions,
                 "model": self.cfg.model},
                lambda: run_semantic_escalation(self.llm, registry, st, self.cfg, pid, unresolved))
            if escalation.get('context_assessments'):
                extra = {**reconciliation['extraction'],
                         'context_assessments': reconciliation['extraction'].get('context_assessments', [])
                                                + escalation['context_assessments']}
                reconciled_extraction = reconcile_context(registry, extra, st)['extraction']
            else:
                reconciled_extraction = reconciliation['extraction']
        else:
            escalation, fp_esc = stage("semantic_escalation", {"up": fp_reconcile, "enabled": False},
                                       lambda: {"skipped": True, "reason": "disabled_or_baseline"})
            reconciled_extraction = reconciliation['extraction']
        if stop_at < STAGES.index("ontology_resolve"):
            return out
        from .post_llm_review import read_mapping_decisions, apply_mapping_overrides
        overrides_path = store.dir / "mapping_decisions.json"
        decisions = read_mapping_decisions(overrides_path) if self.cfg.extraction_mode == 'algorithmic' else {'decisions': []}
        decisions_hash = sha256_json(decisions)
        def do_resolve():
            result = self.ontology_resolver.resolve_extraction(
                {"pass1": p1, "pass2": p2, "pass3": reconciled_extraction})
            result = apply_reviewed_mappings(result, selection, self.ontology_resolver)
            if self.cfg.extraction_mode == 'algorithmic':
                result = apply_mapping_overrides(result, decisions, self.ontology_resolver, st)
            return result
        aligned, fp_aligned = stage("ontology_resolve",
            {"up": fp_esc, "resolver": self.ontology_resolver.fingerprint,
             "decisions": decisions_hash}, do_resolve)
        if stop_at < STAGES.index("validate"):
            return out

        def do_validate():
            validated = validate_paper(aligned, paragraphs, self.profile,
                                       self.cfg.min_confidence_for_auto_accept,
                                       approved_primary_sentence_ids=(
                                           None if full_paper else {e["id"] for e in selection["extract"]}),
                                       approved_visual_paragraph_ids=set(selection["approved_visuals"]))
            return annotate_validation(validated, aligned)

        val, fp_val = stage("validate", {"up": fp_aligned,
                                       "profile": sha256_json(self.profile.summary()),
                                       "min_conf": self.cfg.min_confidence_for_auto_accept}, do_validate)
        if stop_at < STAGES.index("post_llm_review"):
            return out
        if self.cfg.extraction_mode == 'algorithmic':
            from .post_llm_review import build_post_llm_manifest
            # Save mapping dependencies in a separate machine artifact;
            # mapping_decisions.json remains an explicit, independent overlay.
            old_mapping_manifest = store.load('post_llm_review')
            manifest, fp_manifest = stage('post_llm_review',
                {'up': fp_val, 'decisions': decisions_hash},
                lambda: build_post_llm_manifest(val, aligned, st, self.ontology_resolver,
                                                decisions, old_mapping_manifest))
        else:
            manifest, fp_manifest = stage('post_llm_review', {'up': fp_val, 'mode': 'four_pass'},
                                          lambda: {'skipped': True, 'mode': 'four_pass'})
        if self.cfg.extraction_mode == 'algorithmic':
            from .payload_manifest import save_immutable_snapshot
            save_immutable_snapshot(store.dir, 'post_llm_review', manifest)
        if stop_at < STAGES.index("resolve"):
            return out
<<<<<<< HEAD
        res, fp_res = stage("resolve", {"up": fp_manifest}, lambda: resolve_paper(val))
        # Optional enrichment: link materials to Materials Project entries (computed reference data;
        # no Claude call). Runs when cfg.mp_link is set, or when asked for with until="materials_link".
        # A lookup failure is recorded per material, never raised.
        if self.cfg.mp_link or until == "materials_link":
            stage("materials_link", {"up": fp_res, "mp": self.mp_lookup.fingerprint()},
                  lambda: link_paper(res, st, self.mp_lookup))
=======
        from .unified_facts import build_unified_fact_store
        from .fact_store_merge import merge_validated_facts, unresolved_candidates
        from .postmerge_ontology_resolution import resolve_unified_statements
        from .scientific_store import consolidate_store
        from .fact_review_report import write_fact_review
        from .graph_semantic_validator import write_preflight_rdf
        def do_final():
            resolved = resolve_paper(val)
            legacy = build_unified_fact_store(
                pid, resolved, registry=registry if self.cfg.extraction_mode == 'algorithmic' else {},
                structure=st, context_output=reconciled_extraction,
                approved_evidence_ids=(None if full_paper else
                                        {e['id'] for e in selection['extract']}))
            if self.cfg.extraction_mode == 'algorithmic' and not preflight.get('skipped'):
                store_v2 = merge_validated_facts(pid, preflight, legacy, st,
                                                 context_output=reconciled_extraction,
                                                 resolved=resolved)
                # Every statement, not just LLM-amended relationships, receives
                # a local post-merge ontology attempt against the active OWL.
                store_v2 = resolve_unified_statements(
                    store_v2, self.ontology_resolver, proposals=gap_proposals,
                    registry_path=self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                    structure=st, auto_resolve=self.cfg.auto_ontology_resolution)
                merged_gaps = cluster_gaps(store_v2, self.ontology_resolver)
                # Previous notebook queries are supported during migration.
                store_v2['facts'] = legacy['facts']
                store_v2['canonical_fact_ids'] = legacy['canonical_fact_ids']
                resolved['fact_store'] = consolidate_store(store_v2,
                    gap_report=merged_gaps,
                    proposals=store_v2['merged_ontology_mapping_proposals'],
                    preserve_provisional=self.cfg.auto_preserve_provisional)
            else:
                resolved['fact_store'] = legacy
            return resolved
        mapping_memory = self.cfg.resolution_dir / 'ontology_mapping_registry.json'
        mapping_memory_fingerprint = (sha256_json(read_json(mapping_memory))
                                      if mapping_memory.exists() else None)
        final, _ = stage('resolve', {'up': fp_manifest, 'fact_store_version': '5.0-universal-semantic-graph',
                                    'preflight': fp_preflight,
                                    'gap_proposals': sha256_json(gap_proposals or {}),
                                    'registry': mapping_memory_fingerprint}, do_final)
        if final.get('fact_store'):
            facts = final['fact_store']
            write_json(store.dir / 'fact_store.json', facts)
            if facts.get('statements') is not None:
                if facts.get('postmerge_ontology_resolution'):
                    write_json(store.dir / 'postmerge_ontology_resolution.json',
                               facts['postmerge_ontology_resolution'])
                write_json(store.dir / 'scientific_fact_store.json', facts)
                write_json(store.dir / 'ontology_mapping_proposals.json',
                           {'paper_id':pid, 'proposals':facts.get('ontology_mapping_proposals',[]),
                            'summary':facts.get('ontology_proposal_summary',{})})
            out['fact_store_summary'] = facts['summary']
            if facts.get('statements') is not None:
                write_json(store.dir / 'validated_fact_store.json', facts)
                write_json(store.dir / 'unresolved_candidates.json', unresolved_candidates(facts))
                write_fact_review(facts, store.dir / 'scientific_fact_store.md')
                write_fact_review(facts, store.dir / 'validated_fact_store.md')
                write_preflight_rdf(facts, store.dir / 'validated_graph.ttl')
                from .scientific_semantic_graph import write_semantic_graph_rdf
                if facts.get('semantic_graph'):
                    write_semantic_graph_rdf(facts['semantic_graph'], store.dir / 'scientific_semantic_graph.ttl')
                    write_semantic_graph_rdf(facts['semantic_graph'], store.dir / 'canonical_semantic_graph.ttl', canonical_only=True)
                if self.cfg.preflight_shacl:
                    from .graph_semantic_validator import optional_shacl_check
                    write_json(store.dir / 'post_llm_shacl_report.json', optional_shacl_check(
                        store.dir / 'validated_graph.ttl',
                        self.cfg.project_root / 'ontology' / 'preflight_statement_shapes.ttl'))
                self._write_publication_manifest(pid, store.dir, facts)
>>>>>>> 0be2b207fe94c985ac4d728f28cfc892c7de45e9
        out["meta"] = {"title": st["title"], "pdf": pdf.name, "sha256": pdf_hash,
                       "extraction_mode": self.cfg.extraction_mode,
                       "review_fingerprint": selection["review_fingerprint"],
                       "selected_primary_sentence_ids": [e["id"] for e in selection["extract"]],
                       "approved_primary_sentence_ids": [e["id"] for e in selection["extract"]],
                       "approved_visual_paragraph_ids": selection["approved_visuals"],
                       "documents": [{"chunk": d["chunk"], "chars": d["chars"]} for d in docs],
                       "provider_usage": [u for u in getattr(self.llm, 'ledger', [])
                                          if u.get('paper_id') == pid]}
        return out

    def recompute_local_mappings(self, paper_id: str) -> dict:
        """Revalidate changed mappings from SAVED passes, with no model client or PDF parsing.

        This safe path never invokes run_paper(), _ask_chunks(), or Claude.
        Use after editing mapping_decisions.json or updating the active OWL.
        """
        if self.cfg.extraction_mode != 'algorithmic':
            raise ValueError('Mapping-only recomputation is supported in algorithmic mode')
        store = StageStore(self.cfg.outputs_dir, paper_id)
        cached = {s: store.load(s) for s in ('structure', 'pre_llm_candidates',
                                            'algorithmic_registry', 'pass1', 'pass2', 'pass3', 'visuals')}
        required = ('structure', 'pre_llm_candidates', 'algorithmic_registry', 'pass1', 'pass2', 'pass3')
        missing = [x for x in required if cached[x] is None]
        if missing:
            raise FileNotFoundError('Missing saved stages for local recompute: '+', '.join(missing))
        st = cached['structure']; c = cached['pre_llm_candidates']
        selection = self._selection(st, c, store.dir / 'pre_llm_review.json')
        from .context_reconcile import reconcile_context
        from .post_llm_review import (read_mapping_decisions, apply_mapping_overrides,
                                       build_post_llm_manifest)
        raw = reconcile_context(cached['algorithmic_registry'], cached['pass3'], st)
        escalated = store.load('semantic_escalation') or {}
        if escalated.get('context_assessments'):
            enhanced = {**raw['extraction'],
                        'context_assessments': raw['extraction'].get('context_assessments', [])
                                                + escalated['context_assessments']}
            p3 = reconcile_context(cached['algorithmic_registry'], enhanced, st)['extraction']
        else:
            p3 = raw['extraction']
        original = {'pass1': cached['pass1'], 'pass2': cached['pass2'], 'pass3': p3}
        aligned = apply_reviewed_mappings(self.ontology_resolver.resolve_extraction(original),
                                          selection, self.ontology_resolver)
        decisions = read_mapping_decisions(store.dir / 'mapping_decisions.json')
        aligned = apply_mapping_overrides(aligned, decisions, self.ontology_resolver, st)
        from collections import defaultdict
        cues = defaultdict(set)
        for ev in st.get('semantic_evidence', []):
            cues[ev['paragraph_id']].update(ev.get('scientific_roles', []))
        vis = cached['visuals'] or {'overrides': {}, 'added': []}
        paragraphs = [{**p, **vis.get('overrides', {}).get(p['id'], {}),
                       'scientific_cues': sorted(cues[p['id']])} for p in st['paragraphs']]
        paragraphs += vis.get('added', [])
        val = validate_paper(aligned, paragraphs, self.profile,
                             self.cfg.min_confidence_for_auto_accept,
                             approved_primary_sentence_ids=(None if selection.get('full_paper') else
                             {e['id'] for e in selection.get('extract', [])}),
                             approved_visual_paragraph_ids=set(selection.get('approved_visuals', [])))
        val = annotate_validation(val, aligned)
        old_manifest = store.load('post_llm_review')
        manifest = build_post_llm_manifest(val, aligned, st, self.ontology_resolver,
                                           decisions, old_manifest)
        key = sha256_json({'source': cached['pass3'].get('_fingerprint'),
                          'decisions': decisions, 'ontology': self.ontology_resolver.fingerprint})
        store.save('ontology_resolve', aligned, key)
        store.save('validate', val, key)
        store.save('post_llm_review', manifest, key)
        from .payload_manifest import save_immutable_snapshot
        save_immutable_snapshot(store.dir, 'post_llm_review', manifest)
        from .unified_facts import build_unified_fact_store
        from .fact_store_merge import merge_validated_facts, unresolved_candidates
        from .postmerge_ontology_resolution import resolve_unified_statements
        from .scientific_store import consolidate_store
        from .fact_review_report import write_fact_review
        from .context_triples import build_preflight_statements
        from .ontology_gap_miner import (align_preflight, cluster_gaps, write_proposed_vocabulary,
                                             resolution_audit, list_missing_ontology)
        from .graph_semantic_validator import validate_statements, write_preflight_rdf
        final = resolve_paper(val)
        legacy = build_unified_fact_store(
            paper_id, final, registry=cached['algorithmic_registry'], structure=st,
            context_output=p3, approved_evidence_ids=(
                None if selection.get('full_paper') else
                {e['id'] for e in selection.get('extract', [])}))
        if self.cfg.rdf_first_preflight:
            preflight = validate_statements(align_preflight(build_preflight_statements(
                paper_id, st, cached['algorithmic_registry'],
                allowed_evidence_ids=(None if selection.get('full_paper') else
                                      {e['id'] for e in selection.get('extract', [])}),
                resolver=self.ontology_resolver),
                self.ontology_resolver))
            write_json(store.dir / 'preflight' / 'statements.json', preflight)
            write_preflight_rdf(preflight, store.dir / 'preflight' / 'graph.ttl')
            from .scientific_semantic_graph import write_semantic_graph_rdf
            write_semantic_graph_rdf(preflight['semantic_graph'],
                                     store.dir / 'preflight' / 'scientific_semantic_graph.ttl')
            gaps = cluster_gaps(preflight, self.ontology_resolver)
            initial_gaps = gaps
            write_json(store.dir / 'preflight' / 'ontology_gaps_initial.json', gaps)
            write_json(store.dir / 'preflight' / 'ambiguity_queue.json',
                       {'paper_id': paper_id, 'questions': preflight['ambiguity_queue']})
            write_proposed_vocabulary(gaps, store.dir / 'preflight' / 'proposed_vocabulary.ttl')
            from .ontology_gap_llm import propose_gap_mappings, apply_approved_registry
            saved_proposals = read_json(store.dir / 'preflight' / 'ontology_mapping_proposals.json') \
                if (store.dir / 'preflight' / 'ontology_mapping_proposals.json').exists() else None
            # Never make provider calls from recompute_local_mappings().
            memory_proposals = propose_gap_mappings(gaps, self.ontology_resolver, st,
                self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                enable_llm=False, paper_id=paper_id,
                auto_resolve=self.cfg.auto_ontology_resolution)
            if saved_proposals:
                remembered={x['gap_id']:x for x in saved_proposals.get('proposals', [])}
                for prop in memory_proposals['proposals']:
                    if not (prop['status']=='approved_registry' or prop.get('auto_validated')) and prop['gap_id'] in remembered:
                        prop.update(remembered[prop['gap_id']])
            preflight = validate_statements(apply_approved_registry(
                preflight, memory_proposals, self.ontology_resolver))
            gaps = cluster_gaps(preflight, self.ontology_resolver)
            write_json(store.dir / 'preflight' / 'ontology_gaps.json', gaps)
            write_json(store.dir / 'preflight' / 'ontology_resolution_audit.json',
                       resolution_audit(initial_gaps, gaps, memory_proposals))
            write_json(store.dir / 'preflight' / 'missing_ontology_categories.json', {
                'paper_id':paper_id, 'missing_ontology':list_missing_ontology(gaps)})
            facts = merge_validated_facts(paper_id, preflight, legacy, st,
                                          context_output=p3, resolved=final)
            facts = resolve_unified_statements(
                facts, self.ontology_resolver, proposals=memory_proposals,
                registry_path=self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                structure=st, auto_resolve=self.cfg.auto_ontology_resolution)
            gaps = cluster_gaps(facts, self.ontology_resolver)
            merged_proposals = facts['merged_ontology_mapping_proposals']
            facts = consolidate_store(facts, gap_report=gaps, proposals=merged_proposals,
                                      preserve_provisional=self.cfg.auto_preserve_provisional)
            write_proposed_vocabulary(gaps, store.dir / 'preflight' / 'proposed_vocabulary.ttl',
                                      memory_proposals)
            facts['facts'] = legacy['facts']
            facts['canonical_fact_ids'] = legacy['canonical_fact_ids']
        else:
            facts = legacy
        final['fact_store'] = facts
        final = store.save('resolve', final, key)
        write_json(store.dir / 'fact_store.json', facts)
        if facts.get('statements') is not None:
            if facts.get('postmerge_ontology_resolution'):
                write_json(store.dir / 'postmerge_ontology_resolution.json',
                           facts['postmerge_ontology_resolution'])
            write_json(store.dir / 'scientific_fact_store.json', facts)
            write_json(store.dir / 'ontology_mapping_proposals.json',
                       {'paper_id':paper_id, 'proposals':facts.get('ontology_mapping_proposals',[]),
                        'summary':facts.get('ontology_proposal_summary',{})})
            write_json(store.dir / 'validated_fact_store.json', facts)
            write_json(store.dir / 'unresolved_candidates.json', unresolved_candidates(facts))
            write_fact_review(facts, store.dir / 'scientific_fact_store.md')
            write_fact_review(facts, store.dir / 'validated_fact_store.md')
            write_preflight_rdf(facts, store.dir / 'validated_graph.ttl')
            from .scientific_semantic_graph import write_semantic_graph_rdf
            if facts.get('semantic_graph'):
                write_semantic_graph_rdf(facts['semantic_graph'], store.dir / 'scientific_semantic_graph.ttl')
                write_semantic_graph_rdf(facts['semantic_graph'], store.dir / 'canonical_semantic_graph.ttl', canonical_only=True)
            self._write_publication_manifest(paper_id, store.dir, facts)
        return {'paper_id': paper_id, 'ontology_resolve': aligned, 'validate': val,
                'post_llm_review': manifest, 'resolve': final,
                'fact_store_summary': facts['summary'],
                'llm_calls': 0, 'recalculation': 'local_only'}

    def _selection(self, st, candidates, review_path) -> dict:
        """What Claude may read. With Config.pre_llm_review off: the whole paper and every table/figure crop
        (table_vision/figure_vision still apply). With it on: automatically selected evidence (explicit exclusions honored), and opted-in crops."""
        if not self.cfg.pre_llm_review:
            visuals = [x["paragraph_id"] for x in st.get("tables", []) + st.get("figures", [])
                       if x.get("paragraph_id")]
            return {"full_paper": True, "extract": [], "context_only": [], "hints": {},
                    "review_fingerprint": None, "approved_visuals": visuals, "counts": {}}
        review = read_or_create_review(review_path, st, candidates)
        return reviewed_selection(st, candidates, review, self.ontology_resolver)

    def _documents(self, st, paragraphs, selection) -> list[dict]:
        if selection.get("full_paper"):
            return X.build_documents({**st, "paragraphs": paragraphs}, st["title"],
                                     self.cfg.skip_sections, self.cfg.max_chars_per_call)
        return approved_documents(st, selection, self.cfg.max_chars_per_call)

    def _llm_inputs(self, st, vis, selection):
        """Paragraphs (with table/figure vision applied), the documents sent to Claude, and the fingerprint
        inputs of the Claude passes."""
        from collections import defaultdict
        cues = defaultdict(set)
        for ev in st.get("semantic_evidence", []):
            cues[ev["paragraph_id"]].update(ev.get("scientific_roles", []))
        paragraphs = [{**p, **vis["overrides"].get(p["id"], {}),
                       "scientific_cues": sorted(cues[p["id"]])} for p in st["paragraphs"]] + vis["added"]
        docs = self._documents(st, paragraphs, selection)
        if selection.get("full_paper"):  # vision transcriptions are already in the full document
            return paragraphs, docs, self._llm_fp(docs, selection)
        # Transcriptions from explicitly approved vision assets may supplement
        # the source sentence packets; they are never silently included.
        visual_paragraphs = [p for p in paragraphs if p.get("text_source") == "claude_vision"
                             and p["id"] in selection["approved_visuals"]]
        visual_paragraphs += [p for p in vis.get("added", []) if p.get("provenance") == "claude_vision"]
        if visual_paragraphs:
            extras = X.build_documents({**st, "paragraphs": visual_paragraphs}, st["title"],
                                       self.cfg.skip_sections, self.cfg.max_chars_per_call)
            for extra in extras:
                extra["chunk"] = len(docs)
                docs.append(extra)
        return paragraphs, docs, self._llm_fp(docs, selection)

    def _llm_fp(self, docs, selection) -> dict:
        if self.cfg.extraction_mode == "algorithmic":
            from .algorithmic_context import CONTEXT_SYSTEM, FOCUSED_SYSTEM, CONTEXT_SCHEMAS, FOCUSED_TASK_VERSION
            return {"review": selection["review_fingerprint"],
                    "docs": sha256_json([d["text"] for d in docs]),
                    "system": sha256_json(FOCUSED_SYSTEM if self.cfg.context_call_mode == 'ambiguities_only'
                                          else CONTEXT_SYSTEM),
                    "prompt_protocol": (FOCUSED_TASK_VERSION if self.cfg.context_call_mode == 'ambiguities_only'
                                        and self.cfg.rdf_first_preflight else 'legacy-broad-or-targeted'),
                    "cfg": self.cfg.fingerprint_fields(),
                    "schemas": sha256_json({k: v.model_json_schema()
                                            for k, v in CONTEXT_SCHEMAS.items()})}
        return {"review": selection["review_fingerprint"], "candidates": self.ontology_resolver.fingerprint,
                "docs": sha256_json([d["text"] for d in docs]), "system": sha256_json(self.system),
                "fewshot": sha256_json(self.fewshot), "cfg": self.cfg.fingerprint_fields(),
                "schemas": sha256_json({k: v.model_json_schema() for k, v in self.schemas.items()})}

    def _pass_saved(self, pid, st, passes, selection=None) -> bool:
        """True only when the exact reviewed input and output-stage hashes match."""
        if self.cfg.extraction_mode == "algorithmic":
            # The existing four-pass cache-chain cannot certify a two-call run.
            # Conservatively estimate a fresh extraction; cache mechanisms still
            # skip actual repeated stages through their exact fingerprints.
            return False
        store = StageStore(self.cfg.outputs_dir, pid)
        if selection is None:
            return False
        can = store.load("pre_llm_candidates")
        if not can:
            return False
        visual_fp = sha256_json({"v": PIPELINE_VERSION, "stage": "visuals",
                                 "up": can.get("_fingerprint"),
                                 "review": selection["review_fingerprint"],
                                 "approved_visuals": sorted(selection["approved_visuals"]),
                                 "model": self.cfg.model,
                                 "table_vision": self.cfg.table_vision,
                                 "figure_vision": self.cfg.figure_vision})
        vis = store.load("visuals", visual_fp)
        if not vis:
            return False
        if passes == 0:
            return True
        llm_fp = self._llm_inputs(st, vis, selection)[2]
        up = None
        for k in range(1, passes + 1):
            inputs = {**llm_fp, **({"up": up} if up else {})}
            up = sha256_json({"v": PIPELINE_VERSION, "stage": f"pass{k}", **inputs})
            if store.load(f"pass{k}", up) is None:
                return False
        return True

    def estimate_cost_from_preflight(self, package: dict, until: str = "resolve",
                                     show: bool = True) -> dict:
        """Price the EXACT reviewed text packets previewed by the notebook.

        package = {paper_id, structure, selection, documents}, where documents
        is transmission_tables(...)["packets_raw"]. Do not rerun preflight or
        silently skip a saved extraction: this is a fresh-run cost projection.
        Uses only local token approximations and saved usage; no API
        calls of any kind (including token-counting) are made.
        """
        from . import cost
        pid = package["paper_id"]
        st = package["structure"]
        selection = package["selection"]
        docs = package["documents"]
        if not isinstance(docs, list) or not docs or any(
                not isinstance(d, dict) or not isinstance(d.get("text"), str)
                for d in docs):
            raise ValueError("Preflight package must contain nonempty raw text packets")
        # Guard against a notebook where the review was changed after the table
        # was built, or packets were accidentally edited/reordered in memory.
        expected = self._documents(st, st["paragraphs"], selection)
        if [d["text"] for d in expected] != [d["text"] for d in docs]:
            raise ValueError("Preflight package no longer matches the selected evidence; "
                             "rerun the transmission preview cell before costing")
        stop = STAGES.index(until)
        passes = (2 if stop >= STAGES.index("pass3") else 0) if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic" \
            else max(0, min(3, stop - STAGES.index("visuals")))
        count = cost.TokenCounter(model=self.cfg.model)
        if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic":
            from .algorithmic_context import CONTEXT_SYSTEM, FOCUSED_SYSTEM
            system_tokens = count(FOCUSED_SYSTEM if self.cfg.context_call_mode == 'ambiguities_only'
                                  else CONTEXT_SYSTEM)
        else:
            system_tokens = count(self.system)
        approved_assets = set(selection.get("approved_visuals", []))
        images = 0
        if stop >= STAGES.index("visuals"):
            if self.cfg.parser == "docling":
                if self.cfg.table_vision != "never":
                    images += sum(1 for t in st.get("tables", [])
                                  if t.get("paragraph_id") in approved_assets and t.get("crop")
                                  and (self.cfg.table_vision == "always" or
                                       (self.cfg.table_vision == "fallback" and t.get("needs_vision"))))
                if self.cfg.figure_vision:
                    images += sum(1 for f in st.get("figures", [])
                                  if f.get("paragraph_id") in approved_assets and f.get("crop"))
            elif self.cfg.table_vision != "never":
                images = len({p["page"] for p in st["paragraphs"]
                              if p["id"] in approved_assets
                              and (p["kind"] == "table" or
                                   p.get("caption_of", "").startswith("table"))})
        registry_tokens = 0
        registry_tokens_by_chunk = []
        algorithmic_inputs_by_chunk = []
        if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic":
            from .algorithmic_extraction import build_algorithmic_registry
            from .algorithmic_context import planned_context_inputs
            candidates = package.get("candidates")
            if candidates is None:
                candidates = StageStore(self.cfg.outputs_dir, pid).load("pre_llm_candidates") if hasattr(self.cfg, "outputs_dir") else None
            if candidates is None:
                raise ValueError("Algorithmic preflight cost requires candidate-stage data. "
                                 "Add 'candidates': cand_review to preflight_package")
            fresh = build_algorithmic_registry(st, candidates, selection, self.ontology_resolver)
            supplied = package.get("algorithmic_registry")
            if supplied is not None and sha256_json({k: supplied.get(k) for k in fresh}) != sha256_json(fresh):
                raise ValueError("Algorithmic registry changed; rerun preflight before costing")
            preflight_for_prompt = None
            if self.cfg.rdf_first_preflight and self.cfg.context_call_mode == 'ambiguities_only':
                from .context_triples import build_preflight_statements
                from .ontology_gap_miner import align_preflight
                from .graph_semantic_validator import validate_statements
                preflight_for_prompt = validate_statements(align_preflight(build_preflight_statements(
                    pid, st, fresh, allowed_evidence_ids=(None if selection.get('full_paper') else
                                                         {e['id'] for e in selection['extract']})),
                    self.ontology_resolver))
            plans = planned_context_inputs(fresh, st, docs,
                mode=self.cfg.context_call_mode,
                max_questions=self.cfg.max_ambiguity_questions_per_call,
                preflight=preflight_for_prompt)
            algorithmic_inputs_by_chunk = [{
                'chunk': p['chunk'],
                'call_type': p.get('call_type', 'context3a'),
                'source3a_tokens': count(p['source3a']),
                'task3a_tokens': count(p['task3a']),
                'source3b_tokens': count(p['source3b']) if p['run3b'] else 0,
                'task3b_tokens': count(p['task3b']) if p['run3b'] else 0,
                'run3b': p['run3b'],
                'features3a': cost.prompt_workload(p['task3a']),
                'features3b': cost.prompt_workload(p['task3b']) if p['run3b'] else {},
            } for p in plans]
            registry_tokens_by_chunk = [p['task3a_tokens'] for p in algorithmic_inputs_by_chunk]
            registry_tokens = sum(registry_tokens_by_chunk)
        rows = [{"paper_id": pid,
                 "doc_tokens": ([p['source3a_tokens'] for p in algorithmic_inputs_by_chunk]
                                 if self.cfg.extraction_mode == 'algorithmic' else
                                 [count(d["text"]) for d in docs]) if passes else [],
                 "chunks": ([p['chunk'] for p in plans] if self.cfg.extraction_mode == 'algorithmic'
                            else [d.get("chunk", i) for i, d in enumerate(docs)]),
                 "registry_tokens": registry_tokens,
                 "registry_tokens_by_chunk": registry_tokens_by_chunk,
                 "algorithmic_inputs_by_chunk": algorithmic_inputs_by_chunk,
                 "images": images,
                 "saved": False}]
        outputs = cost.output_range(cost.observed_outputs(self.cfg.cache_dir, self.cfg.model))
        history = cost.observed_calls(self.cfg.cache_dir, self.cfg.model,
                                      getattr(self.cfg, 'response_dir', None))
        result = cost.estimate(
            self.cfg.model, system_tokens, rows, outputs,
            passes, mode=getattr(self.cfg, "extraction_mode", "four_pass"),
            observations=history,
            max_output_tokens=getattr(self.cfg, "max_output_tokens", 32000),
            max_split_attempts=getattr(self.cfg, "max_split_attempts", 8),
        )
        if (self.cfg.enable_ontology_gap_llm and
                self.cfg.extraction_mode=='algorithmic' and
                STAGES.index(until)>=STAGES.index('preflight')):
            from .ontology_gap_miner import cluster_gaps
            from .ontology_auto_resolution import remaining_gap_count
            forecast=cost.ontology_gap_llm_upper_bound(
                self.cfg.model,
                min(self.cfg.max_ontology_gaps_per_paper,
                    remaining_gap_count(cluster_gaps(preflight_for_prompt, self.ontology_resolver), self.ontology_resolver,
                        st, self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                        auto_resolve=self.cfg.auto_ontology_resolution))
                if preflight_for_prompt else self.cfg.max_ontology_gaps_per_paper,
                batch_size=self.cfg.ontology_gap_batch_size)
            result['ontology_gap_llm_potential_high_usd']=forecast['high_usd']
            result['ontology_gap_llm_calls_upper']=forecast['calls_upper']
            result['high_usd']+=forecast['high_usd']
            result['calls']+=forecast['calls_upper']
        result["source"] = "preflight_package"
        result["extraction_mode"] = getattr(self.cfg, "extraction_mode", "four_pass")
        result["packet_count"] = len(docs)
        result["packet_sha256"] = sha256_json([d["text"] for d in docs])
        if (getattr(self.cfg, 'extraction_mode', 'four_pass') == 'algorithmic'
                and getattr(self.cfg, 'allow_semantic_escalation', False)):
            from .semantic_escalation import plan_semantic_escalation
            plan = plan_semantic_escalation(fresh, st, self.cfg)
            potential = min(self.cfg.semantic_escalation_max_usd,
                            plan.get('cost_upper_usd', 0.0)) if plan.get('will_call') else 0.0
            result['escalation_potential_high_usd'] = potential
            result['high_usd'] += potential
            if result['rows']:
                result['rows'][0]['high_usd'] += potential
        result["text"] = cost.summary_text(self.cfg.model, system_tokens,
                                            count.exact, outputs, result)
        if result.get('ontology_gap_llm_calls_upper'):
            result['text'] += (f"\n  Optional ontology-gap proposals: up to "
                f"{result['ontology_gap_llm_calls_upper']} batches, "
                f"${result['ontology_gap_llm_potential_high_usd']:.4f} additional forecast "
                "(before exact cache replay / approved mapping reuse).")
        result["text"] += ("\n  input: EXACT preflight preview packets "
                            f"({len(docs)} chunks; hypothetical fresh extraction, "
                            "not zeroed by an existing cached run)")
        if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic":
            result["text"] += ("\n  3b input is a preflight projection; context links generated "
                               "by 3a can expand the second request. Actual usage is authoritative.")
        if images:
            result["text"] += ("\n  Note: opted-in vision can create extra "
                               "transcription text packets not in this preview.")
        if show:
            print(result["text"], flush=True)
        return result

    def estimate_cost(self, papers=None, until="resolve", show=True) -> dict:
        """What the Claude stages up to `until` would cost, before calling anything. With
        Config.pre_llm_review on, automatically selected text and explicitly opted-in vision are counted."""
        from . import cost
        stop = STAGES.index(until)
        passes = (2 if stop >= STAGES.index("pass3") else 0) if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic" \
            else max(0, min(3, stop - STAGES.index("visuals")))
        # With review on, fail closed for the complete batch before contacting token-counting APIs.
        approved = []
        for pdf in papers or self.papers():
            pid = paper_id_from_filename(pdf)
            r = self.run_paper(pdf, until="human_review")
            st, candidates = r["structure"], r["pre_llm_candidates"]
            selection = self._selection(st, candidates, StageStore(self.cfg.outputs_dir, pid).dir / "pre_llm_review.json")
            approved.append((pdf, pid, st, selection))
        count = cost.TokenCounter(model=self.cfg.model)
        if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic":
            from .algorithmic_context import CONTEXT_SYSTEM, FOCUSED_SYSTEM
            system_tokens = count(FOCUSED_SYSTEM if self.cfg.context_call_mode == 'ambiguities_only'
                                  else CONTEXT_SYSTEM)
        else:
            system_tokens = count(self.system)
        rows = []
        for pdf, pid, st, selection in approved:
            docs = self._documents(st, st["paragraphs"], selection)
            approved_assets = set(selection["approved_visuals"])
            images = 0
            if stop >= STAGES.index("visuals"):
                if self.cfg.parser == "docling":
                    if self.cfg.table_vision != "never":
                        images += sum(1 for t in st.get("tables", []) if t.get("paragraph_id") in approved_assets
                                      and t.get("crop") and (self.cfg.table_vision == "always"
                                      or (self.cfg.table_vision == "fallback" and t.get("needs_vision"))))
                    if self.cfg.figure_vision:
                        images += sum(1 for f in st.get("figures", []) if f.get("paragraph_id") in approved_assets and f.get("crop"))
                elif self.cfg.table_vision != "never":
                    images = len({p["page"] for p in st["paragraphs"] if p["id"] in approved_assets
                                  and (p["kind"] == "table" or p.get("caption_of", "").startswith("table"))})
            registry_tokens = 0
            registry_tokens_by_chunk = []
            algorithmic_inputs_by_chunk = []
            if getattr(self.cfg, "extraction_mode", "four_pass") == "algorithmic":
                from .algorithmic_extraction import build_algorithmic_registry
                from .algorithmic_context import planned_context_inputs
                c = StageStore(self.cfg.outputs_dir, pid).load("pre_llm_candidates")
                if c is None:
                    raise ValueError("Missing pre_llm_candidates stage for algorithmic costing")
                r = build_algorithmic_registry(st, c, selection, self.ontology_resolver)
                preview = None
                if self.cfg.rdf_first_preflight and self.cfg.context_call_mode == 'ambiguities_only':
                    from .context_triples import build_preflight_statements
                    from .ontology_gap_miner import align_preflight
                    from .graph_semantic_validator import validate_statements
                    preview = validate_statements(align_preflight(build_preflight_statements(
                        pid, st, r, allowed_evidence_ids=(None if selection.get('full_paper') else
                                                          {e['id'] for e in selection['extract']})),
                        self.ontology_resolver))
                plans = planned_context_inputs(r, st, docs,
                    mode=self.cfg.context_call_mode,
                    max_questions=self.cfg.max_ambiguity_questions_per_call,
                    preflight=preview)
                algorithmic_inputs_by_chunk = [{
                    'chunk': p['chunk'],
                'call_type': p.get('call_type', 'context3a'),
                'source3a_tokens': count(p['source3a']),
                    'task3a_tokens': count(p['task3a']),
                    'source3b_tokens': count(p['source3b']) if p['run3b'] else 0,
                    'task3b_tokens': count(p['task3b']) if p['run3b'] else 0,
                    'run3b': p['run3b'],
                    'features3a': cost.prompt_workload(p['task3a']),
                    'features3b': cost.prompt_workload(p['task3b']) if p['run3b'] else {},
                } for p in plans]
                registry_tokens_by_chunk = [p['task3a_tokens'] for p in algorithmic_inputs_by_chunk]
                registry_tokens = sum(registry_tokens_by_chunk)
            rows.append({"paper_id": pid, "doc_tokens": ([p['source3a_tokens'] for p in algorithmic_inputs_by_chunk]
                         if self.cfg.extraction_mode == 'algorithmic' else [count(d["text"]) for d in docs]) if passes else [],
                         "chunks": ([p['chunk'] for p in plans] if self.cfg.extraction_mode == 'algorithmic'
                                    else [d.get("chunk", i) for i, d in enumerate(docs)]),
                         "registry_tokens": registry_tokens,
                         "registry_tokens_by_chunk": registry_tokens_by_chunk,
                         "algorithmic_inputs_by_chunk": algorithmic_inputs_by_chunk,
                         "images": images, "saved": self._pass_saved(pid, st, passes, selection)})
        outputs = cost.output_range(cost.observed_outputs(self.cfg.cache_dir, self.cfg.model))
        history = cost.observed_calls(self.cfg.cache_dir, self.cfg.model,
                                      getattr(self.cfg, 'response_dir', None))
        result = cost.estimate(
            self.cfg.model, system_tokens, rows, outputs,
            passes, mode=getattr(self.cfg, "extraction_mode", "four_pass"),
            observations=history,
            max_output_tokens=getattr(self.cfg, "max_output_tokens", 32000),
            max_split_attempts=getattr(self.cfg, "max_split_attempts", 8),
        )
        if (self.cfg.enable_ontology_gap_llm and
                self.cfg.extraction_mode=='algorithmic' and
                stop >= STAGES.index('preflight')):
            from .ontology_gap_miner import cluster_gaps
            potential=0.0; extra_calls=0
            for row,(_pdf,pid,st,selection) in zip(result['rows'],approved):
                from .algorithmic_extraction import build_algorithmic_registry
                from .context_triples import build_preflight_statements
                from .ontology_gap_miner import align_preflight
                from .graph_semantic_validator import validate_statements
                cand=StageStore(self.cfg.outputs_dir,pid).load('pre_llm_candidates')
                reg=build_algorithmic_registry(st,cand,selection,self.ontology_resolver)
                preview=validate_statements(align_preflight(build_preflight_statements(
                    pid,st,reg,allowed_evidence_ids=(None if selection.get('full_paper') else
                        {e['id'] for e in selection['extract']})),self.ontology_resolver))
                from .ontology_auto_resolution import remaining_gap_count
                gaps=remaining_gap_count(cluster_gaps(preview, self.ontology_resolver), self.ontology_resolver,
                    st, self.cfg.resolution_dir / 'ontology_mapping_registry.json',
                    auto_resolve=self.cfg.auto_ontology_resolution)
                forecast=cost.ontology_gap_llm_upper_bound(self.cfg.model,
                    min(gaps,self.cfg.max_ontology_gaps_per_paper),
                    batch_size=self.cfg.ontology_gap_batch_size)
                row['ontology_gap_llm_high_usd']=forecast['high_usd']
                row['high_usd']+=forecast['high_usd']
                potential+=forecast['high_usd']; extra_calls+=forecast['calls_upper']
            result['high_usd']+=potential
            result['ontology_gap_llm_potential_high_usd']=potential
            result['ontology_gap_llm_calls_upper']=extra_calls
            result['calls']+=extra_calls
        if (getattr(self.cfg, 'extraction_mode', 'four_pass') == 'algorithmic'
                and getattr(self.cfg, 'allow_semantic_escalation', False)):
            from .semantic_escalation import plan_semantic_escalation
            possible = 0.0
            for row, (pdf, pid, st, selection) in zip(result['rows'], approved):
                candidate = StageStore(self.cfg.outputs_dir, pid).load('pre_llm_candidates')
                reg = build_algorithmic_registry(st, candidate, selection, self.ontology_resolver)
                plan = plan_semantic_escalation(reg, st, self.cfg)
                high = min(self.cfg.semantic_escalation_max_usd,
                           plan.get('cost_upper_usd', 0.0)) if plan.get('will_call') else 0.0
                row['escalation_potential_high_usd'] = high
                row['high_usd'] += high
                possible += high
            result['high_usd'] += possible
            result['escalation_potential_high_usd'] = possible
        result["text"] = cost.summary_text(self.cfg.model, system_tokens, count.exact, outputs, result)
        if result.get('ontology_gap_llm_calls_upper'):
            result['text'] += (f"\n  Optional ontology-gap proposals: up to "
                f"{result['ontology_gap_llm_calls_upper']} batches, "
                f"${result['ontology_gap_llm_potential_high_usd']:.4f} additional forecast "
                "(before exact cache replay / approved mapping reuse).")
        if show:
            print(result["text"], flush=True)
        return result

    def check_schemas(self, until="resolve", show=True) -> dict:
        """Confirm the API accepts every output schema the stages up to `until` will send (a few tokens each;
        a schema that passed before is remembered). Raises SchemaTooComplex naming any refused schema."""
        stop = STAGES.index(until)
        names = []
        if stop >= STAGES.index("visuals"):
            if self.cfg.table_vision != "never":
                names.append("page_tables")
            if self.cfg.figure_vision:
                names.append("figure_description")
        names += [n for n, s in (("samples_processes", "pass1"), ("measurements", "pass2"), ("relations", "pass3"),
                                 ("applications_comparisons", "pass3")) if stop >= STAGES.index(s)]
        if self.cfg.extraction_mode == "algorithmic":
            from .algorithmic_context import CONTEXT_SCHEMAS
            chosen = {n: self.schemas[n] for n in names if n in ("page_tables", "figure_description")}
            if stop >= STAGES.index("pass3"):
                if self.cfg.context_call_mode == 'ambiguities_only':
                    chosen['focused_ambiguities'] = CONTEXT_SCHEMAS['focused_ambiguities']
                else:
                    chosen.update({k: CONTEXT_SCHEMAS[k] for k in ('context_relations', 'context_comparisons')})
        else:
            chosen = {n: self.schemas[n] for n in names}
        if (self.cfg.enable_ontology_gap_llm and
                stop >= STAGES.index('preflight') and
                self.cfg.extraction_mode=='algorithmic'):
            from .ontology_gap_llm import GapDecisions
            chosen['ontology_gap_decisions']=GapDecisions
        status = self.llm.check_schemas(chosen)
        if show and status:
            print("Output schemas:", ", ".join(f"{k} {v}" for k, v in status.items()), flush=True)
        return status

    def run_all(self, until="resolve", force=(), papers=None, stop_on_error=False, max_cost_usd=None) -> dict:
        """Run the stages for each paper. Before the first Claude call, the cost estimate is printed;
        with max_cost_usd (argument or Config), the run stops if the high estimate is above it."""
        results, errors = {}, {}
        self.update_checksums()
        if STAGES.index(until) >= STAGES.index("visuals"):
            from .cost import CostLimitExceeded
            # Resolve source-selection manifests without constructing an LLM
            # client or contacting any token-counting API. Only after source selection
            # should schema checks/cost estimation reach model infrastructure.
            est = self.estimate_cost(papers, until)
            if self.cfg.allow_live_calls and est.get('calls', 0) > 0:
                self.check_schemas(until)
            limit = max_cost_usd if max_cost_usd is not None else self.cfg.max_cost_usd
            if limit is not None and est["high_usd"] > limit:
                raise CostLimitExceeded(f"High estimate ${est['high_usd']:.2f} is above max_cost_usd=${limit:.2f}. "
                                        "Raise the limit or run fewer papers.")
        for pdf in papers or self.papers():
            print(f"[{pdf.name}]", flush=True)
            try:
                results[paper_id_from_filename(pdf)] = self.run_paper(pdf, until=until, force=force)
            except Exception as exc:
                errors[pdf.name] = f"{type(exc).__name__}: {exc}"
                print("  ERROR:", errors[pdf.name], flush=True)
                if stop_on_error:
                    traceback.print_exc()
                    raise
        return {"results": results, "errors": errors}

    # ------------------------------------------------------------------
<<<<<<< HEAD
    def link_materials(self, results: dict, force: bool = False) -> dict:
        """Run only the materials_link stage for papers that already have a saved `resolve` output.

        Nothing earlier is re-run and no Claude call is made, so this is safe on a finished batch
        (e.g. after load_results). Uses the same fingerprint as run_paper, so both share one saved
        stage. Updates `results` in place and returns it."""
        for pid, r in results.items():
            res, st = r.get("resolve"), r.get("structure")
            if not res or not st:
                continue
            store = StageStore(self.cfg.outputs_dir, pid)
            fp = sha256_json({"v": PIPELINE_VERSION, "stage": "materials_link",
                              "up": res.get("_fingerprint"), "mp": self.mp_lookup.fingerprint()})
            cached = None if force else store.load("materials_link", fp)
            r["materials_link"] = cached if cached is not None else store.save(
                "materials_link", link_paper(res, st, self.mp_lookup), fp)
        return results
=======
    def _write_publication_manifest(self, paper_id, directory, fact_store):
        """Auditable hand-off: report first, then export/publish. No DB connection."""
        directory=Path(directory)
        from .io_utils import sha256_file
        report=directory/'scientific_fact_store.md'
        store_path=directory/'scientific_fact_store.json'
        rdf=directory/'validated_graph.ttl'
        doc={'paper_id':paper_id,'store_version':fact_store.get('version'),
             'source':'scientific_fact_store.json','review':'scientific_fact_store.md',
             'canonical_count':fact_store.get('summary',{}).get('validated',0),
             'candidate_count':fact_store.get('summary',{}).get('candidates',0),
             'review_generated':report.exists(), 'database_uploaded':False,
             'requires_explicit_publish_call':True,
             'files_sha256':{f.name:sha256_file(f) for f in (
                store_path,report,rdf,directory/'scientific_semantic_graph.ttl',
                directory/'canonical_semantic_graph.ttl') if f.exists()}}
        from .publication_readiness import assess_publication
        readiness = assess_publication(fact_store) if fact_store.get('statements') is not None else {'ready':True,'blockers':[]}
        write_json(directory/'publication_readiness.json', readiness)
        doc['publication_readiness'] = {
            'ready':readiness['ready'], 'blocker_count':len(readiness['blockers']),
            'policy_version':readiness.get('version')}
        write_json(directory/'publication_manifest.json',doc)
        return doc

    def publish_neo4j(self, out_dir: Path | None = None, *, dry_run: bool = True,
                      uri=None, user=None, password=None, database=None, driver=None) -> dict:
        """Explicit Neo4j publication from a prior Pipeline.export() call.

        dry_run=True requires no Neo4j installation or credentials. The review
        report and unified store must exist for every paper in the package.
        """
        from .neo4j_publisher import publish_graph
        out_dir=Path(out_dir or self.cfg.graph_dir)
        manifest=out_dir/'publication_manifest.json'
        if not manifest.exists():
            raise FileNotFoundError('Run Pipeline.export() to create a publication manifest first')
        record=read_json(manifest)
        for paper_id in record.get('paper_ids',[]):
            directory=self.cfg.outputs_dir/paper_id
            for name in ('scientific_fact_store.json','scientific_fact_store.md',
                         'publication_manifest.json','publication_readiness.json'):
                if not (directory/name).exists():
                    raise FileNotFoundError(f'Missing review prerequisite: {directory/name}')
            from .publication_readiness import assess_publication
            stored = read_json(directory/'scientific_fact_store.json')
            readiness = assess_publication(stored)
            if not readiness['ready']:
                raise ValueError(f'Current scientific publication audit blocks {paper_id}: {readiness["blockers"][:4]}')
            for name,digest in record.get('review_artifact_hashes',{}).get(paper_id,{}).items():
                artifact=directory/name
                if not artifact.exists() or sha256_file(artifact)!=digest:
                    raise ValueError(f'Review output changed after graph export: {artifact}. Re-export first.')
        return publish_graph(out_dir, uri=uri,user=user,password=password,
                             database=database,dry_run=dry_run,driver=driver)
>>>>>>> 0be2b207fe94c985ac4d728f28cfc892c7de45e9

    def export(self, results: dict, out_dir: Path | None = None, prune_classes=True) -> dict:
        """Write data/graph/: nodes.jsonl, relationships.jsonl, graph.ttl, review_queue.csv,
        ontology_gaps.csv, run_manifest.json."""
        out_dir = Path(out_dir or self.cfg.graph_dir)
        resolved = {pid: r["resolve"] for pid, r in results.items() if "resolve" in r}
<<<<<<< HEAD
        links = {pid: r["materials_link"] for pid, r in results.items() if r.get("materials_link")}
        def graph_for(statuses, destination):
            gb = GraphBuilder(self.profile, include_statuses=statuses)
            for pid, res in resolved.items():
                gb.add_paper(pid, results[pid].get("meta", {}), res, links=links.get(pid))
=======
        # Verify that the readable report still corresponds to the same store
        # finalized by the pipeline, before generating a database package.
        review_hashes={}
        readiness_reports={}
        for pid,res in resolved.items():
            store_data=res.get('fact_store') or {}
            if store_data.get('statements') is None:
                continue  # legacy four-pass behavior remains supported
            directory=self.cfg.outputs_dir/pid
            manifest_path=directory/'publication_manifest.json'
            if not manifest_path.exists():
                raise FileNotFoundError(f'Missing reviewed-store manifest: {manifest_path}')
            manifest=read_json(manifest_path)
            for name,digest in manifest.get('files_sha256',{}).items():
                artifact=directory/name
                if not artifact.exists() or sha256_file(artifact)!=digest:
                    raise ValueError(f'Review artifact changed since finalization: {artifact}; '
                                     'regenerate the review before exporting')
            if sha256_json(read_json(directory/'scientific_fact_store.json'))!=sha256_json(store_data):
                raise ValueError(f'Stored fact data differs from requested export for {pid}')
            from .publication_readiness import assess_publication
            check = assess_publication(store_data)
            write_json(directory/'publication_readiness.json', check)
            readiness_reports[pid] = check
            if not check['ready']:
                raise ValueError(f'Unsafe canonical graph statements in {pid}: {check["blockers"][:5]}')
            review_hashes[pid]=manifest.get('files_sha256',{})
        def graph_for(statuses, destination):
            gb = GraphBuilder(self.profile, include_statuses=statuses)
            for pid, res in resolved.items():
                store = res.get('fact_store', {})
                if store.get('statements') is not None:
                    gb.add_fact_store(pid, results[pid].get('meta', {}), store)
                else:
                    gb.add_paper(pid, results[pid].get("meta", {}), res)
>>>>>>> 0be2b207fe94c985ac4d728f28cfc892c7de45e9
            if prune_classes:
                gb.prune_unused_classes()
            info = gb.write(destination)
            info["rdf_triples"] = gb.write_turtle(destination / "graph.ttl")
            return info
        # The canonical graph contains only mechanically auto-accepted assertions.
        # They remain unverified scientific facts; reviewed/provisional claims are segregated.
        info = graph_for(("auto_accepted",), out_dir)
        candidate_dir = out_dir / "candidates"
<<<<<<< HEAD
        info["candidate_graph"] = graph_for(("auto_accepted", "needs_review"), candidate_dir)
        info["review_queue_rows"] = write_review_queue(resolved, out_dir / "review_queue.csv", links=links)
        if links:
            info["materials_link_rows"] = write_links_csv(links, out_dir / "materials_links.csv")
=======
        info["candidate_graph"] = graph_for(("candidate_accepted", "needs_review"), candidate_dir)
        info["review_queue_rows"] = write_review_queue(resolved, out_dir / "review_queue.csv")
>>>>>>> 0be2b207fe94c985ac4d728f28cfc892c7de45e9
        info["ontology_gap_rows"] = len(write_ontology_gaps(resolved, out_dir / "ontology_gaps.csv"))
        write_json(out_dir / "run_manifest.json", self.manifest())
        write_json(out_dir / 'publication_manifest.json', {
            'store_type':'scientific_fact_store', 'paper_ids':sorted(resolved),
            'human_readable_review_required':True,
            'review_artifact_hashes':review_hashes,
            'scientific_readiness':{pid:{'ready':v['ready'],'canonical_checked':v['canonical_checked'],
                'candidate_checked':v['candidate_checked'], 'policy_version':v['version']} for pid,v in readiness_reports.items()},
            'canonical_nodes':info['nodes'],
            'canonical_relationships':info['relationships'],
            'candidate_nodes':info['candidate_graph']['nodes'],
            'candidate_relationships':info['candidate_graph']['relationships'],
            'database_uploaded':False, 'publish_requires_explicit_call':True})
        return info


def load_results(outputs_dir: Path) -> dict:
    """Reload saved stage outputs (e.g. in a fresh session) without running anything."""
    res = {}
    for d in sorted(Path(outputs_dir).iterdir()):
        if d.is_dir() and not d.name.startswith("_"):
            r = {"paper_id": d.name}
            for s in STAGES:
                p = d / f"{s}.json"
                if p.exists():
                    r[s] = read_json(p)
            if "ingest" in r and "structure" in r:
                r["meta"] = {"title": r["structure"].get("title"), "pdf": r["ingest"]["source"]["pdf"],
                             "sha256": r["ingest"]["source"]["sha256"]}
            res[d.name] = r
    return res
