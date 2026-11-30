"""Runs the pipeline stages for each paper and saves each result to data/extractions/<paper>/<stage>.json.

A stage is skipped when its saved result came from the same inputs (its "fingerprint").
Claude answers are also cached by exact request, so re-running never pays twice for the same call.
"""
from __future__ import annotations

import traceback
from collections import defaultdict
from functools import cached_property
from pathlib import Path

from .. import extract as X
from ..ontology_loader import Ontology, Profile
from ..ontology_resolver import OntologyResolver, annotate_validation
from . import cost
from .claim_provenance import link_specimen_mentions
from .config import Config, load_api_key, software_versions
from .evidence_context import enrich_structure
from .export import GraphBuilder, write_ontology_gaps, write_review_queue
from .io_utils import StageStore, paper_id_from_filename, read_json, sha256_file, sha256_json, write_json
from .llm import ClaudeExtractor, drop_null_text
from .materials_link import MPLookup, link_paper, write_links_csv
from .observations import write_observations
from .resolve import resolve_paper
from .schemas import build_schemas
from .source_rdf import write_source_rdf
from .validate import validate_paper

PIPELINE_VERSION = "1.1.0"     # 4-pass, whole paper (pre-LLM review removed)
INGEST_CACHE_VERSION = "0.8.1"  # Docling conversion unchanged: keep reusing saved ingests
STAGES = ["ingest", "structure", "visuals", "pass1", "pass2", "pass3",
          "ontology_resolve", "validate", "resolve", "materials_link"]
PASSES = ("pass1", "pass2", "pass3")


class Pipeline:
    def __init__(self, cfg: Config, mock_responder=None):
        if cfg.parser not in ("docling", "pdfplumber"):
            raise ValueError(f"parser must be 'docling' or 'pdfplumber', not {cfg.parser!r}")
        self.cfg = cfg
        self._mock_responder = mock_responder   # tests answer instead of Claude

    # Everything below loads on first use, so parsing alone needs no ontology or API key.
    @cached_property
    def ontology(self):
        if self.cfg.ontology_file is None:
            raise FileNotFoundError(f"No ontology for the LLM stages: {'; '.join(self.cfg.notes)}. "
                                    "Put the .owl in ontology/ or set ONTOLOGY_FILE.")
        return Ontology(self.cfg.ontology_file)

    @cached_property
    def profile(self):
        return Profile(self.ontology, self.cfg.profile_file)

    @cached_property
    def schemas(self):
        return build_schemas(self.profile)

    @cached_property
    def ontology_resolver(self):
        return OntologyResolver(self.profile)

    @cached_property
    def system(self):
        return X.system_prompt(self.profile)

    @cached_property
    def fewshot(self):
        return X.load_fewshot(self.cfg.fewshot_file)

    @cached_property
    def llm(self):
        c = self.cfg
        return ClaudeExtractor(c.model, c.cache_dir, load_api_key(c.project_root),
                               max_output_tokens=c.max_output_tokens, allow_live_calls=c.allow_live_calls,
                               use_prompt_caching=c.use_prompt_caching, system_cache_ttl=c.system_cache_ttl,
                               mock_responder=self._mock_responder)

    @cached_property
    def docling(self):
        from .docling_ingest import DoclingParser
        return DoclingParser(self.cfg.docling)

    @cached_property
    def mp_lookup(self):
        return MPLookup(self.cfg.cache_dir / "mp", db_version=self.cfg.mp_db_version,
                        allow_live=self.cfg.mp_allow_live)

    @cached_property
    def shortlist_mapper(self):
        from ..ontology_resolver.shortlist import ShortlistMapper
        llm = ClaudeExtractor(self.cfg.shortlist_model, self.cfg.cache_dir, load_api_key(self.cfg.project_root),
                              allow_live_calls=self.cfg.allow_live_calls, mock_responder=self._mock_responder)
        return ShortlistMapper(self.ontology_resolver, llm, min_confidence=self.cfg.shortlist_min_confidence)

    # -- paper files -----------------------------------------------------------
    def papers(self) -> list[Path]:
        """Every PDF under data/publications/ (subfolders included)."""
        pdfs = (p for p in self.cfg.papers_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")
        return sorted(pdfs, key=lambda p: p.name.lower())

    def find_papers(self, names) -> list[Path]:
        """File names, stems or paper IDs -> PDF paths."""
        found, missing = [], []
        for n in names:
            hits = [p for p in self.papers() if n in (p.name, p.stem, paper_id_from_filename(p))]
            found.extend(hits) if hits else missing.append(n)
        if missing:
            raise FileNotFoundError(f"Not found under {self.cfg.papers_dir}: {missing}")
        return found

    def update_checksums(self) -> dict:
        """Record the SHA-256 of every file in data/publications/ in checksums.json."""
        path = self.cfg.checksums_file
        sums = read_json(path) if path.exists() and path.read_text(encoding="utf-8").strip() else {}
        for f in sorted(self.cfg.papers_dir.rglob("*")):
            if f.is_file() and not f.name.startswith("."):
                sums[f.relative_to(self.cfg.project_root).as_posix()] = sha256_file(f)
        write_json(path, dict(sorted(sums.items())))
        return sums

    def manifest(self) -> dict:
        """What produced this run: versions, config, ontology and paper hashes."""
        return {"pipeline_version": PIPELINE_VERSION, "config": self.cfg.as_dict(),
                "software": software_versions(), "ontology": self.profile.summary(), "llm": self.llm.status,
                "system_prompt_sha256": sha256_json(self.system), "ontology_notes": self.cfg.notes,
                "papers": [{"paper_id": paper_id_from_filename(p), "file": p.name, "sha256": sha256_file(p)}
                           for p in self.papers()]}

    # -- one paper -------------------------------------------------------------
    def run_paper(self, pdf: Path, until: str = "resolve", force: tuple = ()) -> dict:
        """Run the stages for one PDF up to `until`; returns {stage: result}."""
        pid = paper_id_from_filename(pdf)
        store = StageStore(self.cfg.outputs_dir, pid)
        out = {"paper_id": pid}
        last = STAGES.index(until)

        def stage(name, inputs, compute):
            """Load the saved result if its inputs are unchanged, else compute and save it."""
            version = INGEST_CACHE_VERSION if name == "ingest" else PIPELINE_VERSION
            fp = sha256_json({"v": version, "stage": name, **inputs})
            saved = None if name in force else store.load(name, fp)
            out[name] = saved if saved is not None else store.save(name, compute(), fp)
            return out[name], fp

        def done(name):
            return last < STAGES.index(name)

        # 1. Read the PDF and split it into sections, paragraphs, tables and figures.
        pdf_hash = sha256_file(pdf)
        if self.cfg.parser == "docling":
            from .docling_ingest import load_docling_document, structure_from_docling
            ing, fp = stage("ingest", {"pdf": pdf_hash, "parser": "docling", "docling": self.docling.fingerprint()},
                            lambda: self.docling.convert(pdf, store.dir))
            if done("structure"):
                return out
            st, fp = stage("structure", {"up": fp}, lambda: enrich_structure(
                structure_from_docling(load_docling_document(store.dir / "docling.json"), ing, pdf)))
        else:
            from .ingest import ingest_pdf
            from .structure import build_structure
            ing, fp = stage("ingest", {"pdf": pdf_hash, "parser": "pdfplumber"}, lambda: ingest_pdf(pdf))
            if done("structure"):
                return out
            st, fp = stage("structure", {"up": fp}, lambda: enrich_structure(build_structure(ing)))
        write_observations(st, store.dir / "observations.json")
        write_source_rdf(st, store.dir / "source_records.ttl", pid)

        # 2. Claude reads table images Docling couldn't structure (and figures if figure_vision is on).
        if done("visuals"):
            return out
        vis, _ = stage("visuals", self._visual_inputs(fp), lambda: self._visuals(pdf, st, store.dir, pid))

        # 3. Claude's three extraction passes over the paper text.
        paragraphs, docs, llm_fp = self._llm_inputs(st, vis)
        run_pass = {
            "pass1": lambda p: X.run_pass1(self.llm, self.schemas, self.system, docs, self.fewshot, pid, self.profile),
            "pass2": lambda p: X.run_pass2(self.llm, self.schemas, self.system, docs, self.fewshot,
                                           p["pass1"], pid, self.profile),
            "pass3": lambda p: X.run_pass3(self.llm, self.schemas, self.system, docs, self.fewshot,
                                           self.profile, p["pass1"], p["pass2"], pid),
        }
        passes, up = {}, None
        for name in PASSES:
            if done(name):
                return out
            passes[name], up = stage(name, {**llm_fp, **({"up": up} if up else {})},
                                     lambda: run_pass[name](passes))
            if name == "pass1":
                self._save_specimen_links(st, passes["pass1"], store.dir, out)
        passes = {k: drop_null_text(v) for k, v in passes.items()}   # Claude sometimes writes "null" as text

        # 4. Match terms to ontology classes, check everything against the source, merge duplicates.
        if done("ontology_resolve"):
            return out
        aligned, fp = stage("ontology_resolve",
                            {"up": up, "resolver": self.ontology_resolver.fingerprint,
                             "shortlist": self.shortlist_mapper.fingerprint if self.cfg.shortlist_mapping else None},
                            lambda: self._resolve_terms(passes, pid))
        if done("validate"):
            return out
        val, fp = stage("validate", {"up": fp, "profile": sha256_json(self.profile.summary()),
                                     "min_conf": self.cfg.min_confidence_for_auto_accept},
                        lambda: self._validate(aligned, paragraphs, st))
        if done("resolve"):
            return out
        res, fp = stage("resolve", {"up": fp}, lambda: resolve_paper(val))

        # 5. Optional: link materials to Materials Project entries.
        if self.cfg.mp_link or until == "materials_link":
            stage("materials_link", {"up": fp, "mp": self.mp_lookup.fingerprint()},
                  lambda: link_paper(res, st, self.mp_lookup))
        out["meta"] = {"title": st["title"], "pdf": pdf.name, "sha256": pdf_hash,
                       "documents": [{"chunk": d["chunk"], "chars": d["chars"]} for d in docs],
                       "provider_usage": [u for u in self.llm.ledger if u.get("paper_id") == pid]}
        return out

    # -- steps used by run_paper -------------------------------------------------
    def _visual_inputs(self, structure_fp) -> dict:
        c = self.cfg
        return {"up": structure_fp, "model": c.model, "table_vision": c.table_vision, "figure_vision": c.figure_vision}

    def _visuals(self, pdf, st, out_dir, pid) -> dict:
        """Claude transcribes tables Docling couldn't structure (and describes figures if figure_vision is on)."""
        skipped = {"overrides": {}, "added": [], "skipped": True}
        if self.cfg.parser == "docling":
            if not st.get("tables") and not st.get("figures"):
                return skipped
            return X.run_visuals_docling(self.llm, self.schemas, st, out_dir, pid, self.system,
                                         self.cfg.table_vision, self.cfg.figure_vision)
        if self.cfg.table_vision == "never" or not X.table_pages(st):
            return skipped
        return {"overrides": {}, "added": X.run_table_vision(self.llm, self.schemas, pdf, st, pid, self.system),
                "pages": X.table_pages(st)}

    def _llm_inputs(self, st, vis):
        """Paragraphs with table/figure transcriptions applied, the text chunks sent to Claude, and their fingerprint."""
        cues = defaultdict(set)   # scientific roles detected per paragraph (a hint shown to Claude)
        for ev in st.get("semantic_evidence", []):
            cues[ev["paragraph_id"]].update(ev.get("scientific_roles", []))
        paragraphs = [{**p, **vis["overrides"].get(p["id"], {}), "scientific_cues": sorted(cues[p["id"]])}
                      for p in st["paragraphs"]] + vis["added"]
        docs = X.build_documents({**st, "paragraphs": paragraphs}, st["title"],
                                 self.cfg.skip_sections, self.cfg.max_chars_per_call)
        fp = {"docs": sha256_json([d["text"] for d in docs]), "system": sha256_json(self.system),
              "fewshot": sha256_json(self.fewshot), "cfg": self.cfg.fingerprint_fields(),
              "schemas": sha256_json({k: v.model_json_schema() for k, v in self.schemas.items()})}
        return paragraphs, docs, fp

    def _save_specimen_links(self, st, pass1, out_dir, out):
        """Which sample each formula mention in the text most likely refers to (a review aid)."""
        links = link_specimen_mentions(st, pass1)
        write_json(out_dir / "specimen_link_candidates.json", links)
        out["specimen_links"] = {"path": str(out_dir / "specimen_link_candidates.json"),
                                 "unique_formula_candidates": sum(bool(s["matched_sample_id"]) for s in links),
                                 "unresolved": sum(not s["matched_sample_id"] for s in links)}

    def _resolve_terms(self, passes, pid) -> dict:
        result = self.ontology_resolver.resolve_extraction(passes)
        if self.cfg.shortlist_mapping:
            result = self.shortlist_mapper.apply(result, paper_id=pid)
        return result

    def _validate(self, aligned, paragraphs, st) -> dict:
        visuals = {x["paragraph_id"] for x in st.get("tables", []) + st.get("figures", []) if x.get("paragraph_id")}
        val = validate_paper(aligned, paragraphs, self.profile, self.cfg.min_confidence_for_auto_accept,
                             approved_primary_sentence_ids=None, approved_visual_paragraph_ids=visuals)
        return annotate_validation(val, aligned)

    # -- cost ------------------------------------------------------------------
    def _images(self, st, until) -> int:
        """How many table/figure images Claude would look at."""
        c = self.cfg
        if STAGES.index(until) < STAGES.index("visuals"):
            return 0
        if c.parser != "docling":
            return 0 if c.table_vision == "never" else len(X.table_pages(st))
        tables = sum(1 for t in st.get("tables", []) if t.get("crop")
                     and (c.table_vision == "always" or (c.table_vision == "fallback" and t.get("needs_vision"))))
        figures = sum(1 for f in st.get("figures", []) if f.get("crop"))
        return (0 if c.table_vision == "never" else tables) + (figures if c.figure_vision else 0)

    def estimate_cost(self, papers=None, until="resolve", show=True) -> dict:
        """Estimated Claude cost of the stages up to `until`, printed before anything is called."""
        count = cost.TokenCounter(self.llm.client, self.cfg.model)
        n_passes = max(0, min(3, STAGES.index(until) - STAGES.index("visuals")))
        rows = []
        for pdf in papers or self.papers():
            r = self.run_paper(pdf, until="structure")   # parsing only: free
            st = r["structure"]
            docs = X.build_documents(st, st["title"], self.cfg.skip_sections, self.cfg.max_chars_per_call)
            rows.append({"paper_id": r["paper_id"], "images": self._images(st, until),
                         "doc_tokens": [count(d["text"]) for d in docs] if n_passes else [],
                         "saved": self._passes_saved(r["paper_id"], st, n_passes)})
        system_tokens = count(self.system)
        outputs = cost.output_range(cost.observed_outputs(self.cfg.cache_dir, self.cfg.model))
        result = cost.estimate(self.cfg.model, system_tokens, rows, outputs, n_passes)
        result["text"] = cost.summary_text(self.cfg.model, system_tokens, count.exact, outputs, result)
        if show:
            print(result["text"], flush=True)
        return result

    def _passes_saved(self, pid, st, n_passes) -> bool:
        """True when the visuals and Claude passes are already saved for exactly these inputs (so they're free)."""
        store = StageStore(self.cfg.outputs_dir, pid)
        vis = store.load("visuals", sha256_json({"v": PIPELINE_VERSION, "stage": "visuals",
                                                 **self._visual_inputs(st.get("_fingerprint"))}))
        if not vis:
            return False
        llm_fp, up = self._llm_inputs(st, vis)[2], None
        for name in PASSES[:n_passes]:
            up = sha256_json({"v": PIPELINE_VERSION, "stage": name, **llm_fp, **({"up": up} if up else {})})
            if store.load(name, up) is None:
                return False
        return True

    def check_schemas(self, until="resolve", show=True) -> dict:
        """Ask the API once whether it accepts each output schema (a few tokens; remembered afterwards)."""
        last = STAGES.index(until)
        names = []
        if last >= STAGES.index("visuals"):
            names += ["page_tables"] if self.cfg.table_vision != "never" else []
            names += ["figure_description"] if self.cfg.figure_vision else []
        names += [n for n, s in (("samples_processes", "pass1"), ("measurements", "pass2"),
                                 ("relations", "pass3"), ("applications_comparisons", "pass3"))
                  if last >= STAGES.index(s)]
        status = self.llm.check_schemas({n: self.schemas[n] for n in names})
        if show and status:
            print("Output schemas:", ", ".join(f"{k} {v}" for k, v in status.items()), flush=True)
        return status

    # -- many papers -------------------------------------------------------------
    def run_all(self, until="resolve", force=(), papers=None, stop_on_error=False, max_cost_usd=None) -> dict:
        """Run every paper. Before any Claude call, print the cost estimate and stop if it is above max_cost_usd."""
        self.update_checksums()
        if STAGES.index(until) >= STAGES.index("visuals"):
            est = self.estimate_cost(papers, until)
            self.check_schemas(until)
            limit = max_cost_usd if max_cost_usd is not None else self.cfg.max_cost_usd
            if limit is not None and est["high_usd"] > limit:
                raise cost.CostLimitExceeded(f"High estimate ${est['high_usd']:.2f} is above max_cost_usd="
                                             f"${limit:.2f}. Raise the limit or run fewer papers.")
        results, errors = {}, {}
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

    def link_materials(self, results: dict, force: bool = False) -> dict:
        """Run only the Materials Project linking on papers that already have a saved `resolve` result."""
        for pid, r in results.items():
            if not r.get("resolve") or not r.get("structure"):
                continue
            store = StageStore(self.cfg.outputs_dir, pid)
            fp = sha256_json({"v": PIPELINE_VERSION, "stage": "materials_link",
                              "up": r["resolve"].get("_fingerprint"), "mp": self.mp_lookup.fingerprint()})
            saved = None if force else store.load("materials_link", fp)
            r["materials_link"] = saved if saved is not None else store.save(
                "materials_link", link_paper(r["resolve"], r["structure"], self.mp_lookup), fp)
        return results

    def export(self, results: dict, out_dir: Path | None = None, prune_classes=True) -> dict:
        """Write the graph files to data/graph/ (confident items) and data/graph/candidates/ (all items)."""
        out_dir = Path(out_dir or self.cfg.graph_dir)
        resolved = {pid: r["resolve"] for pid, r in results.items() if "resolve" in r}
        links = {pid: r["materials_link"] for pid, r in results.items() if r.get("materials_link")}

        def write_graph(statuses, folder):
            gb = GraphBuilder(self.profile, include_statuses=statuses)
            for pid, res in resolved.items():
                gb.add_paper(pid, results[pid].get("meta", {}), res, links=links.get(pid))
            if prune_classes:
                gb.prune_unused_classes()
            info = gb.write(folder)
            info["rdf_triples"] = gb.write_turtle(folder / "graph.ttl")
            return info

        info = write_graph(("auto_accepted",), out_dir)
        info["candidate_graph"] = write_graph(("auto_accepted", "needs_review"), out_dir / "candidates")
        info["review_queue_rows"] = write_review_queue(resolved, out_dir / "review_queue.csv", links=links)
        if links:
            info["materials_link_rows"] = write_links_csv(links, out_dir / "materials_links.csv")
        info["ontology_gap_rows"] = len(write_ontology_gaps(resolved, out_dir / "ontology_gaps.csv"))
        write_json(out_dir / "run_manifest.json", self.manifest())
        return info


def load_results(outputs_dir: Path) -> dict:
    """Reload the saved stage results (e.g. in a new session) without running anything."""
    results = {}
    for d in sorted(Path(outputs_dir).iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        r = {"paper_id": d.name, **{s: read_json(d / f"{s}.json") for s in STAGES if (d / f"{s}.json").exists()}}
        if "ingest" in r and "structure" in r:
            r["meta"] = {"title": r["structure"].get("title"), "pdf": r["ingest"]["source"]["pdf"],
                         "sha256": r["ingest"]["source"]["sha256"]}
        results[d.name] = r
    return results
