"""Pipeline settings. Every path defaults to the repo layout, relative to project_root."""
from __future__ import annotations

import importlib.metadata
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    project_root: Path
    # Paths (None = default location under the repo)
    papers_dir: Path | None = None        # data/publications/
    ontology_file: Path | None = None     # chosen via ONTOLOGY_FILE or ontology/slice_manifest.json
    profile_file: Path | None = None      # ontology/slice_manifest.json
    fewshot_file: Path | None = None      # data/fewshot_examples.json
    outputs_dir: Path | None = None       # data/extractions/<paper_id>/<stage>.json
    graph_dir: Path | None = None         # data/graph/
    gold_dir: Path | None = None          # data/gold/ (hand-checked answers for evaluation)
    cache_dir: Path | None = None         # data/cache/ (saved Claude answers)
    checksums_file: Path | None = None    # checksums.json

    # Reading the PDF
    parser: str = "docling"               # "docling" (layout model) or "pdfplumber" (simple fallback)
    docling: dict = field(default_factory=dict)   # overrides for docling_ingest.DOCLING_DEFAULTS
    table_vision: str = "fallback"        # Claude reads table images: "fallback" (when Docling failed), "always", "never"
    figure_vision: bool = False           # Claude describes figure images (extra cost)

    # Claude
    model: str = "claude-sonnet-5-5"
    max_output_tokens: int = 16000
    allow_live_calls: bool = True         # False = only replay saved answers (no charges)
    use_prompt_caching: bool = True       # cache the long system prompt between calls
    system_cache_ttl: str = "1h"          # "1h" or "5m"
    max_cost_usd: float | None = None     # stop before calling Claude if the estimate is higher

    # What Claude reads: the whole paper except these sections
    max_chars_per_call: int = 120_000     # longer papers are split into chunks
    skip_sections: tuple = ("references", "acknowledgements", "author_info", "front_matter_meta")

    # After Claude
    min_confidence_for_auto_accept: float = 0.85
    shortlist_mapping: bool = False       # a small model picks a class for terms with no exact match
    shortlist_model: str = "claude-haiku-5-5"
    shortlist_min_confidence: float = 0.8
    mp_link: bool = False                 # link materials to Materials Project entries (needs MP_API_KEY)
    mp_db_version: str | None = None      # pin a Materials Project release for reproducible runs
    mp_allow_live: bool = True            # False = only saved Materials Project answers

    notes: list = field(default_factory=list)   # messages from choosing the ontology file

    def __post_init__(self):
        from ..ontology_loader import resolve_ontology_file
        r = Path(self.project_root).resolve()
        self.project_root = r
        self.papers_dir = Path(self.papers_dir or r / "data" / "publications")
        self.profile_file = Path(self.profile_file or r / "ontology" / "slice_manifest.json")
        self.fewshot_file = Path(self.fewshot_file or r / "data" / "fewshot_examples.json")
        self.outputs_dir = Path(self.outputs_dir or r / "data" / "extractions")
        self.graph_dir = Path(self.graph_dir or r / "data" / "graph")
        self.gold_dir = Path(self.gold_dir or r / "data" / "gold")
        self.cache_dir = Path(self.cache_dir or r / "data" / "cache")
        self.checksums_file = Path(self.checksums_file or r / "checksums.json")
        load_env(r)
        if self.ontology_file is None:
            try:
                self.ontology_file, self.notes = resolve_ontology_file(r / "ontology", self.profile_file)
            except FileNotFoundError as exc:
                self.notes = [str(exc)]   # parsing works without it; the Claude stages will complain
        if self.ontology_file is not None:
            self.ontology_file = Path(self.ontology_file)
        for d in (self.outputs_dir, self.cache_dir, self.graph_dir):
            d.mkdir(parents=True, exist_ok=True)

    def fingerprint_fields(self) -> dict:
        """The settings that change what Claude extracts (a change re-runs the Claude stages)."""
        return {"parser": self.parser, "docling": self.docling, "table_vision": self.table_vision,
                "figure_vision": self.figure_vision, "model": self.model, "max_output_tokens": self.max_output_tokens,
                "max_chars_per_call": self.max_chars_per_call, "skip_sections": list(self.skip_sections)}

    def as_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def load_api_key(project_root: Path) -> str | None:
    """ANTHROPIC_API_KEY from the environment or .env (never printed)."""
    load_env(project_root)
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    return key if key and not key.endswith("...") else None


def load_env(project_root: Path) -> None:
    """Load <repo>/.env into the environment (variables already set win)."""
    from dotenv import load_dotenv
    env = Path(project_root) / ".env"
    if env.exists():
        load_dotenv(env, override=False)


def software_versions() -> dict:
    """Installed versions of the main packages, for the run manifest."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("anthropic", "pydantic", "rdflib", "pandas", "neo4j", "mp-api", "pymatgen", "docling"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out
