"""Pipeline settings."""
from __future__ import annotations

import importlib.metadata
import os
import platform
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Paths follow the repo layout (all relative to the repo root)."""
    project_root: Path
    papers_dir: Path | None = None
    ontology_file: Path | None = None
    profile_file: Path | None = None
    fewshot_file: Path | None = None
    outputs_dir: Path | None = None
    graph_dir: Path | None = None
    gold_dir: Path | None = None
    cache_dir: Path | None = None
    response_dir: Path | None = None
    checksums_file: Path | None = None
    resolution_dir: Path | None = None

    parser: str = "docling"
    docling: dict = field(default_factory=dict)
    table_vision: str = "fallback"
    figure_vision: bool = False

    extraction_mode: str = "algorithmic"

    context_call_mode: str = "ambiguities_only"
    max_ambiguity_questions_per_call: int = 12
    rdf_first_preflight: bool = True
    auto_ontology_resolution: bool = True
    auto_preserve_provisional: bool = True
    enable_ontology_gap_llm: bool = False
    max_ontology_gaps_per_paper: int = 16
    ontology_gap_batch_size: int = 8
    preflight_shacl: bool = True

    model: str = "claude-sonnet-5-5"
    max_output_tokens: int = 32000
    allow_live_calls: bool = False
    use_prompt_caching: bool = True
    system_cache_ttl: str = "1h"
    auto_split_on_max_tokens: bool = True
    max_split_attempts: int = 8
    max_cost_usd: float | None = None

    allow_semantic_escalation: bool = False
    semantic_escalation_max_usd: float = 0.25
    semantic_escalation_max_questions: int = 3

    pre_llm_review: bool = True

    max_chars_per_call: int = 15_000
    skip_sections: tuple = ("references", "acknowledgements", "author_info", "front_matter_meta")

    min_confidence_for_auto_accept: float = 0.85

    mp_link: bool = False
    mp_db_version: str | None = None
    mp_allow_live: bool = True

    extra: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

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
        self.response_dir = Path(self.response_dir or r / "data" / "llm_responses")
        self.checksums_file = Path(self.checksums_file or r / "checksums.json")
        self.resolution_dir = Path(self.resolution_dir or r / "data" / "resolution")
        load_env(r)
        if self.ontology_file is None:
            try:
                self.ontology_file, self.notes = resolve_ontology_file(r / "ontology", self.profile_file)
            except FileNotFoundError as exc:
                self.notes = [str(exc)]
        if self.max_chars_per_call < 512 or self.max_output_tokens <= 0:
            raise ValueError("max_chars_per_call must be >=512 and max_output_tokens must be positive")
        if not 1 <= self.max_split_attempts <= 32:
            raise ValueError("max_split_attempts must be between 1 and 32")
        if self.context_call_mode not in ("ambiguities_only", "broad"):
            raise ValueError("context_call_mode must be ambiguities_only or broad")
        if not 1 <= self.max_ambiguity_questions_per_call <= 50:
            raise ValueError("max_ambiguity_questions_per_call must be 1..50")
        if not 0 <= self.max_ontology_gaps_per_paper <= 100:
            raise ValueError("max_ontology_gaps_per_paper must be between 0 and 100")
        if not 1 <= self.ontology_gap_batch_size <= 20:
            raise ValueError("ontology_gap_batch_size must be between 1 and 20")
        if self.extraction_mode not in ("four_pass", "algorithmic"):
            raise ValueError("extraction_mode must be 'four_pass' or 'algorithmic'")
        if self.semantic_escalation_max_usd < 0 or not 0 <= self.semantic_escalation_max_questions <= 10:
            raise ValueError("Invalid semantic escalation budget or question limit")
        if self.ontology_file is not None:
            self.ontology_file = Path(self.ontology_file)
        for d in (self.outputs_dir, self.cache_dir, self.response_dir, self.graph_dir, self.resolution_dir):
            d.mkdir(parents=True, exist_ok=True)

    def fingerprint_fields(self) -> dict:
        """Settings that affect results (used to decide when to skip a stage)."""
        return {
            "extraction_mode": self.extraction_mode,
            "context_call_mode": self.context_call_mode,
            "max_ambiguity_questions_per_call": self.max_ambiguity_questions_per_call,
            "rdf_first_preflight": self.rdf_first_preflight,
            "preflight_shacl": self.preflight_shacl,
            "enable_ontology_gap_llm": self.enable_ontology_gap_llm,
            "auto_ontology_resolution": self.auto_ontology_resolution,
            "auto_preserve_provisional": self.auto_preserve_provisional,
            "max_ontology_gaps_per_paper": self.max_ontology_gaps_per_paper,
            "ontology_gap_batch_size": self.ontology_gap_batch_size,
            "parser": self.parser,
            "docling": self.docling,
            "table_vision": self.table_vision,
            "figure_vision": self.figure_vision,
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "max_chars_per_call": self.max_chars_per_call,
            "auto_split_on_max_tokens": self.auto_split_on_max_tokens,
            "max_split_attempts": self.max_split_attempts,
            "skip_sections": list(self.skip_sections),
            "pre_llm_review": self.pre_llm_review,
        }

    def as_dict(self) -> dict:
        return {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}


def load_api_key(project_root: Path) -> str | None:
    """Get ANTHROPIC_API_KEY from the environment or .env. Never printed."""
    load_env(project_root)
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    return key if key and not key.endswith("...") else None


def load_env(project_root: Path) -> None:
    """Load .env into os.environ (existing variables win)."""
    env = Path(project_root) / ".env"
    if not env.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env, override=False)
    except ImportError:
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                if k.strip() and v.strip() and not os.getenv(k.strip()):
                    os.environ[k.strip()] = v.strip().strip('"').strip("'")


def software_versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("anthropic", "pdfplumber", "pydantic", "rdflib", "owlready2", "pint", "rank-bm25", "pandas", "neo4j",
                "mp-api", "pymatgen"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out
