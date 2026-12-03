# feder-kg

Knowledge graph for FEDER data: an OWL ontology loaded into Neo4j, populated with entities/relationships extracted
from publications by Claude (constrained to the ontology, every item traced to a page and an exact quote),
exposed through a FastAPI service and a chatbot.

## Layout

| Path | Purpose |
|------|---------|
| `ontology/` | `.owl` files + `slice_manifest.json` (edit in Protégé) |
| `ontology/slice_manifest.json` | Which ontology file and subtrees/relations the extractor may use |
| `feder-graph/` | Existing graph export (`nodes`/`relationships` jsonl) |
| `notebooks/` | Class notebooks (chunking, OpenAI extraction) + `master_pipeline.ipynb` |
| `data/publications/` | Source publications (not committed — see `checksums.json`) |
| `data/extractions/` | Per-paper stage outputs (`<paper_id>/<stage>.json`, `docling.json`, figure/table `crops/`, `debug/` pages) |
| `data/graph/` | Extracted graph (`nodes`/`relationships` jsonl, `graph.ttl`, review queue, ontology gaps) |
| `data/gold/` | Hand-annotated papers for evaluation |
| `data/fewshot_examples.json` | Positive + "wrong" examples that teach Claude the extraction policy |
| `src/ontology_loader.py` | Ontology + slice manifest → Neo4j schema (constraints, class hierarchy) |
| `src/extract.py` | Claude entity/relationship extraction (runs the full pipeline) |
| `src/load_graph.py` | Writes extracted graph jsonl into Neo4j |
| `src/pipeline/docling_ingest.py` | PDF parsing with Docling: layout, reading order, tables, figures, captions; debug page overlays |
| `src/pipeline/` | Other extraction internals: schemas, Claude client, validation, export (`ingest.py` = old pdfplumber parser) |
| `src/ontology_resolver/` | Maps extracted terms to ontology classes (no API calls); `scientific_aliases.json` holds approved aliases |
| `src/pipeline/pre_llm_review.py` | Optional sentence-by-sentence review before any Claude call (`--pre-llm-review`) |
| `src/pipeline/materials_link.py` | Optional: checks material formulas and links them to Materials Project entries (`--mp-link`) |
| `compressed_owl/` | Zipped v11 ontology (the `.owl` is ~160 MB, so it is not committed directly) |
| `src/paper_graph.py` | Query functions over the notebook's full-paper graph (`organization/neo4j_full_paper.json` files, or Neo4j) |
| `src/queries.py` | `load_graph()` (picks the graph source), plus queries over the legacy JSONL export |
| `src/api.py` | FastAPI wrapping the query functions, plus `/chat` |
| `src/chatbot.py` | Chatbot: Claude answering questions by calling the query functions as tools |
| `scripts/` | One-off transfer/restore scripts |
| `checksums.json` | Checksums of data files (updated by `src.extract`) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

docker compose up -d             # local Neo4j at http://localhost:7474
```

Extract the v11 ontology into `ontology/` (`-j` drops the zip's folders; don't unzip it into the repo root, it
would overwrite this README):

```bash
unzip -j compressed_owl/matsci_v11_parsing_aligned_package.zip '*.owl' -d ontology/
```

Put PDFs in `data/publications/`. `ontology/slice_manifest.json` names the ontology file to load and maps the
extractor's groups (material, sample, process, technique, property, phenomenon, …) to subtrees of the ontology.

PDFs are parsed with [Docling](https://github.com/docling-project/docling). Its models (layout, TableFormer, figure
classifier) download from Hugging Face on first use; to fetch them up front:

```bash
docling-tools models download layout tableformer picture_classifier
```

## Build the graph

```bash
python -m src.extract --until structure --debug-pages   # local only (no API): parse PDFs, draw detected regions
python -m src.ontology_loader              # Neo4j constraints + ontology class hierarchy
python -m src.extract                      # PDFs → data/extractions/ → data/graph/
python -m src.load_graph --replace         # data/graph/*.jsonl → Neo4j
python -m scripts.transfer_feder_neo4j     # optional: existing feder-graph/ export → Neo4j
```

Useful flags: `python -m src.ontology_loader --dry-run` (slice summary only),
`python -m src.extract --until structure` (local stages only, no API calls),
`--debug-pages` (coloured boxes for detected text/headings/tables/figures in `data/extractions/<paper>/debug/`),
`--papers <file.pdf>` (selected papers), `--no-live` (replay cached Claude responses only),
`--table-vision fallback|always|never` (Claude re-reads table crops; default: only tables Docling couldn't structure),
`--figure-vision` (Claude describes each figure: axes, samples, conditions, no values), `--ocr` (scanned PDFs),
`--parser pdfplumber` (old heuristic parser), `--model claude-haiku-5-5` / `claude-opus-5-5` (default `claude-sonnet-5-5`).

`--pre-llm-review` (Claude reads only the sentences and table/figure crops approved in
`data/extractions/<paper>/pre_llm_review.json`; edit it with the widget in `master_pipeline.ipynb`. Default: the full paper).

To inspect each stage, review results and evaluate against `data/gold/`, use `notebooks/master_pipeline.ipynb`.

### How terms get ontology classes

After the three Claude passes, the `ontology_resolve` stage checks each extracted term against the active
ontology slice. A term gets a class IRI only if it matches exactly one class label or an approved alias in
`src/ontology_resolver/scientific_aliases.json`. Anything else (ambiguous, broader-only, or missing) is kept with
candidate classes and flagged for review, and only auto-accepted items go into `data/graph/`; items needing review
are written to `data/graph/candidates/`. To see how a term would map:

```bash
python -m src.ontology_resolver lookup property "magnetic susceptibility"
```

Offline tests (no API key): `python scripts/test_ontology_resolver.py`, `scripts/test_semantic_integration.py`,
`scripts/test_pre_llm_review.py` (each takes `--owl ontology/matsci-v11-parsing-aligned-cleaned.owl`).

Prompt caching: the system prompt (the ontology glossary, most of the input) is cached for an hour. Each pass
writes it once per run and every later paper reads it, so the first paper costs more than the rest. Check
`cache_read_input_tokens` in `pl.llm.usage_table()` after a run of two or more papers.

## Materials Project linking (optional)

With `--mp-link` (or `Config(mp_link=True)`, or notebook section 5.1 for papers already processed), a
`materials_link` stage runs after `resolve`, with no Claude call. Put your free key from the Materials Project
dashboard in `.env` as `MP_API_KEY=...` (never commit it). Per material: the formula is checked locally (real
elements only, so labels like `PR1` are rejected; doped/variable formulas are set aside; `Se3Bi2` = `Bi2Se3`),
then one cached MP search per paper. A material is linked only when unambiguous: a single MP entry, or several
polymorphs where the paper states a space group near the formula and exactly one entry has it. Everything else
keeps its candidates and goes to the review queue. Export adds `MPEntry` nodes with
`Material -[:CORRESPONDS_TO]-> MPEntry`, `rdfs:seeAlso` links in `graph.ttl`, and `data/graph/materials_links.csv`.
MP values are **computed (DFT)** reference data for an idealized crystal, never merged with the paper's measurements.
Offline test: `python scripts/test_materials_link.py --owl ontology/matsci-v11-provenance-enriched.owl`.

## Ask the graph (chatbot)

The chatbot reads the graph the master notebook builds. Run the notebook for each paper through its last cell,
which writes `data/extractions/<paper>/organization/neo4j_full_paper.json`. Then, with `ANTHROPIC_API_KEY` in `.env`:

```bash
python -m src.chatbot                  # chat in the terminal; --show-tools prints each query it runs
python -m src.chatbot --source neo4j   # the papers published to Neo4j (PUBLISH_FULL_PAPER = True in the notebook)
```

To build and publish every paper at once (the notebook's steps in a loop, no Claude calls), with Neo4j running
(`docker compose up -d`) and `NEO4J_URI`/`NEO4J_USER`/`NEO4J_PASSWORD` in `.env`:

```bash
python scripts/publish_all.py                 # all papers in data/publications/ (--papers QM012 QM034 for some)
python scripts/publish_all.py --no-publish    # only write the neo4j_full_paper.json files
```

Graph sources (`--source`, `GraphChat(source=...)`, `load_graph(...)`, or `GRAPH_SOURCE` for the API):

| Source | Reads |
|---|---|
| `auto` (default) | the full-paper files if any exist, else the legacy export |
| `files` | every `data/extractions/*/organization/neo4j_full_paper.json` |
| `neo4j` | `SGPaper`/`SGElement` nodes, using `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` (read-only) |
| `legacy` | the old JSONL export in `data/graph/[candidates/]` (`--graph-dir` to choose) |

Claude answers only from what the query tools return:
- materials: by name, formula in any spelling (`Ni3In2S2`, `Ni_{3}In_{2}S_{2}`, `In2Ni3S2`) or elements, grouped across papers;
- a material's specimens, process steps (with conditions, ingredients and step order), measurements and author claims;
- measurements by property and by unit-converted value range;
- cross-paper comparisons, author claims (with hedging and citations), and full-text search over the parsed papers;
- Materials Project (see below).

Every fact is cited as `[paper_id, p. N]` with its sentence. Everything in the graph was extracted automatically, and the
chatbot says so: statuses like `candidate`, `verified` and `source_linked` describe the extraction, not a human review.

Two cases the answers flag explicitly:
- **Values the pipeline found in a sentence but could not tie to a property** (`UnboundAttribute`, e.g. "MR was 120% at 2 K
  and 9 T") are returned as `UnboundQuantities` with the sentence, so they can still be answered from.
- **Measurements and process steps with no explicit link to a material** carry `material_basis`: "linked in the graph",
  "named in the evidence sentence", or "paper's main material".

Each turn is logged to `data/chat_logs/<date>.jsonl`.

In Python or a notebook:

```python
from src.chatbot import GraphChat
chat = GraphChat()                     # or GraphChat(source="neo4j")
print(chat.ask("Which materials show magnetoresistance above 100%?")["answer"])
```

Materials Project in the chatbot (needs `MP_API_KEY`; responses cached in `data/cache/mp/`):
- `materials_project_link` matches a graph material to its MP entry on the spot. It uses the reduced formula, plus the space
  group the paper states, to choose between polymorphs.
- `materials_project_lookup` lists all entries for any formula.
- `materials_project_details` gives one entry's magnetism, formation energy, density and more.

Answers call an entry "the" match only when the link is unambiguous, and always label MP values as computed.

The query functions work on their own too, without Claude: `from src.queries import load_graph; kg = load_graph()`.
Offline test (builds two small papers with the notebook's steps; needs the unzipped ontology):
`python scripts/test_chatbot.py`.

## Run the API

```bash
uvicorn src.api:app --reload           # then open http://127.0.0.1:8000/docs
```

Endpoints: `/stats`, `/papers`, `/papers/{id}`, `/materials?q=&elements=`, `/materials/{name}`,
`/measurements?property=&min_value=&max_value=&unit=`, `/compare?property=`, `/synthesis?material=&process=`,
`/claims?q=&material=`, `/search?q=`, `/materials/{name}/materials-project`, `/materials-project/{formula}`,
`/materials-project/entry/{mp_id}`, `POST /chat` (`{"question": ..., "session_id": ...}`), and
`POST /reload` after a new notebook run. `GRAPH_SOURCE`, `CHAT_MODEL` (and `GRAPH_DIR` for the legacy export) can be
set in `.env`.
