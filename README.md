# SynthGraph

SynthGraph turns materials-science papers into a knowledge graph you can explore in Neo4j or ask questions about
through a chatbot. It pulls the materials, synthesis steps, conditions, measurements and author claims out of each
paper, links them to a materials-science ontology, and keeps every fact tied to the sentence and page it came from.

How it works, in short:

1. **Parse** each PDF with Docling (layout, reading order, tables, figures).
2. **Extract** materials, processes, conditions, measurements and claims with rule-based code. Claude review is
   optional and off by default.
3. **Organize** each paper into a GEMD-style graph (materials, specimens, process runs, measurements) and match
   terms against the ontology.
4. **Publish** each paper's graph to Neo4j.
5. **Ask** questions through a chatbot. Claude answers using fixed query tools over the graph and cites
   `[paper, page]` for every fact.

Everything in the graph is extracted automatically. Statuses like `candidate`, `verified` or `source_linked` describe
how the extraction was checked against the source, not a human review.

## Layout

| Path | What's there |
|------|--------------|
| `notebooks/master_pipeline.ipynb` | The main pipeline for one paper (replay an archived paper, or process a PDF), plus a chatbot cell |
| `corpus_replay/` | 50 already-processed and reviewed papers (`papers/*.json.gz`) and `run.py` to load them into Neo4j |
| `scripts/chat_web.py` | Local web page for the chatbot, with a button to open Neo4j |
| `src/chatbot.py` | The chatbot: Claude answering questions by calling the query tools |
| `src/paper_graph.py` | Queries over the full-paper graphs (the JSON files or Neo4j) |
| `src/queries.py` | `load_graph()`, which picks the graph source, plus queries over the older JSONL export |
| `src/api.py` | FastAPI app with the same queries and a `/chat` endpoint |
| `src/pipeline/` | Pipeline code: parsing, extraction, organization, validation, export, Materials Project linking |
| `src/ontology_resolver/` | Rule-based matching of terms to ontology classes (no API calls) |
| `config/graph_schema_v4.yaml` | Schema for the per-paper graph |
| `ontology/` | The OWL ontology, its index (`v6/scientific_review_index.json`), units and the slice manifest |
| `data/publications/` | Source PDFs (not committed; see `checksums.json`) |
| `data/extractions/<paper>/` | Saved outputs for each paper; the final graph is `organization/neo4j_full_paper.json` |
| `data/chat_logs/` | One log line per chatbot question |
| `docker-compose.yml` | Local Neo4j |
| `src/extract.py`, `src/load_graph.py`, `src/ontology_loader.py` | The older Claude-based extraction path (see the end of this file) |

## Setup

Run these commands from the project root. The setup below was tested with Python 3.11 on Windows. Start Docker Desktop before the Neo4j steps.

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. If PowerShell blocks activation, use `.\.venv\Scripts\python.exe` in place of `python`.

If the pip upgrade reports `CERTIFICATE_VERIFY_FAILED` on Windows, point pip at a PEM bundle from your administrator, or export the Windows trust store for this environment and retry the installation commands above:

```powershell
python -c "import ssl,pathlib; pathlib.Path('.venv/windows-ca.pem').write_text(''.join(ssl.DER_cert_to_PEM_cert(c) for s in ('ROOT','CA') for c,t,u in ssl.enum_certificates(s) if t=='x509_asn'),encoding='ascii')"
$env:PIP_CERT = (Resolve-Path .venv/windows-ca.pem).Path
```

**PDF and ontology inputs.** Archived replay and Neo4j chat use the committed snapshots. For fresh PDF processing, place at least one paper in `data/publications/` and copy `ontology/matsci-v11-evidence-context-enriched.owl` from the team's shared archive. The matching index at `ontology/v6/scientific_review_index.json` is already tracked. The notebook checks the OWL against the index. The standalone ontology lookup also requires the OWL.

**Keys and settings.** Put these in a `.env` file in the project root (it's gitignored, so don't commit it):

```
ANTHROPIC_API_KEY=...          # for the chatbot (and the optional Claude steps)
MP_API_KEY=...                 # optional, for Materials Project lookups
GRAPH_SOURCE=neo4j             # FastAPI reads the published archive
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=change-me
```

**Neo4j.** Start it with Docker:

```bash
docker compose up -d             # browser at http://localhost:7474
```

On first startup the container can show `Up` before Bolt accepts connections. Before publishing, open the Neo4j browser and run `RETURN 1 AS ready`, or use the command below with your configured login. Continue once it returns `1`.

```bash
docker compose exec neo4j cypher-shell -u neo4j "RETURN 1 AS ready"
```

The login comes from `NEO4J_USER` / `NEO4J_PASSWORD` (default `neo4j` / `change-me`). The password only takes
effect the first time the database is created in `neo4j/data`.

## Quick start

With Neo4j running and `.env` filled in:

```bash
python corpus_replay/run.py              # check the 50 archived papers
python corpus_replay/run.py --publish    # load them into Neo4j
python scripts/chat_web.py --source neo4j
```

The last command opens the chat page in your browser. You can also open http://localhost:7474 to look at the graph
directly; there are some starter queries further down.

## The chatbot

### Web page

```bash
python scripts/chat_web.py --source neo4j    # use the papers in Neo4j
python scripts/chat_web.py --source neo4j --port 8080 --no-browser
```

- Type a question and press Enter (Shift+Enter for a new line). Follow-up questions keep the conversation.
- **Explore the graph in Neo4j** opens the Neo4j browser in a new tab. Set `NEO4J_BROWSER_URL` in `.env` if
  yours isn't at http://localhost:7474.
- **New conversation** clears the chat.
- **Show queries used** lists the graph queries behind each answer.

It runs on your machine only, and stops with Ctrl+C. Each question is a paid Claude call.

### Terminal, Python and API

```bash
python -m src.chatbot --source neo4j --show-tools
```

```python
from src.chatbot import GraphChat
chat = GraphChat(source="neo4j")
print(chat.ask("Which materials show magnetoresistance above 100%?")["answer"])
```

```bash
python -m uvicorn src.api:app --port 8001  # open http://127.0.0.1:8001/docs
```

API endpoints:

- Graph: `/stats`, `/papers`, `/papers/{id}`, `/materials?q=&elements=`, `/materials/{name}`
- Queries: `/measurements?property=&min_value=&max_value=&unit=`, `/compare?property=`,
  `/synthesis?material=&process=`, `/claims?q=&material=`, `/search?q=`
- Materials Project: `/materials/{name}/materials-project`, `/materials-project/{formula}`,
  `/materials-project/entry/{mp_id}`
- Chat: `POST /chat` with `{"question": ..., "session_id": ...}`
- `POST /reload` re-reads the graph after you add papers.

### Where the chatbot reads from

Use `--source`, `GraphChat(source=...)`, or `GRAPH_SOURCE` in `.env` for the API.

| Source | Reads |
|---|---|
| `auto` (default) | The JSON files if there are any, otherwise the older export |
| `files` | Every `data/extractions/*/organization/neo4j_full_paper.json` written by the notebook |
| `neo4j` | Everything published to Neo4j (read-only) |
| `legacy` | The older JSONL export in `data/graph/` |

The archived papers in `corpus_replay/` reach the chatbot through Neo4j, so publish them first and use
`--source neo4j`. The graph is loaded once at startup, so restart (or `POST /reload`) after adding papers.

### What it can answer

Claude doesn't write its own queries. It picks from 13 tools and fills in their filters:

- **Overview:** `graph_stats`, `list_papers`, `paper_summary`
- **Materials:** `find_materials` (by name, any formula spelling, or elements), `material_profile`
- **Synthesis:** `synthesis_routes`, which gives process steps with ingredients, conditions and step order
- **Measurements:** `find_measurements` (by property and unit-converted value range), `compare_property`
- **Claims:** `find_claims`, which gives what the authors say, with hedging and citations
- **Full text:** `search_paper_text`, a keyword search over the parsed papers
- **Materials Project:** `materials_project_link`, `materials_project_lookup`, `materials_project_details`

Answers only use what the tools return, and every fact is cited as `[paper_id, p. N]`. Two kinds of result are flagged:

- **Numbers the pipeline found but didn't tie to a property** come back as `UnboundQuantities`, with the sentence.
  For example, "MR was 120% at 2 K and 9 T".
- **Measurements or steps with no direct link to a material** say how they were matched (`material_basis`): linked
  in the graph, named in the sentence, or the paper's main material.

Materials Project values are computed (DFT) reference data, and the chatbot always labels them that way. Lookups are
cached in `data/cache/mp/`. When a formula has several entries, the space group stated in the paper is used to pick
one.

## The master notebook

`notebooks/master_pipeline.ipynb` walks through the whole pipeline for one paper. It has two modes, set by the
`SYNTHGRAPH_MODE` environment variable (or by editing `PIPELINE_MODE` in the setup cell):

- **`replay` (default):** steps through one of the archived papers in `corpus_replay/`, including its saved Claude
  review. It doesn't need the PDFs or an API key. Pick the paper with `SYNTHGRAPH_PAPER` (default `QM103`).
- **`pdf`:** processes a PDF from `data/publications/` from scratch. Pick it in the setup cell
  (`PAPER_PATH = papers[...]`). The export cell writes `data/extractions/<paper>/organization/neo4j_full_paper.json`.

To publish the paper to Neo4j, set `PUBLISH_FULL_PAPER = True` in the export cell (or `SYNTHGRAPH_PUBLISH=1`).
Re-publishing a paper replaces its old version.

The pdf mode's defaults make no Claude calls (`extraction_mode="algorithmic"`, `allow_live_calls=False`). The
optional review cells show a cost estimate before anything is sent.

Launch Jupyter from the activated environment with `python -m jupyterlab notebooks/master_pipeline.ipynb`. Select the environment's Python kernel and run all cells. Default replay works before Neo4j publication.

The last cell is a chatbot cell. With `ASK_CHATBOT = False` it only shows the graph summary; set it to `True` to ask
a question.

Docling downloads its models from Hugging Face the first time it runs. To fetch them ahead of time:

```bash
docling-tools models download layout tableformer picture_classifier
```

## Exploring the graph in Neo4j

Every paper node has the label `SGPaper` and properties `paper`, `id`, `kind`, `label` and `data` (a JSON string with
the details and evidence). Chemical elements are shared across papers as `SGElement` nodes.

```cypher
// which papers are loaded
MATCH (p:SGPaper {id: '@paper'}) RETURN p.paper

// one paper's process steps and measurements, as a graph
MATCH path = (p:SGPaper)-[:HAS_INGREDIENT|HAS_CONDITION|MEASURES_PROPERTY|HAS_OBSERVATION|HAS_VALUE]->(x)
WHERE p.kind IN ['ProcessRun', 'MeasurementRun'] AND p.paper CONTAINS 'QM012'
RETURN path

// materials and their elements
MATCH (m:SGPaper {kind: 'MaterialIdentity'})-[r:HAS_ELEMENT]->(e:SGElement)
RETURN m, r, e LIMIT 100
```

Formulas in the evidence text are often written like `Ni_{3}In_{2}S_{2}`, so search for both spellings.

## Older pipeline

Before the notebook flow, extraction was done by Claude in several passes and exported as JSONL to `data/graph/`.
That code is still here and works, but the notebook and `corpus_replay/` are the current path.

```bash
python -m src.extract --until structure    # local steps only, no API calls
python -m src.extract                      # PDFs -> data/extractions/ -> data/graph/
python -m src.ontology_loader              # Neo4j constraints and ontology classes
python -m src.load_graph --replace         # data/graph/*.jsonl -> Neo4j
```

To see how a term maps to the ontology:

```bash
python -m src.ontology_resolver lookup property "magnetic susceptibility"
```
