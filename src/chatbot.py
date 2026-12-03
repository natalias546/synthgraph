"""Chatbot: answering questions about the knowledge graph by calling query tools.

Usage:
    python -m src.chatbot                      # chat in the terminal (graph: see src.queries.load_graph)
    python -m src.chatbot --source neo4j       # papers published to Neo4j instead of the local files
    python -m src.chatbot --source legacy --graph-dir data/graph/candidates   # old JSONL export
    python -m src.chatbot --model claude-haiku-5-5 --show-tools

Default source "auto": the full-paper packages the master notebook writes
(data/extractions/<paper>/organization/neo4j_full_paper.json), else the legacy export.

In a notebook:
    from src.chatbot import GraphChat
    chat = GraphChat()
    print(chat.ask("Which materials have magnetoresistance above 100%?")["answer"])
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from .queries import GRAPH_SOURCES, ROOT, load_graph

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOOL_ROUNDS = 8
MAX_RESULT_CHARS = 24_000

SYSTEM = """You answer questions about a materials-science knowledge graph built from research papers \
(mainly quantum materials: kagome metals, topological materials, superconductors). You can only know \
what the tools return.

How to answer:
- Use the tools for every factual statement. If the tools return nothing relevant, say that the graph \
does not contain it; never fill gaps from your own knowledge. You may explain general concepts briefly \
if asked, but label that as general background, not as something from the papers.
- Cite every fact from a paper as [paper_id, p. N] and quote the supporting text when it is short. \
Use the paper title the first time a paper is mentioned.
- Everything in the graph was extracted automatically; nothing has been checked by a person. Status \
fields describe the extraction: "candidate", "algorithmic", "derived", "needs_review" mean inferred and \
unconfirmed; "verified", "source_linked", "source" mean the code matched it to the source sentence. \
Say "unreviewed" when you rely on candidate or needs_review items, and never call anything human-verified.
- Some results carry material_basis: how a measurement or process was tied to the material ("linked in \
the graph", "named in the evidence sentence", or "paper's main material"). For the last one, say the \
paper's sentence does not name the material itself.
- find_measurements and material_profile can return "UnboundQuantities": numbers the pipeline found in a \
sentence but did not tie to a property. Read the quote to tell the property value from its conditions, \
quote the sentence, and say the value was not structured by the pipeline.
- Author claims (find_claims) are what the authors state, with their hedging and citations; report \
them as the authors' statements, not as established facts. Statements attributed to cited work are \
not the paper's own result.
- Materials Project entries are computed (DFT) reference data for idealized crystals. Never present \
them as measured values, never merge them with a paper's numbers, and say "computed" whenever you \
quote one. Different MP entries for one formula are different polymorphs.
- For a material that is in the graph, use materials_project_link: it picks the MP entry using the \
paper's own stated space group. Call an entry "the" MP match only when its status is "linked" (say \
how: unique formula or space group). For "ambiguous" or "space_group_conflict", list the candidates \
and say which space group the paper states, if any. Use materials_project_details for magnetism, \
formation energy, density or elastic moduli of a specific MP ID, and cite MP IDs with their link.
- Values a paper cites from other work (data_origin "cited", attribution other than "this_paper", or a \
reference like [12] in the quote) are not that paper's own results; say so.
- Report values with their units and conditions (temperature, field, ...). Don't convert or average \
values across papers unless asked, and then show the originals too.
- If a material name is ambiguous, use the matches the tool returns and ask which one is meant.
- If structured facts are missing, try search_paper_text: the graph only holds what was extracted, \
while the text search covers the full parsed papers.
- Be concise. Use a short table when comparing several values."""

TOOLS = [
    {"name": "graph_stats",
     "description": "Counts of papers, materials, samples, measurements etc. in the graph, and how many are unreviewed. "
                    "Use for questions about the graph itself or to check that data exists.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "list_papers",
     "description": "All papers in the graph with their IDs, titles and how many facts were extracted from each.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "paper_summary",
     "description": "The materials, samples, process steps, measurements, applications and comparisons extracted from one paper.",
     "input_schema": {"type": "object", "properties": {
         "paper_id": {"type": "string", "description": "Paper ID or a unique part of it, e.g. 'QM039'."}},
         "required": ["paper_id"]}},
    {"name": "find_materials",
     "description": "Find materials by name, formula (any element order or subscripts) or alias, and/or by the elements "
                    "they contain. Returns each material with the papers it appears in.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Name, formula or part of one, e.g. 'CsV3Sb5' or 'kagome'."},
         "elements": {"type": "array", "items": {"type": "string"}, "description": "Element symbols that must all be present, e.g. ['Mn','Sn']."},
         "limit": {"type": "integer", "default": 25}}}},
    {"name": "material_profile",
     "description": "Everything the graph holds about one material: papers, samples, synthesis steps with parameters, "
                    "measurements, and any linked Materials Project entry. Best first call for 'what do we know about X'.",
     "input_schema": {"type": "object", "properties": {
         "material": {"type": "string", "description": "Material name, formula or ID."}},
         "required": ["material"]}},
    {"name": "find_measurements",
     "description": "Search measured properties. Filter by property (text or ontology class, subclasses included), material, "
                    "value range, data origin or paper. Value bounds are in `unit` and are unit-converted, e.g. "
                    "min_value=5, unit='K' for 'above 5 K'.",
     "input_schema": {"type": "object", "properties": {
         "property": {"type": "string", "description": "e.g. 'resistivity', 'magnetoresistance', 'critical temperature'."},
         "material": {"type": "string"},
         "min_value": {"type": "number"}, "max_value": {"type": "number"},
         "unit": {"type": "string", "description": "Unit of min_value/max_value, e.g. 'K', 'mOhm cm', '%'. Required for a value filter across papers."},
         "data_origin": {"type": "string", "enum": ["experimental", "computed", "cited", "unclear"]},
         "paper_id": {"type": "string"},
         "limit": {"type": "integer", "default": 40}}}},
    {"name": "compare_property",
     "description": "One property across materials and papers, grouped by material (for 'how do papers differ on ...').",
     "input_schema": {"type": "object", "properties": {
         "property": {"type": "string"},
         "materials": {"type": "array", "items": {"type": "string"}, "description": "Optional: restrict to these materials."}},
         "required": ["property"]}},
    {"name": "synthesis_routes",
     "description": "Process steps for a material and/or a process type (e.g. 'flux', 'annealing', 'chemical vapor transport'), "
                    "with parameters (temperature, time, ...), inputs, outputs and step order.",
     "input_schema": {"type": "object", "properties": {
         "material": {"type": "string"}, "process": {"type": "string"},
         "limit": {"type": "integer", "default": 20}}}},
    {"name": "find_claims",
     "description": "Author statements extracted from the papers (conclusions, interpretations, reported observations, "
                    "comparisons with prior work), with stance, hedging (e.g. 'suggests'), citations and attribution. "
                    "Use for 'what do the authors conclude/claim about ...' and for context around measurements.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Words the statement should contain, e.g. 'topological insulator'."},
         "material": {"type": "string"},
         "paper_id": {"type": "string"},
         "limit": {"type": "integer", "default": 20}}}},
    {"name": "search_paper_text",
     "description": "Full-text search over the parsed papers' paragraphs. Use when the structured graph lacks something, "
                    "for context, or for questions about methods and discussion. Returns paragraphs with paper and page.",
     "input_schema": {"type": "object", "properties": {
         "query": {"type": "string"},
         "paper_id": {"type": "string", "description": "Optional: restrict to one paper (ID or unique part)."},
         "k": {"type": "integer", "default": 8}},
         "required": ["query"]}},
    {"name": "materials_project_link",
     "description": "The Materials Project entry for a material that is in the graph: the link made during processing, "
                    "or matched now (one entry for the formula, or the polymorph with the space group the paper states). "
                    "Returns status (linked / ambiguous / space_group_conflict / not_in_mp / ...), the chosen MP ID, "
                    "the paper's space-group sentences and the candidates. COMPUTED reference data, not measurements.",
     "input_schema": {"type": "object", "properties": {
         "material": {"type": "string", "description": "Material name, formula or ID as in the graph."}},
         "required": ["material"]}},
    {"name": "materials_project_details",
     "description": "One Materials Project entry in detail: space group, stability (energy above hull, formation energy), "
                    "band gap and whether it is direct, metal or not, magnetic ordering and moment, density, volume, "
                    "elastic moduli when computed. COMPUTED reference data.",
     "input_schema": {"type": "object", "properties": {
         "mp_id": {"type": "string", "description": "e.g. 'mp-149'."}},
         "required": ["mp_id"]}},
    {"name": "materials_project_lookup",
     "description": "All Materials Project entries for any chemical formula, whether or not it is in the graph: crystal "
                    "structure (space group), stability (energy above hull), computed band gap, MP ID and link. "
                    "COMPUTED reference data, not measurements.",
     "input_schema": {"type": "object", "properties": {
         "formula": {"type": "string", "description": "Fixed-stoichiometry formula, e.g. 'CsV3Sb5'."}},
         "required": ["formula"]}},
]


def run_tool(kg, name: str, args: dict) -> dict:
    """Dispatch one tool call to the query layer. Errors come back as data for Claude to read."""
    try:
        if name == "graph_stats":
            return kg.stats()
        if name == "list_papers":
            return kg.list_papers()
        if name == "paper_summary":
            return kg.paper_summary(args["paper_id"])
        if name == "find_materials":
            return kg.find_materials(args.get("query"), args.get("elements"), int(args.get("limit", 25)))
        if name == "material_profile":
            return kg.material_profile(args["material"])
        if name == "find_measurements":
            return kg.find_measurements(**{k: args.get(k) for k in ("property", "material", "min_value", "max_value", "unit",
                                                                     "data_origin", "paper_id")},
                                        limit=int(args.get("limit", 40)))
        if name == "compare_property":
            return kg.compare_property(args["property"], args.get("materials"))
        if name == "synthesis_routes":
            return kg.synthesis_routes(args.get("material"), args.get("process"), int(args.get("limit", 20)))
        if name == "find_claims":
            return kg.find_claims(args.get("query"), args.get("material"), args.get("paper_id"), int(args.get("limit", 20)))
        if name == "search_paper_text":
            return kg.search_text(args["query"], args.get("paper_id"), int(args.get("k", 8)))
        if name == "materials_project_link":
            return kg.mp_link(args["material"])
        if name == "materials_project_details":
            return kg.mp_details(args["mp_id"])
        if name == "materials_project_lookup":
            return kg.mp_lookup(args["formula"])
        return {"error": f"unknown tool {name}"}
    except Exception as exc:  # returned to the model, which can retry with other arguments
        return {"error": f"{type(exc).__name__}: {exc}"}


def _block(b) -> dict | None:
    """A response content block reduced to the fields the API accepts back in the history."""
    get = (lambda k: b.get(k)) if isinstance(b, dict) else (lambda k: getattr(b, k, None))
    if get("type") == "text":
        return {"type": "text", "text": get("text") or ""}
    if get("type") == "tool_use":
        return {"type": "tool_use", "id": get("id"), "name": get("name"), "input": get("input") or {}}
    return None


def _dump(result: dict) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + ' ... [truncated: ask a narrower question or use a smaller limit]'
    return text


class GraphChat:
    """Multi-turn chat over the knowledge graph (kg: a PaperGraph or KnowledgeGraph; default load_graph(source))."""

    def __init__(self, kg=None, client=None, model: str = DEFAULT_MODEL,
                 max_tokens: int = 4000, project_root: Path = ROOT, log_dir: Path | None = None,
                 reviewed_only: bool = False, source: str = "auto"):
        self.kg = kg or load_graph(source, project_root=project_root, reviewed_only=reviewed_only)
        self.model = model
        self.max_tokens = max_tokens
        self.messages: list[dict] = []
        self.log_dir = Path(log_dir) if log_dir else Path(project_root) / "data" / "chat_logs"
        if client is None:
            import anthropic
            from .pipeline.config import load_api_key
            key = load_api_key(Path(project_root))
            if not key:
                raise RuntimeError("ANTHROPIC_API_KEY is not set (put it in .env).")
            client = anthropic.Anthropic(api_key=key, max_retries=3)
        self.client = client
        # System prompt and tool definitions are identical every turn: cache them.
        self._system = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
        self._tools = [dict(t) for t in TOOLS]
        self._tools[-1]["cache_control"] = {"type": "ephemeral"}

    def reset(self):
        self.messages = []

    def ask(self, question: str, on_tool=None) -> dict:
        """One user turn. Returns {"answer", "tool_calls": [{name, input, result_chars}], "usage"}."""
        self.messages.append({"role": "user", "content": question})
        calls, usage = [], {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0}
        for _ in range(MAX_TOOL_ROUNDS + 1):
            resp = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, system=self._system,
                                               tools=self._tools, messages=self.messages)
            for k in usage:
                usage[k] += getattr(resp.usage, k, 0) or 0
            content = [_block(b) for b in resp.content]
            content = [b for b in content if b]
            self.messages.append({"role": "assistant", "content": content})
            tool_uses = [b for b in content if b.get("type") == "tool_use"]
            if resp.stop_reason != "tool_use" or not tool_uses:
                answer = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
                break
            results = []
            for b in tool_uses:
                result = run_tool(self.kg, b["name"], b.get("input") or {})
                text = _dump(result)
                calls.append({"name": b["name"], "input": b.get("input") or {}, "result_chars": len(text)})
                if on_tool:
                    on_tool(b["name"], b.get("input") or {})
                results.append({"type": "tool_result", "tool_use_id": b["id"], "content": text})
            self.messages.append({"role": "user", "content": results})
        else:
            answer = ("I stopped after the maximum number of tool calls without a final answer. "
                      "Try a narrower question.")
            self.messages.append({"role": "assistant", "content": answer})
        out = {"answer": answer, "tool_calls": calls, "usage": usage}
        self._log(question, out)
        return out

    def _log(self, question: str, out: dict):
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            rec = {"time": dt.datetime.now().isoformat(timespec="seconds"), "model": self.model,
                   "graph": str(getattr(self.kg, "source", None) or self.kg.graph_dir), "question": question, **out}
            with open(self.log_dir / f"{dt.date.today().isoformat()}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError:
            pass


def main():
    ap = argparse.ArgumentParser(description="Chat with the knowledge graph (Claude + query tools).")
    ap.add_argument("--source", choices=GRAPH_SOURCES, default="auto",
                    help="files = notebook's full-paper packages, neo4j = published papers, legacy = old JSONL export")
    ap.add_argument("--graph-dir", type=Path, default=None, help="legacy export folder (implies --source legacy)")
    ap.add_argument("--reviewed-only", action="store_true", help="legacy export: data/graph/ (auto-accepted only)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--show-tools", action="store_true", help="print each tool call")
    args = ap.parse_args()
    kg = load_graph(args.source, args.graph_dir, reviewed_only=args.reviewed_only)
    chat = GraphChat(kg, model=args.model)
    s = kg.stats()
    print(f"Graph: {s['source']}\n  {s['counts']}")
    print("Ask a question. Commands: /reset (new conversation), /quit.\n")
    show = (lambda n, a: print(f"  [tool] {n} {json.dumps(a, ensure_ascii=False)}")) if args.show_tools else None
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/reset":
            chat.reset()
            print("(new conversation)\n")
            continue
        try:
            r = chat.ask(q, on_tool=show)
        except Exception as exc:
            print(f"error: {type(exc).__name__}: {exc}\n")
            continue
        u = r["usage"]
        print(f"\nbot> {r['answer']}\n   ({len(r['tool_calls'])} tool calls, {u['input_tokens']} in / "
              f"{u['output_tokens']} out tokens, {u['cache_read_input_tokens']} cached)\n")


if __name__ == "__main__":
    main()
