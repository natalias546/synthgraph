"""A basic local web page for the chatbot, with a button to open the Neo4j browser.

Run from the project root (ANTHROPIC_API_KEY in .env):
    python scripts/chat_web.py                   # opens http://127.0.0.1:8000
    python scripts/chat_web.py --source neo4j    # chat over the papers published to Neo4j
    python scripts/chat_web.py --port 8080 --no-browser

The page sends each question to the chatbot (src/chatbot.py), which answers from the knowledge graph.
The "Explore the graph in Neo4j" button opens the Neo4j browser (NEO4J_BROWSER_URL in .env, default
http://localhost:7474); Neo4j itself must be running (docker compose up -d). Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import uuid
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.pipeline.config import load_env  # noqa: E402

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Synthgraph chat</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 820px; margin: 24px auto; padding: 0 16px; color: #222; }
  header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; }
  h1 { font-size: 1.3em; margin: 0; }
  #graph { color: #666; font-size: 0.85em; margin: 6px 0 14px; }
  #log { border: 1px solid #ccc; border-radius: 6px; padding: 12px; height: 60vh; overflow-y: auto; background: #fafafa; }
  .msg { margin: 0 0 14px; white-space: pre-wrap; line-height: 1.45; }
  .user { font-weight: 600; }
  .bot { }
  .tools { color: #777; font-size: 0.8em; margin-top: 4px; }
  .err { color: #b00020; }
  form { display: flex; gap: 8px; margin-top: 12px; }
  textarea { flex: 1; font: inherit; padding: 8px; height: 3.2em; resize: vertical; }
  button, a.button { font: inherit; padding: 8px 14px; border: 1px solid #888; border-radius: 6px;
                     background: #fff; color: #222; cursor: pointer; text-decoration: none; }
  button[disabled] { opacity: 0.5; cursor: wait; }
  .row { display: flex; gap: 8px; margin-top: 8px; }
</style>
</head>
<body>
<header>
  <h1>Synthgraph knowledge graph chat</h1>
  <a class="button" href="__NEO4J__" target="_blank" rel="noopener">Explore the graph in Neo4j &rarr;</a>
</header>
<div id="graph">Graph: __GRAPH__</div>
<div id="log"><div class="msg bot">Ask about the materials, synthesis, measurements or claims in the processed papers.
Every answer cites [paper, page]. Example: "How was Ni3In2S2 grown, and what was measured?"</div></div>
<form id="f">
  <textarea id="q" placeholder="Type a question and press Enter (Shift+Enter for a new line)" autofocus></textarea>
  <button id="send" type="submit">Send</button>
</form>
<div class="row">
  <button id="reset" type="button">New conversation</button>
  <label style="align-self:center;font-size:0.85em;color:#666"><input type="checkbox" id="showtools"> show queries used</label>
</div>
<script>
let session = null;
const log = document.getElementById('log'), q = document.getElementById('q'), send = document.getElementById('send');
function esc(s) { return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function fmt(s) { return esc(s).replace(/\\*\\*(.+?)\\*\\*/g, '<b>$1</b>').replace(/`([^`]+)`/g, '<code>$1</code>'); }
function add(cls, html) { const d = document.createElement('div'); d.className = 'msg ' + cls; d.innerHTML = html;
  log.appendChild(d); log.scrollTop = log.scrollHeight; return d; }
async function ask(text) {
  add('user', esc(text));
  const wait = add('bot', '<i>Thinking&hellip; (querying the graph)</i>');
  send.disabled = true;
  try {
    const r = await fetch('/chat', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                    body: JSON.stringify({question: text, session_id: session})});
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || r.statusText);
    session = data.session_id;
    let html = fmt(data.answer || '(no answer)');
    if (document.getElementById('showtools').checked && data.tool_calls && data.tool_calls.length)
      html += '<div class="tools">Queries: ' + data.tool_calls.map(c => esc(c.name + ' ' + JSON.stringify(c.input))).join('<br>') + '</div>';
    wait.innerHTML = html;
  } catch (e) {
    wait.className = 'msg err'; wait.textContent = 'Error: ' + e.message;
  } finally { send.disabled = false; q.focus(); log.scrollTop = log.scrollHeight; }
}
document.getElementById('f').addEventListener('submit', e => { e.preventDefault();
  const t = q.value.trim(); if (t && !send.disabled) { q.value = ''; ask(t); } });
q.addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault();
  document.getElementById('f').requestSubmit(); } });
document.getElementById('reset').addEventListener('click', async () => {
  if (session) await fetch('/reset', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                       body: JSON.stringify({session_id: session})});
  session = null; log.innerHTML = ''; add('bot', 'New conversation. Ask a question.'); });
</script>
</body>
</html>
"""


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


class ResetRequest(BaseModel):
    session_id: str


def create_app(source: str = "auto", model: str | None = None, neo4j_url: str | None = None,
               kg=None, client_factory=None) -> FastAPI:
    """The web app. kg / client_factory are for tests (a prebuilt graph, a fake Claude client)."""
    from src.chatbot import DEFAULT_MODEL, GraphChat
    from src.queries import load_graph

    load_env(ROOT)
    neo4j_url = neo4j_url or os.getenv("NEO4J_BROWSER_URL") or "http://localhost:7474"
    if kg is None:
        try:
            kg = load_graph(source, project_root=ROOT)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(f"Could not load the knowledge graph: {exc}")
    graph_label = kg.stats().get("source", source)
    sessions: dict[str, GraphChat] = {}
    lock = threading.Lock()
    app = FastAPI(title="Synthgraph chat")

    @app.get("/", response_class=HTMLResponse)
    def page():
        import html
        return PAGE.replace("__NEO4J__", html.escape(neo4j_url, quote=True)).replace("__GRAPH__", html.escape(str(graph_label)))

    @app.post("/chat")
    def chat(req: ChatRequest):
        if not req.question.strip():
            raise HTTPException(400, "Empty question.")
        sid = req.session_id if req.session_id in sessions else uuid.uuid4().hex
        with lock:
            if sid not in sessions:
                try:
                    sessions[sid] = GraphChat(kg, client=client_factory() if client_factory else None,
                                              model=model or os.getenv("CHAT_MODEL", DEFAULT_MODEL), project_root=ROOT)
                except RuntimeError as exc:          # e.g. ANTHROPIC_API_KEY missing
                    raise HTTPException(503, str(exc))
        chat_ = sessions[sid]
        before = len(chat_.messages)
        try:
            r = chat_.ask(req.question.strip())
        except Exception as exc:                      # API errors (auth, rate limit, network)
            del chat_.messages[before:]               # drop the failed turn so the conversation stays valid
            raise HTTPException(502, f"The chatbot call failed: {type(exc).__name__}: {exc}")
        return {"session_id": sid, "answer": r["answer"], "tool_calls": r["tool_calls"]}

    @app.post("/reset")
    def reset(req: ResetRequest):
        sessions.pop(req.session_id, None)
        return {"ok": True}

    return app


def main():
    from src.queries import GRAPH_SOURCES
    ap = argparse.ArgumentParser(description="Local web page for the knowledge-graph chatbot.")
    ap.add_argument("--source", choices=GRAPH_SOURCES, default="auto",
                    help="files = notebook's neo4j_full_paper.json files, neo4j = published papers (default: auto)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None, help="Claude model (default: CHAT_MODEL or the chatbot default)")
    ap.add_argument("--neo4j-url", default=None, help="Neo4j browser address (default: NEO4J_BROWSER_URL or http://localhost:7474)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    args = ap.parse_args()

    import uvicorn
    print("Loading the knowledge graph...")
    app = create_app(args.source, args.model, args.neo4j_url)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Chat page: {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
