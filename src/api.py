"""FastAPI app for the graph queries and the chatbot.

Run:  uvicorn src.api:app --reload   then open http://127.0.0.1:8000/docs

Settings (.env or environment):
  GRAPH_SOURCE   auto (default), files, neo4j or legacy
  GRAPH_DIR      folder of the old JSONL export (means legacy)
  CHAT_MODEL     model for /chat
  ANTHROPIC_API_KEY for /chat, MP_API_KEY for Materials Project lookups
It only reads; nothing here changes the graph.
"""
from __future__ import annotations

import os
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .pipeline.config import load_env
from .queries import ROOT, load_graph

load_env(ROOT)
app = FastAPI(title="feder-kg", description="Query the materials knowledge graph extracted from papers.")


@lru_cache(maxsize=1)
def kg():
    try:
        return load_graph(os.getenv("GRAPH_SOURCE") or "auto", os.getenv("GRAPH_DIR") or None)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(503, str(exc))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reload")
def reload_graph():
    """Reload the graph after new papers are added."""
    kg.cache_clear()
    return kg().stats()


@app.get("/stats")
def stats():
    return kg().stats()


@app.get("/papers")
def papers():
    return kg().list_papers()


@app.get("/papers/{paper_id}")
def paper(paper_id: str):
    return kg().paper_summary(paper_id)


@app.get("/materials")
def materials(q: str | None = None, elements: list[str] | None = Query(None), limit: int = 25):
    return kg().find_materials(q, elements, limit)


@app.get("/materials/{material}")
def material(material: str):
    return kg().material_profile(material)


@app.get("/measurements")
def measurements(property: str | None = None, material: str | None = None, min_value: float | None = None,
                 max_value: float | None = None, unit: str | None = None, data_origin: str | None = None,
                 paper_id: str | None = None, limit: int = 40):
    return kg().find_measurements(property, material, min_value, max_value, unit, data_origin, paper_id, limit)


@app.get("/compare")
def compare(property: str, materials: list[str] | None = Query(None)):
    return kg().compare_property(property, materials)


@app.get("/synthesis")
def synthesis(material: str | None = None, process: str | None = None, limit: int = 40):
    return kg().synthesis_routes(material, process, limit)


@app.get("/claims")
def claims(q: str | None = None, material: str | None = None, paper_id: str | None = None, limit: int = 20):
    """Author claims (full-paper graph only)."""
    return kg().find_claims(q, material, paper_id, limit)


@app.get("/search")
def search(q: str, paper_id: str | None = None, k: int = 8):
    return kg().search_text(q, paper_id, k)


@app.get("/materials/{material}/materials-project")
def material_mp_link(material: str):
    """Materials Project entry for a material in the graph."""
    return kg().mp_link(material)


@app.get("/materials-project/entry/{mp_id}")
def materials_project_entry(mp_id: str):
    """Details for one Materials Project entry."""
    return kg().mp_details(mp_id)


@app.get("/materials-project/{formula}")
def materials_project(formula: str):
    """All Materials Project entries for a formula."""
    return kg().mp_lookup(formula)


class ChatRequest(BaseModel):
    question: str
    session_id: str | None = None


_sessions: dict = {}


@app.post("/chat")
def chat(req: ChatRequest):
    """One chat turn. Send back the session_id to keep the conversation going."""
    from .chatbot import DEFAULT_MODEL, GraphChat
    sid = req.session_id or uuid.uuid4().hex
    if sid not in _sessions:
        try:
            _sessions[sid] = GraphChat(kg(), model=os.getenv("CHAT_MODEL", DEFAULT_MODEL), project_root=Path(ROOT))
        except RuntimeError as exc:
            raise HTTPException(503, str(exc))
    r = _sessions[sid].ask(req.question)
    return {"session_id": sid, **r}
