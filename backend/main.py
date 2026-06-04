"""
FastAPI server — exposes the Clinical Trial Agent as a REST API.

Endpoints:
  POST /api/setup    — set OpenAI API key + ingest PDFs
  POST /api/query    — ask a clinical question (runs the LangGraph agent)
  GET  /api/status   — check index status
  POST /api/upload   — upload a PDF clinical document
  POST /api/reload   — force re-ingest all PDFs
"""

import shutil
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent import ingest_pdfs, run_agent, get_chroma_collection, DATA_DIR, _current_api_key
import agent as agent_module

app = FastAPI(title="Clinical Trial Document Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Request models ─────────────────────────────────────────────────────────────

class SetupRequest(BaseModel):
    api_key: str

class QueryRequest(BaseModel):
    question: str

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/api/setup")
async def setup(req: SetupRequest):
    """Initialize the agent with an OpenAI key and ingest any PDFs in /data."""
    try:
        result = ingest_pdfs(api_key=req.api_key)
        agent_module._current_api_key = req.api_key
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/query")
async def query(req: QueryRequest):
    """
    Run a clinical question through the LangGraph agent.
    Returns the answer + a trace of which tools were called.
    """
    if agent_module._current_api_key is None:
        raise HTTPException(status_code=400, detail="Engine not initialized. Call /api/setup first.")
    try:
        return run_agent(question=req.question, api_key=agent_module._current_api_key)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status")
async def status():
    """Return current index status."""
    if agent_module._current_api_key is None:
        return {"initialized": False, "chunk_count": 0}
    try:
        collection = get_chroma_collection(agent_module._current_api_key)
        pdf_files = list(DATA_DIR.glob("*.pdf"))
        return {
            "initialized": True,
            "chunk_count": collection.count(),
            "files": [f.name for f in pdf_files],
        }
    except Exception:
        return {"initialized": False, "chunk_count": 0}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF clinical document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")
    dest = DATA_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"message": f"Uploaded {file.filename}"}


@app.post("/api/reload")
async def reload():
    """Force re-ingest all PDFs."""
    if agent_module._current_api_key is None:
        raise HTTPException(status_code=400, detail="Call /api/setup first.")
    try:
        return ingest_pdfs(api_key=agent_module._current_api_key, force_reload=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
