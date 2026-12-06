"""Money Lens: web server.

Cloud Run entrypoint:  uvicorn app:app --host 0.0.0.0 --port $PORT
Local:                 uv run app.py   ->  http://localhost:8000
"""

import json
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import ingest
from sandbox_selftest import run_selftest

ROOT = Path(__file__).parent
SAMPLE_FILES = ["chase_checking.csv", "amex_card.csv", "capone_card.csv"]

app = FastAPI()


@app.exception_handler(ingest.IngestError)
async def ingest_error(_, exc: ingest.IngestError):
    # Problems the user can fix: show the message, not a 500.
    return JSONResponse(status_code=400, content={"error": str(exc)})


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


# --- Session and files -------------------------------------------------------------

@app.post("/api/session")
def new_session():
    return {"session_id": ingest.new_session_id()}


@app.post("/api/upload")
async def upload(session_id: str = Form(...), file: UploadFile = File(...)):
    content = await file.read(ingest.MAX_UPLOAD_BYTES + 1)
    # Mapping may call the model: keep it off the event loop.
    return await run_in_threadpool(ingest.upload, session_id, file.filename or "upload.csv", content)


@app.post("/api/samples")
async def load_samples(session_id: str = Form(...)):
    """'Try with sample data': upload the synthetic files. The user still confirms each mapping."""
    def run():
        have = {f["filename"] for f in ingest.list_files(session_id)}
        # Clicking twice must not add the same files twice.
        return [ingest.upload(session_id, name, (ROOT / "data" / "samples" / name).read_bytes())
                for name in SAMPLE_FILES if name not in have]
    return {"uploads": await run_in_threadpool(run)}


class ConfirmRequest(BaseModel):
    session_id: str
    file_id: str
    mapping: dict | None = None  # None = accept the proposal as is


@app.post("/api/confirm")
async def confirm(req: ConfirmRequest):
    result = await run_in_threadpool(ingest.confirm, req.session_id, req.file_id, req.mapping)
    return {**result, "summary": ingest.summary(req.session_id)}


@app.get("/api/file")
async def file_detail(session_id: str, file_id: str):
    """Reopen one file's mapping card, also after it was confirmed: the user can check or fix it any time."""
    return await run_in_threadpool(ingest.file_detail, session_id, file_id)


class PreviewRequest(BaseModel):
    session_id: str
    file_id: str
    mapping: dict


@app.post("/api/preview")
async def preview(req: PreviewRequest):
    """The preview and totals for a mapping the user is still editing. Nothing is saved."""
    return await run_in_threadpool(ingest.file_detail, req.session_id, req.file_id, req.mapping)


@app.get("/api/files")
def files(session_id: str):
    return {"files": ingest.list_files(session_id), "summary": ingest.summary(session_id)}


# --- Chat ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.post("/api/chat")
async def chat(req: ChatRequest):
    import chat as chat_mod  # imports the agent (and LiteLLM) only when someone chats
    ingest.session_dir(req.session_id)  # validates the id
    result = await chat_mod.answer(req.session_id, req.message)
    # One log line per answer: Cloud Run logs then give tokens and cost per request.
    print(json.dumps({"event": "chat", "usage": result.get("usage"), "error": result.get("error"),
                      "tools": [c["name"] for c in result.get("tool_calls", [])]}), flush=True)
    return result


@app.post("/api/clear-chat")
async def clear_chat(session_id: str = Form(...)):
    from agents import SQLiteSession
    ingest.session_dir(session_id)  # validates the id
    await SQLiteSession(session_id, str(ingest.DATA_ROOT / "conversations.db")).clear_session()
    return {"status": "ok"}


# --- Diagnostics -------------------------------------------------------------------

@app.get("/sandbox-test")
async def sandbox_test():
    # The self-test spawns subprocesses and waits on them; keep it off the event loop.
    return await run_in_threadpool(run_selftest)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
