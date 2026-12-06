"""Money Lens: web server.

Cloud Run entrypoint:  uvicorn app:app --host 0.0.0.0 --port $PORT
Local:                 uv run app.py   ->  http://localhost:8000
"""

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


@app.get("/api/files")
def files(session_id: str):
    return {"files": ingest.list_files(session_id), "summary": ingest.summary(session_id)}


# --- Diagnostics -------------------------------------------------------------------

@app.get("/sandbox-test")
async def sandbox_test():
    # The self-test spawns subprocesses and waits on them; keep it off the event loop.
    return await run_in_threadpool(run_selftest)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
