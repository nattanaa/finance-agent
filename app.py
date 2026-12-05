"""Finance agent: skeleton. For now it only serves a page and the sandbox self-test,
so we can confirm the sandbox works on Cloud Run before building on it.

Cloud Run entrypoint:  uvicorn app:app --host 0.0.0.0 --port $PORT
Local:                 uv run app.py   ->  http://localhost:8000
"""

import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from sandbox_selftest import run_selftest

app = FastAPI()


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.get("/sandbox-test")
async def sandbox_test():
    # The self-test spawns subprocesses and waits on them; keep it off the event loop.
    return await run_in_threadpool(run_selftest)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
