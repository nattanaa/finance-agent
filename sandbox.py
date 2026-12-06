"""Run model-written pandas code in a locked-down subprocess.

Layers of defense (none is perfect alone; together they are reasonable):
1. Static check (AST): only allow-listed imports, no dunder access, no dangerous
   builtins, no pandas/numpy file or network I/O.
2. Separate process: isolated mode (-I), minimal env, temp working dir, wall-clock timeout.
3. OS limits inside the child: CPU seconds, memory, no file writes.
4. Runtime lockdown inside the child: sockets disabled, open() removed before user code runs.
5. Data in, JSON out: the code sees only the small tables we pass, and must set `result`.
"""

import ast
import json
import os
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = {"pandas", "numpy", "math", "json", "datetime", "statistics"}
BLOCKED_NAMES = {
    "__import__", "eval", "exec", "compile", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "memoryview", "exit", "quit",
}
# pandas/numpy can read and write files and URLs on their own (read_csv, to_parquet,
# read_pickle runs arbitrary code). Block every I/O entry point by name; keep the
# in-memory conversions the model legitimately needs.
SAFE_TO = {"to_dict", "to_list", "tolist", "to_numpy", "to_records", "to_frame",
           "to_period", "to_timestamp", "to_datetime", "to_timedelta", "to_numeric", "to_string"}
NUMPY_IO = {"load", "loadtxt", "genfromtxt", "fromfile", "save", "savez", "savetxt", "tofile", "memmap", "fromregex"}

WALL_TIMEOUT_S = 15
CPU_LIMIT_S = int(os.environ.get("SANDBOX_CPU_SECONDS", "5"))
MEMORY_LIMIT_MB = int(os.environ.get("SANDBOX_MEMORY_MB", "768"))


class SandboxError(Exception):
    pass


def _is_io(attr: str) -> bool:
    if attr.startswith("read_"):
        return True
    if attr.startswith("to_") and attr not in SAFE_TO:
        return True
    return attr in NUMPY_IO


def check_code(code: str) -> None:
    """Reject code that tries to escape before it ever runs."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise SandboxError(f"SyntaxError: {e}")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                if n.split(".")[0] not in ALLOWED_IMPORTS:
                    raise SandboxError(f"Import of '{n}' is not allowed. Allowed: {sorted(ALLOWED_IMPORTS)}")
        if isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            raise SandboxError(f"Use of '{node.id}' is not allowed.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxError(f"Access to '{node.attr}' is not allowed.")
        if isinstance(node, ast.Attribute) and _is_io(node.attr):
            raise SandboxError(f"File/network I/O ('{node.attr}') is not allowed. Use the tables provided.")


# Runs inside the child process. Settings, code, and data arrive on stdin as JSON.
CHILD = r'''
import json, sys
payload = json.loads(sys.stdin.read())
# -I hides PYTHONPATH and site dirs; restore the parent's import path so pandas is found
# however the platform installed it (venv, buildpack layer, ...).
sys.path[:] = payload["sys_path"]

import resource
mem = payload["memory_mb"] * 1024 * 1024
resource.setrlimit(resource.RLIMIT_CPU, (payload["cpu_s"], payload["cpu_s"]))
try:
    resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
except (ValueError, OSError):
    pass  # macOS does not support an address-space limit; Linux (Cloud Run) does
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))   # cannot write files

import math, statistics, datetime
import numpy as np
import pandas as pd

import socket
def _no_net(*a, **k):
    raise PermissionError("Network access is disabled in the sandbox.")
socket.socket = _no_net
socket.create_connection = _no_net

import builtins
for name in ("open", "input", "breakpoint", "exit", "quit"):
    if hasattr(builtins, name):
        delattr(builtins, name)

tables = {name: pd.DataFrame(rows) for name, rows in payload["tables"].items()}
env = {"pd": pd, "np": np, "math": math, "json": json, "statistics": statistics,
       "datetime": datetime, **tables}
try:
    exec(payload["code"], env)
    out = {"ok": True, "result": env.get("result")}
except BaseException as e:
    out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
sys.stdout.write(json.dumps(out, default=str))
'''


def run_code(code: str, tables: dict[str, list[dict]]) -> dict:
    """Run code against the given tables. The code must assign a JSON-able `result`.

    Always returns a dict: {"ok": True, "result": ...} or {"ok": False, "error": ...}.
    Errors are written for the model to read and fix its code.
    """
    try:
        check_code(code)
    except SandboxError as e:
        return {"ok": False, "error": f"Blocked before running: {e}"}

    payload = {
        "code": code, "tables": tables, "sys_path": sys.path,
        "cpu_s": CPU_LIMIT_S, "memory_mb": MEMORY_LIMIT_MB,
    }
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if "LD_LIBRARY_PATH" in os.environ:  # some platforms need it to load numpy's native libs
        env["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]

    with tempfile.TemporaryDirectory() as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", CHILD],
                input=json.dumps(payload, default=str),
                capture_output=True, text=True, timeout=WALL_TIMEOUT_S, cwd=tmp, env=env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Timed out after {WALL_TIMEOUT_S}s. Simplify the computation."}

    if proc.returncode == -9 and not proc.stdout:
        return {"ok": False, "error": f"Stopped: used more than {CPU_LIMIT_S}s of CPU. Simplify the computation."}
    if proc.returncode != 0 and not proc.stdout:
        return {"ok": False, "error": f"Sandbox process died (code {proc.returncode}): {proc.stderr[-300:]}"}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": f"No result. stderr: {proc.stderr[-300:]}"}
