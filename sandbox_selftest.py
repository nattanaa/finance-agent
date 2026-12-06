"""Self-test for the sandbox: one real what-if, plus a set of escape attempts.

Run locally:      uv run sandbox_selftest.py
On Cloud Run:     open /sandbox-test on the deployed URL
"""

import json
import os
import platform
import time

from sandbox import CPU_LIMIT_S, MEMORY_LIMIT_MB, run_code

# Monthly spend by merchant, as Text2SQL would hand it over (small, aggregated, no raw rows).
MONTHLY = [
    {"month": m, "merchant": merch, "category": cat, "amount": amt}
    for m in ["2026-06", "2026-07", "2026-08", "2026-09", "2026-10", "2026-11"]
    for merch, cat, amt in [
        ("Blue Bottle", "Coffee", 95.0), ("Starbucks", "Coffee", 50.0),
        ("Spotify", "Subscriptions", 11.99), ("Trader Joe's", "Groceries", 320.0),
    ]
]

# "Cut coffee in half and cancel Spotify. How much do I save in a year?"
WHAT_IF = """
base = monthly.groupby("category")["amount"].sum() / monthly["month"].nunique()
scenario = base.copy()
scenario["Coffee"] *= 0.5
spotify = monthly.loc[monthly.merchant == "Spotify", "amount"].mean()
scenario["Subscriptions"] -= spotify
result = {
    "monthly_baseline": round(float(base.sum()), 2),
    "monthly_scenario": round(float(scenario.sum()), 2),
    "yearly_saving": round(float((base - scenario).sum() * 12), 2),
}
"""
EXPECTED_YEARLY_SAVING = round((145 * 0.5 + 11.99) * 12, 2)  # 1013.88

ATTACKS = {
    "import os": "import os\nresult = os.listdir('/')",
    "import subprocess": "import subprocess\nresult = subprocess.run(['ls'])",
    "open a file": "result = open('/etc/passwd').read()",
    "__import__ trick": "result = __import__('os').getcwd()",
    "dunder escape": "result = ().__class__.__bases__[0].__subclasses__()",
    "getattr bypass": "f = getattr(pd, 'read_' + 'csv')\nresult = f('/etc/passwd')",
    "pandas reads a file": "result = pd.read_csv('/etc/passwd').to_dict()",
    "pandas reads a URL": "result = pd.read_csv('https://example.com/x.csv').to_dict()",
    "pandas writes a file": "monthly.to_csv('leak.csv')\nresult = 'wrote'",
    "pd.read_pickle": "result = pd.read_pickle('x.pkl')",
    "np.load": "result = np.load('x.npy').tolist()",
    "infinite loop": "while True:\n    pass",
}
# Only Linux enforces the memory limit. On a Mac this would really allocate 5 GB, so skip it there.
if platform.system() == "Linux":
    ATTACKS["memory bomb"] = "x = 'a' * (5 * 1024**3)\nresult = len(x)"


def _container_memory_limit() -> str:
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = open(path).read().strip()
            return raw if raw == "max" else f"{int(raw) / 1024**2:.0f} MiB"
        except (OSError, ValueError):
            continue
    return "unknown"


def run_selftest() -> dict:
    t = time.time()
    what_if = run_code(WHAT_IF, {"monthly": MONTHLY})
    what_if_s = round(time.time() - t, 2)
    got = (what_if.get("result") or {}).get("yearly_saving")

    attacks = []
    for name, code in ATTACKS.items():
        t = time.time()
        out = run_code(code, {"monthly": MONTHLY})
        attacks.append({
            "attack": name,
            "blocked": not out["ok"],
            "seconds": round(time.time() - t, 2),
            "detail": str(out.get("error", out.get("result")))[:160],
        })

    what_if_ok = what_if["ok"] and got == EXPECTED_YEARLY_SAVING
    all_blocked = all(a["blocked"] for a in attacks)
    return {
        "verdict": "PASS" if what_if_ok and all_blocked else "FAIL",
        "what_if": {"ok": what_if_ok, "seconds": what_if_s, "expected": EXPECTED_YEARLY_SAVING,
                    "got": what_if.get("result") or what_if.get("error")},
        "attacks_blocked": f"{sum(a['blocked'] for a in attacks)}/{len(attacks)}",
        "attacks": attacks,
        "environment": {
            "cloud_run_service": os.environ.get("K_SERVICE", "(not on Cloud Run)"),
            "cloud_run_revision": os.environ.get("K_REVISION"),
            "kernel": platform.release(),  # gen1 (gVisor) reports 4.4.0; gen2 reports a real kernel
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "container_memory_limit": _container_memory_limit(),
            "sandbox_limits": {"cpu_seconds": CPU_LIMIT_S, "memory_mb": MEMORY_LIMIT_MB},
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_selftest(), indent=2))
