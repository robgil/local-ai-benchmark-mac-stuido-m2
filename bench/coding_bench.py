#!/usr/bin/env python3
"""Coding-focused speed benchmark for local Ollama models.

Three modes:
  single     — single-shot throughput at short/medium/long prompt sizes
  multiturn  — 5-turn coding conversation (tests KV cache reuse across turns)
  coldstart  — unload + first-request latency (proxy for time-to-first-token)
  all        — run all three (default)

Hits Ollama HTTP API directly. Outputs results/coding_<mode>_<ts>.csv and
prints a ranked summary table per mode.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

OLLAMA = "http://localhost:11434"

# --- Coding-shaped prompts ---------------------------------------------------

SHORT_PROMPT = """Write a Python function `reverse_linked_list(head)` that reverses
a singly linked list in-place and returns the new head. Include type hints and
docstring."""

# ~150 lines, ~2K tokens — typical "refactor a file" workload
MEDIUM_PROMPT = """Refactor the following Python module so that:
1. All functions have type hints.
2. The class uses dataclasses.
3. The retry logic is extracted into a decorator.

```python
""" + ("""def call_api(url, payload, retries=3, timeout=10):
    for attempt in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            elif r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            else:
                raise RuntimeError(f"client error: {r.status_code}")
        except (ConnectionError, Timeout):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("retries exhausted")


class APIClient:
    def __init__(self, base_url, api_key, default_timeout=10):
        self.base_url = base_url
        self.api_key = api_key
        self.default_timeout = default_timeout
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"

    def post(self, endpoint, payload, timeout=None):
        url = f"{self.base_url}{endpoint}"
        timeout = timeout or self.default_timeout
        return call_api(url, payload, timeout=timeout)

""" * 8) + "```\nProvide the refactored code only."

# ~8K tokens — debugging across files
LONG_PROMPT = """The following codebase has a subtle bug where the rate
limiter occasionally allows requests through when it shouldn't. Find the bug
and explain how to fix it.

```python
""" + ("""# token_bucket.py
import time
import threading


class TokenBucket:
    def __init__(self, capacity, refill_rate):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.tokens = capacity
        self.last_refill = time.time()
        self.lock = threading.Lock()

    def consume(self, tokens=1):
        with self.lock:
            now = time.time()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_refill = now
            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False


# rate_limiter.py
class RateLimiter:
    def __init__(self, requests_per_second, burst=None):
        burst = burst or requests_per_second
        self.bucket = TokenBucket(capacity=burst, refill_rate=requests_per_second)

    def allow(self, cost=1):
        return self.bucket.consume(cost)


# server.py
from flask import Flask, request, jsonify
limiter = RateLimiter(requests_per_second=10, burst=20)
app = Flask(__name__)

@app.route('/api/<path:endpoint>', methods=['GET', 'POST'])
def proxy(endpoint):
    cost = 1 if request.method == 'GET' else 5
    if not limiter.allow(cost=cost):
        return jsonify({'error': 'rate limited'}), 429
    return handle_request(endpoint, request)

""" * 12) + "```\nExplain the bug and the fix."

# --- Multi-turn conversation -------------------------------------------------

MULTITURN_SYSTEM = "You are a helpful coding assistant. Answer concisely."
MULTITURN_TURNS = [
    "Write a Python function to compute the SHA-256 hash of a file in chunks.",
    "Now adapt it to also return the file size in bytes.",
    "Add an option to use SHA-512 instead, selected by a parameter.",
    "Write a unit test for it using pytest and tempfile.",
    "Convert the whole thing into a CLI using argparse.",
]


# --- Ollama HTTP helpers -----------------------------------------------------

def _post(path: str, payload: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(
        OLLAMA + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def unload(model: str) -> None:
    try:
        _post("/api/generate", {"model": model, "keep_alive": 0}, timeout=30)
    except Exception:
        pass


def unload_all() -> None:
    # Evict every currently-loaded model so the next bench gets exclusive unified
    # memory for its weights + KV cache. Without this, OLLAMA_MAX_LOADED_MODELS=2
    # leaves a co-resident model occupying ~20 GB and shrinks the KV headroom of
    # the model under test.
    try:
        with urllib.request.urlopen(OLLAMA + "/api/ps", timeout=10) as resp:
            data = json.loads(resp.read().decode())
    except Exception:
        return
    loaded = [m["name"] for m in data.get("models", [])]
    for name in loaded:
        unload(name)
    if loaded:
        time.sleep(2)  # let evictions settle


# --- Bench modes -------------------------------------------------------------

def bench_single(model: str, *, iters: int = 3, num_predict: int = 256, think: bool | None = None) -> list[dict]:
    """Single-shot throughput across short/medium/long prompts."""
    out: list[dict] = []
    for scenario, prompt in (("short", SHORT_PROMPT), ("medium", MEDIUM_PROMPT), ("long", LONG_PROMPT)):
        for i in range(1, iters + 1):
            body = {
                "model": model, "prompt": prompt, "stream": False,
                "options": {"num_predict": num_predict, "seed": 42},
            }
            if think is not None:
                body["think"] = think
            r = _post("/api/generate", body)
            pe = r.get("prompt_eval_count", 0)
            pd = r.get("prompt_eval_duration", 1) / 1e9
            ec = r.get("eval_count", 0)
            ed = r.get("eval_duration", 1) / 1e9
            total = r.get("total_duration", 0) / 1e6
            out.append({
                "mode": "single", "model": model, "scenario": scenario, "iter": i,
                "prompt_tokens": pe, "prefill_tok_s": round(pe / pd, 1) if pd > 0 else 0,
                "decode_tokens": ec, "decode_tok_s": round(ec / ed, 1) if ed > 0 else 0,
                "total_ms": int(total),
            })
            print(f"  [{scenario:6}] iter {i}: prefill={pe}t @ {pe/pd:5.0f}t/s, decode={ec}t @ {ec/ed:5.1f}t/s, total={int(total)}ms")
    return out


def bench_multiturn(model: str, *, num_predict: int = 256, think: bool | None = None) -> list[dict]:
    """5-turn coding chat — tests KV cache reuse and growing-context handling."""
    messages = [{"role": "system", "content": MULTITURN_SYSTEM}]
    out: list[dict] = []
    for turn, user_msg in enumerate(MULTITURN_TURNS, 1):
        messages.append({"role": "user", "content": user_msg})
        body = {
            "model": model, "messages": messages, "stream": False,
            "options": {"num_predict": num_predict, "seed": 42},
        }
        if think is not None:
            body["think"] = think
        t0 = time.time()
        r = _post("/api/chat", body)
        wall = time.time() - t0
        msg = r.get("message", {})
        content = msg.get("content", "")
        pe = r.get("prompt_eval_count", 0)
        pd = r.get("prompt_eval_duration", 1) / 1e9
        ec = r.get("eval_count", 0)
        ed = r.get("eval_duration", 1) / 1e9
        out.append({
            "mode": "multiturn", "model": model, "scenario": f"turn{turn}", "iter": 1,
            "prompt_tokens": pe, "prefill_tok_s": round(pe / pd, 1) if pd > 0 else 0,
            "decode_tokens": ec, "decode_tok_s": round(ec / ed, 1) if ed > 0 else 0,
            "total_ms": int(wall * 1000),
        })
        print(f"  turn {turn}: prefill={pe}t @ {pe/pd:5.0f}t/s, decode={ec}t @ {ec/ed:5.1f}t/s, wall={wall:5.1f}s")
        messages.append({"role": "assistant", "content": content})
    return out


def bench_coldstart(model: str, *, iters: int = 3) -> list[dict]:
    """Time to first token after unloading the model."""
    out: list[dict] = []
    for i in range(1, iters + 1):
        unload_all()
        t0 = time.time()
        r = _post("/api/generate", {
            "model": model, "prompt": "Reply: OK", "stream": False,
            "options": {"num_predict": 4, "seed": 42},
        })
        wall = time.time() - t0
        load = r.get("load_duration", 0) / 1e9
        total = r.get("total_duration", 0) / 1e9
        out.append({
            "mode": "coldstart", "model": model, "scenario": "cold", "iter": i,
            "prompt_tokens": r.get("prompt_eval_count", 0), "prefill_tok_s": 0,
            "decode_tokens": r.get("eval_count", 0), "decode_tok_s": 0,
            "total_ms": int(wall * 1000),
        })
        print(f"  cold iter {i}: load={load:5.1f}s, total={total:5.1f}s, wall={wall:5.1f}s")
    return out


# --- Aggregation -------------------------------------------------------------

def summarize(rows: list[dict]) -> None:
    by_mode_model: dict[tuple, list[dict]] = {}
    for r in rows:
        by_mode_model.setdefault((r["mode"], r["model"]), []).append(r)

    for mode in sorted({r["mode"] for r in rows}):
        print(f"\n=== {mode} summary ===")
        if mode == "single":
            print(f"{'model':32} {'short_decode':>12} {'medium_decode':>13} {'long_decode':>11} {'long_prefill':>12}")
            models = sorted({k[1] for k in by_mode_model if k[0] == "single"})
            ranked = []
            for m in models:
                rs = by_mode_model[("single", m)]
                s = statistics.median(r["decode_tok_s"] for r in rs if r["scenario"] == "short" and r["decode_tok_s"] > 0) if any(r["scenario"] == "short" for r in rs) else 0
                med = statistics.median(r["decode_tok_s"] for r in rs if r["scenario"] == "medium" and r["decode_tok_s"] > 0) if any(r["scenario"] == "medium" for r in rs) else 0
                lng = statistics.median(r["decode_tok_s"] for r in rs if r["scenario"] == "long" and r["decode_tok_s"] > 0) if any(r["scenario"] == "long" for r in rs) else 0
                lp = statistics.median(r["prefill_tok_s"] for r in rs if r["scenario"] == "long" and r["prefill_tok_s"] > 0) if any(r["scenario"] == "long" for r in rs) else 0
                ranked.append((m, s, med, lng, lp))
            for m, s, med, lng, lp in sorted(ranked, key=lambda x: -x[1]):
                print(f"{m:32} {s:>10.1f}t/s {med:>11.1f}t/s {lng:>9.1f}t/s {lp:>10.0f}t/s")
        elif mode == "multiturn":
            print(f"{'model':32} {'turn1_ms':>10} {'turn5_ms':>10} {'total_5turn_s':>13}")
            models = sorted({k[1] for k in by_mode_model if k[0] == "multiturn"})
            ranked = []
            for m in models:
                rs = by_mode_model[("multiturn", m)]
                t1 = next((r["total_ms"] for r in rs if r["scenario"] == "turn1"), 0)
                t5 = next((r["total_ms"] for r in rs if r["scenario"] == "turn5"), 0)
                total = sum(r["total_ms"] for r in rs) / 1000.0
                ranked.append((m, t1, t5, total))
            for m, t1, t5, total in sorted(ranked, key=lambda x: x[3]):
                print(f"{m:32} {t1:>10} {t5:>10} {total:>12.1f}s")
        elif mode == "coldstart":
            print(f"{'model':32} {'median_cold_ms':>15}")
            models = sorted({k[1] for k in by_mode_model if k[0] == "coldstart"})
            ranked = []
            for m in models:
                rs = by_mode_model[("coldstart", m)]
                med = int(statistics.median(r["total_ms"] for r in rs))
                ranked.append((m, med))
            for m, med in sorted(ranked, key=lambda x: x[1]):
                print(f"{m:32} {med:>15}")


# --- main --------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multiturn", "coldstart", "all"], default="all")
    ap.add_argument("--models", nargs="+", required=True, help="ollama tags to bench")
    ap.add_argument("--iters", type=int, default=3, help="iterations per scenario (single + coldstart)")
    ap.add_argument("--num-predict", type=int, default=256)
    ap.add_argument("--out", default="", help="csv output path (default: results/coding_<mode>_<ts>.csv)")
    ap.add_argument("--think", choices=["true", "false"], default=None,
                    help="set think=true/false in requests (for reasoning models). Default: unset")
    args = ap.parse_args()
    think_val = None if args.think is None else (args.think == "true")

    Path("results").mkdir(exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else Path(f"results/coding_{args.mode}_{ts}.csv")

    modes = [args.mode] if args.mode != "all" else ["coldstart", "single", "multiturn"]
    rows: list[dict] = []
    for mode in modes:
        for model in args.models:
            print(f"\n--- {mode} :: {model} ---")
            unload_all()
            try:
                if mode == "single":
                    rows.extend(bench_single(model, iters=args.iters, num_predict=args.num_predict, think=think_val))
                elif mode == "multiturn":
                    rows.extend(bench_multiturn(model, num_predict=args.num_predict, think=think_val))
                elif mode == "coldstart":
                    rows.extend(bench_coldstart(model, iters=args.iters))
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}")

    # write CSV
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "mode", "model", "scenario", "iter",
            "prompt_tokens", "prefill_tok_s", "decode_tokens", "decode_tok_s", "total_ms",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nWrote {len(rows)} rows to {out_path}")

    summarize(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
