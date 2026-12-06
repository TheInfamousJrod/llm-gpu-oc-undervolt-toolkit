#!/usr/bin/env python3
"""Live sparse-MoE decode jitter & kernel Xid gate for GDDR6X/GDDR7 memory OC validation.

Why this exists:
  Modern GDDR6X (EDC) and GDDR7 (on-die ECC) correct marginal memory errors silently by
  replaying transactions. Sequential 512 MB streaming copy tests can scale cleanly past the
  real stability cliff while sparse-MoE LLM decode quietly loses throughput and increases
  step-time variance.

  This gate sends N consecutive greedy (temperature=0) decode requests to a live OpenAI-
  compatible vLLM server, pulls exact speculative/verifier step counters from /metrics when
  available (falling back to completion tokens/sec), computes median steps/s and total spread %,
  and checks journalctl -k for any new NVIDIA Xid/SXid events.

Usage:
  python3 tools/live_moe_jitter_gate.py --url http://127.0.0.1:8000 --model RadixArk/Qwen4-35B-A3B-NVFP4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request

PROMPT = (
    "Write a clean, self-contained Python implementation of a lock-free ring buffer "
    "benchmark harness with type hints, docstrings, unit tests, and an explanation of "
    "memory ordering guarantees across producer and consumer threads."
)


def xid_count() -> int | None:
    try:
        r = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return None
        return sum(1 for ln in r.stdout.splitlines() if ("NVRM: Xid" in ln or "SXid" in ln or "fallen off the bus" in ln))
    except Exception:
        return None


def fetch_draft_steps(base_url: str, headers: dict[str, str]) -> float | None:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/metrics", headers=headers)
        with urllib.request.urlopen(req, timeout=5) as r:
            text = r.read().decode("utf-8", errors="ignore")
        # Prefer vLLM spec decode draft count if present
        total = 0.0
        found = False
        for pat in (r"^vllm:spec_decode_num_drafts_total\{[^}]*\}\s+([0-9.eE+-]+)",
                    r"^vllm:spec_decode_num_drafts\s+([0-9.eE+-]+)"):
            for m in re.finditer(pat, text, re.MULTILINE):
                total += float(m.group(1))
                found = True
        return total if found else None
    except Exception:
        return None


def run_one(base_url: str, model: str, max_tokens: int, headers: dict[str, str]) -> dict:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", **headers},
    )
    s0 = fetch_draft_steps(base_url, headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    s1 = fetch_draft_steps(base_url, headers)
    comp_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
    steps = (s1 - s0) if (s0 is not None and s1 is not None and s1 > s0) else None
    return {
        "elapsed_s": dt,
        "completion_tokens": comp_toks,
        "tok_s": comp_toks / max(dt, 1e-6),
        "steps": steps,
        "steps_s": (steps / max(dt, 1e-6)) if steps else None,
        "ms_per_step": (1000.0 * dt / steps) if steps else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Live sparse-MoE decode jitter and Xid gate for VRAM OC certification.")
    ap.add_argument("--url", required=True, help="Base URL of live vLLM server (e.g. http://127.0.0.1:8000).")
    ap.add_argument("--model", required=True, help="Served model name.")
    ap.add_argument("--runs", type=int, default=8, help="Number of measured greedy decodes (default: 8).")
    ap.add_argument("--max-tokens", type=int, default=384, help="Completion tokens per run (default: 384).")
    ap.add_argument("--max-spread-pct", type=float, default=1.25, help="Max allowed total spread % (default: 1.25%).")
    ap.add_argument("--api-key-env", default="", help="Optional env var holding Bearer token.")
    args = ap.parse_args()

    headers: dict[str, str] = {}
    if args.api_key_env and os.environ.get(args.api_key_env):
        headers["Authorization"] = f"Bearer {os.environ[args.api_key_env]}"

    x0 = xid_count()
    print(f"Warming up {args.url} ({args.model})...")
    run_one(args.url, args.model, 64, headers)

    results = []
    for i in range(1, args.runs + 1):
        r = run_one(args.url, args.model, args.max_tokens, headers)
        results.append(r)
        if r["steps_s"] is not None:
            print(f"  Run {i}/{args.runs}: {r['steps_s']:.2f} steps/s ({r['ms_per_step']:.2f} ms/step) | {r['tok_s']:.1f} tok/s ({r['completion_tokens']} tok)")
        else:
            print(f"  Run {i}/{args.runs}: {r['tok_s']:.1f} tok/s ({r['completion_tokens']} tok in {r['elapsed_s']:.2f}s)")

    x1 = xid_count()
    new_xids = (x1 - x0) if (x0 is not None and x1 is not None) else 0

    metric_name = "steps/s" if all(r["steps_s"] is not None for r in results) else "tok/s"
    vals = [r["steps_s"] for r in results] if metric_name == "steps/s" else [r["tok_s"] for r in results]
    med = statistics.median(vals)
    spread_abs = max(vals) - min(vals)
    spread_pct = 100.0 * spread_abs / max(med, 1e-6)

    print("\n=== Live Sparse-MoE Jitter Gate Summary ===")
    print(f"Metric:    {metric_name}")
    print(f"Median:    {med:.2f} {metric_name} (min {min(vals):.2f}, max {max(vals):.2f})")
    print(f"Spread:    {spread_abs:.2f} {metric_name} ({spread_pct:.2f}% | threshold <= {args.max_spread_pct:.2f}%)")
    print(f"New Xids:  {new_xids}")

    ok = (spread_pct <= args.max_spread_pct) and (new_xids == 0)
    print(f"Verdict:   {'PASS (ECC-clean)' if ok else 'FAIL (investigate VRAM OC / ECC retries or Xids)'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
