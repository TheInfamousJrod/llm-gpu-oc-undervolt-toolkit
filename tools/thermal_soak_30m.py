#!/usr/bin/env python3
"""30-minute simultaneous multi-endpoint LLM thermal soak & equilibrium verifier.

Drives mixed prefill + decode traffic across one or more OpenAI-compatible vLLM endpoints
simultaneously while sampling 1 Hz GPU telemetry (core temp, fan %, power draw, SM clocks,
throttle flags, and optional read-only GA102 BAR0 GDDR6X junction temperature).

Safety: stops load generation immediately if any monitored GPU exceeds --abort-core-c or
--abort-junc-c for 3 consecutive seconds. Checks journalctl -k for new NVIDIA Xid events.

Usage:
  sudo python3 tools/thermal_soak_30m.py \
    --endpoint main=http://127.0.0.1:8004=my-main-model:2:5500 \
    --endpoint worker=http://127.0.0.1:8005=my-worker-model:2:4000 \
    --gpus 0,1,2,3,4,5 --gddr6x-bin /usr/local/bin/gddr6x_temp
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from datetime import datetime, timezone

VOCAB_CHUNK = (
    "distributed systems thermal equilibrium tensor parallel memory bandwidth kernel fusion "
    "speculative decoding rejection sampling cache locality prefetch scheduling telemetry clock "
    "frequency voltage curve power envelope steady state airflow radiator static pressure "
).split()


def make_prompt(target_words: int) -> str:
    nonce = uuid.uuid4().hex
    rng = random.Random(nonce)
    filler = " ".join(rng.choices(VOCAB_CHUNK, k=target_words))
    return (
        f"[soak-id:{nonce}] Analyze the following technical log excerpt and write a structured "
        f"engineering breakdown covering architecture tradeoffs, memory bottlenecks, and failure "
        f"modes with Python pseudocode:\n\n{filler}\n\nProvide a thorough technical response."
    )


def xid_count() -> int | None:
    try:
        r = subprocess.run(["journalctl", "-k", "-b", "--no-pager"], capture_output=True, text=True, timeout=10)
        if r.returncode != 0:
            return None
        return sum(1 for ln in r.stdout.splitlines() if ("NVRM: Xid" in ln or "SXid" in ln or "fallen off the bus" in ln))
    except Exception:
        return None


def normalize_bdf(raw: str) -> str:
    parts = raw.strip().lower().split(":")
    if len(parts) == 3 and len(parts[0]) == 8:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def query_bar0_gddr6x(gddr6x_bin: str, bdf_to_idx: dict[str, int]) -> dict[int, float]:
    if os.geteuid() != 0 or not gddr6x_bin or not os.path.exists(gddr6x_bin) or not bdf_to_idx:
        return {}
    try:
        p = subprocess.run([gddr6x_bin] + list(bdf_to_idx.keys()), capture_output=True, text=True, timeout=3)
        out: dict[int, float] = {}
        for line in p.stdout.splitlines():
            m = re.match(r"GPU \d+ \(([^)]+)\): GDDR6X_junction=([0-9.]+) C", line)
            if m:
                bdf = m.group(1).lower()
                if bdf in bdf_to_idx:
                    out[bdf_to_idx[bdf]] = float(m.group(2))
        return out
    except Exception:
        return {}


def query_nvidia_smi(gpu_filter: set[int] | None) -> tuple[list[dict], dict[str, int]]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,pci.bus_id,name,temperature.gpu,fan.speed,power.draw,power.limit,clocks.gr,clocks.mem,utilization.gpu,"
        "clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.sw_power_cap",
        "--format=csv,noheader,nounits",
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    rows: list[dict] = []
    bdf_to_idx: dict[str, int] = {}
    if p.returncode != 0:
        return rows, bdf_to_idx

    def fval(s: str) -> float:
        try:
            return float(s)
        except Exception:
            return 0.0

    for line in p.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 13:
            continue
        idx = int(parts[0])
        if gpu_filter is not None and idx not in gpu_filter:
            continue
        bdf = normalize_bdf(parts[1])
        bdf_to_idx[bdf] = idx
        rows.append({
            "idx": idx,
            "bdf": bdf,
            "name": parts[2],
            "temp_c": fval(parts[3]),
            "fan_pct": fval(parts[4]),
            "power_w": fval(parts[5]),
            "power_limit_w": fval(parts[6]),
            "sm_mhz": fval(parts[7]),
            "mem_mhz": fval(parts[8]),
            "util_pct": fval(parts[9]),
            "hw_therm_thr": parts[10] == "Active",
            "sw_therm_thr": parts[11] == "Active",
            "pwr_cap_thr": parts[12] == "Active",
        })
    return rows, bdf_to_idx


def parse_endpoint(spec: str) -> dict:
    # Format: name=url=model[:workers[:prefill_words]]
    parts = spec.split("=", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --endpoint {spec!r}; expected name=url=model[:workers[:prefill_words]]")
    name, url, tail = parts
    tparts = tail.split(":")
    model = tparts[0]
    workers = int(tparts[1]) if len(tparts) > 1 and tparts[1] else 2
    prefill_words = int(tparts[2]) if len(tparts) > 2 and tparts[2] else 4500
    return {"name": name, "url": url.rstrip("/"), "model": model, "workers": workers, "prefill_words": prefill_words}


def wait_for_health(ep: dict, api_key: str, timeout_s: int = 120) -> bool:
    t0 = time.time()
    url = f"{ep['url']}/health"
    while time.time() - t0 < timeout_s:
        try:
            req = urllib.request.Request(url)
            if api_key:
                req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(req, timeout=5) as r:
                if r.status == 200:
                    print(f"[ready] {ep['name']} ({ep['url']}) healthy", flush=True)
                    return True
        except Exception:
            pass
        time.sleep(2)
    print(f"[timeout] {ep['name']} ({url}) not healthy after {timeout_s}s", file=sys.stderr)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description="30-minute simultaneous LLM thermal soak & equilibrium certifier.")
    ap.add_argument("--endpoint", action="append", required=True, help="Endpoint spec: name=url=model[:workers[:prefill_words]]. Repeatable.")
    ap.add_argument("--gpus", default="", help="Comma-separated GPU indices to monitor (default: all GPUs).")
    ap.add_argument("--duration", type=int, default=1800, help="Soak duration in seconds (default: 1800 = 30 min).")
    ap.add_argument("--abort-core-c", type=float, default=80.0, help="Hard core temperature abort in C (default: 80).")
    ap.add_argument("--abort-junc-c", type=float, default=98.0, help="Hard BAR0 GDDR6X junction abort in C (default: 98).")
    ap.add_argument("--gddr6x-bin", default="/usr/local/bin/gddr6x_temp", help="Path to compiled gddr6x_temp binary.")
    ap.add_argument("--api-key-env", default="", help="Optional env var name holding Bearer API key.")
    ap.add_argument("--out-dir", default="./soak_logs", help="Output directory for CSV/JSON/summary.")
    args = ap.parse_args()

    endpoints = [parse_endpoint(s) for s in args.endpoint]
    gpu_filter = {int(x.strip()) for x in args.gpus.split(",") if x.strip()} if args.gpus.strip() else None
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    os.makedirs(args.out_dir, exist_ok=True)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    csv_path = os.path.join(args.out_dir, f"soak_{ts}.csv")
    summary_json = os.path.join(args.out_dir, f"soak_{ts}_summary.json")

    for ep in endpoints:
        if not wait_for_health(ep, api_key):
            return 1

    xids_before = xid_count()
    stop_evt = threading.Event()
    stats_lock = threading.Lock()
    ep_stats = {ep["name"]: {"reqs_ok": 0, "reqs_err": 0, "prompt_toks": 0, "comp_toks": 0} for ep in endpoints}

    def worker_loop(ep: dict):
        step = 0
        while not stop_evt.is_set():
            step += 1
            words = ep["prefill_words"] if (step % 2 == 1) else 250
            payload = json.dumps({
                "model": ep["model"],
                "messages": [{"role": "user", "content": make_prompt(words)}],
                "max_tokens": 1024,
                "temperature": 0.6,
            }).encode("utf-8")
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(f"{ep['url']}/v1/chat/completions", data=payload, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    usage = data.get("usage") or {}
                    with stats_lock:
                        s = ep_stats[ep["name"]]
                        s["reqs_ok"] += 1
                        s["prompt_toks"] += int(usage.get("prompt_tokens") or 0)
                        s["comp_toks"] += int(usage.get("completion_tokens") or 0)
            except Exception:
                with stats_lock:
                    ep_stats[ep["name"]]["reqs_err"] += 1
                if not stop_evt.is_set():
                    time.sleep(2)

    for ep in endpoints:
        for _ in range(ep["workers"]):
            threading.Thread(target=worker_loop, args=(ep,), daemon=True).start()

    t_start = time.time()
    aborted = False
    abort_reason = None
    hot_streak: dict[int, int] = {}
    junc_streak: dict[int, int] = {}
    samples_by_gpu: dict[int, list[tuple[float, dict]]] = {}
    total_power_samples: list[tuple[float, float]] = []

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "elapsed_s", "gpu_idx", "name", "temp_c", "fan_pct",
            "power_w", "power_limit_w", "sm_mhz", "mem_mhz", "util_pct",
            "hw_therm_thr", "sw_therm_thr", "pwr_cap_thr", "gddr6x_junc_c",
        ])
        next_print = 60
        while True:
            elapsed = time.time() - t_start
            if elapsed >= args.duration:
                break
            rows, bdf_to_idx = query_nvidia_smi(gpu_filter)
            junc_map = query_bar0_gddr6x(args.gddr6x_bin, bdf_to_idx)
            ptot = 0.0
            for r in rows:
                idx = r["idx"]
                r["junc_c"] = junc_map.get(idx)
                ptot += r["power_w"]
                w.writerow([
                    round(elapsed, 1), idx, r["name"], r["temp_c"], r["fan_pct"],
                    r["power_w"], r["power_limit_w"], r["sm_mhz"], r["mem_mhz"], r["util_pct"],
                    int(r["hw_therm_thr"]), int(r["sw_therm_thr"]), int(r["pwr_cap_thr"]),
                    "" if r["junc_c"] is None else r["junc_c"],
                ])
                samples_by_gpu.setdefault(idx, []).append((elapsed, r))
                if r["temp_c"] >= args.abort_core_c:
                    hot_streak[idx] = hot_streak.get(idx, 0) + 1
                    if hot_streak[idx] >= 3:
                        aborted = True
                        abort_reason = f"GPU {idx} core reached {r['temp_c']} C (>= {args.abort_core_c} C for 3s)"
                else:
                    hot_streak[idx] = 0
                if r["junc_c"] is not None and r["junc_c"] >= args.abort_junc_c:
                    junc_streak[idx] = junc_streak.get(idx, 0) + 1
                    if junc_streak[idx] >= 3:
                        aborted = True
                        abort_reason = f"GPU {idx} GDDR6X junction reached {r['junc_c']:.1f} C (>= {args.abort_junc_c} C for 3s)"
                else:
                    junc_streak[idx] = 0
            total_power_samples.append((elapsed, ptot))
            f.flush()
            if aborted:
                print(f"[SAFETY ABORT] {abort_reason}", flush=True)
                break
            if elapsed >= next_print:
                t_str = " ".join(
                    f"G{r['idx']}:{int(r['temp_c'])}C"
                    + (f"(J{int(r['junc_c'])}C)" if r.get("junc_c") is not None else "")
                    + f"/{int(r['sm_mhz'])}MHz/{int(r['power_w'])}W"
                    for r in rows
                )
                print(f"[{int(elapsed):4d}s / {args.duration}s] total={ptot:.0f}W | {t_str}", flush=True)
                next_print += 60
            time.sleep(1.0)

    stop_evt.set()
    actual_s = time.time() - t_start
    xids_after = xid_count()
    new_xids = (xids_after - xids_before) if (xids_before is not None and xids_after is not None) else 0

    summary = {
        "timestamp_utc": ts,
        "duration_s": round(actual_s, 1),
        "aborted": aborted,
        "abort_reason": abort_reason,
        "new_xids": new_xids,
        "endpoints": ep_stats,
        "combined_power_w": {
            "avg": round(sum(p for _, p in total_power_samples) / max(1, len(total_power_samples)), 1),
            "peak": round(max((p for _, p in total_power_samples), default=0.0), 1),
        },
        "gpus": {},
    }

    print(f"\n=== Thermal Soak Summary ({actual_s:.1f}s | aborted={aborted} | new_xids={new_xids}) ===")
    print("GPU | Last5m Core | Peak Core | 10m Drift | Junc 5m/Pk | Avg/Peak W | Busy SM | ThermThr")
    any_fail = aborted or (new_xids > 0)
    for idx in sorted(samples_by_gpu.keys()):
        arr = samples_by_gpu[idx]
        peak_t = max(r["temp_c"] for _, r in arr)
        avg_w = sum(r["power_w"] for _, r in arr) / len(arr)
        peak_w = max(r["power_w"] for _, r in arr)
        busy = [r for _, r in arr if r["util_pct"] >= 50]
        busy_sm = sum(r["sm_mhz"] for r in busy) / len(busy) if busy else 0.0
        therm_thr = sum(1 for _, r in arr if r["hw_therm_thr"] or r["sw_therm_thr"])
        w_mid = [r["temp_c"] for e, r in arr if actual_s - 900 <= e < actual_s - 600]
        w_end = [r["temp_c"] for e, r in arr if e >= actual_s - 300]
        mid_avg = sum(w_mid) / len(w_mid) if w_mid else peak_t
        end_avg = sum(w_end) / len(w_end) if w_end else peak_t
        drift = end_avg - mid_avg
        j_all = [r["junc_c"] for _, r in arr if r.get("junc_c") is not None]
        j_end = [r["junc_c"] for e, r in arr if e >= actual_s - 300 and r.get("junc_c") is not None]
        j_pk = round(max(j_all), 1) if j_all else None
        j_5m = round(sum(j_end) / len(j_end), 1) if j_end else j_pk
        if therm_thr > 0 or drift >= 1.0:
            any_fail = True
        summary["gpus"][str(idx)] = {
            "last_5m_core_c": round(end_avg, 1),
            "peak_core_c": peak_t,
            "drift_last_10m_c": round(drift, 2),
            "last_5m_junc_c": j_5m,
            "peak_junc_c": j_pk,
            "avg_power_w": round(avg_w, 1),
            "peak_power_w": round(peak_w, 1),
            "busy_sm_mhz": round(busy_sm, 0),
            "thermal_throttle_samples": therm_thr,
        }
        j_txt = f"{j_5m:4.1f}/{j_pk:4.1f}C" if j_pk is not None else "    n/a   "
        print(f"G{idx:<2d} | {end_avg:9.1f} C | {peak_t:7.1f} C | {drift:+7.2f} C | {j_txt:10s} | {avg_w:4.0f}/{peak_w:4.0f}W | {busy_sm:4.0f}MHz | {therm_thr}")

    with open(summary_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    print(f"\nSaved CSV: {csv_path}\nSaved JSON: {summary_json}")
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
