#!/usr/bin/env python3
"""Isolated per-GPU deterministic compute / memory / combined LLM stress worker.

Spawns one child process per visible CUDA GPU so an unstable OC on one GPU
never taints other GPUs and reports the exact failing GPU index.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback


def _gpu_child(dev: int, mode: str, duration: float, ref_entry: dict | None, q: mp.Queue):
    res = {"dev": dev, "ok": False, "fail_reason": None}
    try:
        import torch
        import torch.nn.functional as F

        torch.cuda.set_device(dev)
        device = torch.device(f"cuda:{dev}")
        torch.backends.cuda.matmul.allow_tf32 = False

        if mode == "compute":
            g = torch.Generator(device=device).manual_seed(1337)
            a_bf16 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            b_bf16 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            a_fp32 = torch.randn((2048, 2048), device=device, dtype=torch.float32, generator=g) * 0.03
            b_fp32 = torch.randn((2048, 2048), device=device, dtype=torch.float32, generator=g) * 0.03
            q_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            k_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            v_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            x_mlp = torch.randn((512, 2048), device=device, dtype=torch.bfloat16, generator=g) * 0.1
            w1 = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.03
            w3 = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.03
            w2 = torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g) * 0.03

            # Flops per composite iteration:
            # 6 * (2 * 4096^3) + 2 * (2 * 2048^3) + 4 * (4 * 16 * 2 * 1024^2 * 128) + 4 * (3 * 2 * 512 * 2048 * 4096)
            flops_per_iter = (
                6.0 * (2.0 * 4096**3)
                + 2.0 * (2.0 * 2048**3)
                + 4.0 * (4.0 * 16.0 * 2.0 * (1024**2) * 128.0)
                + 4.0 * (3.0 * 2.0 * 512.0 * 2048.0 * 4096.0)
            )

            def one_iter():
                c_bf = a_bf16 @ b_bf16
                for _ in range(5):
                    c_bf = a_bf16 @ b_bf16
                c_fp = a_fp32 @ b_fp32
                c_fp = a_fp32 @ b_fp32
                att = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                for _ in range(3):
                    att = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                mlp = (F.silu(x_mlp @ w1) * (x_mlp @ w3)) @ w2
                for _ in range(3):
                    mlp = (F.silu(x_mlp @ w1) * (x_mlp @ w3)) @ w2
                return c_bf, c_fp, att, mlp

            # Warmup
            for _ in range(2):
                one_iter()
            torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            t_end = t0 + duration
            iters = 0
            c_bf = c_fp = att = mlp = None
            while time.perf_counter() < t_end:
                c_bf, c_fp, att, mlp = one_iter()
                iters += 1
                if iters % 8 == 0:
                    torch.cuda.synchronize(device)
                    if not (
                        torch.isfinite(c_bf).all()
                        and torch.isfinite(c_fp).all()
                        and torch.isfinite(att).all()
                        and torch.isfinite(mlp).all()
                    ):
                        res["fail_reason"] = f"NaN/Inf detected at iter {iters}"
                        q.put(res)
                        return
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0

            if not (
                torch.isfinite(c_bf).all()
                and torch.isfinite(c_fp).all()
                and torch.isfinite(att).all()
                and torch.isfinite(mlp).all()
            ):
                res["fail_reason"] = "NaN/Inf at final verification"
                q.put(res)
                return

            chks = {
                "bf16": round(float(c_bf.float().sum().item()), 4),
                "fp32": round(float(c_fp.sum().item()), 4),
                "sdpa": round(float(att.float().sum().item()), 4),
                "swiglu": round(float(mlp.float().sum().item()), 4),
            }
            if ref_entry and "checksums" in ref_entry:
                ref_c = ref_entry["checksums"]
                for k, tol in (("fp32", 1e-3), ("bf16", 5e-3), ("sdpa", 5e-3), ("swiglu", 5e-3)):
                    rv = ref_c[k]
                    cv = chks[k]
                    denom = max(abs(rv), 1.0)
                    if abs(cv - rv) / denom > tol:
                        res["fail_reason"] = f"Checksum mismatch on {k}: got {cv} vs ref {rv}"
                        res["checksums"] = chks
                        q.put(res)
                        return

            tflops = (iters * flops_per_iter) / (dt * 1e12)
            res.update({
                "ok": True,
                "iters": iters,
                "elapsed_s": round(dt, 3),
                "tflops": round(tflops, 2),
                "checksums": chks,
            })

        elif mode == "memory":
            numel = 128 * 1024 * 1024  # 512 MB float32 >> L2 cache
            a = torch.arange(numel, device=device, dtype=torch.float32) * 1e-7
            b = torch.empty_like(a)
            g = torch.Generator(device=device).manual_seed(99)
            m1 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            m2 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02

            for _ in range(4):
                b.copy_(a)
                _ = m1 @ m2
            torch.cuda.synchronize(device)

            bws = []
            t_end = time.perf_counter() + duration
            while time.perf_counter() < t_end:
                t0 = time.perf_counter()
                for _ in range(20):
                    b.copy_(a)
                torch.cuda.synchronize(device)
                dt = time.perf_counter() - t0
                bws.append((20.0 * 2.0 * numel * 4.0) / (dt * 1e9))
                for _ in range(6):
                    _ = m1 @ m2
                torch.cuda.synchronize(device)

            chk = round(float(b[:1048576].sum().item()), 3)
            if not math.isfinite(chk):
                res["fail_reason"] = "Non-finite memory checksum"
                q.put(res)
                return
            if ref_entry and "checksum" in ref_entry:
                if abs(chk - ref_entry["checksum"]) > 0.05:
                    res["fail_reason"] = f"Memory checksum mismatch: got {chk} vs ref {ref_entry['checksum']}"
                    res["checksum"] = chk
                    q.put(res)
                    return

            bws_s = sorted(bws)
            n = len(bws_s)
            med = bws_s[n // 2]
            p05 = bws_s[max(0, int(n * 0.05))]
            p95 = bws_s[min(n - 1, int(n * 0.95))]
            iqr_spread = 100.0 * (p95 - p05) / max(med, 1e-6)
            full_spread = 100.0 * (bws_s[-1] - bws_s[0]) / max(med, 1e-6)
            res.update({
                "ok": True,
                "median_gb_s": round(med, 1),
                "p05_gb_s": round(p05, 1),
                "p95_gb_s": round(p95, 1),
                "min_gb_s": round(bws_s[0], 1),
                "max_gb_s": round(bws_s[-1], 1),
                "iqr_spread_pct": round(iqr_spread, 2),
                "full_spread_pct": round(full_spread, 2),
                "samples": n,
                "checksum": chk,
            })

        elif mode == "combined":
            # Realistic LLM-like mixed decode (memory streaming) + prefill/MLP (tensor+SDPA)
            numel = 128 * 1024 * 1024  # 512 MB
            a = torch.arange(numel, device=device, dtype=torch.float32) * 1e-7
            b = torch.empty_like(a)
            g = torch.Generator(device=device).manual_seed(1337)
            m1 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            m2 = torch.randn((4096, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.02
            q_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            k_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            v_t = torch.randn((4, 16, 1024, 128), device=device, dtype=torch.bfloat16, generator=g) * 0.2
            x_mlp = torch.randn((512, 2048), device=device, dtype=torch.bfloat16, generator=g) * 0.1
            w1 = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.03
            w3 = torch.randn((2048, 4096), device=device, dtype=torch.bfloat16, generator=g) * 0.03
            w2 = torch.randn((4096, 2048), device=device, dtype=torch.bfloat16, generator=g) * 0.03

            flops_block = (
                4.0 * (2.0 * 4096**3)
                + 2.0 * (4.0 * 16.0 * 2.0 * (1024**2) * 128.0)
                + 2.0 * (3.0 * 2.0 * 512.0 * 2048.0 * 4096.0)
            )
            bytes_block = 12.0 * 2.0 * numel * 4.0  # 12.288 GB per block

            for _ in range(3):
                b.copy_(a)
                _ = m1 @ m2
                _ = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
            torch.cuda.synchronize(device)

            bws = []
            tflops_arr = []
            t_start = time.perf_counter()
            t_end = t_start + duration
            blocks = 0
            c_gemm = att = mlp = None
            while time.perf_counter() < t_end:
                t_b0 = time.perf_counter()
                for _ in range(12):
                    b.copy_(a)
                torch.cuda.synchronize(device)
                dt_bw = time.perf_counter() - t_b0
                bws.append(bytes_block / (dt_bw * 1e9))

                t_c0 = time.perf_counter()
                for _ in range(4):
                    c_gemm = m1 @ m2
                for _ in range(2):
                    att = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True)
                for _ in range(2):
                    mlp = (F.silu(x_mlp @ w1) * (x_mlp @ w3)) @ w2
                torch.cuda.synchronize(device)
                dt_c = time.perf_counter() - t_c0
                tflops_arr.append(flops_block / (dt_c * 1e12))
                blocks += 1

            total_dt = time.perf_counter() - t_start
            if not (torch.isfinite(c_gemm).all() and torch.isfinite(att).all() and torch.isfinite(mlp).all()):
                res["fail_reason"] = "NaN/Inf in combined workload"
                q.put(res)
                return

            chk_mem = round(float(b[:1048576].sum().item()), 3)
            chk_gemm = round(float(c_gemm.float().sum().item()), 4)
            if ref_entry:
                if "checksum_mem" in ref_entry and abs(chk_mem - ref_entry["checksum_mem"]) > 0.05:
                    res["fail_reason"] = f"Combined mem checksum mismatch: {chk_mem} vs {ref_entry['checksum_mem']}"
                    q.put(res)
                    return
                if "checksum_gemm" in ref_entry:
                    rv = ref_entry["checksum_gemm"]
                    if abs(chk_gemm - rv) / max(abs(rv), 1.0) > 5e-3:
                        res["fail_reason"] = f"Combined gemm checksum mismatch: {chk_gemm} vs {rv}"
                        q.put(res)
                        return

            bws_s = sorted(bws)
            tf_s = sorted(tflops_arr)
            n = len(bws_s)
            med_bw = bws_s[n // 2]
            p05_bw = bws_s[max(0, int(n * 0.05))]
            p95_bw = bws_s[min(n - 1, int(n * 0.95))]
            med_tf = tf_s[len(tf_s) // 2]
            res.update({
                "ok": True,
                "blocks_per_s": round(blocks / total_dt, 3),
                "median_gb_s": round(med_bw, 1),
                "p05_gb_s": round(p05_bw, 1),
                "iqr_spread_pct": round(100.0 * (p95_bw - p05_bw) / max(med_bw, 1e-6), 2),
                "median_tflops": round(med_tf, 2),
                "blocks": blocks,
                "checksum_mem": chk_mem,
                "checksum_gemm": chk_gemm,
            })
        else:
            res["fail_reason"] = f"Unknown mode: {mode}"
    except Exception as ex:
        res["ok"] = False
        res["fail_reason"] = f"{type(ex).__name__}: {ex}"
        res["traceback"] = traceback.format_exc()[-600:]
    q.put(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["compute", "memory", "combined"], required=True)
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--ref-json", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    import torch
    n = torch.cuda.device_count()
    refs = {}
    if args.ref_json and os.path.exists(args.ref_json):
        with open(args.ref_json) as f:
            refs = json.load(f)

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = []
    for d in range(n):
        p = ctx.Process(target=_gpu_child, args=(d, args.mode, args.duration, refs.get(str(d)), q))
        p.start()
        procs.append((d, p))

    results = {}
    timeout_s = args.duration + 45.0
    deadline = time.perf_counter() + timeout_s
    for d, p in procs:
        rem = max(0.5, deadline - time.perf_counter())
        p.join(timeout=rem)
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            results[str(d)] = {"dev": d, "ok": False, "fail_reason": "Worker process timeout"}

    while not q.empty():
        r = q.get_nowait()
        results[str(r["dev"])] = r

    for d, p in procs:
        if str(d) not in results:
            results[str(d)] = {
                "dev": d, "ok": False,
                "fail_reason": f"Worker crashed silently (exitcode={p.exitcode})",
            }

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
    print("WORKER_JSON:" + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
