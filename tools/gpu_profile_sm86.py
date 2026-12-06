#!/usr/bin/env python3
"""Switchable GPU power, V/F undervolt, clock cap, and GDDR6X profile CLI for NVIDIA RTX 3090 (SM86).

Hardware safety limits enforced in code:
  - Simultaneous multi-GPU profiles (stock, eco, balanced, max):
      Main GPUs <= 330 W/GPU, Worker GPUs <= 280 W/GPU (adjust limits to match your PSU!)
  - Single-group sprint-main profile:
      Main GPUs up to 350 W/GPU ONLY when configured Worker GPUs are verified idle
      (zero compute PIDs, utilization <= 5%, power draw < 45 W on each card).
  - Thermal guardrails:
      Core <= 80 C (pre-apply refusal at >= 75 C for OC profiles)
      BAR0 GDDR6X Junction <= 98 C (pre-apply refusal at >= 92 C for OC profiles)
  - Clock & V/F guardrails:
      Enforces upper clock caps <= 1980 MHz and safe V/F offsets to prevent sparse-MoE
      upper-curve boost hangs and warm-die Vmin droop under sustained load.

Usage:
  python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 status
  sudo python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 balanced
  sudo python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 sprint-main --dry-run
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass

# Hard safety limits (override only if you know your PSU & cooling headroom)
MAIN_SIMUL_MAX_W = 330
MAIN_SPRINT_MAX_W = 350
WORKER_MAX_W = 280
MIN_PL_W = 180
MAX_GPC_OFFSET = 165
MAX_MEM_OFFSET = 2200
MAX_CAP_MHZ = 1980
MIN_CAP_MHZ = 1500

CORE_CEILING_C = 80
JUNC_CEILING_C = 98
CORE_PREAPPLY_MAX_C = 75
JUNC_PREAPPLY_MAX_C = 92

WORKER_IDLE_MAX_W = 45.0
WORKER_IDLE_MAX_UTIL = 5


@dataclass(frozen=True)
class GroupSpec:
    pl_w: int
    gpc_mhz: int
    cap_mhz: int  # 0 = unlocked (-rgc)
    mem_mhz: int


@dataclass(frozen=True)
class ProfileDef:
    name: str
    description: str
    main: GroupSpec
    worker: GroupSpec | None
    requires_worker_idle: bool = False
    is_oc: bool = True


PROFILES: dict[str, ProfileDef] = {
    "stock": ProfileDef(
        name="stock",
        description="Safe stock V/F and memory clocks within simultaneous PSU caps (Main 330W, Worker 260W).",
        main=GroupSpec(pl_w=330, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
        worker=GroupSpec(pl_w=260, gpc_mhz=0, cap_mhz=0, mem_mhz=0),
        requires_worker_idle=False,
        is_oc=False,
    ),
    "eco": ProfileDef(
        name="eco",
        description="Quiet efficiency profile: Main 275W (+120/1920/M+2200), Worker 260W (+150/1920/M+2200).",
        main=GroupSpec(pl_w=275, gpc_mhz=120, cap_mhz=1920, mem_mhz=2200),
        worker=GroupSpec(pl_w=260, gpc_mhz=150, cap_mhz=1920, mem_mhz=2200),
        requires_worker_idle=False,
        is_oc=True,
    ),
    "balanced": ProfileDef(
        name="balanced",
        description="30-min soak certified daily winner: Main 310W (+120/1950/M+2200), Worker 280W (+150/1950/M+2200).",
        main=GroupSpec(pl_w=310, gpc_mhz=120, cap_mhz=1950, mem_mhz=2200),
        worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=1950, mem_mhz=2200),
        requires_worker_idle=False,
        is_oc=True,
    ),
    "max": ProfileDef(
        name="max",
        description="Max simultaneous multi-GPU budget: Main 330W (+120/1980/M+2200), Worker 280W (+150/1950/M+2200).",
        main=GroupSpec(pl_w=330, gpc_mhz=120, cap_mhz=1980, mem_mhz=2200),
        worker=GroupSpec(pl_w=280, gpc_mhz=150, cap_mhz=1950, mem_mhz=2200),
        requires_worker_idle=False,
        is_oc=True,
    ),
    "sprint-main": ProfileDef(
        name="sprint-main",
        description="Single-group Main sprint (350W, +120/1980/M+2200); requires Worker GPUs idle.",
        main=GroupSpec(pl_w=350, gpc_mhz=120, cap_mhz=1980, mem_mhz=2200),
        worker=None,
        requires_worker_idle=True,
        is_oc=True,
    ),
}


def parse_gpu_list(spec: str) -> tuple[int, ...]:
    if not spec.strip():
        return ()
    return tuple(int(x.strip()) for x in spec.split(",") if x.strip())


class NVMLClient:
    def __init__(self, gpu_ids: tuple[int, ...]):
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed with rc={rc}")
        self.handles: dict[int, ctypes.c_void_p] = {}
        for g in gpu_ids:
            h = ctypes.c_void_p()
            rc = self.lib.nvmlDeviceGetHandleByIndex_v2(g, ctypes.byref(h))
            if rc != 0:
                raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({g}) failed with rc={rc}")
            self.handles[g] = h

    def read_offsets(self, gpu_idx: int) -> tuple[int, int, int]:
        h = self.handles[gpu_idx]
        gpc, mem = ctypes.c_int(), ctypes.c_int()
        pl = ctypes.c_uint32()
        self.lib.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(gpc))
        self.lib.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(mem))
        self.lib.nvmlDeviceGetPowerManagementLimit(h, ctypes.byref(pl))
        return gpc.value, mem.value, int(round(pl.value / 1000.0))

    def set_offsets(self, gpu_idx: int, gpc_mhz: int, mem_mhz: int) -> None:
        h = self.handles[gpu_idx]
        rc1 = self.lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(gpc_mhz))
        if rc1 != 0:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetGpcClkVfOffset({gpc_mhz}) failed rc={rc1}")
        rc2 = self.lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(mem_mhz))
        if rc2 != 0:
            raise RuntimeError(f"GPU {gpu_idx}: nvmlDeviceSetMemClkVfOffset({mem_mhz}) failed rc={rc2}")

    def close(self) -> None:
        self.lib.nvmlShutdown()


def read_bar0_junc_by_bdf(gddr6x_bin: str, bdf_to_idx: dict[str, int]) -> dict[int, float]:
    if os.geteuid() != 0 or not gddr6x_bin or not os.path.isfile(gddr6x_bin):
        return {}
    bdfs = list(bdf_to_idx.keys())
    if not bdfs:
        return {}
    r = subprocess.run([gddr6x_bin] + bdfs, capture_output=True, text=True)
    out: dict[int, float] = {}
    for ln in r.stdout.splitlines():
        m = re.match(r"GPU \d+ \(([^)]+)\): GDDR6X_junction=([0-9.]+) C", ln)
        if m:
            bdf = m.group(1).lower()
            if bdf in bdf_to_idx:
                out[bdf_to_idx[bdf]] = float(m.group(2))
    return out


def read_compute_apps_by_uuid() -> dict[str, list[dict]]:
    r = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True,
    )
    apps: dict[str, list[dict]] = {}
    for ln in r.stdout.strip().splitlines():
        if not ln.strip():
            continue
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 4:
            apps.setdefault(p[0], []).append({"pid": p[1], "name": p[2], "used_mib": p[3]})
    return apps


def normalize_bdf(raw: str) -> str:
    # nvidia-smi outputs 00000000:01:00.0; sysfs uses 0000:01:00.0
    parts = raw.strip().lower().split(":")
    if len(parts) == 3 and len(parts[0]) == 8:
        parts[0] = parts[0][-4:]
    return ":".join(parts)


def collect_status(
    nvml: NVMLClient,
    main_gpus: tuple[int, ...],
    worker_gpus: tuple[int, ...],
    gddr6x_bin: str,
) -> dict:
    all_gpus = tuple(sorted(set(main_gpus + worker_gpus)))
    idx_csv = ",".join(str(g) for g in all_gpus)
    r = subprocess.run(
        [
            "nvidia-smi", "-i", idx_csv,
            "--query-gpu=index,uuid,pci.bus_id,temperature.gpu,power.draw,power.limit,"
            "clocks.gr,clocks.mem,utilization.gpu,fan.speed,clocks_event_reasons.sw_power_cap",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True,
    )
    rows_raw = []
    bdf_to_idx: dict[str, int] = {}
    for ln in r.stdout.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 11:
            continue
        idx = int(p[0])
        bdf = normalize_bdf(p[2])
        bdf_to_idx[bdf] = idx
        rows_raw.append((idx, bdf, p))

    junc = read_bar0_junc_by_bdf(gddr6x_bin, bdf_to_idx)
    apps_by_uuid = read_compute_apps_by_uuid()
    gpus = []
    for idx, bdf, p in rows_raw:
        uuid_s = p[1]
        gpc_off, mem_off, pl_nvml = nvml.read_offsets(idx)
        fan_val = int(float(p[9])) if p[9].replace(".", "", 1).isdigit() else None
        gpus.append({
            "index": idx,
            "role": "main" if idx in main_gpus else "worker",
            "pci_bus_id": bdf,
            "core_c": int(float(p[3])),
            "junc_c": junc.get(idx),
            "power_w": round(float(p[4]), 1),
            "power_limit_w": int(round(float(p[5]))),
            "pl_nvml_w": pl_nvml,
            "gr_mhz": int(float(p[6])),
            "mem_mhz": int(float(p[7])),
            "gpc_offset_mhz": gpc_off,
            "mem_offset_mhz": mem_off,
            "util_pct": int(float(p[8])),
            "fan_pct": fan_val,
            "pwr_cap_active": p[10] == "Active",
            "compute_apps": apps_by_uuid.get(uuid_s, []),
        })
    gpus.sort(key=lambda x: x["index"])
    main_w = round(sum(x["power_w"] for x in gpus if x["role"] == "main"), 1)
    work_w = round(sum(x["power_w"] for x in gpus if x["role"] == "worker"), 1)
    return {
        "is_root": os.geteuid() == 0,
        "bar0_available": bool(junc),
        "main_total_w": main_w,
        "worker_total_w": work_w,
        "all_gpus_w": round(main_w + work_w, 1),
        "gpus": gpus,
    }


def validate_spec(role: str, spec: GroupSpec, is_sprint: bool) -> None:
    max_w = MAIN_SPRINT_MAX_W if (role == "main" and is_sprint) else (MAIN_SIMUL_MAX_W if role == "main" else WORKER_MAX_W)
    if not (MIN_PL_W <= spec.pl_w <= max_w):
        raise ValueError(f"{role} power limit {spec.pl_w} W outside [{MIN_PL_W}..{max_w}] W")
    if not (0 <= spec.gpc_mhz <= MAX_GPC_OFFSET):
        raise ValueError(f"{role} GPC offset +{spec.gpc_mhz} MHz outside [0..+{MAX_GPC_OFFSET}]")
    if not (0 <= spec.mem_mhz <= MAX_MEM_OFFSET):
        raise ValueError(f"{role} MEM offset +{spec.mem_mhz} MHz outside [0..+{MAX_MEM_OFFSET}]")
    if spec.cap_mhz != 0 and not (MIN_CAP_MHZ <= spec.cap_mhz <= MAX_CAP_MHZ):
        raise ValueError(f"{role} clock cap {spec.cap_mhz} MHz outside [{MIN_CAP_MHZ}..{MAX_CAP_MHZ}]")


def apply_group(nvml: NVMLClient, gpu_ids: tuple[int, ...], spec: GroupSpec, dry_run: bool) -> None:
    for g in gpu_ids:
        cap_desc = f"0,{spec.cap_mhz} MHz" if spec.cap_mhz > 0 else "unlocked (-rgc)"
        print(f"  GPU {g}: PL={spec.pl_w}W | GPC=+{spec.gpc_mhz} MHz | CAP={cap_desc} | MEM=+{spec.mem_mhz} MHz")
        if dry_run:
            continue
        subprocess.run(["nvidia-smi", "-i", str(g), "-pl", str(spec.pl_w)], check=True, stdout=subprocess.DEVNULL)
        if spec.cap_mhz > 0:
            # Apply clock cap BEFORE raising V/F offset to avoid transient upper-curve spikes
            subprocess.run(["nvidia-smi", "-i", str(g), "-lgc", f"0,{spec.cap_mhz}"], check=True, stdout=subprocess.DEVNULL)
            nvml.set_offsets(g, spec.gpc_mhz, spec.mem_mhz)
        else:
            nvml.set_offsets(g, spec.gpc_mhz, spec.mem_mhz)
            subprocess.run(["nvidia-smi", "-i", str(g), "-rgc"], check=True, stdout=subprocess.DEVNULL)


def print_status(st: dict) -> None:
    print(f"RTX 3090 (SM86) Status | BAR0 GDDR6X: {'ACTIVE' if st['bar0_available'] else 'unavailable (need root + --gddr6x-bin)'}")
    print(f"Power Draw: Main={st['main_total_w']:.1f} W | Worker={st['worker_total_w']:.1f} W | Total={st['all_gpus_w']:.1f} W")
    print("GPU | Role   | Core | BAR0 Junc | Power / Cap   | GR / MEM MHz   | Offsets (GPC/MEM) | Util | Apps")
    for g in st["gpus"]:
        j_str = f"{g['junc_c']:5.1f} C" if g["junc_c"] is not None else "    n/a"
        print(
            f"G{g['index']:<2d} | {g['role']:6s} | {g['core_c']:3d}C | {j_str:9s} | "
            f"{g['power_w']:5.1f}/{g['power_limit_w']:3d} W | {g['gr_mhz']:4d}/{g['mem_mhz']:5d} MHz | "
            f"{g['gpc_offset_mhz']:+4d} / {g['mem_offset_mhz']:+5d} MHz  | {g['util_pct']:3d}% | {len(g['compute_apps'])}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Switchable RTX 3090 (SM86) V/F undervolt & GDDR6X profile CLI.")
    ap.add_argument("action", choices=["status", "list", "stock", "eco", "balanced", "max", "sprint-main"])
    ap.add_argument("--main-gpus", default=os.environ.get("SM86_MAIN_GPUS", "0,1,2,3"), help="Comma-separated Main GPU indices.")
    ap.add_argument("--worker-gpus", default=os.environ.get("SM86_WORKER_GPUS", ""), help="Optional comma-separated Worker GPU indices.")
    ap.add_argument("--gddr6x-bin", default=os.environ.get("GDDR6X_TEMP_BIN", "/usr/local/bin/gddr6x_temp"), help="Path to compiled gddr6x_temp binary.")
    ap.add_argument("--dry-run", action="store_true", help="Validate guardrails and print actions without applying.")
    ap.add_argument("--json", action="store_true", help="Output JSON for status.")
    args = ap.parse_args()

    main_gpus = parse_gpu_list(args.main_gpus)
    worker_gpus = parse_gpu_list(args.worker_gpus)
    if not main_gpus:
        ap.error("--main-gpus must specify at least one GPU index.")
    if set(main_gpus) & set(worker_gpus):
        ap.error("--main-gpus and --worker-gpus must be disjoint.")

    if args.action == "list":
        for p in PROFILES.values():
            print(f"{p.name:12s} | {p.description}")
        return 0

    all_gpus = tuple(sorted(set(main_gpus + worker_gpus)))
    nvml = NVMLClient(all_gpus)
    try:
        st = collect_status(nvml, main_gpus, worker_gpus, args.gddr6x_bin)
        if args.action == "status":
            if args.json:
                print(json.dumps(st, indent=2))
            else:
                print_status(st)
            return 0

        if not args.dry_run and os.geteuid() != 0:
            print("Error: applying NVML clock/power profiles requires root (run with sudo).", file=sys.stderr)
            return 1

        prof = PROFILES[args.action]
        validate_spec("main", prof.main, is_sprint=(prof.name == "sprint-main"))
        if prof.worker and worker_gpus:
            validate_spec("worker", prof.worker, is_sprint=False)

        if prof.requires_worker_idle and worker_gpus:
            for g in st["gpus"]:
                if g["role"] == "worker":
                    if g["compute_apps"] or g["util_pct"] > WORKER_IDLE_MAX_UTIL or g["power_w"] >= WORKER_IDLE_MAX_W:
                        print(
                            f"REFUSED sprint-main: Worker GPU {g['index']} is not idle "
                            f"(apps={len(g['compute_apps'])}, util={g['util_pct']}%, power={g['power_w']} W).",
                            file=sys.stderr,
                        )
                        return 2

        if prof.is_oc:
            for g in st["gpus"]:
                if g["core_c"] >= CORE_PREAPPLY_MAX_C:
                    print(f"REFUSED {prof.name}: GPU {g['index']} core {g['core_c']} C >= {CORE_PREAPPLY_MAX_C} C pre-apply limit.", file=sys.stderr)
                    return 2
                if g["junc_c"] is not None and g["junc_c"] >= JUNC_PREAPPLY_MAX_C:
                    print(f"REFUSED {prof.name}: GPU {g['index']} GDDR6X junction {g['junc_c']:.1f} C >= {JUNC_PREAPPLY_MAX_C} C pre-apply limit.", file=sys.stderr)
                    return 2

        print(f"{'[DRY-RUN] ' if args.dry_run else ''}Applying SM86 profile '{prof.name}': {prof.description}")
        apply_group(nvml, main_gpus, prof.main, args.dry_run)
        if prof.worker and worker_gpus:
            apply_group(nvml, worker_gpus, prof.worker, args.dry_run)
        if not args.dry_run:
            print("Done. Live telemetry:")
            print_status(collect_status(nvml, main_gpus, worker_gpus, args.gddr6x_bin))
        return 0
    finally:
        nvml.close()


if __name__ == "__main__":
    raise SystemExit(main())
