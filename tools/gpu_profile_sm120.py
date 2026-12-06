#!/usr/bin/env python3
"""Switchable RTX 5090 (SM120 Blackwell) power, undervolt, and GDDR7 profile CLI.

Safety guarantees enforced in code:
  - Strictly enforces power limit <= 575 W (valid range 400..575 W).
  - Enforces the Blackwell SM120 two-regime upper-V/F cliff guard:
      * gpc <= +350 MHz ONLY when max_clk > 0 and max_clk <= 3050 MHz
      * gpc <= +300 MHz whenever max_clk == 0 (unlocked) or max_clk > 3050 MHz
  - Uses safe transition ordering so gpc > +300 MHz is never active while clocks are unlocked.

Usage:
  python3 tools/gpu_profile_sm120.py status
  sudo python3 tools/gpu_profile_sm120.py eff
  sudo python3 tools/gpu_profile_sm120.py max --mem 5500
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys

DEFAULT_SAFE_MEM = 5500
MIN_SAFE_POWER_W = 400
MAX_SAFE_POWER_W = 575
MAX_SAFE_GPC_CAPPED = 350
MAX_SAFE_GPC_UNLOCKED = 300
UPPER_VF_CAP_MHZ = 3050
MAX_SAFE_MEM_OFFSET = 6000

# profile -> (power_limit_w, gpc_offset_mhz, max_clk_mhz, uses_safe_mem, description)
PROFILES = {
    "eco":   (400, 350, 2850, True,  "Max efficiency (400W, +350 MHz, 2850 MHz cap | +14.5% c4 vs stock at -45W avg / -99W peak)"),
    "eff":   (450, 350, 3000, True,  "Daily sweet spot (450W, +350 MHz, 3000 MHz cap | ~99.2-99.5% of 575W c4 speed at -65 to -81W avg)"),
    "bal":   (500, 350, 3050, True,  "High-prefill capped (500W, +350 MHz, 3050 MHz cap | 98.5% max prefill at -78W peak)"),
    "max":   (575, 300, 0,    True,  "Max speed unlocked (575W, +300 MHz, unlocked, +5500 GDDR7 | zero ECC replay jitter)"),
    "stock": (575, 0,   0,    False, "Stock factory clocks at 575W cap (+0 MHz core, +0 mem)"),
}


class ClockOffsetV1(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint32),
        ("type", ctypes.c_uint32),
        ("pstate", ctypes.c_uint32),
        ("clockOffsetMHz", ctypes.c_int32),
        ("minClockOffsetMHz", ctypes.c_int32),
        ("maxClockOffsetMHz", ctypes.c_int32),
    ]


NVML_CLOCK_OFFSET_V1 = (1 << 24) | ctypes.sizeof(ClockOffsetV1)
NVML_CLOCK_GRAPHICS = 0
NVML_CLOCK_MEM = 2


def validate_guard(pl_w: int, gpc: int, max_clk: int, mem: int) -> None:
    if pl_w < MIN_SAFE_POWER_W or pl_w > MAX_SAFE_POWER_W:
        raise ValueError(f"Power limit {pl_w} W out of safe bounds [{MIN_SAFE_POWER_W}..{MAX_SAFE_POWER_W}]")
    if max_clk < 0:
        raise ValueError(f"max_clk {max_clk} MHz must be >= 0 (0 = unlocked)")
    if gpc < 0:
        raise ValueError(f"GPC offset {gpc} MHz must be >= 0")
    if 0 < max_clk <= UPPER_VF_CAP_MHZ:
        if gpc > MAX_SAFE_GPC_CAPPED:
            raise ValueError(f"GPC +{gpc} MHz exceeds capped safe ceiling (+{MAX_SAFE_GPC_CAPPED} MHz at <= {UPPER_VF_CAP_MHZ} MHz)")
    else:
        if gpc > MAX_SAFE_GPC_UNLOCKED:
            raise ValueError(
                f"Blackwell upper-V/F cliff guard: refusing gpc=+{gpc} MHz with max_clk={max_clk} MHz "
                f"(must be <= +{MAX_SAFE_GPC_UNLOCKED} MHz when unlocked or > {UPPER_VF_CAP_MHZ} MHz)"
            )
    if mem < 0 or mem > MAX_SAFE_MEM_OFFSET:
        raise ValueError(f"MEM offset +{mem} out of safe bounds [0..{MAX_SAFE_MEM_OFFSET}]")


class SM120NVML:
    def __init__(self, gpu_idx: int):
        self.gpu_idx = gpu_idx
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        rc = self.lib.nvmlInit_v2()
        if rc != 0:
            raise RuntimeError(f"nvmlInit_v2 failed (rc={rc})")
        self.h = ctypes.c_void_p()
        rc = self.lib.nvmlDeviceGetHandleByIndex_v2(gpu_idx, ctypes.byref(self.h))
        if rc != 0:
            self.lib.nvmlShutdown()
            raise RuntimeError(f"nvmlDeviceGetHandleByIndex_v2({gpu_idx}) failed (rc={rc})")

    def read_offsets_and_pl(self) -> dict:
        gpc, mem = ctypes.c_int(), ctypes.c_int()
        pl = ctypes.c_uint32()
        self.lib.nvmlDeviceGetGpcClkVfOffset(self.h, ctypes.byref(gpc))
        self.lib.nvmlDeviceGetMemClkVfOffset(self.h, ctypes.byref(mem))
        self.lib.nvmlDeviceGetPowerManagementLimit(self.h, ctypes.byref(pl))
        return {"gpc": gpc.value, "mem": mem.value, "pl_w": int(round(pl.value / 1000.0))}

    def _set_offsets(self, gpc: int, mem: int) -> None:
        for pstate in (0, 2):
            for ctype, val in ((NVML_CLOCK_GRAPHICS, gpc), (NVML_CLOCK_MEM, mem)):
                co = ClockOffsetV1()
                co.version = NVML_CLOCK_OFFSET_V1
                co.type = ctype
                co.pstate = pstate
                co.clockOffsetMHz = val
                rc = self.lib.nvmlDeviceSetClockOffsets(self.h, ctypes.byref(co))
                if rc != 0:
                    raise RuntimeError(f"nvmlDeviceSetClockOffsets(type={ctype}, pstate={pstate}, val={val}) rc={rc}")

    def apply(self, pl_w: int, gpc: int, max_clk: int, mem: int) -> None:
        validate_guard(pl_w, gpc, max_clk, mem)
        idx = str(self.gpu_idx)
        subprocess.run(["nvidia-smi", "-i", idx, "-pl", str(pl_w)], check=True, stdout=subprocess.DEVNULL)
        if 0 < max_clk <= UPPER_VF_CAP_MHZ:
            subprocess.run(["nvidia-smi", "-i", idx, "-lgc", f"0,{max_clk}"], check=True, stdout=subprocess.DEVNULL)
            self._set_offsets(gpc, mem)
        else:
            self._set_offsets(gpc, mem)
            if max_clk > 0:
                subprocess.run(["nvidia-smi", "-i", idx, "-lgc", f"0,{max_clk}"], check=True, stdout=subprocess.DEVNULL)
            else:
                subprocess.run(["nvidia-smi", "-i", idx, "-rgc"], check=True, stdout=subprocess.DEVNULL)

    def close(self) -> None:
        self.lib.nvmlShutdown()


def print_status(gpu_idx: int) -> None:
    r = subprocess.run(
        [
            "nvidia-smi", "-i", str(gpu_idx),
            "--query-gpu=name,temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,clocks.max.gr,pstate,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True, text=True, check=True,
    )
    p = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    nvml = SM120NVML(gpu_idx)
    try:
        st = nvml.read_offsets_and_pl()
    finally:
        nvml.close()
    print(f"GPU {gpu_idx}: {p[0]}")
    print(f"  Power:       {p[2]} W / {p[3]} W cap (NVML={st['pl_w']} W, ceiling <= {MAX_SAFE_POWER_W} W)")
    print(f"  Clocks:      GR={p[4]} MHz (max {p[6]} MHz) | MEM={p[5]} MHz | PState={p[7]}")
    print(f"  VF Offsets:  gpc={st['gpc']:+d} MHz | mem={st['mem']:+d}")
    print(f"  Temp / VRAM: {p[1]} C | {p[8]} / {p[9]} MiB")


def main() -> int:
    ap = argparse.ArgumentParser(description="Switchable RTX 5090 (SM120) V/F undervolt & GDDR7 profile CLI.")
    ap.add_argument("profile", choices=["eco", "eff", "bal", "max", "stock", "status", "list"])
    ap.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0).")
    ap.add_argument("--mem", type=int, default=None, help=f"Override GDDR7 memory offset [0..{MAX_SAFE_MEM_OFFSET}] (default: +{DEFAULT_SAFE_MEM}).")
    ap.add_argument("--dry-run", action="store_true", help="Validate guards and print target settings without applying.")
    args = ap.parse_args()

    if args.profile == "status":
        print_status(args.gpu)
        return 0
    if args.profile == "list":
        for name, (pw, g, mc, um, desc) in PROFILES.items():
            cap = f"{mc} MHz" if mc > 0 else "unlocked"
            m = f"+{DEFAULT_SAFE_MEM}" if um else "+0"
            print(f"  {name:6s} | {pw:3d} W | gpc=+{g:<3d} | clk={cap:8s} | mem={m:5s} | {desc}")
        return 0

    pl_w, gpc, max_clk, uses_mem, desc = PROFILES[args.profile]
    mem = 0 if not uses_mem else (args.mem if args.mem is not None else DEFAULT_SAFE_MEM)
    if args.profile == "stock" and args.mem not in (None, 0):
        ap.error("Profile 'stock' requires --mem 0.")

    validate_guard(pl_w, gpc, max_clk, mem)
    cap_txt = f"{max_clk} MHz" if max_clk > 0 else "unlocked"
    print(f"{'[DRY-RUN] ' if args.dry_run else ''}GPU {args.gpu} -> {args.profile}: {pl_w}W | gpc=+{gpc} MHz | cap={cap_txt} | mem=+{mem} ({desc})")
    if args.dry_run:
        return 0
    if os.geteuid() != 0:
        print("Error: applying NVML clock/power profiles requires root (run with sudo).", file=sys.stderr)
        return 1

    nvml = SM120NVML(args.gpu)
    try:
        nvml.apply(pl_w, gpc, max_clk, mem)
    finally:
        nvml.close()
    print_status(args.gpu)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
