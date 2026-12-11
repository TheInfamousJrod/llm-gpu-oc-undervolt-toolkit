# LLM GPU Overclocking, V/F Undervolting & Thermal Certification Toolkit

Production-tested Linux NVML profiles, read-only GA102 BAR0 GDDR6X junction telemetry, live sparse-MoE ECC-replay jitter gating, and 30-minute simultaneous thermal soak certification for **NVIDIA RTX 3090 (SM86 Ampere)** and **NVIDIA RTX 5090 (SM120 Blackwell)** local LLM workstations.

Every profile in this repository was certified with **zero kernel Xids** (`journalctl -k`), bit-exact numerical integrity (Mean NLL against a 6x unquantized BF16 reference), and real multi-model workloads (`vLLM`, `qwen4_fast`, `qwengine`, `Basalt`) across `1x RTX 5090` and `1x / 2x / 4x / 6x RTX 3090`, earning **100% `verifiedRun=true` `b=1` LocalMaxxing** speed submissions, KV-Cache sweeps, and Inference Matrices.

---

## Step 0 (RTX 3090 / SM86 Prerequisite): Unlock Tensor Cores First

Before touching a single clock offset or power cap on consumer RTX 3090s, apply **[`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock)**.

NVIDIA artificially halves FP16/BF16 Tensor Core throughput (with FP32 accumulation) on consumer GeForce Ampere cards, capping an RTX 3090 at **71 TFLOPS** instead of its native **142 TFLOPS**. `Zagitta/gpu-unlock` lifts that cap cleanly without flashing your VBIOS, delivering roughly **2x higher compute ceiling** on long-context prefill and batched decoding. On Linux multi-GPU workstations, pair this with `iommu=pt pcie_aspm=off` in GRUB and the CPU `performance` governor to remove IOTLB DMA overhead and PCIe wake latency.

---

## Four Counter-Intuitive Rules of LLM GPU Tuning

Gaming stress tests and dense GEMM benchmarks consistently lie about local LLM stability. Across both Ampere (SM86) and Blackwell (SM120), four empirical findings governed every safe profile in this toolkit:

1. **Dense GEMM hides sparse-MoE V/F instability.**
   Heavy synthetic GEMMs hit the card's power limit early and throttle clocks down the V/F curve (e.g., `1,872-1,909 MHz` on RTX 3090). Sparse MoE LLM decode draws much less power (`~240-260 W/card` on 3090, `~350-450 W` on 5090), allowing GPU Boost to climb straight to the top of the V/F curve where aggressive undervolts crash immediately:
   - On **RTX 5090 (SM120)**, `+350 MHz` to `+450 MHz` V/F offset is bit-exact when clock-capped `<= 3,050 MHz` (saving ~`58 W` at constant clock), whereas `+375 MHz` unlocked past `3,050 MHz` trips Blackwell's PMU halt (`Xid 62`). Splitting profiles into **`+350 MHz` capped `<= 3,050 MHz`** (`eco`/`eff`/`bal`) vs **`+300 MHz` unlocked** (`max`) completely eliminates the cliff.
   - On **RTX 3090 (SM86)**, `+180 MHz` passed synthetic GEMM cleanly while sparse MoE vLLM boosted to `2,040 MHz` and hung multi-GPU IPC collectives. Enforcing hard upper caps (`<= 1,950-1,980 MHz`) and stepping back to `+120 MHz` (quad) / `+150 MHz` (pair) eliminates upper-curve hangs.

2. **Synthetic memory bandwidth sweeps miss silent GDDR6X/GDDR7 ECC retries.**
   Modern GDDR6X (EDC) and GDDR7 (on-die ECC) silently retry marginal memory transactions instead of crashing CUDA. On water-cooled RTX 5090, 512 MB sequential copy scaled monotonically all the way to NVML max **`+6000` (`1,838.4 GB/s`, `+20.4%`, `0.15%` IQR)**. Yet under live 256-expert sparse MoE decode (`8x384` greedy), **`+5500`** (`190.12 steps/s`, `5.26 ms/step`, `1.00%` spread, **`0.9740` NLL**) strictly beat **`+5750`** (`189.13 steps/s`, `1.52%` spread, `0.9853` NLL) because random expert fetches triggered subtle ECC retries at `+5750`. Always certify VRAM OC with [`tools/live_moe_jitter_gate.py`](./tools/live_moe_jitter_gate.py) plus an NLL check.

3. **Short benchmarks miss warm-die Vmin droop.**
   Silicon requires slightly higher voltage once die temperatures rise from cold (`40-50 C`) to steady-state heat soak (`65-75 C`). On a 6x RTX 3090 workstation, `Main GPC=+180 MHz @ 1,980 MHz` passed every 2-minute benchmark cleanly, then hung at `t=390s` (6.5 minutes) during a simultaneous 6-GPU thermal soak when combined chassis heat reached `65 C` core / `80 C` GDDR6X junction. Stepping back to **`+120 MHz`** while keeping **`MEM=+2200` (+11.8% bandwidth)** passed a full 30-minute simultaneous dual-endpoint soak (`1,800.5 s`, `0` Xids, `0` throttle, `1,175/1,175` requests succeeded).

4. **Standard `nvidia-smi` is blind to RTX 3090 backside GDDR6X junction temperatures.**
   Micron GDDR6X modules on RTX 3090 cards run **11 to 21 C hotter** than the GPU core and begin thermal throttling at `110 C`. [`tools/gddr6x_temp.c`](./tools/gddr6x_temp.c) performs a read-only (`O_RDONLY`, `PROT_READ`, zero writes) BAR0 MMIO read of GA102 register `0x0000E2A8` directly via `/sys/bus/pci/devices/<bdf>/resource0`. It works natively on modern Linux kernels (`6.12+`, `7.0+`) with `sudo` and requires **no kernel patches and no `iomem=relaxed`**.

---

## Certified Profiles & Real LLM Benchmarks

### 1. SM120 Blackwell (`1x` Water-Cooled RTX 5090, `<= 575 W`)

Measured on `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin W4A16 + `DFlash2 k=7` + `1M` NVFP4 QSA KV + Vision ON, `0` Xids):

| Profile (`gpu_profile_sm120.py`) | PL / GPC / Cap / MEM | Avg `ms/step` | `c=4` Agg (`tok/s`) | `c=4` Avg / Pk W | Efficiency (`tok/s per 100 W`) | `10K` Prefill | Peak Temp | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `stock` | `575W / +0 / unl / +0` | `5.71` | `738.6` | `417 / 511 W` | `177.2` | `23,657` | `39 C` | Factory baseline |
| `eco` | `400W / +350 / 2850 / +5500` | `5.41` | `845.4 (+14.5%)` | `372 / 412 W` | **`227.2 (+28.2%)`** | `23,465` | **`34 C`** | Beats stock by `+14.5%` at `-99 W` peak |
| **`eff` (Daily Winner)** | **`450W / +350 / 3000 / +5500`** | `5.36` | **`867.3` (99.2% max)** | **`395 / 457 W`** | **`219.8 (+24.0%)`** | `24,426` | `36 C` | `99.5%` of `575W` LMX `R4` (`1,327.7` @ `-65 W`, `327.3/100W`) |
| `bal` | `500W / +350 / 3050 / +5500` | `5.32` | `841.5` | `414 / 475 W` | `203.1` | `24,782` | `35 C` | `98.5%` of max prefill at `-78 W` peak |
| **`max` (Peak Winner)** | **`575W / +300 / unl / +5500`** | **`5.25`** | **`874.7` (local C4: `1,420.1`)** | `476 / 553 W` | `184.0` | **`25,154`** | `40 C` | **`639.4 R1`**, **`615.8 C1`**, `0.9740` NLL, `0` Xids |

*(Note: In live `SPEED-Bench 1k c4` and LocalMaxxing `R4` comparisons, `eff` delivered `1,327.7` vs `1,334` `R4` at `-65 W` and `973.3` vs `1,002` `SPEED-Bench c4` at `-79 W`.)*

### 2. SM86 Ampere (`6x` RTX 3090: `4x` Main + `2x` Worker, `Zagitta/gpu-unlock` Active)

All 6 cards scaled linearly with zero EDC replays (`0.14-0.20%` IQR) through `MEM=+2600` (`956-958 GB/s`, `+13.9%` vs stock `840.8 GB/s`), backed off `-400 MT/s` to **`MEM=+2200` (`938-940 GB/s`, `+11.8%`)** for 24/7 stability:

| Profile (`gpu_profile_sm86.py`) | Main `4x` (`PL / GPC / Cap / MEM`) | Worker `2x` (`PL / GPC / Cap / MEM`) | 6-GPU PSU Cap | Best Use |
|---|---|---|---|---|
| `stock` | `330W / +0 / unl / +0` | `260W / +0 / unl / +0` | `1,840 W` | Stock baseline |
| `eco` | `275W / +120 / 1920 / +2200` | `260W / +150 / 1920 / +2200` | `1,620 W` | Quietest simultaneous 6-GPU (`-220 W` cap) |
| **`balanced` (30m Soak Certified)** | **`310W / +120 / 1950 / +2200`** | **`280W / +150 / 1950 / +2200`** | **`1,800 W`** | Daily 24/7 multi-endpoint production |
| `max` | `330W / +120 / 1980 / +2200` | `280W / +150 / 1950 / +2200` | `1,880 W` | Maximum simultaneous prefill headroom |
| `sprint-main` | `350W / +120 / 1980 / +2200` | Refused unless idle | `1,400 W` + idle | Single-quad isolated sprints |

**30-Minute Simultaneous Dual-Endpoint Soak Proof (`balanced`, `1,800 W` cap):**
- Duration: `1,800.5 s` (`0` kernel Xids, `0` thermal throttle samples, `1,175 / 1,175` requests passed across both simultaneous endpoints).
- Combined 6-GPU power: `1,657.1 W` avg (`1,757.4 W` peak).
- Thermal equilibrium: Core `52.5-69.4 C` last-5m (`71 C` peak, max 10-minute drift `+0.10 C`), BAR0 GDDR6X junction `65.7-89.3 C` last-5m (`92.0 C` peak, well under the `98 C` abort and `110 C` throttle floor).

**Verified Live vLLM Overclock Lifts (Zero Xids, Clean NLL, APPROVED LocalMaxxing):**
- `4x RTX 3090` `Qwen4-35B-A3B-NVFP4` (`1M` BF16 KV, `sprint-main`): `LMX R1` `367.5 -> 398.5 tok/s (+8.4%)`, `LMX C1` `439.8 -> 455.1 (+3.5%)`, `SPEED-Bench 1k c4` `706.4 -> 765.5 (+8.4%)`, step time `7.73 -> 7.35-7.40 ms` (`69 C` core / `84 C` BAR0 junc).
- `2x RTX 3090` `Qwen4-35B-A3B-NVFP4` (`512K` BF16 KV, `balanced`): `LMX R1` `370.0 -> 394.9 (+6.7%)`, `LMX C1` `411.0 -> 417.6`, `16k c1` `+6.0%` (`62 C` / `86 C` junc).
- `4x RTX 3090` `Qwen4-35B-A3B` **Unquantized BF16** (`64K` BF16 KV, `sprint-main`): `LMX R1` `288.1 -> 343.5 (+19.2%)`, `LMX C1` `288.3 -> 342.6 (+18.8%)`, `SPEED-Bench 16k c1` `+12.0%` (`67 C` / `82 C` junc). Dense unquantized weights are maximally memory-bandwidth bound, so `+11.8%` GDDR6X bandwidth + unlocked clocks deliver an outsized `+19%` gain.
- **Dec 11 Extended OC-Certified Campaign (`1x`, `2x`, `4x` `sprint-main` & `6x` `balanced` `1,800 W`, `0` Xids):**
  - `1x RTX 3090` (`sprint-main`, `<= 71 C` core / `<= 78 C` BAR0 junc): `qwen4_fast v0.4.0` **`465.3 R1 / 433.3 C1`**, `qwengine` NVFP4 **`308.2 R1 / 318.1 C1`** + 1x KV sweep, `vLLM dev840_sm86` Inkling **`265.3 R1 / 247.4 C1`** + APPROVED Matrix.
  - `4x RTX 3090` (`sprint-main`, `<= 71 C` / `<= 78 C` BAR0): Official FP8 (`1207`) **`360.3 R1 (+10.1%) / 391.3 C1 (+7.9%)`**; Inkling `dev840_sm86` **`490.2 R1 (+10.8%)`** & Prime **`1,341.1`** local C4 (`+26.2%`).
  - `6x RTX 3090` (`balanced` `1,800 W` cap, **`66-74 C` BAR0 junc**, `0` Xids): Qwen4 Unquantized BF16 (`1207` MTP `k=3`) **`212.1 R1 / 230.3 C1 (+12.1%)`** (`602.6` local C4) and first-ever 6x Inkling (`DP=3 x TP=2`, 3x NVLink4 pairs) **`342.0 R1 / 362.7 C1`** + APPROVED Matrix.
  - `1x RTX 5090` (`max 575 W +300/+5500`, `29-38 C`, **`0` Xids**, restored to `450 W eff` daily afterward): powered **14 new APPROVED LocalMaxxing runs** (`Basalt v0.7.3` Qwen4 **`871.2 R1 / 797.9 C1`**, `41.9K` cold prefill; `vLLM Marlin` Qwen4 `OceanZ` **`637.2 C1`** + `15/15` Matrix `c8=1,319.7`; `Basalt` Inkling **`636.7 C1`** Official & **`453.9 R1`** Prime; first-ever `1x 5090` Prime `15/15` Matrix `c8=1,022.5`; plus `llama.cpp` `UD-Q4_K_XL` `272.8/291.1` at `357 W / 33 C` and `ExLlamaV3` `4.0bpw` `226.9/230.4` at `306 W / 32 C`).

*(Important note on RTX 3090 low-power floor: setting a 3090 down to `210 W` while keeping `+2200` memory OC starves the SM voltage rail down to ~`1,300 MHz`, cutting `c=4` throughput by `-22%` and worsening `tok/s per 100 W`. Keep RTX 3090 cards at `>= 260-275 W` when pairing with a `+2200` GDDR6X offset.)*

---

## Quickstart (5-Step Safe Certification Workflow)

### 1. Build the Read-Only BAR0 GDDR6X Junction Reader (RTX 3090 / GA102)
```bash
gcc -O2 -Wall -Wextra tools/gddr6x_temp.c -o gddr6x_temp
sudo install -m 0755 gddr6x_temp /usr/local/bin/gddr6x_temp
sudo /usr/local/bin/gddr6x_temp
```

### 2. Record Stock Deterministic Checksums & Bin Per-GPU Silicon
```bash
# Capture stock reference checksums first:
python3 tools/stress_worker.py --mode memory --duration 12 --out-json ref_mem.json
python3 tools/stress_worker.py --mode compute --duration 12 --out-json ref_compute.json

# After applying a candidate profile, verify bit-exact checksums + low IQR bandwidth spread:
python3 tools/stress_worker.py --mode memory --duration 15 --ref-json ref_mem.json
python3 tools/stress_worker.py --mode combined --duration 20
```

### 3. Apply a Switchable Profile (Always Dry-Run First)
```bash
# RTX 3090 (SM86) multi-GPU:
python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 balanced --dry-run
sudo python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 balanced

# RTX 5090 (SM120) daily efficiency sweet spot (450W, +350 MHz @ 3000 MHz cap, +5500 GDDR7):
python3 tools/gpu_profile_sm120.py --gpu 0 eff --dry-run
sudo python3 tools/gpu_profile_sm120.py --gpu 0 eff
```

### 4. Run the Live Sparse-MoE Jitter & Xid Gate Against Your vLLM Server
```bash
python3 tools/live_moe_jitter_gate.py \
  --url http://127.0.0.1:8000 \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --runs 8 --max-tokens 384 --max-spread-pct 1.25
```
If `spread_pct > 1.25%` or median `steps/s` drops when increasing memory offset, step back `-250` to `-500` on your memory offset (silent ECC/EDC replay zone).

### 5. Certify 24/7 Stability with a 30-Minute Simultaneous Thermal Soak
```bash
sudo python3 tools/thermal_soak_30m.py \
  --endpoint main=http://127.0.0.1:8004=my-main-model:2:5500 \
  --endpoint worker=http://127.0.0.1:8005=my-worker-model:2:4000 \
  --gpus 0,1,2,3,4,5 \
  --gddr6x-bin /usr/local/bin/gddr6x_temp \
  --duration 1800 --abort-core-c 80 --abort-junc-c 98
```
Only install [`systemd/gpu-vf-undervolt.service.example`](./systemd/gpu-vf-undervolt.service.example) for boot persistence **after** your rig passes a full 30-minute soak with `0` Xids, `0` thermal throttle, last-10-minute drift `< 1.0 C`, and BAR0 GDDR6X junction `<= 95 C`.

---

## Credits & Companion Repositories

- **RTX 3090 142 TFLOPS BF16 Tensor Core unlock:** Simon ([`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock))
- **Linux GA102 BAR0 `0x0000E2A8` GDDR6X MMIO telemetry lineage:** Ole Algoritme ([`olealgoritme/gddr6`](https://github.com/olealgoritme/gddr6))
- **Interactive Hardware x Model Benchmark Hub:** [GitHub Repo](https://github.com/TheInfamousJrod/local-llm-hardware-benchmarks) | [Live GitHub Pages](https://theinfamousjrod.github.io/local-llm-hardware-benchmarks/) | [Live HF Space](https://huggingface.co/spaces/ronburgundyswanson/local-llm-hardware-benchmarks) | [HF Dataset](https://huggingface.co/datasets/ronburgundyswanson/local-llm-hardware-benchmarks-data)
- **Hugging Face Mirror & Collection:** [`ronburgundyswanson/llm-gpu-oc-undervolt-toolkit`](https://huggingface.co/datasets/ronburgundyswanson/llm-gpu-oc-undervolt-toolkit) | [Full Toolkit Collection](https://huggingface.co/collections/ronburgundyswanson/local-llm-hardware-benchmarks-and-vllm-tuning-toolkits-6b1474aa4df96aab3c8ed7f6)
- **Qwen4-35B-A3B SM86 & SM120 vLLM Tuning Toolkit:** [`TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/qwen4-35b-a3b-sm86-sm120-tuning)
- **User-Space NVLink-Pair & Pure-PCIe vLLM Collectives:** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **End-to-End Speed, Long-Context Recall & Quality Suite:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)

## License

Apache 2.0. Overclocking, undervolting, and reading hardware registers are performed strictly at your own risk.
