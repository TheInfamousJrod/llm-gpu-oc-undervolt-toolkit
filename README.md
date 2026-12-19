# LLM GPU Overclocking, V/F Undervolting & Thermal Certification Toolkit

Production-tested Linux NVML profiles, read-only GA102 BAR0 GDDR6X junction telemetry, live sparse-MoE ECC-replay jitter gating, and 30-minute simultaneous thermal soak certification for **NVIDIA RTX 3090 (SM86 Ampere)** and **NVIDIA RTX 5090 (SM120 Blackwell)** local LLM workstations.

Every profile in this repository was certified with **zero kernel Xids** (`journalctl -k`), bit-exact numerical integrity (Mean NLL against a 6x unquantized BF16 reference), and real multi-model workloads (`vLLM`, `qwen4_fast`, `qwengine`, `Basalt`, `FlashRT`) across `1x RTX 5090` and `1x / 2x / 4x / 6x RTX 3090`, earning **100% `verifiedRun=true` `b=1` LocalMaxxing** speed submissions, KV-Cache sweeps, and Inference Matrices.

---

## Step 0 (RTX 3090 / SM86 Prerequisites): Tensor Core Unlock, ReBAR + BAR1-P2P, & CUDA P0

Before touching a single clock offset or power cap on consumer RTX 3090s:

1. **Apply [`Zagitta/gpu-unlock`](https://github.com/Zagitta/gpu-unlock):**
   NVIDIA artificially halves FP16/BF16 Tensor Core throughput (with FP32 accumulation) on consumer GeForce Ampere cards, capping an RTX 3090 at **71 TFLOPS** instead of its native **142 TFLOPS**. `Zagitta/gpu-unlock` lifts that cap cleanly without flashing your VBIOS, delivering roughly **2x higher compute ceiling** on long-context prefill and batched decoding. On Linux multi-GPU workstations, pair this with `iommu=pt pcie_aspm=off` in GRUB and the CPU `performance` governor to remove IOTLB DMA overhead and PCIe wake latency.

2. **32 GiB OEM ReBAR VBIOS + `595.112.07-p2p` BAR1 PCIe P2P + NVLink4 Coexistence:**
   Flashing exact Subsystem-ID-matching official OEM Resizable BAR VBIOSes (`32,768 MiB` BAR1 per RTX 3090 with `NVreg_EnableResizableBar=1`, Native UEFI, `Launch CSM=Disabled`, `Above 4G Decoding=Enabled`, `ACS=Disabled`) and building patched open kernel modules (`595.112.07` + NVLink+BAR1-P2P coexistence + WRX80 `CNS` unlock) produces **`72/72 OK`** across `nvidia-smi topo -p2p r` and `w` on a 9-GPU host (`30/30` directed 3090 pairs `cudaDeviceCanAccessPeer=1`, bit-exact checksum PASS, `0` Xids):
   - **NVLink4 pairs preserved:** **`52.5 GB/s`** unidirectional / **`96.7-96.8 GB/s`** bidirectional inside `(0<->5, 1<->6, 7<->8)`.
   - **Cross-root-complex BAR1 PCIe P2P:** **`26.2 GB/s`** unidirectional / **`39.6-46.6 GB/s`** bidirectional (`26.2 / 30.5-34.5 GB/s` same-RC `PHB`).
   - **Live PyTorch NCCL `all_reduce` (`NCCL_P2P_LEVEL=SYS`):** **`27.50 GB/s`** busbw on 4x 3090 (`32.18 us` @ 8 KB) and **`27.33 GB/s`** busbw on 6x 3090 (`39.65 us` @ 8 KB / `30.85 us` @ 64 KB).

3. **CUDA Force P2 -> P0 State (`CudaNoStablePerfLimit`, `"0x166c5e": 0`) & Critical P0 Offset Calibration:**
   Stock NVIDIA Linux drivers drop CUDA workloads from `P0` to `P2` on Ampere (`9,751 -> 9,501 MHz`, `-250 MHz` real / `-500 MT/s` effective) and from `P0` to `P1` on Blackwell (`14,001 -> 13,801 MHz`, `-200 MHz` real). Writing `/etc/nvidia/nvidia-application-profiles-rc` (and bind-mounting it read-only into Docker containers via `-v /etc/nvidia/nvidia-application-profiles-rc:/etc/nvidia/nvidia-application-profiles-rc:ro`) lifts the CUDA performance-state cap cleanly:
   ```json
   {
     "rules": [
       { "pattern": { "feature": "true", "matches": "" }, "profile": "NoStablePerfLimit" }
     ],
     "profiles": [
       { "name": "NoStablePerfLimit", "settings": [ { "key": "0x166c5e", "value": 0 } ] }
     ]
   }
   ```
   **Critical P0 GDDR6X Calibration Rule (Avoid GSP `Xid 119/120` Crashes):**
   Because P0 raises the Ampere GDDR6X base clock `+250 MHz` real (`+500 MT/s` effective) from `9,501` to `9,751 MHz`, **legacy P2 memory offsets must be reduced by `-500` when enabling P0**:
   - `P2 MEM=+2200` ran at `10,601 MHz`. Leaving `MEM=+2200` active under P0 drives GDDR6X to **`10,851 MHz`** (`+50 MHz` past the `10,801 MHz` ceiling) and trips GSP firmware timeouts (`Xid 119 / 120 / 154`) in `<30 s` on live multi-GPU load.
   - `P0 MEM=+2000` (`10,751 MHz`) passed 20 minutes of continuous 7-iteration benchmarks (`0` Xids), then tripped a single card's GSP (`Xid 120`, `GSP_RM_CONTROL 0x20808542` + `Xid 154`) at **`t=1,082 s` (`18m02s`)** during a simultaneous 6-GPU thermal soak right on a prefill power-cap transition while cool (`60 C` Core / `74 C` BAR0).
   - **`P0 MEM=+1700` (`10,601 MHz`)** matches the exact prior soak-certified GDDR6X frequency and passed a full **30-minute simultaneous dual-endpoint soak (`1,801.2 s`, `0` Xids, `0` thermal throttle)**.

---

## Five Counter-Intuitive Rules of LLM GPU Tuning

Gaming stress tests and dense GEMM benchmarks consistently lie about local LLM stability. Across both Ampere (SM86) and Blackwell (SM120), five empirical findings governed every safe profile in this toolkit:

1. **Dense GEMM hides sparse-MoE V/F instability.**
   Heavy synthetic GEMMs hit the card's power limit early and throttle clocks down the V/F curve (e.g., `1,872-1,909 MHz` on RTX 3090). Sparse MoE LLM decode draws much less power (`~240-260 W/card` on 3090, `~350-450 W` on 5090), allowing GPU Boost to climb straight to the top of the V/F curve where aggressive undervolts crash immediately:
   - On **RTX 5090 (SM120)**, `+350 MHz` to `+450 MHz` V/F offset is bit-exact when clock-capped `<= 3,050 MHz` (saving ~`58 W` at constant clock), whereas `+375 MHz` unlocked past `3,050 MHz` trips Blackwell's PMU halt (`Xid 62`). Splitting profiles into **`+350 MHz` capped `<= 3,050 MHz`** (`eco`/`eff`/`bal`) vs **`+300 MHz` unlocked** (`max`) completely eliminates the cliff.
   - On **RTX 3090 (SM86)**, `+180 MHz` passed synthetic GEMM cleanly while sparse MoE vLLM boosted to `2,040 MHz` and hung multi-GPU IPC collectives. Enforcing hard upper caps (`<= 1,950-1,980 MHz` on Main, **`1,830 MHz`** on `280 W` Worker cards) and stepping back to `+120 MHz` (quad) / `+150 MHz` (pair) eliminates upper-curve hangs and cuts power-cap thrashing (`SW_PWR_CAP` `100% -> 32-35%`).

2. **Synthetic memory bandwidth sweeps miss silent GDDR6X/GDDR7 ECC retries.**
   Modern GDDR6X (EDC) and GDDR7 (on-die ECC) silently retry marginal memory transactions instead of crashing CUDA. On water-cooled RTX 5090, 512 MB sequential copy scaled monotonically all the way to NVML max **`+6000` (`1,838.4 GB/s`, `+20.4%`, `0.15%` IQR)**. Yet under live 256-expert sparse MoE decode (`8x384` greedy), **`+5500`** (`190.12 steps/s`, `5.26 ms/step`, `1.00%` spread, **`0.9740` NLL**) strictly beat **`+5750`** (`189.13 steps/s`, `1.52%` spread, `0.9853` NLL) because random expert fetches triggered subtle ECC retries at `+5750`. Always certify VRAM OC with [`tools/live_moe_jitter_gate.py`](./tools/live_moe_jitter_gate.py) plus an NLL check.

3. **Short benchmarks miss warm-die Vmin droop and delayed GSP MCLK cliffs.**
   Silicon requires slightly higher voltage once die temperatures rise from cold (`40-50 C`) to steady-state heat soak (`60-75 C`), and marginal GDDR6X P0 offsets can survive 20 minutes of discrete benchmarks before failing under sustained simultaneous bursts:
   - `Main GPC=+180 MHz @ 1,980 MHz` passed every 2-minute benchmark, then hung at `t=390 s` during a simultaneous 6-GPU soak. Stepping back to `+120 MHz` cured it completely.
   - `P0 MEM=+2000` (`10,751 MHz`) passed 20 minutes of 7-iteration benchmarks with `0` Xids, then threw `Xid 120` at `t=1,082 s` (`18m02s`) of simultaneous soak. Stepping back `-300` to **`P0 MEM=+1700` (`10,601 MHz`)** passed the full 30-minute soak (`1,801.2 s`, `0` Xids, `1,203/1,203` requests).

4. **Clamping a power-limited GPU's SM ceiling cuts heat and jitter without hurting real throughput.**
   At `280 W` with a `1,950 MHz` ceiling, dual-GPU Worker cards sat in `SW_PWR_CAP` throttling `97-100%` of the time with `+/-60-68 MHz` clock jitter. Clamping the Worker pair to **`1,830 MHz`** (`--worker-cap 1830`) cut `SW_PWR_CAP` from `100% -> 32-35%`, halved SM clock jitter, trimmed **`14 W`** steady-state (`22 W` at `1,800 MHz`), improved `C4` TTFT by `~30 ms`, and dropped the hottest card's 30-minute soak peak from `71 C Core / 92.0 C BAR0` down to **`64 C Core / 84 C BAR0`** while completing more requests (`545` vs `532`).

5. **Standard `nvidia-smi` is blind to RTX 3090 backside GDDR6X junction temperatures.**
   Micron GDDR6X modules on RTX 3090 cards run **11 to 21 C hotter** than the GPU core and begin thermal throttling at `110 C`. [`tools/gddr6x_temp.c`](./tools/gddr6x_temp.c) performs a read-only (`O_RDONLY`, `PROT_READ`, zero writes) BAR0 MMIO read of GA102 register `0x0000E2A8` directly via `/sys/bus/pci/devices/<bdf>/resource0`. It works natively on modern Linux kernels (`6.12+`, `7.0+`) with `sudo` and requires **no kernel patches and no `iomem=relaxed`**.

---

## Certified Profiles & Real LLM Benchmarks

### 1. SM120 Blackwell (`1x` Water-Cooled RTX 5090, `<= 575 W`)

Water-cooled RTX 5090 stays `<= 42 C` core under full `575 W` sustained LLM load (`max --mem 5500` is the active daily peak baseline; `450 W eff` remains the quiet efficiency option). Measured on `RadixArk/Qwen4-35B-A3B-NVFP4` (Marlin W4A16 + `DFlash2 k=7` + `1M` NVFP4 QSA KV + Vision ON, `0` Xids):

| Profile (`gpu_profile_sm120.py`) | PL / GPC / Cap / MEM | Avg `ms/step` | `c=4` Agg (`tok/s`) | `c=4` Avg / Pk W | Efficiency (`tok/s per 100 W`) | `10K` Prefill | Peak Temp | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `stock` | `575W / +0 / unl / +0` | `5.71` | `738.6` | `417 / 511 W` | `177.2` | `23,657` | `39 C` | Factory baseline |
| `eco` | `400W / +350 / 2850 / +5500` | `5.41` | `845.4 (+14.5%)` | `372 / 412 W` | **`227.2 (+28.2%)`** | `23,465` | **`34 C`** | Beats stock by `+14.5%` at `-99 W` peak |
| `eff` (Efficiency Option) | `450W / +350 / 3000 / +5500` | `5.36` | `867.3 (99.2% max)` | **`395 / 457 W`** | **`219.8 (+24.0%)`** | `24,426` | `36 C` | `99.5%` of `575W` LMX `R4` (`1,327.7` @ `-65 W`, `327.3/100W`) |
| `bal` | `500W / +350 / 3050 / +5500` | `5.32` | `841.5` | `414 / 475 W` | `203.1` | `24,782` | `35 C` | `98.5%` of max prefill at `-78 W` peak |
| **`max --mem 5500` (Daily Peak)** | **`575W / +300 / unl / +5500`** | **`5.25`** | **`874.7` (local C4: `1,420.1`)** | `476 / 553 W` | `184.0` | **`25,154`** | `<= 42 C` | **Basalt `936.6 R1 / 840.8 C1`, FlashRT `683.8 C1 / 608.1 R1`, `0` Xids** |

- **SM120 `P1 -> P0` `CudaNoStablePerfLimit` Discovery:** Stock Linux driver `595.99.02` drops CUDA from `P0` (`14,001 + offset`) to `P1` (`13,801 + offset`, `-200 MHz` real / `-400 MT/s` effective). At `MEM=+5500`, stock runs `P1 (16,551 MHz, 1,814.84 GB/s, 0.34% spread)`, while isolated `CudaNoStablePerfLimit` (`"0x166c5e": 0`) locks `P0 (16,751 MHz)` and lifts sustained 1 GB D2D bandwidth to **`1,833.90 GB/s` (`+19.06 GB/s` / `+1.05%`, `0.25%` spread, `+3.0 W`, `0` Xids)**. If deploying `P0` persistently on SM120, re-verify live sparse-MoE decode across `P0 +5100/+5300/+5500` because `P0 +5500` clocks `+75 MHz` real above `P1 +5750`.
- **Dec 12 SM120 Campaign (`max --mem 5500`, `<= 42 C` water-cooled, `0` hardware/OC Xids, 12 new `APPROVED` `verifiedRun=True` LMX runs):** `Basalt v0.7.3+sm120-opt` + `dari-ai` Qwen4 **`936.6 R1`** (`36 C / 480.4 W`, `1M` decode fixed `123.4 -> 416.9 tok/s` with 3/3 NIAH PASS @ `979.7K`, `1,736.8 C4`, `2,559.2 R8`), Sharp-Q `dt=0.25` **`840.8 C1`**, Two-Stage SpecInfer `basalt-ddtree-s2` **`833.9 C1 / 918.0 R1`**, `Basalt+rh3l` Official Inkling `1M` **`556.7 R1`** & Prime `1M` **`1,177.1 C4`**, `FlashRT` FP8 (`8K` `c=1`) Official **`608.1 R1 / 614.2 C1`** & Prime **`683.8 C1 / 468.0 R1`** (plus native BF16 **`564.8 R1 / 630.8 C1`**), and `vLLM Wave 2` Official `308K` BF16-KV **`441.0 C1`**.

**RTX 5060 Ti 16 GB (SM120 Blackwell, GDDR7, `<= 180 W`) Certified OC & Telemetry Note (Dec 18, 2026):**
- On a dual RTX 5060 Ti 16 GB pair running the full Dec 18 `Muse-Glimmer-1.5-30B` campaign (`vLLM` `Marlin` W4A16, `SGLang`, `llama.cpp` `Q4_K`/`Q6_K`/`Q8_0`/`NVFP4`), Card A (MSI) held **`+375 GPC / +5750 MEM`** (`16,876 MHz` live P0 GDDR7 via `CudaNoStablePerfLimit`) at `180 W` while Card B (Gigabyte) ran stock **`0 / 0`** (`14,001 MHz` live P0 GDDR7) reflecting card-to-card silicon bin variance.
- Peak thermals stayed `<= 61 C` Core / `<= 62 C` GDDR7 VRAM junction (monitored read-only in user mode via [`rigtop`](https://github.com/TheInfamousJrod/rigtop) NvAPI `MemoryChannels`) with **`0` kernel Xids** across 14 verified `APPROVED` LocalMaxxing runs (`195.7 R1 / 141.9 C1` @ `244.3 W` = `80.1 R1 tok/s per 100 W`, `181.4 R1 / 141.9 C1` `1M` INT8 KV @ `240.8 W`, and `54.9 R1 / 44.3 C1` `1x` @ `88.5 W`).

### 2. SM86 Ampere (`6x` RTX 3090: `4x` Main + `2x` Worker, `Zagitta/gpu-unlock` + ReBAR + BAR1-P2P + CUDA P0)

All 6 cards scaled linearly with zero EDC replays (`0.14-0.20%` IQR) through `10,801 MHz` synthetic (`956-958 GB/s`, `+13.9%` vs stock `840.8 GB/s`), backed off to **`10,601 MHz` (`P0 --mem 1700`, `938-940 GB/s`, `+11.8%`)** for 24/7 GSP-clean stability (legacy P2 hosts without `CudaNoStablePerfLimit` pass `--mem 2200` for the same `10,601 MHz`):

| Profile (`gpu_profile_sm86.py`) | Main `4x` (`PL / GPC / Cap / P0 MEM`) | Worker `2x` (`PL / GPC / Cap / P0 MEM`) | 6-GPU PSU Cap | Best Use |
|---|---|---|---|---|
| `stock` | `330W / +0 / unl / +0` (`9,751 MHz`) | `260W / +0 / unl / +0` (`9,751 MHz`) | `1,840 W` | Stock P0 baseline |
| `eco` | `275W / +120 / 1920 / +1700` | `260W / +150 / 1830 / +1700` | `1,620 W` | Quietest simultaneous 6-GPU (`-220 W` cap) |
| **`balanced` (30m P0 Soak Certified)** | **`310W / +120 / 1950 / +1700`** | **`280W / +150 / 1830 / +1700`** | **`1,800 W`** | Daily 24/7 multi-endpoint production (`P0 10,601 MHz`) |
| `max` | `330W / +120 / 1980 / +1700` | `280W / +150 / 1830 / +1700` | `1,880 W` | Maximum simultaneous prefill headroom |
| `sprint-main` | `350W / +120 / 1980 / +1700` | Refused unless idle | `1,400 W` + idle | Single-quad isolated sprints |

**Certified 2026-12-13 30-Minute Simultaneous Dual-Endpoint Thermal Soak (`balanced --mem 1700 --worker-cap 1830`, `P0 10,601 MHz` inside Docker + `32 GiB` ReBAR + `595.112.07-p2p` + `NCCL_P2P_LEVEL=SYS`):**
- **Duration & Integrity:** `1,801.2 s`, **`0` kernel Xids**, **`0` thermal throttle samples** across all 6 GPUs.
- **Combined 6-GPU Power:** `1,653.4 W` avg (`1,672.0 W` last-5m avg, `1,765.7 W` peak vs `1,800 W` cap).
- **Simultaneous Production Requests (`+2.3%` to `+2.4%` vs prior Dec 6 P2 soak):** Main `4x` TP4 **`658 ok / 0 err`** (up from `643 / 0`) + Worker `2x` TP2 **`545 ok / 0 err`** (up from `532 / 0`) = **`1,203 / 1,203` zero-error requests**.
- **Thermal Equilibrium (Core `47.3-63.9 C`, BAR0 GDDR6X `60-84 C`, max 10-minute drift `+0.53 C`):**

| GPU | Role | Start Core | Min 15-20 Core | Last-5m Core | Peak Core | 10m Drift | BAR0 Junc (5m / Peak) | Avg / Peak Power | Busy SM Avg (Min) | Therm Throttle |
|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|
| **G0** | `main (TP4)` | `26 C` | `47.1 C` | `47.3 C` | `49 C` | `+0.14 C` | `60 / 62 C` | `268 / 295 W` | `1948 (1845) MHz` | `0` |
| **G1** | `worker (TP2)` | `27 C` | `49.8 C` | `50.0 C` | `51 C` | `+0.13 C` | `61 / 62 C` | `277 / 281 W` | `1720 (1185) MHz` | `0` |
| **G5** | `main (TP4)` | `31 C` | `54.4 C` | `54.8 C` | `56 C` | `+0.40 C` | `74 / 74 C` | `273 / 304 W` | `1943 (1710) MHz` | `0` |
| **G6** | `worker (TP2)` | `31 C` | `63.4 C` | **`63.9 C`** | **`64 C`** | `+0.53 C` | **`84 / 84 C`** | `277 / 281 W` | `1687 (1155) MHz` | `0` |
| **G7** | `main (TP4)` | `33 C` | `58.5 C` | `58.9 C` | `60 C` | `+0.43 C` | `74 / 74 C` | `278 / 304 W` | `1945 (1710) MHz` | `0` |
| **G8** | `main (TP4)` | `32 C` | `48.1 C` | `48.3 C` | `50 C` | `+0.20 C` | `64 / 64 C` | `280 / 305 W` | `1944 (1710) MHz` | `0` |

*(Compared against the prior Dec 6 P2 soak without the Worker `1,830 MHz` clamp, hottest-card `G6` dropped **`-7 C` Core (`71 -> 64 C`)** and **`-8 C` BAR0 GDDR6X junction (`92.0 -> 84 C`, leaving `14 C` margin below the `98 C` abort ceiling)** while delivering higher total throughput across both endpoints.)*

**Verified Live vLLM Overclock & P0/BAR1-P2P Lifts (Zero Xids, Clean NLL, APPROVED LocalMaxxing):**
- `4x RTX 3090` `Qwen4-35B-A3B-NVFP4` (`1M` BF16 KV, `sprint-main`): `LMX R1` `367.5 -> 398.5 tok/s (+8.4%)`, `LMX C1` `439.8 -> 455.1 (+3.5%)`, `SPEED-Bench 1k c4` `706.4 -> 765.5 (+8.4%)`, step time `7.73 -> 7.35-7.40 ms` (`69 C` core / `84 C` BAR0 junc).
- `2x RTX 3090` `Qwen4-35B-A3B-NVFP4` (`512K` BF16 KV, `balanced`): `LMX R1` `370.0 -> 394.9 (+6.7%)`, `LMX C1` `411.0 -> 417.6`, `16k c1` `+6.0%` (`62 C` / `86 C` junc).
- `4x RTX 3090` `Qwen4-35B-A3B` **Unquantized BF16** (`64K` BF16 KV, `sprint-main`): `LMX R1` `288.1 -> 343.5 (+19.2%)`, `LMX C1` `288.3 -> 342.6 (+18.8%)`, `SPEED-Bench 16k c1` `+12.0%` (`67 C` / `82 C` junc). Dense unquantized weights are maximally memory-bandwidth bound, so `+11.8%` GDDR6X bandwidth + unlocked clocks deliver an outsized `+19%` gain.
- **Dec 11-13 Extended SM86 Campaign (`1x`, `2x`, `4x`, `6x` RTX 3090, `0` hardware/GSP Xids, 14 new `APPROVED` `verifiedRun=True` LMX runs on Dec 12-13):**
  - `1x RTX 3090`: `qwen4_fast v0.4.0` **`465.3 R1 / 433.3 C1`**, `qwengine` NVFP4 **`308.2 R1 / 318.1 C1`**, unified `vLLM dev840` Inkling Base `98K` (`108.6K` BF16 KV via `#69444`) **`305.9 R1 / 242.5 C1`**.
  - `2x RTX 3090`: unified `vLLM dev840` Inkling Base `512K` (`672.8K` BF16 KV) **`432.2 R1`** (`896.1` C4) & Prime `512K` **`274.3 R1`** (`457.7 C1`, `980.9` C4).
  - `4x RTX 3090`: Inkling Prime `1M` (`1.96M` BF16 KV) **`558.4 C1 (+20.0%) / 329.1 R1`** (`1,168.7` C4); Inkling Base `1M` **`467.6 R1`** (`490.2 R1` at `32K`); Official Qwen4 FP8 `1M` (`2.72M` NVFP4 KV via `#73459`) **`343.1 R1 / 347.2 C1`** (`839.1` C4) & `512K` BF16 KV **`360.3 R1 / 391.3 C1`**; Qwen4 Unquantized BF16 `512K` (`747.6K` NVFP4 KV) **`297.4 R1 / 299.1 C1`** (`645.1` C4).
  - `6x RTX 3090` (`balanced` `1,800 W` cap + 6x BAR1-P2P, **`66-74 C` BAR0 junc**): Qwen4 Unquantized BF16 `1M` (`Turbo v4` `TP=2 x PP=3` `MTP k=4`) **`216.4 R1 / 237.4 C1`** (`715.7` C4 at stock P0) and `6x` Inkling Prime (`DP=3 x TP=2`, `max-num-seqs=16`, `1.84M` total KV) **`2,053.7 tok/s` median (`2,212.5` peak) at `c=12`** (`68 C` BAR0).

*(Important note on RTX 3090 low-power floor: setting a 3090 down to `210 W` while keeping `+1700` P0 / `+2200` P2 memory OC starves the SM voltage rail down to ~`1,300 MHz`, cutting `c=4` throughput by `-22%` and worsening `tok/s per 100 W`. Keep RTX 3090 cards at `>= 260-275 W` when pairing with a `+1700` P0 / `+2200` P2 GDDR6X offset.)*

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
# RTX 3090 (SM86) multi-GPU (P0-certified 10,601 MHz + Worker 1,830 MHz clamp):
python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 balanced --mem 1700 --worker-cap 1830 --dry-run
sudo python3 tools/gpu_profile_sm86.py --main-gpus 0,1,2,3 --worker-gpus 4,5 balanced --mem 1700 --worker-cap 1830
# (Legacy P2 hosts without CudaNoStablePerfLimit can pass --mem 2200 to reach the same 10,601 MHz.)

# RTX 5090 (SM120) water-cooled daily peak (575 W, +300 unlocked, +5500 GDDR7) or 450 W eff option:
python3 tools/gpu_profile_sm120.py --gpu 0 max --mem 5500 --dry-run
sudo python3 tools/gpu_profile_sm120.py --gpu 0 max --mem 5500
# sudo python3 tools/gpu_profile_sm120.py --gpu 0 eff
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
- **Muse-Glimmer-1.5-30B SM86 & SM120 Tuning (`1x-6x RTX 3090` & `1x-2x RTX 5060 Ti 16 GB`):** [`TheInfamousJrod/muse-glimmer-1.5-30b-sm86-sm120-tuning`](https://github.com/TheInfamousJrod/muse-glimmer-1.5-30b-sm86-sm120-tuning)
- **Linux CPU, GPU, VRAM & RAM Terminal Monitor:** [`TheInfamousJrod/rigtop`](https://github.com/TheInfamousJrod/rigtop)
- **User-Space NVLink-Pair & Pure-PCIe vLLM Collectives:** [`TheInfamousJrod/vllm-nvlink-pair-comm`](https://github.com/TheInfamousJrod/vllm-nvlink-pair-comm)
- **End-to-End Speed, Long-Context Recall & Quality Suite:** [`TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests`](https://github.com/TheInfamousJrod/vllm-honest-bench-speed-and-quality-tests)

## License

Apache 2.0. Overclocking, undervolting, and reading hardware registers are performed strictly at your own risk.
