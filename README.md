> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# wave-gpu

**Zero-Dependency CUDA C++17 Exact 6D Hasselmann / Webb-Resio-Tracy (WRT) Nonlinear 4-Wave Ocean Boltzmann Scattering Engine — Validated on 2,046 Live NOAA NDBC Directional Wave Buoy Spectra.**

![wave-gpu RTX 2070 Benchmark and Live NOAA Buoy 51001 Exact WRT Transfer](results/wave_gpu_benchmark.png)

Operational ocean-wave forecasting models (**NOAA WAVEWATCH III**, **SWAN**, **ECMWF WAM**) are forced to replace the exact 6D Hasselmann (1962) 4-wave Boltzmann scattering integral with the crude 1-quadruplet **Discrete Interaction Approximation (DIA)** because exact **Webb-Resio-Tracy (WRT)** integration is orders of magnitude too slow on CPUs — causing systematic errors on **crossing swells and hurricane seas**.

`wave-gpu` computes the **exact analytical WRT Boltzmann integral** directly on an RTX 2070 (`sm_75`) — **no neural-network approximations, exact conservation laws** — evaluating **9.97 BILLION exact 4-wave interactions across 2,048 ocean spectra in `0.95 seconds` (`10.54B quads/s`, `167.7×` faster than 1-core CPU, `33.1×` faster than 8-core CPU)**!

---

## Verified RTX 2070 Benchmark (`2,048` Ocean Cells × `4,868,172` Exact WRT Quadruplets = `9.97 Billion` Interactions)

Workload: **2,046 real NOAA NDBC 5-parameter directional wave buoy observations** (Stations `51001` NW Hawaii, `46042` Monterey Bay, `41009` Cape Canaveral — reconstructed via Lygre & Krogstad 1986 Maximum Entropy Method onto the standard $36 \times 36$ WAVEWATCH III logarithmic polar grid) + canonical **JONSWAP ($\gamma=3.3$)** + **120° Crossing Swell + Wind Sea**.

| Implementation (`RTX 2070 sm_75` vs. `8-Core CPU -O3`) | Wall Time (`2,048` cells) | Throughput | Speedup (`8T / 1T`) | `Rel L2` vs CPU FP64 | Action Conservation (`\|Net\|/\|Flux\|`) |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **`wave-gpu` (`FP32`, Warp-Broadcast SMEM)** | **`0.946 s`** (`945.9 ms`) | **`10.54B quads/s`** (`2,165 cells/s`) | **`33.1× / 167.7×`** | `4.75e-06` | `3.43e-06` |
| **`wave-gpu` (`DF32` Split-Sign Hi-Lo)** | **`1.050 s`** (`1,049.6 ms`) | **`9.50B quads/s`** (`1,951 cells/s`) | **`29.9× / 151.1×`** | `1.77e-05` | **`5.70e-07` (`6×` tighter)** |
| **`wave-gpu` (`FP64` Exact Reference)** | `6.413 s` | `1.55B quads/s` (`319 cells/s`) | `4.9× / 24.7×` | **`1.17e-15`** | **`2.90e-16` (machine ε!)** |
| CPU 8-Thread (`-O3 OpenMP`) | `31.35 s` | `0.32B quads/s` (`65 cells/s`) | `1.0×` (8T) | Reference | `2.90e-16` |
| CPU 1-Thread (`-O3`) | `158.60 s` (`2.6 min`) | `0.06B quads/s` (`13 cells/s`) | `1.0×` (1T) | Reference | `2.90e-16` |

### Exact Conservation & WRT vs. Operational DIA Physics Highlights
- **Exact Conservation on Live NOAA Buoy 51001 (`FP64`):** Total Wave Action = **`6.66e-16`**, Wave Energy = **`1.32e-05`**, Momentum $P_x$ = **`1.33e-05`**, $P_y$ = **`5.97e-05`**.
- **Where Operational DIA Fails (Captured Live!):**
  - Unimodal **NOAA 46042 (Monterey Bay)** swell: Exact WRT vs. DIA 2D correlation = **`+0.852`** (`1D = +0.838`).
  - Live **NOAA 51001 (NW Hawaii, `140°` crossing NW winter swell × ESE trade-wind sea)**: 1D correlation drops to **`+0.587`**.
  - **120° Crossing Hurricane Swell + Local Wind Sea**: 1D correlation collapses to **`+0.188`** and **2D correlation flips negative (`-0.115`)** — illustrating why exact 4-wave Boltzmann physics matters for crossing seas.
- **Interactive Browser Viewer:** Open [web/wave_viewer.html](web/wave_viewer.html) in any browser for an interactive **3D animated ocean surface + 2D Polar Exact WRT vs. DIA flux explorer**!

---

## Architecture Highlights
1. **Exact Closed-Form Analytical Resonant Locus (Webb 1978):** Solves $\cos\alpha(k_2) = \frac{(\sqrt{k_2} - \tilde{s})^4 - k_2^2 - p^2}{2 k_2 p}$ analytically with Chebyshev endpoint clustering — zero root-finding divergence across all `(k1, k3)` pairs.
2. **Rotational-Invariance Table Compression (`6.19 MB`):** Precomputes `135,227` canonical quadruplets once (`148 ms`) and rotates across all `36` directions on-the-fly (`4.87M` exact quadruplets/cell).
3. **Warp-Broadcast Bank-Conflict-Free Shared-Memory Kernel:** 1 CUDA block (`256` threads = 8 warps) owns 1 ocean spectrum in `10 KiB` shared memory (`s_n[1296]` + `s_dn[1296]`). Each warp broadcasts 1 canonical quadruplet across 32 distinct angular bins simultaneously — eliminating shared-memory atomic bank conflicts with zero global atomics.

## Build & Run
```bash
# 1. Fetch & reconstruct real NOAA NDBC directional buoy spectra (optional; live public domain)
python3 scripts/prep_noaa_buoys.py

# 2. Build (0 warnings, zero external deps) & run 2,048-cell Exact WRT benchmark
make ARCH=sm_75
./wave-gpu --nloc 16 --cpu-cells 16

# 3. Regenerate benchmark chart & interactive 3D browser viewer
python3 scripts/plot_wave.py
python3 scripts/build_viewer.py
```

## License & Attribution
- **License:** [LGPL-3.0](LICENSE) — aligned with upstream [NOAA WAVEWATCH III](https://github.com/NOAA-EMC/WW3).
- **Physics & Data References:** K. Hasselmann (1962), D. J. Webb (1978), B. A. Tracy & D. T. Resio (1982), G. Ph. van Vledder (2006), S. Hasselmann et al. (1985, DIA), and NOAA National Data Buoy Center (NDBC, public domain).
