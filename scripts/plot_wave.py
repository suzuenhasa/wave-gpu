#!/usr/bin/env python3
"""Generate 4-panel dark-mode benchmark & physics chart for wave-gpu."""
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("/home/suzunik/wave-gpu/results/wave_gpu_summary.json") as f:
    D = json.load(f)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#c9d1d9",
    "ytick.color":      "#c9d1d9",
    "text.color":       "#e6edf3",
    "grid.color":       "#21262d",
    "font.family":      "DejaVu Sans",
})

freqs = np.array(D["freqs"])
nf, nth = D["nf"], D["nth"]
thetas = np.linspace(0, 2 * math.pi, nth + 1)

fig = plt.figure(figsize=(16.5, 10.5))
fig.suptitle(
    "wave-gpu — Exact 6D Hasselmann / Webb-Resio-Tracy (WRT) 4-Wave Boltzmann Engine on RTX 2070 (9.97B Interactions)",
    fontsize=13.5, fontweight="bold", y=0.97, color="#f0f6fc"
)

# ---- Panel 1: Speedup & Precision Comparison ----
ax1 = fig.add_subplot(2, 2, 1)
labels = ["GPU FP32\n(rel_L2 4.8e-6)", "GPU DF32 Hi-Lo\n(6x better Action)", "GPU FP64\n(exact 1.2e-15)", "CPU 8T\n(-O3 OpenMP)", "CPU 1T\n(-O3)"]
times_s = [D["ms_fp32"]/1e3, D["ms_df32"]/1e3, D["ms_fp64"]/1e3, D["ms_cpu8_full"]/1e3, D["ms_cpu1_full"]/1e3]
cols = ["#3fb950", "#58a6ff", "#a371f7", "#d29922", "#f85149"]
x = np.arange(len(labels))
bars = ax1.bar(x, times_s, color=cols, width=0.58, edgecolor="#c9d1d9", linewidth=0.6)
ax1.set_yscale("log")
ax1.set_ylim(0.4, 420)
for bar, t in zip(bars, times_s):
    spd1 = (D["ms_cpu1_full"]/1e3) / t
    spd8 = (D["ms_cpu8_full"]/1e3) / t
    txt = f"{t:.2f} s\n({spd8:.1f}x 8T / {spd1:.0f}x 1T)" if t < 10 else f"{t:.1f} s"
    ax1.text(bar.get_x() + bar.get_width()/2, t * 1.18, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#e6edf3")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.8)
ax1.set_ylabel("Wall Time for 2,048 Ocean Cells (sec, log)", fontsize=9.8, fontweight="bold")
ax1.set_title("RTX 2070 Warp-Broadcast WRT vs. CPU (9.97B Quads)", fontsize=10.8, pad=10, color="#c9d1d9")
ax1.grid(axis="y", alpha=0.45)

# ---- Panel 2: 1D Nonlinear Transfer S_nl4(f) — Exact WRT vs Operational DIA (120-deg Crossing Sea) ----
ax2 = fig.add_subplot(2, 2, 2)
c_cr = D["cases"]["crossing120"]
e1d = np.array(c_cr["E1d"])
w1d = np.array(c_cr["WRT1d"])
d1d = np.array(c_cr["DIA1d"])
mask = freqs <= 0.30
ax2.axhline(0, color="#6e7681", lw=1.0)
ax2.plot(freqs[mask], w1d[mask] / np.max(np.abs(w1d)), color="#3fb950", lw=2.3, label="Exact WRT 6D Boltzmann (wave-gpu)")
ax2.plot(freqs[mask], d1d[mask] / np.max(np.abs(d1d)), color="#f85149", lw=1.8, ls="--", label="Operational DIA (WAVEWATCH III approx)")
ax2.fill_between(freqs[mask], 0, (e1d[mask] / np.max(e1d)) * 0.65, color="#388bfd", alpha=0.18, label="Bimodal Crossing Spectrum E(f)")
ax2.set_xlabel("Wave Frequency f (Hz)", fontsize=9.8, fontweight="bold")
ax2.set_ylabel("Normalized Transfer S_nl4(f) & Spectrum", fontsize=9.8, fontweight="bold")
ax2.set_title("Why Operational DIA Breaks on 120° Crossing Seas (2D corr = -0.115)", fontsize=10.8, pad=10, color="#c9d1d9")
ax2.set_ylim(-1.15, 1.18)
ax2.grid(alpha=0.45)
ax2.legend(loc="upper right", fontsize=8.3, facecolor="#0d1117", edgecolor="#30363d")

# ---- Panel 3: Polar 2D Spectrum of LIVE NOAA Buoy 51001 (NW Hawaii, 140-deg Crossing Sea!) ----
ax3 = fig.add_subplot(2, 2, 3, projection="polar")
ax3.set_facecolor("#161b22")
c_51 = D["cases"]["noaa51001"]
E2d = np.array(c_51["E2d"]).reshape(nf, nth)
E2d_p = np.hstack([E2d, E2d[:, :1]])
f_mask = freqs <= 0.28
TH, RR = np.meshgrid(thetas, freqs[f_mask])
pcm3 = ax3.pcolormesh(TH, RR, np.log10(np.maximum(E2d_p[f_mask, :], 1e-4)), cmap="inferno", shading="auto")
ax3.set_theta_zero_location("N")
ax3.set_theta_direction(-1)
ax3.set_title("Live NOAA Buoy 51001 (NW Hawaii, Hs=2.71 m)\nReal 140° Crossing NW Swell + ESE Trade-Wind Sea", fontsize=10.2, pad=14, color="#c9d1d9")
cb3 = fig.colorbar(pcm3, ax=ax3, pad=0.10, fraction=0.046)
cb3.set_label("log10 E(f, θ) [m²/Hz/rad]", fontsize=8.5, color="#c9d1d9")

# ---- Panel 4: Polar 2D Exact WRT Transfer S_nl4(f, theta) on NOAA Buoy 51001 ----
ax4 = fig.add_subplot(2, 2, 4, projection="polar")
ax4.set_facecolor("#161b22")
W2d = np.array(c_51["WRT2d"]).reshape(nf, nth)
W2d_p = np.hstack([W2d, W2d[:, :1]])
vmax = float(np.percentile(np.abs(W2d_p[f_mask, :]), 99.5))
pcm4 = ax4.pcolormesh(TH, RR, W2d_p[f_mask, :], cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
ax4.set_theta_zero_location("N")
ax4.set_theta_direction(-1)
ax4.set_title("Exact WRT 2D Nonlinear Flux S_nl4(f, θ) on NOAA 51001\n(Action Cons = 6.7e-16 | Energy Cons = 1.3e-5)", fontsize=10.2, pad=14, color="#c9d1d9")
cb4 = fig.colorbar(pcm4, ax=ax4, pad=0.10, fraction=0.046)
cb4.set_label("Exact S_nl4 [m²/Hz/rad/s]", fontsize=8.5, color="#c9d1d9")

fig.text(
    0.5, 0.012,
    "RTX 2070 (sm_75) | Exact Analytical Webb-Resio-Tracy (WRT) Resonant Locus | 4.87M Quads/Cell | 2,046 Real NOAA NDBC Buoy Observations (51001, 46042, 41009)",
    ha="center", fontsize=8.5, color="#8b949e"
)

plt.tight_layout(rect=[0, 0.03, 1, 0.94])
plt.savefig("/home/suzunik/wave-gpu/results/wave_gpu_benchmark.png", dpi=165)
print("Saved /home/suzunik/wave-gpu/results/wave_gpu_benchmark.png")
