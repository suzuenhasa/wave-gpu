#!/usr/bin/env python3
"""Build the standalone WebGL ocean tank from the GPU evolution trajectories."""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / "results/wave_evolution_3d.json").open() as f:
    D = json.load(f)

NF, NTH = D["nf"], D["nth"]
freqs = np.array(D["freqs"])
df = np.array(D["df"])
dth = 2 * math.pi / NTH
G = 9.80665
N_COMP = 96
rng = np.random.default_rng(2026)


def wave_modes(frames):
    """Group nearby spectral bins once, sharing modes and phases across time and models."""
    spectra = np.array([[f["E_wrt"], f["E_dia"]] for f in frames])
    variance = np.maximum(0, spectra) * np.repeat(df * dth, NTH)
    # Select energetic bins spread across log frequency and circular direction.
    # At each step prioritize bins poorly represented by the modes chosen so far.
    # Give empty bins a negligible weight so even sparse test spectra have
    # enough distinct groups to populate the fixed-size shader arrays.
    weight = np.maximum(variance.mean(axis=(0, 1)), np.finfo(float).tiny)
    band, direction = np.indices((NF, NTH)).reshape(2, -1)
    angle = direction * dth
    coords = np.column_stack((band, 5 * np.cos(angle), 5 * np.sin(angle)))
    distance = np.full(weight.size, np.inf)
    group = np.zeros(weight.size, dtype=int)
    index = np.argmax(weight)
    for i in range(N_COMP):
        d = np.sum((coords - coords[index]) ** 2, axis=1)
        group[d < distance] = i
        distance = np.minimum(distance, d)
        index = np.argmax(distance * weight)

    # Use the energy-weighted center of each group for dispersion. Preserve total
    # variance, so Hs = 4 sqrt(sum(A² / 2)) even with only 96 rendered modes.
    modes = []
    amplitudes = []
    for i in range(N_COMP):
        mask = group == i
        fi, x, z = np.average(coords[mask], weights=weight[mask], axis=0)
        omega = 2 * math.pi * np.interp(fi, np.arange(NF), freqs)
        k = omega ** 2 / G
        theta = math.atan2(z, x)
        modes.append([k * math.cos(theta), k * math.sin(theta), omega, rng.uniform(0, 2 * math.pi)])
        amplitudes.append(np.sqrt(2 * variance[:, :, mask].sum(axis=-1)))
    # The evolved storms can put enough energy in short waves for a Gerstner
    # surface to fold over itself. Roll off those wavelengths for display only,
    # then restore each frame's total variance. The plots use unfiltered data.
    amplitudes = np.stack(amplitudes, axis=-1)
    k = np.linalg.norm(np.array(modes)[:, :2], axis=1)
    hs = 4 * np.sqrt(variance.sum(axis=-1, keepdims=True))
    amplitudes /= np.sqrt(1 + (k * hs / 1.4) ** 4)
    rendered_hs = np.sqrt(8 * np.sum(amplitudes ** 2, axis=-1, keepdims=True))
    amplitudes *= np.divide(hs, rendered_hs, out=np.zeros_like(hs), where=rendered_hs > 0)
    return np.round(modes, 7).tolist(), np.round(amplitudes, 6).tolist()


def compact_grid(arr_flat):
    # Downsample 36 frequencies to 18 bands and quantize relative to the peak.
    a = np.array(arr_flat).reshape(NF, NTH)
    a2 = 0.5 * (a[0::2, :] + a[1::2, :])
    mx = float(np.max(np.abs(a2))) + 1e-12
    q = np.clip(np.round(a2 / mx * 100.0), -100, 100).astype(int)
    return [float(f"{mx:.6g}"), q.ravel().tolist()]


cases_out = []
for c in D["cases"]:
    modes, amplitudes = wave_modes(c["frames"])
    frames_out = []
    for fr, (cw, cd) in zip(c["frames"], amplitudes):
        frames_out.append({
            "t": fr["t_hr"],
            "w_hs": fr["wrt_hs"], "w_tp": fr["wrt_tp"],
            "d_hs": fr["dia_hs"], "d_tp": fr["dia_tp"],
            "cw": cw, "cd": cd,
            "ew": compact_grid(fr["E_wrt"]),
            "sw": compact_grid(fr["S_wrt"]),
            "ed": compact_grid(fr["E_dia"]),
            "sd": compact_grid(fr["S_dia"]),
        })
    cases_out.append({"key": c["key"], "modes": modes, "frames": frames_out})

payload = {"n_comp": N_COMP, "gravity": G, "cases": cases_out}
template = Path(__file__).with_name("wave_3d_tank.html.in").read_text(encoding="utf-8")
html = template.replace("__TANK_DATA__", json.dumps(payload, separators=(",", ":")))
(ROOT / "web/wave_3d_tank.html").write_text(html, encoding="utf-8")
print(f"[build_3d_tank] Wrote web/wave_3d_tank.html ({len(html)/1024:.1f} KB)")
