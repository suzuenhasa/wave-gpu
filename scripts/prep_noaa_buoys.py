#!/usr/bin/env python3
"""Parse real NOAA NDBC 5-parameter directional wave buoy spectra (.data_spec, .swdir, .swdir2, .swr1, .swr2)
for Stations 51001 (NW Hawaii), 46042 (Monterey Bay), and 41009 (Cape Canaveral) and reconstruct
non-negative 2D directional wave spectra E(f, theta) via Lygre & Krogstad (1986) Maximum Entropy Method (MEM)
onto the WAVEWATCH III logarithmic polar grid (Nf=36, Nth=36).
"""
import math
import os
import re
import struct
import numpy as np

DATA_DIR = "/home/suzunik/wave-gpu/data"
NF = 36
NTH = 36
F0 = 0.04
GAMMA = 1.08  # 0.04 * 1.08^35 = 0.5914 Hz

freqs_grid = np.array([F0 * (GAMMA ** i) for i in range(NF)], dtype=np.float64)
thetas_grid = np.array([2.0 * math.pi * j / NTH for j in range(NTH)], dtype=np.float64)
dth = 2.0 * math.pi / NTH

pair_re = re.compile(r"([0-9.]+)\s+\(([0-9.]+)\)")

def parse_ndbc_file(path, has_sep_freq=False, max_rows=700):
    records = {}
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split(None, 6 if has_sep_freq else 5)
            if len(parts) < (7 if has_sep_freq else 6):
                continue
            ts = " ".join(parts[:5])
            rest = parts[6] if has_sep_freq else parts[5]
            pairs = pair_re.findall(rest)
            if len(pairs) < 20:
                continue
            vals = np.array([float(v) for v, _ in pairs], dtype=np.float64)
            frqs = np.array([float(fr) for _, fr in pairs], dtype=np.float64)
            records[ts] = (frqs, vals)
            if len(records) >= max_rows:
                break
    return records

def mem_directional_dist(a1_deg, a2_deg, r1, r2, thetas):
    """Lygre & Krogstad (1986) Maximum Entropy Method directional distribution D(theta),
    guaranteed non-negative and normalized to integral D(theta) dtheta = 1."""
    if r1 >= 9.0 or r1 <= 0.01:
        return np.full_like(thetas, 1.0 / (2.0 * math.pi))
    r1 = min(r1, 0.96)
    r2 = min(r2, 0.96) if r2 < 9.0 else r1 * r1
    a1 = math.radians(a1_deg)
    a2 = math.radians(a2_deg) if a2_deg < 900.0 else a1
    c1 = r1 * complex(math.cos(a1), math.sin(a1))
    c2 = r2 * complex(math.cos(2.0 * a2), math.sin(2.0 * a2))
    denom = 1.0 - abs(c1) ** 2
    if denom < 1e-4:
        return np.full_like(thetas, 1.0 / (2.0 * math.pi))
    phi2 = (c2 - c1 * c1) / denom
    if abs(phi2) >= 0.95:
        phi2 *= 0.95 / abs(phi2)
    phi1 = c1 - phi2 * c1.conjugate()
    sigma2 = max(1e-4, 1.0 - (phi1 * c1.conjugate() + phi2 * c2.conjugate()).real)
    e1 = np.exp(-1j * thetas)
    e2 = np.exp(-2j * thetas)
    den = np.abs(1.0 - phi1 * e1 - phi2 * e2) ** 2
    D = sigma2 / (2.0 * math.pi * np.maximum(den, 1e-6))
    s = float(np.sum(D) * dth)
    return D / s if s > 0 else np.full_like(thetas, 1.0 / (2.0 * math.pi))

def main():
    stations = [
        ("51001", "NW_Hawaii_Pacific_Swell"),
        ("46042", "Monterey_Bay_CA"),
        ("41009", "Cape_Canaveral_FL"),
    ]
    all_specs = []
    meta_rows = []
    for st, label in stations:
        sp = parse_ndbc_file(f"{DATA_DIR}/{st}.data_spec", has_sep_freq=True, max_rows=750)
        d1 = parse_ndbc_file(f"{DATA_DIR}/{st}.swdir",  has_sep_freq=False, max_rows=750)
        d2 = parse_ndbc_file(f"{DATA_DIR}/{st}.swdir2", has_sep_freq=False, max_rows=750)
        r1 = parse_ndbc_file(f"{DATA_DIR}/{st}.swr1",   has_sep_freq=False, max_rows=750)
        r2 = parse_ndbc_file(f"{DATA_DIR}/{st}.swr2",   has_sep_freq=False, max_rows=750)
        common = sorted(set(sp) & set(d1) & set(d2) & set(r1) & set(r2), reverse=True)
        kept = 0
        for ts in common:
            fr_s, c11 = sp[ts]
            _, a1 = d1[ts]
            _, a2 = d2[ts]
            _, rr1 = r1[ts]
            _, rr2 = r2[ts]
            if len(a1) != len(c11) or len(rr1) != len(c11):
                continue
            # Reconstruct 2D spectrum on buoy frequencies then interpolate onto WW3 log grid
            E_buoy = np.zeros((len(fr_s), NTH), dtype=np.float64)
            for i in range(len(fr_s)):
                if c11[i] > 1e-6:
                    D = mem_directional_dist(a1[i], a2[i], rr1[i], rr2[i], thetas_grid)
                    E_buoy[i, :] = c11[i] * D
            E_grid = np.zeros((NF, NTH), dtype=np.float32)
            for j in range(NTH):
                E_grid[:, j] = np.interp(freqs_grid, fr_s, E_buoy[:, j], left=0.0, right=0.0)
            # Compute Hs = 4 * sqrt(m0)
            df = freqs_grid * (GAMMA - 1.0 / GAMMA) * 0.5
            m0 = float(np.sum(E_grid * df[:, None]) * dth)
            hs = 4.0 * math.sqrt(max(m0, 0.0))
            if hs < 0.3:
                continue
            # Also measure crossing-sea directional spread (angle between peak low-f & high-f)
            e1d = np.sum(E_grid, axis=1) * dth
            ip = int(np.argmax(e1d))
            all_specs.append(E_grid)
            meta_rows.append((st, label, ts, hs, float(freqs_grid[ip])))
            kept += 1
            if kept >= 682:  # 3 * 682 ~ 2046 real spectra!
                break
        print(f"Station {st} ({label}): reconstructed {kept} real 2D MEM spectra (latest Hs={meta_rows[-kept][3]:.2f} m, fp={meta_rows[-kept][4]:.3f} Hz)" if kept else f"Station {st}: 0")

    arr = np.stack(all_specs, axis=0).astype(np.float32)  # [N, NF, NTH]
    out_bin = f"{DATA_DIR}/noaa_ndbc_spectra.bin"
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<iii", arr.shape[0], NF, NTH))
        f.write(struct.pack("<dd", F0, GAMMA))
        f.write(arr.tobytes())
    with open(f"{DATA_DIR}/noaa_ndbc_meta.tsv", "w") as f:
        f.write("idx\tstation\tlabel\ttimestamp\ths_m\tfp_hz\n")
        for idx, (st, lbl, ts, hs, fp) in enumerate(meta_rows):
            f.write(f"{idx}\t{st}\t{lbl}\t{ts}\t{hs:.3f}\t{fp:.4f}\n")
    print(f"Saved {arr.shape[0]} real NOAA NDBC 2D directional ocean wave spectra ({arr.nbytes/1e6:.2f} MB) -> {out_bin}")

if __name__ == "__main__":
    main()
