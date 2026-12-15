#!/usr/bin/env python3
"""Build self-contained interactive 2D Polar Spectrum + 3D Ocean Surface HTML viewer for wave-gpu."""
import json

with open("/home/suzunik/wave-gpu/results/wave_gpu_summary.json") as f:
    data = json.load(f)

# Compact float rounding so HTML stays lightweight (~180 KB)
compact = {
    "nf": data["nf"], "nth": data["nth"],
    "freqs": [round(x, 4) for x in data["freqs"]],
    "cases": {}
}
for k, v in data["cases"].items():
    compact["cases"][k] = {
        "E1d": [float(f"{x:.4g}") for x in v["E1d"]],
        "WRT1d": [float(f"{x:.4g}") for x in v["WRT1d"]],
        "DIA1d": [float(f"{x:.4g}") for x in v["DIA1d"]],
        "E2d": [float(f"{x:.3g}") for x in v["E2d"]],
        "WRT2d": [float(f"{x:.3g}") for x in v["WRT2d"]],
        "DIA2d": [float(f"{x:.3g}") for x in v["DIA2d"]],
    }

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>wave-gpu — Interactive Exact Hasselmann WRT Ocean Wave Explorer</title>
<style>
  body {{ margin:0; background:#0d1117; color:#e6edf3; font-family:system-ui,-apple-system,sans-serif; }}
  header {{ padding:14px 22px; background:#161b22; border-bottom:1px solid #30363d; display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; }}
  h1 {{ margin:0; font-size:17px; color:#f0f6fc; }}
  .controls {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
  select, button {{ background:#21262d; color:#e6edf3; border:1px solid #30363d; border-radius:6px; padding:6px 11px; font-size:13px; cursor:pointer; }}
  select:hover, button:hover {{ border-color:#58a6ff; }}
  .grid {{ display:grid; grid-template-columns: 1fr 1fr; gap:14px; padding:16px; max-width:1400px; margin:auto; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:12px; }}
  .card h2 {{ margin:0 0 8px 0; font-size:13.5px; color:#79c0ff; }}
  canvas {{ width:100%; display:block; border-radius:6px; background:#0b0f14; }}
  .note {{ text-align:center; font-size:12px; color:#8b949e; padding:8px 16px 18px; }}
</style>
</head>
<body>
<header>
  <h1>wave-gpu — Exact 6D Hasselmann / Webb-Resio-Tracy (WRT) Ocean Wave Explorer (RTX 2070)</h1>
  <div class="controls">
    <label>Sea State:
      <select id="caseSel">
        <option value="noaa51001">Live NOAA Buoy 51001 — NW Hawaii (140° Crossing Swell + Trade Sea)</option>
        <option value="noaa46042">Live NOAA Buoy 46042 — Monterey Bay, CA (Pacific Swell)</option>
        <option value="crossing120">Synthetic 120° Crossing Hurricane Swell + Wind Sea</option>
        <option value="jonswap">Canonical JONSWAP (γ = 3.3, fp = 0.10 Hz)</option>
      </select>
    </label>
    <label>Transfer Mode:
      <select id="modeSel">
        <option value="WRT2d">Exact WRT (6D Boltzmann)</option>
        <option value="DIA2d">Operational DIA (Approx)</option>
        <option value="DIFF">Difference (WRT − DIA)</option>
      </select>
    </label>
    <button id="pauseBtn">Pause Waves</button>
  </div>
</header>
<div class="grid">
  <div class="card">
    <h2>Live 3D Ocean Surface Synthesized from Directional Spectrum E(f, θ)</h2>
    <canvas id="ocean3d" width="640" height="340"></canvas>
  </div>
  <div class="card">
    <h2>1D Frequency Transfer S_nl4(f): Exact WRT (Green) vs. Operational DIA (Red)</h2>
    <canvas id="curve1d" width="640" height="340"></canvas>
  </div>
  <div class="card">
    <h2>2D Polar Directional Wave Spectrum E(f, θ) [log scale]</h2>
    <canvas id="polarE" width="640" height="360"></canvas>
  </div>
  <div class="card">
    <h2 id="polarTitle">2D Polar Nonlinear 4-Wave Flux S_nl4(f, θ)</h2>
    <canvas id="polarS" width="640" height="360"></canvas>
  </div>
</div>
<div class="note">Experimental GPU Acceleration Demo — Not a Source of Truth | 4.87M exact 4-wave quadruplets/cell | 10.54B interactions/s on RTX 2070</div>
<script>
const DATA = {json.dumps(compact)};
const NF = DATA.nf, NTH = DATA.nth, FREQS = DATA.freqs;
let curCase = 'noaa51001', curMode = 'WRT2d', running = true, tSim = 0;

function inferno(x) {{
  x = Math.max(0, Math.min(1, x));
  const r = Math.round(255 * Math.min(1, Math.pow(x, 0.65) * 1.45));
  const g = Math.round(255 * Math.pow(x, 1.5));
  const b = Math.round(255 * Math.sin(x * Math.PI) * 0.65 + (x > 0.85 ? 255 * (x - 0.85) / 0.15 : 0));
  return [r, Math.min(255, g), Math.min(255, b)];
}}
function rdbu(v) {{
  v = Math.max(-1, Math.min(1, v));
  if (v >= 0) return [Math.round(24 + 231 * v), Math.round(28 + 90 * (1 - v)), Math.round(36 + 50 * (1 - v))];
  const a = -v;
  return [Math.round(24 + 40 * (1 - a)), Math.round(28 + 135 * a), Math.round(36 + 219 * a)];
}}

function drawPolar(canvasId, arr, isSigned) {{
  const cv = document.getElementById(canvasId), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, cx = W/2, cy = H/2, R = Math.min(W, H) * 0.42;
  ctx.fillStyle = '#0b0f14'; ctx.fillRect(0, 0, W, H);
  const fMax = 0.28;
  let vmax = 1e-12;
  for (let i = 0; i < NF; i++) if (FREQS[i] <= fMax) for (let j = 0; j < NTH; j++) vmax = Math.max(vmax, Math.abs(arr[i*NTH+j]));
  const dth = 2 * Math.PI / NTH;
  for (let i = 0; i < NF - 1; i++) {{
    if (FREQS[i] > fMax) break;
    const r0 = (FREQS[i] / fMax) * R, r1 = (Math.min(FREQS[i+1], fMax) / fMax) * R;
    for (let j = 0; j < NTH; j++) {{
      const val = arr[i * NTH + j];
      let rgb;
      if (isSigned) rgb = rdbu(val / (vmax * 0.65));
      else {{
        const lv = (Math.log10(Math.max(val, vmax * 1e-4)) - Math.log10(vmax * 1e-4)) / 4.0;
        rgb = inferno(lv);
      }}
      const a0 = j * dth - Math.PI / 2, a1 = (j + 1) * dth - Math.PI / 2;
      ctx.beginPath();
      ctx.arc(cx, cy, r1, a0, a1);
      ctx.arc(cx, cy, r0, a1, a0, true);
      ctx.closePath();
      ctx.fillStyle = `rgb(${{rgb[0]}},${{rgb[1]}},${{rgb[2]}})`;
      ctx.fill();
    }}
  }}
  ctx.strokeStyle = 'rgba(200,210,220,0.22)'; ctx.lineWidth = 1;
  for (const fr of [0.07, 0.14, 0.21, 0.28]) {{
    ctx.beginPath(); ctx.arc(cx, cy, (fr / fMax) * R, 0, 2 * Math.PI); ctx.stroke();
    ctx.fillStyle = '#8b949e'; ctx.font = '10px sans-serif';
    ctx.fillText(fr.toFixed(2) + ' Hz', cx + 4, cy - (fr / fMax) * R + 11);
  }}
  ctx.fillStyle = '#c9d1d9'; ctx.font = 'bold 12px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('N (0°)', cx, cy - R - 8); ctx.fillText('S', cx, cy + R + 16);
  ctx.fillText('E', cx + R + 14, cy + 4); ctx.fillText('W', cx - R - 14, cy + 4);
  ctx.textAlign = 'left';
}}

function draw1D() {{
  const cv = document.getElementById('curve1d'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height, pad = 44;
  ctx.fillStyle = '#0b0f14'; ctx.fillRect(0, 0, W, H);
  const c = DATA.cases[curCase];
  const fMax = 0.30;
  let idxs = [];
  for (let i = 0; i < NF; i++) if (FREQS[i] <= fMax) idxs.push(i);
  const maxW = Math.max(...idxs.map(i => Math.abs(c.WRT1d[i])), 1e-12);
  const maxD = Math.max(...idxs.map(i => Math.abs(c.DIA1d[i])), 1e-12);
  const maxE = Math.max(...idxs.map(i => c.E1d[i]), 1e-12);
  const xOf = f => pad + ((f - 0.04) / (fMax - 0.04)) * (W - 2 * pad);
  const yOf = v => H / 2 - v * (H * 0.40);

  ctx.strokeStyle = '#30363d'; ctx.beginPath(); ctx.moveTo(pad, H/2); ctx.lineTo(W-pad, H/2); ctx.stroke();
  // Spectrum fill
  ctx.beginPath(); ctx.moveTo(xOf(FREQS[idxs[0]]), H/2);
  for (const i of idxs) ctx.lineTo(xOf(FREQS[i]), yOf((c.E1d[i] / maxE) * 0.7));
  ctx.lineTo(xOf(FREQS[idxs[idxs.length-1]]), H/2); ctx.closePath();
  ctx.fillStyle = 'rgba(56,139,253,0.18)'; ctx.fill();

  const plotLine = (arr, mx, col, dash) => {{
    ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.setLineDash(dash);
    ctx.beginPath();
    idxs.forEach((i, k) => {{ const px = xOf(FREQS[i]), py = yOf(arr[i] / mx); k ? ctx.lineTo(px, py) : ctx.moveTo(px, py); }});
    ctx.stroke(); ctx.setLineDash([]);
  }};
  plotLine(c.WRT1d, maxW, '#3fb950', []);
  plotLine(c.DIA1d, maxD, '#f85149', [6, 4]);
  ctx.fillStyle = '#3fb950'; ctx.font = '12px sans-serif'; ctx.fillText('— Exact WRT (6D Boltzmann)', pad + 10, 22);
  ctx.fillStyle = '#f85149'; ctx.fillText('-- Operational DIA (Approx)', pad + 210, 22);
  ctx.fillStyle = '#58a6ff'; ctx.fillText('■ Spectrum E(f)', pad + 400, 22);
}}

// Extract top 36 wave components for real-time 3D ocean surface rendering
let waveComps = [];
function buildWaveComps() {{
  const c = DATA.cases[curCase], E = c.E2d;
  let all = [];
  for (let i = 0; i < NF; i++) {{
    for (let j = 0; j < NTH; j++) {{
      const e = E[i*NTH+j];
      if (e > 0) all.push([e, FREQS[i], j * 2 * Math.PI / NTH, (i * 13 + j * 37) % 100 * 0.0628]);
    }}
  }}
  all.sort((a, b) => b[0] - a[0]);
  const top = all.slice(0, 32);
  const sumE = top.reduce((s, x) => s + x[0], 0) + 1e-12;
  waveComps = top.map(([e, f, th, ph]) => {{
    const w = 2 * Math.PI * f, k = (w * w) / 9.81;
    return {{ amp: Math.sqrt(e / sumE) * 1.9, kx: k * Math.cos(th), ky: k * Math.sin(th), w, ph }};
  }});
}}

function renderOcean3D() {{
  const cv = document.getElementById('ocean3d'), ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.fillStyle = '#070b11'; ctx.fillRect(0, 0, W, H);
  const NX = 42, NY = 28, L = 180;
  for (let iy = NY - 1; iy >= 0; iy--) {{
    ctx.beginPath();
    for (let ix = 0; ix < NX; ix++) {{
      const x = (ix / (NX - 1) - 0.5) * L, y = (iy / (NY - 1) - 0.5) * L;
      let z = 0;
      for (const wc of waveComps) z += wc.amp * Math.cos(wc.kx * x + wc.ky * y - wc.w * tSim + wc.ph);
      const depth = (iy / NY);
      const sx = W * 0.5 + x * (2.6 - depth * 0.9) + (iy - NY/2) * 3.2;
      const sy = H * 0.56 + (iy - NY/2) * 5.2 - z * 11.0;
      ix === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
    }}
    const b = Math.round(135 + (1 - iy / NY) * 110);
    ctx.strokeStyle = `rgba(60, ${{Math.round(b*0.78)}}, ${{b}}, 0.85)`;
    ctx.lineWidth = 1.4;
    ctx.stroke();
  }}
}}

function refreshStatic() {{
  const c = DATA.cases[curCase];
  drawPolar('polarE', c.E2d, false);
  let sArr = c[curMode];
  if (curMode === 'DIFF') {{
    const mW = Math.max(...c.WRT2d.map(Math.abs), 1e-12), mD = Math.max(...c.DIA2d.map(Math.abs), 1e-12);
    sArr = c.WRT2d.map((v, i) => v/mW - c.DIA2d[i]/mD);
  }}
  document.getElementById('polarTitle').textContent = '2D Polar Nonlinear 4-Wave Flux: ' + document.getElementById('modeSel').selectedOptions[0].text;
  drawPolar('polarS', sArr, true);
  draw1D();
  buildWaveComps();
}}

document.getElementById('caseSel').onchange = e => {{ curCase = e.target.value; refreshStatic(); }};
document.getElementById('modeSel').onchange = e => {{ curMode = e.target.value; refreshStatic(); }};
document.getElementById('pauseBtn').onclick = () => {{ running = !running; document.getElementById('pauseBtn').textContent = running ? 'Pause Waves' : 'Resume Waves'; }};

refreshStatic();
function loop() {{ if (running) {{ tSim += 0.06; renderOcean3D(); }} requestAnimationFrame(loop); }}
loop();
</script>
</body>
</html>
"""

with open("/home/suzunik/wave-gpu/web/wave_viewer.html", "w") as f:
    f.write(html)
print("Wrote /home/suzunik/wave-gpu/web/wave_viewer.html")
