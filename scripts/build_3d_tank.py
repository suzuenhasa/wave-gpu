#!/usr/bin/env python3
"""
Build self-contained zero-dependency WebGL2 3D Ocean Tank & 6D Hasselmann WRT vs. DIA
Storm Evolution Viewer (web/wave_3d_tank.html) from GPU-computed results/wave_evolution_3d.json!
"""
import json
import math
import numpy as np

with open("results/wave_evolution_3d.json") as f:
    D = json.load(f)

NF = D["nf"]
NTH = D["nth"]
freqs = np.array(D["freqs"], dtype=np.float64)
df = np.array(D["df"], dtype=np.float64)
dth = 2.0 * math.pi / NTH
G = 9.80665

# Pre-extract Top-96 directional wave components per frame for super-clean 60 FPS WebGL2 Gerstner synthesis,
# PLUS compact downsampled 18x36 polar spectra for the live HUD rose!
N_COMP = 96
rng = np.random.default_rng(2026)
# Deterministic per-(fi, ti) random phases shared identically between WRT and DIA so t=0 matches 100%!
phases = rng.uniform(0.0, 2.0 * math.pi, size=(NF, NTH))

def extract_components(E_flat):
    E = np.array(E_flat, dtype=np.float64).reshape(NF, NTH)
    # Physical component amplitude A_ij = sqrt(2 * E_ij * df_i * dth)
    amp = np.sqrt(np.maximum(0.0, 2.0 * E * df[:, None] * dth))
    flat_idx = np.argsort(amp.ravel())[::-1][:N_COMP]
    comps = []
    for idx in flat_idx:
        fi = int(idx // NTH)
        ti = int(idx % NTH)
        a = float(amp[fi, ti])
        f_hz = float(freqs[fi])
        omega = 2.0 * math.pi * f_hz
        k_mag = (omega * omega) / G
        th = ti * dth
        # Pack [kx, kz, omega, amp, phase] rounded cleanly
        comps.append([
            round(k_mag * math.cos(th), 5),
            round(k_mag * math.sin(th), 5),
            round(omega, 4),
            round(a, 5),
            round(float(phases[fi, ti]), 4),
        ])
    return comps

def compact_grid(arr_flat):
    # Downsample NF=36 -> 18 freq bands (2-band avg) x 36 dirs for ultra-crisp lightweight polar HUD
    a = np.array(arr_flat, dtype=np.float64).reshape(NF, NTH)
    a2 = 0.5 * (a[0::2, :] + a[1::2, :])
    mx = float(np.max(np.abs(a2))) + 1e-12
    # Quantize to signed int8 [-100..100] -> tiny JSON!
    q = np.clip(np.round(a2 / mx * 100.0), -100, 100).astype(int)
    return [round(mx, 5), q.ravel().tolist()]

cases_out = []
for c in D["cases"]:
    frames_out = []
    for fr in c["frames"]:
        frames_out.append({
            "t": fr["t_hr"],
            "w_hs": fr["wrt_hs"], "w_tp": fr["wrt_tp"], "w_th": fr["wrt_th"],
            "d_hs": fr["dia_hs"], "d_tp": fr["dia_tp"], "d_th": fr["dia_th"],
            "cw": extract_components(fr["E_wrt"]),
            "cd": extract_components(fr["E_dia"]),
            "ew": compact_grid(fr["E_wrt"]),
            "sw": compact_grid(fr["S_wrt"]),
            "ed": compact_grid(fr["E_dia"]),
            "sd": compact_grid(fr["S_dia"]),
        })
    cases_out.append({
        "key": c["key"],
        "title": c["title"],
        "frames": frames_out,
    })

payload = {
    "n_comp": N_COMP,
    "cases": cases_out,
}

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>wave-gpu — Live 3D WebGL2 6D Hasselmann Ocean Tank (WRT vs. DIA)</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #050810; color: #e6edf3; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; overflow: hidden; height: 100vh; width: 100vw; user-select: none; }}
  #glCanvas {{ position: fixed; inset: 0; width: 100vw; height: 100vh; display: block; cursor: grab; }}
  #glCanvas:active {{ cursor: grabbing; }}
  #splitLine {{ position: fixed; top: 0; bottom: 0; left: 50%; width: 2px; background: rgba(255,255,255,0.65); box-shadow: 0 0 14px rgba(88,166,255,0.9); pointer-events: none; display: none; z-index: 5; }}
  .split-badge {{ position: fixed; top: 18px; padding: 6px 14px; border-radius: 20px; font-size: 12.5px; font-weight: 700; letter-spacing: 0.4px; backdrop-filter: blur(10px); pointer-events: none; display: none; z-index: 6; }}
  #badgeL {{ left: 24px; background: rgba(20, 83, 45, 0.72); border: 1px solid #3fb950; color: #7ee787; }}
  #badgeR {{ right: 24px; background: rgba(127, 29, 29, 0.72); border: 1px solid #f85149; color: #ffa198; }}

  #dock {{
    position: fixed; left: 18px; bottom: 18px; width: 370px;
    background: rgba(11, 16, 26, 0.78); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.13); border-radius: 14px;
    padding: 15px 16px; display: flex; flex-direction: column; gap: 11px; z-index: 10;
    box-shadow: 0 12px 36px rgba(0,0,0,0.55);
  }}
  .title-row {{ display: flex; justify-content: space-between; align-items: center; }}
  .title-row h1 {{ font-size: 16px; font-family: monospace; color: #58a6ff; }}
  .pill {{ font-size: 10px; padding: 2px 8px; border-radius: 10px; background: rgba(63,185,80,0.18); border: 1px solid #3fb950; color: #7ee787; font-family: monospace; }}
  .sub {{ font-size: 11px; color: #94a3b8; line-height: 1.35; }}
  select {{ width: 100%; background: rgba(15,23,42,0.9); color: #f8fafc; border: 1px solid rgba(255,255,255,0.16); border-radius: 8px; padding: 7px 9px; font-size: 12px; }}
  .row {{ display: flex; gap: 6px; }}
  button {{
    flex: 1; background: rgba(30,41,59,0.85); color: #cbd5e1;
    border: 1px solid rgba(255,255,255,0.13); border-radius: 7px;
    padding: 6px 8px; font-size: 11.5px; cursor: pointer; transition: 0.14s; font-weight: 500;
  }}
  button:hover {{ background: rgba(51,65,85,0.95); color: #fff; }}
  button.active {{ background: #1d4ed8; border-color: #60a5fa; color: #fff; font-weight: 600; }}
  label {{ display: flex; justify-content: space-between; font-size: 11.5px; color: #cbd5e1; margin-bottom: 2px; }}
  input[type=range] {{ width: 100%; accent-color: #38bdf8; }}
  .metrics {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }}
  .mbox {{ background: rgba(15,23,42,0.72); border: 1px solid rgba(255,255,255,0.09); border-radius: 8px; padding: 7px 9px; }}
  .mbox .k {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.4px; }}
  .mbox .v {{ font-size: 14px; font-weight: 700; font-family: monospace; margin-top: 2px; }}
  .v-wrt {{ color: #38bdf8; }}
  .v-dia {{ color: #fb923c; }}

  #polarHud {{
    position: fixed; right: 18px; bottom: 18px; width: 224px;
    background: rgba(11, 16, 26, 0.78); backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.13); border-radius: 14px;
    padding: 11px; z-index: 10; text-align: center;
    box-shadow: 0 12px 36px rgba(0,0,0,0.55);
  }}
  #polarHud h2 {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.7px; color: #94a3b8; margin-bottom: 6px; }}
  #polarCv {{ width: 196px; height: 196px; border-radius: 50%; background: #050912; border: 1px solid rgba(255,255,255,0.1); }}
  .pleg {{ display: flex; justify-content: space-between; font-size: 10px; color: #94a3b8; margin-top: 6px; }}

  #hint {{
    position: fixed; top: 14px; left: 50%; transform: translateX(-50%);
    background: rgba(11,16,26,0.68); backdrop-filter: blur(8px);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 20px;
    padding: 5px 14px; font-size: 11px; color: #cbd5e1; z-index: 8; pointer-events: none;
  }}
</style>
</head>
<body>
<canvas id="glCanvas"></canvas>
<div id="splitLine"></div>
<div id="badgeL" class="split-badge">EXACT 6D HASSELMANN / WRT (RTX 2070)</div>
<div id="badgeR" class="split-badge">OPERATIONAL WAVEWATCH III DIA</div>
<div id="hint">Drag: Orbit 3D Ocean • Scroll: Zoom • Every wave vertex driven by exact RTX 2070 6D WRT spectrum</div>

<div id="dock">
  <div class="title-row">
    <h1>wave-gpu 3D Tank</h1>
    <span class="pill">96-Mode Gerstner WebGL2</span>
  </div>
  <div class="sub">Real-time 3D ocean synthesis directly from GPU-evolved 6D Hasselmann Boltzmann spectra (∂E/∂t = S_nl4)</div>

  <select id="caseSel" onchange="selectCase(this.value)"></select>

  <div class="row">
    <button id="vSplit" class="active" onclick="setView('split')">Split 3D Ocean</button>
    <button id="vSpec" onclick="setView('spec3d')">3D S_nl4 Breakdown</button>
    <button id="vSingle" onclick="setView('single')">Full Ocean</button>
  </div>
  <div class="row">
    <button id="errBtn" class="active" onclick="toggleErr()">🔥 DIA Error Glow: ON</button>
  </div>

  <div>
    <label><span>Storm Evolution (6D Hasselmann)</span><span id="tLbl" style="font-family:monospace;color:#38bdf8;font-weight:700;">t = 0.0 h</span></label>
    <input type="range" id="tSlider" min="0" max="15" step="0.02" value="0"/>
  </div>

  <div class="row">
    <button id="playBtn" class="active" onclick="toggleEvo()">▶ Evolve Storm: ON</button>
    <button onclick="setCam(0.55, 0.28, 88)">Deck View</button>
    <button onclick="setCam(0.85, 0.62, 130)">Aerial</button>
    <button onclick="setCam(0.0, 1.38, 145)">Overhead</button>
  </div>

  <div class="row">
    <button id="thSunset" class="active" onclick="setTheme(0,this)">Sunset</button>
    <button id="thNoon" onclick="setTheme(1,this)">Pacific</button>
    <button id="thNight" onclick="setTheme(2,this)">Moonlit</button>
    <button id="thBio" onclick="setTheme(3,this)">Biolum</button>
  </div>

  <div>
    <label><span>Wave Height Exaggeration</span><span id="ampLbl" style="font-family:monospace;">1.8×</span></label>
    <input type="range" id="ampSlider" min="0.5" max="3.5" step="0.1" value="1.8"/>
  </div>

  <div class="metrics">
    <div class="mbox"><div class="k">Exact 6D WRT</div><div class="v v-wrt" id="mWrt">—</div></div>
    <div class="mbox"><div class="k">Operational DIA</div><div class="v v-dia" id="mDia">—</div></div>
  </div>
</div>

<div id="polarHud">
  <h2 id="polarTitle">Live E(f,θ) &amp; S_nl4 Rose</h2>
  <canvas id="polarCv" width="220" height="220"></canvas>
  <div class="pleg">
    <span style="color:#38bdf8;">● Energy E</span>
    <span style="color:#f43f5e;">▲ S_nl+ Gain</span>
    <span style="color:#818cf8;">▼ S_nl− Sink</span>
  </div>
  <div class="row" style="margin-top:6px;">
    <button id="pModeE" class="active" style="padding:4px;font-size:10.5px;" onclick="setPolarMode('E')">Spectrum E</button>
    <button id="pModeS" style="padding:4px;font-size:10.5px;" onclick="setPolarMode('S')">S_nl4 Flux</button>
  </div>
</div>

<script>
const DATA = {json.dumps(payload, separators=(',', ':'))};
const N_COMP = DATA.n_comp;

// Populate case selector
const sel = document.getElementById('caseSel');
DATA.cases.forEach((c, i) => {{
  const o = document.createElement('option');
  o.value = i; o.textContent = c.title;
  sel.appendChild(o);
}});

let caseIdx = 1; // Default to 120-deg Hurricane Crossing-Sea Collision (starkest WRT vs DIA breakdown: r = -0.115!)
let viewMode = 'split'; // 'single' | 'split' | 'spec3d'
let evoPlay = true;
let frameF = 6.0;
let ampScale = 2.2;
let themeIdx = 0;
let polarMode = 'S';
let showErrGlow = true;
let yaw = 0.62, pitch = 0.30, camDist = 66.0;

function selectCase(i) {{ caseIdx = parseInt(i); frameF = 0; }}
function setView(v) {{
  viewMode = v;
  document.getElementById('vSingle').classList.toggle('active', v === 'single');
  document.getElementById('vSplit').classList.toggle('active', v === 'split');
  document.getElementById('vSpec').classList.toggle('active', v === 'spec3d');
  const isSplit = (v === 'split' || v === 'spec3d');
  document.getElementById('splitLine').style.display = isSplit ? 'block' : 'none';
  document.getElementById('badgeL').style.display = isSplit ? 'block' : 'none';
  document.getElementById('badgeR').style.display = isSplit ? 'block' : 'none';
  if (v === 'spec3d') {{
    document.getElementById('badgeL').textContent = 'EXACT 6D WRT — S_nl4 ENERGY TRANSFER (GOLD=GAIN, BLUE=LOSS)';
    document.getElementById('badgeR').textContent = '1985 DIA SHORTCUT — WRONG QUADRANT & SIGN (2D r = -0.115!)';
  }} else {{
    document.getElementById('badgeL').textContent = 'EXACT 6D HASSELMANN / WRT (4.87M QUADS)';
    document.getElementById('badgeR').textContent = '1985 DIA SHORTCUT (RED GLOW = HEIGHT ERROR vs WRT)';
  }}
}}
function toggleErr() {{
  showErrGlow = !showErrGlow;
  const b = document.getElementById('errBtn');
  b.textContent = showErrGlow ? '🔥 DIA Error Glow: ON' : '🔥 DIA Error Glow: OFF';
  b.classList.toggle('active', showErrGlow);
}}
function toggleEvo() {{
  evoPlay = !evoPlay;
  const b = document.getElementById('playBtn');
  b.textContent = evoPlay ? '▶ Evolve Storm: ON' : '⏸ Evolve Storm: OFF';
  b.classList.toggle('active', evoPlay);
}}
function setCam(y, p, d) {{ yaw = y; pitch = p; camDist = d; }}
function setTheme(t, btn) {{
  themeIdx = t;
  ['thSunset','thNoon','thNight','thBio'].forEach(id => document.getElementById(id).classList.remove('active'));
  btn.classList.add('active');
}}
function setPolarMode(m) {{
  polarMode = m;
  document.getElementById('pModeE').classList.toggle('active', m === 'E');
  document.getElementById('pModeS').classList.toggle('active', m === 'S');
}}

document.getElementById('tSlider').oninput = e => {{ frameF = parseFloat(e.target.value); evoPlay = false; document.getElementById('playBtn').textContent = '⏸ Evolve Storm: OFF'; document.getElementById('playBtn').classList.remove('active'); }};
document.getElementById('ampSlider').oninput = e => {{ ampScale = parseFloat(e.target.value); document.getElementById('ampLbl').textContent = ampScale.toFixed(1) + '×'; }};

// =========================================================================
// WebGL2 Setup + Photorealistic 96-Mode Gerstner Spectral Ocean Shader
// =========================================================================
const canvas = document.getElementById('glCanvas');
const gl = canvas.getContext('webgl2', {{ antialias: true, alpha: false }});
if (!gl) {{ alert('WebGL2 not supported in this browser'); }}

const SKY_VS = `#version 300 es
out vec2 vUv;
void main() {{
  vec2 p = vec2(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID & 2) * 2.0 - 1.0);
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.9999, 1.0);
}}`;

const SKY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 fragColor;
uniform vec3 uCamPos, uCamFwd, uCamRight, uCamUp;
uniform float uAspect;
uniform vec3 uSunDir, uSkyTop, uSkyHor, uSunCol;
void main() {{
  vec2 ndc = vUv * 2.0 - 1.0;
  vec3 rd = normalize(uCamFwd + ndc.x * uAspect * 0.65 * uCamRight + ndc.y * 0.65 * uCamUp);
  float h = clamp(rd.y, 0.0, 1.0);
  vec3 col = mix(uSkyHor, uSkyTop, pow(h, 0.55));
  float sunAmt = max(dot(rd, normalize(uSunDir)), 0.0);
  col += uSunCol * (0.28 * pow(sunAmt, 10.0) + 1.8 * pow(sunAmt, 240.0));
  // Subtle horizon glow
  col += uSunCol * 0.14 * exp(-abs(rd.y) * 9.0) * (0.35 + 0.65 * pow(sunAmt, 2.0));
  fragColor = vec4(col, 1.0);
}}`;

const OCEAN_VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aPos;
uniform mat4 uVP;
uniform float uTime, uAmpScale, uErrMode;
uniform vec4 uWaveA[{N_COMP}];
uniform float uWaveP[{N_COMP}];
uniform vec4 uRefWaveA[{N_COMP}];
uniform float uRefWaveP[{N_COMP}];
out vec3 vWorldPos;
out vec3 vNormal;
out float vFoam;
out float vCrest;
out float vErrH;

void main() {{
  vec3 pos = vec3(aPos.x, 0.0, aPos.y);
  vec3 dPdx = vec3(1.0, 0.0, 0.0);
  vec3 dPdz = vec3(0.0, 0.0, 1.0);
  float steepAcc = 0.0;
  float refY = 0.0;

  for (int i = 0; i < {N_COMP}; ++i) {{
    vec4 w = uWaveA[i];
    float A = w.w * uAmpScale;
    if (A >= 1e-4) {{
      vec2 kv = w.xy;
      float km = length(kv) + 1e-6;
      vec2 dir = kv / km;
      float ph = dot(kv, aPos) - w.z * uTime + uWaveP[i];
      float s = sin(ph), c = cos(ph);
      float Q = min(0.32, 0.55 / max(1.0, km * A * 26.0));
      float QA = Q * A;
      pos.x -= dir.x * QA * s;
      pos.z -= dir.y * QA * s;
      pos.y += A * c;

      float kA = km * A;
      dPdx.x -= dir.x * dir.x * Q * kA * c;
      dPdx.y -= dir.x * kA * s;
      dPdx.z -= dir.x * dir.y * Q * kA * c;

      dPdz.x -= dir.y * dir.x * Q * kA * c;
      dPdz.y -= dir.y * kA * s;
      dPdz.z -= dir.y * dir.y * Q * kA * c;
      steepAcc += kA * max(0.0, c);
    }}
    if (uErrMode > 0.5) {{
      vec4 rw = uRefWaveA[i];
      float rA = rw.w * uAmpScale;
      if (rA >= 1e-4) {{
        refY += rA * cos(dot(rw.xy, aPos) - rw.z * uTime + uRefWaveP[i]);
      }}
    }}
  }}

  vec3 nrm = normalize(cross(dPdz, dPdx));
  vWorldPos = pos;
  vNormal = nrm;
  vCrest = pos.y;
  vErrH = (uErrMode > 0.5) ? abs(pos.y - refY) : 0.0;
  float jac = dPdx.x * dPdz.z - dPdx.z * dPdz.x;
  vFoam = clamp((1.0 - jac) * 1.45 + max(0.0, steepAcc - 0.52) * 1.15, 0.0, 1.0);
  gl_Position = uVP * vec4(pos, 1.0);
}}`;

const OCEAN_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in float vFoam;
in float vCrest;
in float vErrH;
out vec4 fragColor;

uniform vec3 uCamPos, uSunDir, uSkyTop, uSkyHor, uSunCol, uDeepCol, uSssCol;
uniform float uTime, uBioMode, uErrMode;

vec3 microNormal(vec2 p, float t) {{
  float a = sin(p.x * 0.55 + t * 1.9 + sin(p.y * 0.42 - t * 1.3));
  float b = cos(p.y * 0.68 - t * 2.2 + cos(p.x * 0.49 + t * 1.5));
  float c = sin((p.x + p.y) * 1.15 - t * 2.9);
  return normalize(vec3((a + 0.5*c) * 0.045, 1.0, (b - 0.5*c) * 0.045));
}}

void main() {{
  vec3 V = normalize(uCamPos - vWorldPos);
  vec3 L = normalize(uSunDir);
  float dist = length(uCamPos - vWorldPos);
  float microFade = exp(-dist * 0.0085);
  vec3 mn = microNormal(vWorldPos.xz, uTime);
  vec3 N = normalize(vNormal + vec3(mn.x, 0.0, mn.z) * microFade);

  float NoV = max(dot(N, V), 0.0);
  float fresnel = 0.02 + 0.98 * pow(1.0 - NoV, 5.0);

  vec3 R = reflect(-V, N);
  float rh = clamp(R.y, 0.0, 1.0);
  vec3 skyRefl = mix(uSkyHor, uSkyTop, pow(rh, 0.55));
  float sunSpec = pow(max(dot(R, L), 0.0), 180.0);
  float sunGlint = pow(max(dot(R, L), 0.0), 18.0);

  float sssView = pow(clamp(dot(V, -L + N * 0.45), 0.0, 1.0), 3.0);
  float sssCrest = clamp((vCrest + 0.5) * 0.32, 0.0, 1.0);
  vec3 waterBody = uDeepCol * (0.45 + 0.55 * max(dot(N, L), 0.0))
                 + uSssCol * (0.28 * sssCrest + 0.65 * sssView * sssCrest);

  vec3 col = mix(waterBody, skyRefl, clamp(fresnel * 1.1, 0.0, 0.95));
  col += uSunCol * (1.85 * sunSpec + 0.22 * sunGlint * fresnel);

  float foamMask = smoothstep(0.32, 0.92, vFoam);
  vec3 foamCol = mix(vec3(0.92, 0.96, 1.0) * (0.55 + 0.45 * max(dot(N, L), 0.15)),
                     vec3(0.15, 0.95, 1.0) * 1.45, uBioMode);
  col = mix(col, foamCol, foamMask * 0.82);

  // Stark glowing neon crimson/amber error overlay showing exact |eta_DIA - eta_WRT| mis-prediction!
  if (uErrMode > 0.5) {{
    float errGlow = smoothstep(0.65, 4.2, vErrH);
    vec3 errCol = mix(vec3(1.4, 0.25, 0.05), vec3(2.2, 0.08, 0.55), errGlow);
    col = mix(col, errCol, errGlow * 0.82);
  }}

  float fog = 1.0 - exp(-pow(dist * 0.0052, 2.0));
  col = mix(col, uSkyHor, clamp(fog, 0.0, 0.96));

  col = col / (col + vec3(0.75));
  col = pow(max(col, 0.0), vec3(1.0 / 2.05));
  fragColor = vec4(col, 1.0);
}}`;

// 3D Glowing Spectral S_nl4(kx, ky) Landscape Shader — STARK visual proof of DIA breakdown!
const SPEC3D_VS = `#version 300 es
precision highp float;
layout(location=0) in vec2 aPos;
uniform mat4 uVP;
uniform sampler2D uSpecTex;
out float vVal;
out float vRad;
out vec2 vPolar;

float sampleS(vec2 p) {{
  float r = length(p) / 145.0;
  if (r > 1.0) return 0.0;
  float ang = atan(p.y, p.x);
  if (ang < 0.0) ang += 6.2831853;
  float u = ang / 6.2831853;
  // R channel stores (S_norm * 0.5 + 0.5) in [0..1]
  float raw = texture(uSpecTex, vec2(u, r)).r;
  return (raw - 0.5) * 2.0;
}}

void main() {{
  float r = length(aPos) / 145.0;
  float v = sampleS(aPos);
  float sgn = v >= 0.0 ? 1.0 : -1.0;
  float h = sgn * pow(abs(v), 0.65) * 34.0;
  vVal = v;
  vRad = r;
  vPolar = aPos;
  gl_Position = uVP * vec4(aPos.x, h, aPos.y, 1.0);
}}`;

const SPEC3D_FS = `#version 300 es
precision highp float;
in float vVal;
in float vRad;
in vec2 vPolar;
out vec4 fragColor;

void main() {{
  if (vRad > 1.02) discard;
  float av = pow(abs(vVal), 0.65);
  vec3 base = vec3(0.04, 0.06, 0.11);
  vec3 gainCol = mix(vec3(0.95, 0.22, 0.15), vec3(1.0, 0.88, 0.25), clamp(av * 1.25, 0.0, 1.0));
  vec3 lossCol = mix(vec3(0.08, 0.30, 0.95), vec3(0.18, 0.92, 1.0), clamp(av * 1.25, 0.0, 1.0));
  vec3 col = mix(base, (vVal >= 0.0 ? gainCol : lossCol), smoothstep(0.03, 0.65, av));

  // Neon polar compass rings & spokes + contour lines
  float ring = abs(fract(vRad * 4.0) - 0.5);
  float contour = abs(fract(abs(vVal) * 8.0) - 0.5);
  float ang = atan(vPolar.y, vPolar.x);
  float spoke = abs(fract(ang / 0.5235988) - 0.5);
  if (ring < 0.025 || spoke < 0.015) col += vec3(0.12, 0.18, 0.28);
  if (contour < 0.045 && av > 0.08) col += vec3(0.28, 0.28, 0.30);
  if (vRad > 0.985) col = vec3(0.45, 0.72, 1.0);
  fragColor = vec4(col, 1.0);
}}`;

function compileProg(vsSrc, fsSrc) {{
  const vs = gl.createShader(gl.VERTEX_SHADER); gl.shaderSource(vs, vsSrc); gl.compileShader(vs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(vs));
  const fs = gl.createShader(gl.FRAGMENT_SHADER); gl.shaderSource(fs, fsSrc); gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(fs));
  const p = gl.createProgram(); gl.attachShader(p, vs); gl.attachShader(p, fs); gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}

const skyProg = compileProg(SKY_VS, SKY_FS);
const oceanProg = compileProg(OCEAN_VS, OCEAN_FS);
const specProg = compileProg(SPEC3D_VS, SPEC3D_FS);
const specTex = gl.createTexture();
gl.bindTexture(gl.TEXTURE_2D, specTex);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
const specTexBuf = new Uint8Array(36 * 18 * 4);

// Build 160x160 ocean mesh covering 320m x 320m physical ocean patch!
const GRID = 160;
const SIZE = 320.0;
const verts = new Float32Array((GRID + 1) * (GRID + 1) * 2);
let vi = 0;
for (let j = 0; j <= GRID; j++) {{
  for (let i = 0; i <= GRID; i++) {{
    verts[vi++] = (i / GRID - 0.5) * SIZE;
    verts[vi++] = (j / GRID - 0.5) * SIZE;
  }}
}}
const indices = new Uint32Array(GRID * GRID * 6);
let ii = 0;
for (let j = 0; j < GRID; j++) {{
  for (let i = 0; i < GRID; i++) {{
    const a = j * (GRID + 1) + i;
    const b = a + 1;
    const c = a + (GRID + 1);
    const d = c + 1;
    indices[ii++] = a; indices[ii++] = c; indices[ii++] = b;
    indices[ii++] = b; indices[ii++] = c; indices[ii++] = d;
  }}
}}

const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
const vbo = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vbo); gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
const ibo = gl.createBuffer(); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
const skyVao = gl.createVertexArray();

const uSky = {{
  camPos: gl.getUniformLocation(skyProg, 'uCamPos'),
  camFwd: gl.getUniformLocation(skyProg, 'uCamFwd'),
  camRight: gl.getUniformLocation(skyProg, 'uCamRight'),
  camUp: gl.getUniformLocation(skyProg, 'uCamUp'),
  aspect: gl.getUniformLocation(skyProg, 'uAspect'),
  sunDir: gl.getUniformLocation(skyProg, 'uSunDir'),
  skyTop: gl.getUniformLocation(skyProg, 'uSkyTop'),
  skyHor: gl.getUniformLocation(skyProg, 'uSkyHor'),
  sunCol: gl.getUniformLocation(skyProg, 'uSunCol'),
}};

const uOc = {{
  vp: gl.getUniformLocation(oceanProg, 'uVP'),
  time: gl.getUniformLocation(oceanProg, 'uTime'),
  ampScale: gl.getUniformLocation(oceanProg, 'uAmpScale'),
  errMode: gl.getUniformLocation(oceanProg, 'uErrMode'),
  waveA: gl.getUniformLocation(oceanProg, 'uWaveA'),
  waveP: gl.getUniformLocation(oceanProg, 'uWaveP'),
  refWaveA: gl.getUniformLocation(oceanProg, 'uRefWaveA'),
  refWaveP: gl.getUniformLocation(oceanProg, 'uRefWaveP'),
  camPos: gl.getUniformLocation(oceanProg, 'uCamPos'),
  sunDir: gl.getUniformLocation(oceanProg, 'uSunDir'),
  skyTop: gl.getUniformLocation(oceanProg, 'uSkyTop'),
  skyHor: gl.getUniformLocation(oceanProg, 'uSkyHor'),
  sunCol: gl.getUniformLocation(oceanProg, 'uSunCol'),
  deepCol: gl.getUniformLocation(oceanProg, 'uDeepCol'),
  sssCol: gl.getUniformLocation(oceanProg, 'uSssCol'),
  bioMode: gl.getUniformLocation(oceanProg, 'uBioMode'),
}};
const uSp = {{
  vp: gl.getUniformLocation(specProg, 'uVP'),
  tex: gl.getUniformLocation(specProg, 'uSpecTex'),
}};

const THEMES = [
  // 0: Golden Sunset
  {{ sunDir: [-0.65, 0.22, -0.72], skyTop: [0.06, 0.14, 0.34], skyHor: [0.95, 0.48, 0.24], sunCol: [1.55, 0.85, 0.42], deepCol: [0.02, 0.09, 0.18], sssCol: [0.08, 0.48, 0.52], bio: 0.0 }},
  // 1: Pacific Noon
  {{ sunDir: [-0.45, 0.68, -0.58], skyTop: [0.10, 0.36, 0.72], skyHor: [0.68, 0.84, 0.96], sunCol: [1.35, 1.30, 1.18], deepCol: [0.01, 0.12, 0.24], sssCol: [0.04, 0.62, 0.65], bio: 0.0 }},
  // 2: Moonlit Twilight
  {{ sunDir: [-0.55, 0.35, -0.75], skyTop: [0.01, 0.03, 0.09], skyHor: [0.10, 0.18, 0.34], sunCol: [0.65, 0.82, 1.15], deepCol: [0.005, 0.025, 0.07], sssCol: [0.04, 0.22, 0.42], bio: 0.0 }},
  // 3: Bioluminescent Night
  {{ sunDir: [-0.50, 0.30, -0.80], skyTop: [0.008, 0.015, 0.05], skyHor: [0.03, 0.10, 0.22], sunCol: [0.35, 0.85, 1.15], deepCol: [0.005, 0.03, 0.08], sssCol: [0.02, 0.78, 0.95], bio: 1.0 }},
];

// Matrix helpers (column-major)
function mul4(a, b) {{
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  return o;
}}
function perspective(fovY, asp, zn, zf) {{
  const f = 1.0 / Math.tan(fovY * 0.5);
  const o = new Float32Array(16);
  o[0] = f / asp; o[5] = f; o[10] = (zf + zn) / (zn - zf); o[11] = -1; o[14] = (2 * zf * zn) / (zn - zf);
  return o;
}}
function lookAt(eye, tgt, up) {{
  let zx = eye[0]-tgt[0], zy = eye[1]-tgt[1], zz = eye[2]-tgt[2];
  let zl = Math.hypot(zx, zy, zz); zx /= zl; zy /= zl; zz /= zl;
  let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
  let xl = Math.hypot(xx, xy, xz); xx /= xl; xy /= xl; xz /= xl;
  let yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
  const o = new Float32Array(16);
  o[0]=xx; o[1]=yx; o[2]=zx; o[4]=xy; o[5]=yy; o[6]=zy; o[8]=xz; o[9]=yz; o[10]=zz;
  o[12]=-(xx*eye[0]+xy*eye[1]+xz*eye[2]);
  o[13]=-(yx*eye[0]+yy*eye[1]+yz*eye[2]);
  o[14]=-(zx*eye[0]+zy*eye[1]+zz*eye[2]);
  o[15]=1;
  return {{ mat: o, fwd: [-zx,-zy,-zz], right: [xx,xy,xz], up: [yx,yy,yz] }};
}}

// Mouse controls
let drag = false, lx = 0, ly = 0;
canvas.onmousedown = e => {{ drag = true; lx = e.clientX; ly = e.clientY; }};
window.onmouseup = () => {{ drag = false; }};
window.onmousemove = e => {{
  if (!drag) return;
  yaw += (e.clientX - lx) * 0.0065;
  pitch = Math.max(0.08, Math.min(1.45, pitch + (e.clientY - ly) * 0.0065));
  lx = e.clientX; ly = e.clientY;
}};
canvas.onwheel = e => {{
  e.preventDefault();
  camDist = Math.max(36, Math.min(220, camDist * (e.deltaY > 0 ? 1.08 : 0.92)));
}};

function resize() {{
  canvas.width = window.innerWidth * devicePixelRatio;
  canvas.height = window.innerHeight * devicePixelRatio;
}}
window.onresize = resize;
resize();

const waveABuf = new Float32Array(N_COMP * 4);
const wavePBuf = new Float32Array(N_COMP);
const refABuf  = new Float32Array(N_COMP * 4);
const refPBuf  = new Float32Array(N_COMP);

function fillWaveBuf(compA, compB, frac, outA, outP) {{
  for (let i = 0; i < N_COMP; i++) {{
    const a = compA[i], b = compB[i];
    outA[4*i+0] = (1 - frac) * a[0] + frac * b[0];
    outA[4*i+1] = (1 - frac) * a[1] + frac * b[1];
    outA[4*i+2] = (1 - frac) * a[2] + frac * b[2];
    outA[4*i+3] = (1 - frac) * a[3] + frac * b[3];
    outP[i] = a[4];
  }}
}}

function uploadSpecTex(pack) {{
  const vals = pack[1]; // 18 freqs x 36 dirs in [-100..100]
  for (let fi = 0; fi < 18; fi++) {{
    for (let ti = 0; ti < 36; ti++) {{
      const v = vals[fi * 36 + ti] / 100.0;
      const b = Math.max(0, Math.min(255, Math.round((v * 0.5 + 0.5) * 255)));
      const idx = (fi * 36 + ti) * 4;
      specTexBuf[idx] = b; specTexBuf[idx+1] = b; specTexBuf[idx+2] = b; specTexBuf[idx+3] = 255;
    }}
  }}
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, specTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 36, 18, 0, gl.RGBA, gl.UNSIGNED_BYTE, specTexBuf);
}}

function renderSpec3D(vx, vy, vw, vh, vp, pack) {{
  gl.viewport(vx, vy, vw, vh);
  gl.scissor(vx, vy, vw, vh);
  gl.enable(gl.SCISSOR_TEST);
  gl.clearColor(0.03, 0.05, 0.09, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);
  gl.useProgram(specProg);
  gl.bindVertexArray(vao);
  uploadSpecTex(pack);
  gl.uniformMatrix4fv(uSp.vp, false, vp);
  gl.uniform1i(uSp.tex, 0);
  gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
}}

// Polar HUD Canvas Renderer
const pCv = document.getElementById('polarCv');
const pCtx = pCv.getContext('2d');
function drawPolarHud(fr) {{
  const W = pCv.width, H = pCv.height, cx = W/2, cy = H/2, R = W*0.44;
  pCtx.fillStyle = '#050912';
  pCtx.fillRect(0, 0, W, H);

  const pack = (polarMode === 'E') ? fr.ew : fr.sw;
  const vals = pack[1]; // 18 x 36 quantized [-100..100]
  const nF = 18, nT = 36;
  const dth = (2 * Math.PI) / nT;
  for (let fi = 0; fi < nF; fi++) {{
    const r0 = (fi / nF) * R, r1 = ((fi + 1) / nF) * R;
    for (let ti = 0; ti < nT; ti++) {{
      const v = vals[fi * nT + ti] / 100.0;
      if (Math.abs(v) < 0.03) continue;
      if (polarMode === 'E') {{
        const a = Math.min(1, Math.pow(v, 0.55));
        pCtx.fillStyle = `rgba(${{Math.round(56 + 199*a)}}, ${{Math.round(189 + 55*a)}}, 248, ${{0.18 + 0.82*a}})`;
      }} else {{
        const a = Math.min(1, Math.pow(Math.abs(v), 0.6));
        pCtx.fillStyle = v > 0 ? `rgba(244, 63, 94, ${{0.2 + 0.8*a}})` : `rgba(129, 140, 248, ${{0.2 + 0.8*a}})`;
      }}
      pCtx.beginPath();
      pCtx.arc(cx, cy, r1, ti*dth - Math.PI/2, (ti+1)*dth - Math.PI/2);
      pCtx.arc(cx, cy, r0, (ti+1)*dth - Math.PI/2, ti*dth - Math.PI/2, true);
      pCtx.closePath();
      pCtx.fill();
    }}
  }}
  // Polar grid rings
  pCtx.strokeStyle = 'rgba(255,255,255,0.14)';
  pCtx.lineWidth = 1;
  [0.33, 0.66, 1.0].forEach(r => {{ pCtx.beginPath(); pCtx.arc(cx, cy, R*r, 0, Math.PI*2); pCtx.stroke(); }});
  pCtx.fillStyle = '#94a3b8'; pCtx.font = '10px monospace'; pCtx.textAlign = 'center';
  pCtx.fillText('N', cx, 12); pCtx.fillText('S', cx, H - 4);
  pCtx.fillText('E', W - 9, cy + 3); pCtx.fillText('W', 9, cy + 3);
}}

function renderViewport(vx, vy, vw, vh, cam, vp, th, tSec, compA, compB, frac, errMode, refA, refB) {{
  gl.viewport(vx, vy, vw, vh);
  gl.scissor(vx, vy, vw, vh);
  gl.enable(gl.SCISSOR_TEST);
  gl.clear(gl.DEPTH_BUFFER_BIT);

  // 1. Sky dome
  gl.disable(gl.DEPTH_TEST);
  gl.useProgram(skyProg);
  gl.bindVertexArray(skyVao);
  gl.uniform3fv(uSky.camPos, cam.eye);
  gl.uniform3fv(uSky.camFwd, cam.fwd);
  gl.uniform3fv(uSky.camRight, cam.right);
  gl.uniform3fv(uSky.camUp, cam.up);
  gl.uniform1f(uSky.aspect, vw / Math.max(vh, 1));
  gl.uniform3fv(uSky.sunDir, th.sunDir);
  gl.uniform3fv(uSky.skyTop, th.skyTop);
  gl.uniform3fv(uSky.skyHor, th.skyHor);
  gl.uniform3fv(uSky.sunCol, th.sunCol);
  gl.drawArrays(gl.TRIANGLES, 0, 3);

  // 2. 3D Ocean Surface
  gl.enable(gl.DEPTH_TEST);
  gl.useProgram(oceanProg);
  gl.bindVertexArray(vao);
  gl.uniformMatrix4fv(uOc.vp, false, vp);
  gl.uniform1f(uOc.time, tSec);
  gl.uniform1f(uOc.ampScale, ampScale);
  gl.uniform1f(uOc.errMode, errMode ? 1.0 : 0.0);
  gl.uniform3fv(uOc.camPos, cam.eye);
  gl.uniform3fv(uOc.sunDir, th.sunDir);
  gl.uniform3fv(uOc.skyTop, th.skyTop);
  gl.uniform3fv(uOc.skyHor, th.skyHor);
  gl.uniform3fv(uOc.sunCol, th.sunCol);
  gl.uniform3fv(uOc.deepCol, th.deepCol);
  gl.uniform3fv(uOc.sssCol, th.sssCol);
  gl.uniform1f(uOc.bioMode, th.bio);
  fillWaveBuf(compA, compB, frac, waveABuf, wavePBuf);
  gl.uniform4fv(uOc.waveA, waveABuf);
  gl.uniform1fv(uOc.waveP, wavePBuf);
  if (errMode && refA && refB) {{
    fillWaveBuf(refA, refB, frac, refABuf, refPBuf);
    gl.uniform4fv(uOc.refWaveA, refABuf);
    gl.uniform1fv(uOc.refWaveP, refPBuf);
  }}
  gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_INT, 0);
}}

// Initialize default split-screen hurricane collision view!
sel.value = String(caseIdx);
document.getElementById('ampSlider').value = String(ampScale);
document.getElementById('ampLbl').textContent = ampScale.toFixed(1) + '×';
setView('split');
setPolarMode('S');

let lastTs = 0;
function loop(ts) {{
  const dt = lastTs ? Math.min(0.05, (ts - lastTs) * 0.001) : 0.016;
  lastTs = ts;
  const c = DATA.cases[caseIdx];
  const nF = c.frames.length;
  if (evoPlay) {{
    frameF += dt * 0.95;
    if (frameF > nF - 1) frameF = 0.0;
    document.getElementById('tSlider').value = frameF.toFixed(2);
  }}

  const i0 = Math.min(nF - 1, Math.floor(frameF));
  const i1 = Math.min(nF - 1, i0 + 1);
  const frac = frameF - i0;
  const f0 = c.frames[i0], f1 = c.frames[i1];

  const tHr = (1 - frac) * f0.t + frac * f1.t;
  const wHs = (1 - frac) * f0.w_hs + frac * f1.w_hs;
  const wTp = (1 - frac) * f0.w_tp + frac * f1.w_tp;
  const dHs = (1 - frac) * f0.d_hs + frac * f1.d_hs;
  const dTp = (1 - frac) * f0.d_tp + frac * f1.d_tp;
  document.getElementById('tLbl').textContent = `t = ${{tHr.toFixed(1)}} h`;
  document.getElementById('mWrt').textContent = `Hs ${{wHs.toFixed(2)}}m • Tp ${{wTp.toFixed(1)}}s`;
  document.getElementById('mDia').textContent = `Hs ${{dHs.toFixed(2)}}m • Tp ${{dTp.toFixed(1)}}s`;

  const distNow = viewMode === 'spec3d' ? Math.max(camDist, 155.0) : camDist;
  const pitchNow = viewMode === 'spec3d' ? Math.max(pitch, 0.58) : pitch;
  const eye = [
    Math.cos(pitchNow) * Math.sin(yaw) * distNow,
    Math.sin(pitchNow) * distNow + 3.0,
    Math.cos(pitchNow) * Math.cos(yaw) * distNow,
  ];
  const la = lookAt(eye, [0, 0, 0], [0, 1, 0]);
  const cam = {{ eye, fwd: la.fwd, right: la.right, up: la.up }};
  const th = THEMES[themeIdx];
  const tSec = ts * 0.0012;
  const W = canvas.width, H = canvas.height;

  if (viewMode === 'single') {{
    const vp = mul4(perspective(0.88, W / Math.max(H, 1), 0.5, 900.0), la.mat);
    renderViewport(0, 0, W, H, cam, vp, th, tSec, f0.cw, f1.cw, frac, false, null, null);
  }} else if (viewMode === 'split') {{
    const hw = Math.floor(W / 2);
    const vp = mul4(perspective(0.88, hw / Math.max(H, 1), 0.5, 900.0), la.mat);
    renderViewport(0, 0, hw, H, cam, vp, th, tSec, f0.cw, f1.cw, frac, false, null, null);
    renderViewport(hw, 0, W - hw, H, cam, vp, th, tSec, f0.cd, f1.cd, frac, showErrGlow, f0.cw, f1.cw);
  }} else {{
    const hw = Math.floor(W / 2);
    const vp = mul4(perspective(0.82, hw / Math.max(H, 1), 0.5, 900.0), la.mat);
    renderSpec3D(0, 0, hw, H, vp, f0.sw);
    renderSpec3D(hw, 0, W - hw, H, vp, f0.sd);
  }}

  drawPolarHud(f0);
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""

with open("web/wave_3d_tank.html", "w", encoding="utf-8") as f:
    f.write(html)
print(f"[build_3d_tank] Wrote web/wave_3d_tank.html ({len(html)/1024:.1f} KB)")
