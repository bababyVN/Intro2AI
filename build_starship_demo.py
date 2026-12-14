"""Generate an epic 100%-scale SpaceX Starship & Super Heavy orbital mission demo (900+ km downrange, 215+ km apogee, Mechazilla Chopstick Catch + Ship Belly-Flop Flip)."""

from __future__ import annotations

import argparse
import json
import os
import numpy as np

from rocket3d.config import Rocket3DConfig
from rocket3d.controllers import LQR3DController

STARSHIP_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpaceX Starship 100% Scale Orbital Launch &amp; Catch · Group 18 HUST</title>
<style>
:root{
  --bg:#020612;--panel:rgba(6,12,24,0.82);--border:rgba(148,163,184,0.22);
  --cyan:#38bdf8;--amber:#f59e0b;--red:#ef4444;--green:#10b981;--text:#f8fafc;--muted:#94a3b8;
}
*{box-sizing:border-box;user-select:none}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow:hidden}
#viewport{position:fixed;inset:0;display:grid;grid-template-columns:1fr}
#viewport.split{grid-template-columns:1fr 1fr;gap:2px;background:#0f172a}
.cam-pane{position:relative;width:100%;height:100%;overflow:hidden}
.cam-pane canvas{display:block;width:100%;height:100%}

.topbar{
  position:fixed;top:12px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:center;
  pointer-events:none;z-index:20;gap:10px;flex-wrap:wrap;
}
.brand,.top-controls{
  pointer-events:auto;background:var(--panel);backdrop-filter:blur(14px);
  border:1px solid var(--border);border-radius:10px;padding:7px 12px;display:flex;align-items:center;gap:10px;flex-wrap:wrap;
}
.dot{width:9px;height:9px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
.brand h1{font-size:13px;letter-spacing:.10em;text-transform:uppercase;margin:0;font-weight:800}
.brand span{font-size:11px;color:var(--muted)}
.phase-pill{
  padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  background:rgba(56,189,248,0.16);color:var(--cyan);border:1px solid rgba(56,189,248,0.35);
}
.phase-pill.landed{background:rgba(16,185,129,0.2);color:var(--green);border-color:rgba(16,185,129,0.5)}
.phase-pill.crash{background:rgba(239,68,68,0.2);color:var(--red);border-color:rgba(239,68,68,0.5)}
.phase-pill.orbit{background:rgba(245,158,11,0.2);color:var(--amber);border-color:rgba(245,158,11,0.5)}
.phase-pill.plasma{background:rgba(249,115,22,0.25);color:#fdba74;border-color:rgba(249,115,22,0.6)}

select,button{
  font:inherit;font-size:11.5px;color:var(--text);background:rgba(15,23,42,0.92);
  border:1px solid var(--border);border-radius:6px;padding:5px 9px;cursor:pointer;transition:.15s;
}
select:hover,button:hover:not(:disabled){border-color:var(--cyan);background:rgba(30,41,59,0.95)}
button:disabled{opacity:.4;cursor:default}
button.primary{background:linear-gradient(135deg,#0284c7,#0b2a5b);border-color:rgba(56,189,248,0.6);font-weight:700;padding:6px 13px}
button.active{background:rgba(56,189,248,0.22);border-color:var(--cyan);color:var(--cyan);font-weight:700}

.timeline{
  position:fixed;top:62px;left:14px;z-index:18;display:flex;gap:5px;pointer-events:none;flex-wrap:wrap;
}
.tstep{
  font-size:10.5px;padding:3px 8px;border-radius:6px;background:rgba(6,12,24,0.78);
  border:1px solid var(--border);color:var(--muted);letter-spacing:.04em;
}
.tstep.on{color:#fff;border-color:var(--cyan);background:rgba(2,132,199,0.32);font-weight:700}
.tstep.done{color:var(--green);border-color:rgba(16,185,129,0.45)}

.banner{
  position:fixed;top:98px;left:50%;transform:translateX(-50%);z-index:25;pointer-events:none;
  background:rgba(4,9,20,0.90);backdrop-filter:blur(10px);border:1px solid var(--border);
  border-radius:999px;padding:7px 20px;font-size:13px;font-weight:700;letter-spacing:.06em;
  opacity:0;transition:opacity .3s;white-space:nowrap;
}
.banner.show{opacity:1}
.pane-label{
  position:absolute;top:98px;left:14px;z-index:15;background:var(--panel);border:1px solid var(--border);
  padding:4px 10px;border-radius:6px;font-size:11.5px;font-weight:700;color:var(--cyan);pointer-events:none;
}

.hud-bottom{
  position:fixed;bottom:12px;left:14px;right:14px;display:flex;justify-content:space-between;align-items:flex-end;
  gap:12px;pointer-events:none;z-index:20;flex-wrap:wrap;
}
.hud-card{
  pointer-events:auto;background:var(--panel);backdrop-filter:blur(14px);
  border:1px solid var(--border);border-radius:12px;padding:10px 14px;
}
.spacex-telem{display:flex;align-items:center;gap:16px}
.stage-block{display:flex;align-items:center;gap:12px}
.stage-title{font-size:10px;font-weight:800;letter-spacing:.12em;color:var(--cyan);text-transform:uppercase;margin-bottom:3px}
.telem-grid{display:grid;grid-template-columns:repeat(4,minmax(76px,1fr));gap:10px}
.gauge{display:flex;flex-direction:column;gap:1px}
.gauge .lbl{font-size:9.5px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
.gauge .val{font-size:19px;font-weight:800;font-variant-numeric:tabular-nums;color:#fff}
.gauge .unit{font-size:10.5px;color:var(--cyan);margin-left:2px}
.bar-wrap{width:100%;height:5px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;margin-top:3px}
.bar-fill{height:100%;width:0%;background:linear-gradient(90deg,#38bdf8,#10b981);transition:width .06s}
.bar-fill.ch4{background:linear-gradient(90deg,#f59e0b,#38bdf8)}
.engine-ring{display:block}

.mission-ctrl{display:flex;flex-direction:column;gap:7px;min-width:360px}
.slider-row{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.sl{display:flex;flex-direction:column;gap:2px}
.sl label{display:flex;justify-content:space-between;font-size:10.5px;color:var(--muted)}
.sl output{color:var(--cyan);font-weight:600;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--cyan);margin:0}
.btn-row{display:flex;gap:5px;flex-wrap:wrap;align-items:center}

.scale-badge{
  font-size:10.5px;color:#e2e8f0;background:rgba(15,23,42,0.85);padding:3px 8px;border-radius:5px;border:1px solid rgba(56,189,248,0.28);
  font-variant-numeric:tabular-nums;
}
.xray-dock{
  position:fixed;top:64px;right:14px;width:274px;z-index:22;pointer-events:auto;
  background:var(--panel);backdrop-filter:blur(14px);border:1px solid var(--border);
  border-radius:12px;padding:10px 12px;display:flex;flex-direction:column;gap:8px;
}
.xray-dock.hidden{display:none}
.xray-hdr{display:flex;justify-content:space-between;align-items:center;font-size:10.5px;font-weight:800;letter-spacing:.1em;color:var(--cyan);text-transform:uppercase}
.cbf-pill{padding:2px 7px;border-radius:999px;font-size:9.5px;font-weight:800;background:rgba(16,185,129,0.16);color:var(--green);border:1px solid rgba(16,185,129,0.4)}
.cbf-pill.active{background:rgba(249,115,22,0.3);color:#fdba74;border-color:#f97316;box-shadow:0 0 8px rgba(249,115,22,0.6)}
.xray-dock canvas{display:block;width:100%;background:rgba(2,6,18,0.68);border:1px solid rgba(148,163,184,0.18);border-radius:7px}
.batch-summary{font-size:10.5px;line-height:1.35;color:#cbd5e1;font-variant-numeric:tabular-nums}
.batch-summary b{color:#fff}
</style>
</head>
<body>

<div id="viewport"></div>

<div class="topbar">
  <div class="brand">
    <div class="dot" id="live-dot"></div>
    <div>
      <h1>GROUP 18 HUST · SPACEX STARSHIP AI LAB</h1>
      <span>100% Scale (121m × 9m · 279 km Orbit · 920 km) · Res-PPO vs PID / LQR / PPO</span>
    </div>
    <span class="phase-pill" id="phase-pill">ON ORBITAL LAUNCH MOUNT A</span>
    <span class="scale-badge" id="met-clock">T-00:03</span>
  </div>

  <div class="top-controls">
    <select id="sel-track" title="Mission & AI Duel Mode">
      <option value="auto">Mode: Full 920 km Launch (Auto Cam)</option>
      <option value="duel_catch">AI Duel: Mechazilla Catch (Storm)</option>
      <option value="duel_sim2real">AI Duel: Sim-to-Real (50ms Lag + +22% Mass)</option>
      <option value="duel_flip">AI Duel: Starship Belly-Flop Flip</option>
      <option value="split">Split: Booster Catch | Ship 920 km</option>
      <option value="ship">Track: Starship S31 (920 km)</option>
      <option value="booster">Track: Super Heavy B14 (Catch)</option>
    </select>
    <select id="sel-cam" title="Camera view">
      <option value="auto">Cam: Auto Cinematic</option>
      <option value="chase">Cam: Booster / Ship Chase</option>
      <option value="onboard">Cam: Interstage / Flap View</option>
      <option value="tower">Cam: Mechazilla Catch Tower</option>
      <option value="orbit">Cam: Free Mouse Orbit</option>
    </select>
    <select id="sel-warp" title="Simulation Time Warp">
      <option value="auto">Warp: Auto</option>
      <option value="1">1x</option>
      <option value="5">5x</option>
      <option value="15">15x</option>
      <option value="40">40x</option>
    </select>
    <button id="b-vec" class="active" title="Show 3D Thrust / Wind Drag / RL Correction Vectors">Vectors: ON</button>
    <button id="b-xray" title="Toggle Live Neural Network & CBF X-Ray">AI X-Ray: OFF</button>
    <button id="b-audio" title="Synthesized 33-Raptor audio">Audio: OFF</button>
  </div>
</div>

<div class="timeline" id="timeline">
  <span class="tstep" data-st="ascent">1. 33-Raptor Liftoff</span>
  <span class="tstep" data-st="hotstage">2. Hot-Staging (74 km)</span>
  <span class="tstep" data-st="boostback">3. Booster Return &amp; Catch</span>
  <span class="tstep" data-st="orbit">4. Ship Orbit &amp; Starlink (215 km)</span>
  <span class="tstep" data-st="reentry">5. Mach 22 Plasma Re-entry</span>
  <span class="tstep" data-st="flip">6. Belly-Flop &amp; Flip Landing (920 km)</span>
</div>

<div class="banner" id="banner"></div>

<div class="xray-dock hidden" id="xray-dock">
  <div class="xray-hdr">
    <span>AI Neural X-Ray &amp; CBF</span>
    <span class="cbf-pill" id="cbf-pill">CBF: STANDBY</span>
  </div>
  <canvas id="cv-phase" width="248" height="114" title="Phase Portrait: Altitude vs Vertical Sink Speed"></canvas>
  <canvas id="cv-xray" width="248" height="106" title="Live MLP Neurons + PID vs Res-PPO Residual"></canvas>
  <div style="display:flex;gap:5px;align-items:center">
    <button id="b-batch" class="primary" style="flex:1;padding:5px 8px" title="Run 20 real physics landings comparing Ctl A vs Ctl B">Run 20x Batch</button>
    <button id="b-batch-s2r" title="Enable 50ms actuator delay + +-20% mass dispersion in batch">Sim2Real: OFF</button>
  </div>
  <div class="batch-summary" id="batch-summary">Click <b>Run 20x Batch</b> to benchmark Ctl A vs Ctl B live on 20 storm seeds in 0.2s.</div>
  <canvas id="cv-batch" width="248" height="92" style="display:none" title="20-Episode Touchdown Scatter (Pad Error vs Speed)"></canvas>
</div>

<div class="hud-bottom">
  <div class="hud-card spacex-telem">
    <div class="stage-block">
      <canvas id="cv-booster-eng" class="engine-ring" width="84" height="84" title="Super Heavy 33 Raptors"></canvas>
      <div>
        <div class="stage-title">SUPER HEAVY B14 (71m)</div>
        <div class="telem-grid">
          <div class="gauge"><span class="lbl">Altitude</span><div><span class="val" id="b-alt">0.0</span><span class="unit" id="b-alt-u">m</span></div></div>
          <div class="gauge"><span class="lbl">Speed</span><div><span class="val" id="b-spd">0</span><span class="unit">km/h</span></div></div>
          <div class="gauge"><span class="lbl">Downrange</span><div><span class="val" id="b-dr">0.0</span><span class="unit">km</span></div></div>
          <div class="gauge">
            <span class="lbl">LOX / CH4</span>
            <div><span class="val" id="b-fuel" style="font-size:15px">100%</span></div>
            <div class="bar-wrap"><div class="bar-fill" id="bar-bfuel"></div></div>
          </div>
        </div>
      </div>
    </div>

    <div style="width:1px;height:66px;background:var(--border)"></div>

    <div class="stage-block">
      <canvas id="cv-ship-eng" class="engine-ring" width="84" height="84" title="Starship 6 Raptors (3 RVac + 3 SL)"></canvas>
      <div>
        <div class="stage-title">STARSHIP S31 (50.3m)</div>
        <div class="telem-grid">
          <div class="gauge"><span class="lbl">Altitude</span><div><span class="val" id="s-alt">0.0</span><span class="unit" id="s-alt-u">m</span></div></div>
          <div class="gauge"><span class="lbl">Velocity</span><div><span class="val" id="s-spd">0</span><span class="unit" id="s-spd-u">km/h</span></div></div>
          <div class="gauge"><span class="lbl">Downrange</span><div><span class="val" id="s-dr">0.0</span><span class="unit">km</span></div></div>
          <div class="gauge">
            <span class="lbl">Peak G / Fuel</span>
            <div><span class="val" id="s-fuel" style="font-size:15px">100%</span></div>
            <div class="bar-wrap"><div class="bar-fill ch4" id="bar-sfuel"></div></div>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="hud-card mission-ctrl">
    <div class="slider-row">
      <div class="sl"><label>Wind X <output id="o-wx"></output></label><input id="s-wx" type="range" min="-8" max="8" step="0.2"></div>
      <div class="sl"><label>Wind Z <output id="o-wz"></output></label><input id="s-wz" type="range" min="-8" max="8" step="0.2"></div>
      <div class="sl"><label>Gusts <output id="o-gust"></output></label><input id="s-gust" type="range" min="0" max="2.5" step="0.1"></div>
    </div>
    <div class="btn-row">
      <select id="sel-ctl" title="Primary AI Controller (Ctl A)"></select>
      <select id="sel-ctl2" title="Duel Opponent AI Controller (Ctl B)"></select>
      <button id="b-launch" class="primary">Ignite &amp; Launch</button>
      <button id="b-skip-hs" title="Skip to Hot-Staging at 74 km">Jump: Hot-Stage</button>
      <button id="b-skip-catch" title="Skip to Super Heavy Mechazilla Catch">Jump: Catch</button>
      <button id="b-skip-entry" title="Skip to Starship Mach 22 Re-entry & Flip (700+ km)">Jump: Re-entry</button>
    </div>
  </div>
</div>

<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }
}
</script>
<script>
window.SPACEX_DATA = __SPACEX_JSON__;
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

/* ============================================================================
   1. CONSTANTS, REAL-WORLD 100% STARSHIP SPECS & GROUP-18 AI CONTROLLERS
   ============================================================================ */
const DATA = window.SPACEX_DATA;
const C = DATA.cfg;
const D2R = Math.PI / 180;
const R_EARTH = 6371000.0;        // True spherical Earth radius (m)
const G0 = 9.80665;
const CLIP = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const LERP = (a, b, t) => a + (b - a) * CLIP(t, 0, 1);
const F32 = Math.fround;
const GM = C.gimbal_max_deg * D2R;
const HH_RL = C.height / 2;

// Real Starship Block 1/2 100% Dimensions (meters)
const SH_H = 71.0;          // Super Heavy height
const SH_R = 4.5;           // 9.0 m diameter
const SS_H = 50.3;          // Starship height -> 121.3 m full stack
const SS_R = 4.5;           // 9.0 m diameter
const TOWER_H = 146.0;      // Mechazilla tower height
const CATCH_PIN_ALT = 112.0;// Chopstick catch pin world altitude (m)
const OLM_H = 22.0;         // Orbital Launch Mount deck height

/* ---------- RL & Classical Terminal Landing Controllers (Exact Python Parity) ---------- */
function quatToMat(q) {
  const [w, x, y, z] = q;
  const xx=x*x, yy=y*y, zz=z*z, xy=x*y, xz=x*z, yz=y*z, wx=w*x, wy=w*y, wz=w*z;
  return [
    [1-2*(yy+zz), 2*(xy-wz), 2*(xz+wy)],
    [2*(xy+wz), 1-2*(xx+zz), 2*(yz-wx)],
    [2*(xz-wy), 2*(yz+wx), 1-2*(xx+yy)]
  ];
}
function quatMul(a, b) {
  return [
    a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],
    a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],
    a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],
    a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0],
  ];
}
function quatStep(q, w, dt) {
  const ang = Math.hypot(w[0], w[1], w[2]) * dt;
  const half = 0.5 * ang;
  const sc = ang < 1e-8 ? 0.5 * dt : Math.sin(half) / ang * dt;
  const dq = [Math.cos(half), w[0]*sc, w[1]*sc, w[2]*sc];
  let qn = quatMul(q, dq);
  const n = Math.hypot(qn[0], qn[1], qn[2], qn[3]) || 1;
  qn = qn.map(v => v / n);
  return qn[0] < 0 ? qn.map(v => -v) : qn;
}
function axisAngleQuat(ax, ang) {
  const h = 0.5 * ang, s = Math.sin(h);
  const q = [Math.cos(h), ax[0]*s, ax[1]*s, ax[2]*s];
  return q[0] < 0 ? q.map(v => -v) : q;
}
function slerpQuat(q1, q2, t) {
  let dot = q1[0]*q2[0]+q1[1]*q2[1]+q1[2]*q2[2]+q1[3]*q2[3];
  let qb = dot < 0 ? q2.map(v => -v) : q2;
  const r = [LERP(q1[0],qb[0],t), LERP(q1[1],qb[1],t), LERP(q1[2],qb[2],t), LERP(q1[3],qb[3],t)];
  const n = Math.hypot(...r) || 1;
  return r.map(v => v / n);
}

function makeRL(spec) {
  let integ = 0;
  const ctl = {
    diag: null,
    reset() { integ = 0; ctl.diag = null; },
    act(obs) {
      let feat = obs, dragX = 0, dragZ = 0;
      const R0 = quatToMat(obs.slice(6, 10));
      const wx0 = obs[24]*8, wz0 = obs[25]*8, vx0 = obs[3]*10, vy0 = obs[4]*20, vz0 = obs[5]*10;
      const vrx0 = vx0 - wx0, vrz0 = vz0 - wz0, vmag0 = Math.hypot(vrx0, vy0, vrz0);
      dragX = -C.drag_k*vmag0*vrx0/500; dragZ = -C.drag_k*vmag0*vrz0/500;
      if (spec.kind === "res_ppo_pid_cbf") {
        const uy = R0[1][1], y = obs[1]*100;
        const fuel = obs[13]*C.fuel_mass, mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
        const h = Math.max(y - (HH_RL + zcg)*Math.max(uy, 0), 0);
        const db0 = R0[0][0]*dragX + R0[2][0]*dragZ, db2 = R0[0][2]*dragX + R0[2][2]*dragZ;
        feat = [...obs, h/100, vrx0/15, vrz0/15, dragX, dragZ, db0, db2, h < 15 ? 1 : 0].map(F32);
      }
      let h = feat.map((o, i) => F32(CLIP((o - spec.obs_mean[i])/Math.sqrt(spec.obs_var[i]+spec.obs_eps), -spec.obs_clip, spec.obs_clip)));
      const layers = spec.actor, isRelu = spec.kind.includes("relu");
      let neurons = [];
      for (let l = 0; l < layers.length; l++) {
        const { W, b } = layers[l], o = new Array(W.length);
        for (let r = 0; r < W.length; r++) {
          let s = F32(b[r]); const row = W[r];
          for (let c = 0; c < row.length; c++) s += F32(row[c]) * h[c];
          s = F32(s);
          o[r] = l < layers.length - 1 ? (isRelu ? Math.max(0, s) : F32(Math.tanh(s))) : s;
        }
        h = o;
        if (l === 0) neurons = h.slice(0, 20);
      }
      if (spec.kind === "res_ppo_pid_cbf") {
        const p = spec.pid_params, d0 = CLIP(h[0], -1, 1), d1 = CLIP(h[1], -1, 1), d2 = CLIP(h[2], -1, 1);
        const x = obs[0]*50, y = obs[1]*100, z = obs[2]*50, vx = obs[3]*10, vy = obs[4]*20, vz = obs[5]*10;
        const q = obs.slice(6, 10), om = obs.slice(10, 13), fuel = obs[13]*C.fuel_mass;
        const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
        const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
        const hgt = Math.max(y - (HH_RL + zcg)*Math.max(u[1], 0), 0);
        const vt = -Math.max(Math.sqrt(2*p.a_dec*Math.max(hgt - 1, 0)), p.v_floor);
        const ev = vt - vy;
        integ = CLIP(integ + ev*C.dt, -3, 3) * 0.995;
        const Tcmd = mass*(C.g + p.kp_v*ev + p.ki_v*integ) / Math.max(u[1], 0.7);
        const pidThr = Tcmd / C.max_thrust, rlThr = spec.thr_scale * d0;
        const thrPreCbf = pidThr + rlThr;
        let thrCmd = thrPreCbf, cbfActive = false;
        const vs = -Math.max(0.95, Math.sqrt(2*2.2*Math.max(hgt - 1.2, 0)));
        if (spec.use_cbf) {
          if (hgt < 30 && vy < vs) {
            const tr = CLIP(mass*(C.g + 6.0*(vs - vy))/(Math.max(u[1], 0.65)*C.max_thrust), C.min_throttle, 1);
            if (tr > thrCmd + 1e-4) cbfActive = true;
            thrCmd = Math.max(thrCmd, tr);
          }
        }
        const on = thrCmd > p.off_thr, thr = CLIP(thrCmd, C.min_throttle, 1);
        const a0 = on ? C.off_threshold + (thr - C.min_throttle)/(1 - C.min_throttle)*(1 - C.off_threshold) : -1;
        const T = on ? thr*C.max_thrust : 0;
        const fade = CLIP((hgt - 3)/Math.max(p.h_fade, 1e-3), 0, 1);
        const pidAx = (-p.kx*x - p.kvx*vx)*fade, pidAz = (-p.kx*z - p.kvx*vz)*fade;
        const rlAx = spec.lat_scale * d1, rlAz = spec.lat_scale * d2;
        let ax = pidAx + rlAx, az = pidAz + rlAz;
        const ah = Math.hypot(ax, az), thLim = hgt < 6 ? 9.0*D2R : p.theta_max, ahMax = C.g*Math.tan(thLim);
        if (ah > ahMax) { ax *= ahMax/ah; az *= ahMax/ah; }
        const un = Math.hypot(ax, C.g, az) || 1, ud = [ax/un, C.g/un, az/un];
        const ew = [u[1]*ud[2]-u[2]*ud[1], u[2]*ud[0]-u[0]*ud[2], u[0]*ud[1]-u[1]*ud[0]];
        const eb = [R[0][0]*ew[0]+R[1][0]*ew[1]+R[2][0]*ew[2], 0, R[0][2]*ew[0]+R[1][2]*ew[1]+R[2][2]*ew[2]];
        const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcg**2 + fuel*C.tank_len**2/12 + fuel*(C.tank_center-zcg)**2;
        const iroll = 0.5*mass*C.body_radius**2;
        const tx = ilat*(p.kp_th*eb[0] - p.kd_th*om[0]), tz = ilat*(p.kp_th*eb[2] - p.kd_th*om[2]), ty = -iroll*p.kd_roll*om[1];
        const le = HH_RL+zcg, lr = HH_RL-zcg, sgm = Math.sin(GM);
        const sx = CLIP(tz/(le*Math.max(T,1)), -sgm, sgm), sz = CLIP(-tx/(le*Math.max(T,1)), -sgm, sgm);
        const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
        const txr = tx - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tz - (on ? le*T*Math.sin(a1*GM) : 0);
        ctl.diag = { kind: spec.kind, neurons, pidThr, rlThr, cbfActive, thrDeltaCbf: Math.max(0, thrCmd - thrPreCbf), pidAx, pidAz, rlAx, rlAz, dragX, dragZ, hgt, vy, vSafe: vs, thr: on ? thr : 0, ud };
        return [F32(a0), F32(a1), F32(a2), F32(CLIP(-tzr/(lr*C.rcs_force),-1,1)), F32(CLIP(txr/(lr*C.rcs_force),-1,1)), F32(CLIP(ty/(C.rcs_roll_arm*C.rcs_force),-1,1))];
      }
      const actOut = spec.kind === "sac_relu_tanh" ? h.slice(0, C.act_dim).map(v => F32(Math.tanh(v))) : (spec.kind === "td3_relu_tanh" ? h.map(v => F32(Math.tanh(v))) : h);
      const yCur = Math.max(obs[1]*100 - HH_RL, 0);
      ctl.diag = { kind: spec.kind, neurons, pidThr: 0, rlThr: (actOut[0]+1)*0.5, cbfActive: false, thrDeltaCbf: 0, pidAx: 0, pidAz: 0, rlAx: actOut[1]*3, rlAz: actOut[2]*3, dragX, dragZ, hgt: yCur, vy: obs[4]*20, vSafe: -Math.max(1.45, Math.sqrt(2*4.2*Math.max(yCur-0.6,0))), thr: Math.max(0, actOut[0]), ud: [0,1,0] };
      return actOut;
    }
  };
  return ctl;
}
class PID3D {
  constructor(p) { this.p = p; this.integ = 0; this.diag = null; }
  act(obs) {
    const p = this.p;
    const x=obs[0]*50, y=obs[1]*100, z=obs[2]*50, vx=obs[3]*10, vy=obs[4]*20, vz=obs[5]*10;
    const q=obs.slice(6,10), om=obs.slice(10,13), fuel=obs[13]*C.fuel_mass;
    const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
    const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
    const h = Math.max(y - (HH_RL + zcg)*Math.max(u[1], 0), 0);
    const vt = -Math.max(Math.sqrt(2*p.a_dec*Math.max(h-1, 0)), p.v_floor);
    const ev = vt - vy; this.integ = CLIP(this.integ + ev*C.dt, -3, 3)*0.995;
    const Tcmd = mass*(C.g + p.kp_v*ev + p.ki_v*this.integ)/Math.max(u[1], 0.7);
    const thrCmd = Tcmd/C.max_thrust, on = thrCmd > p.off_thr, thr = CLIP(thrCmd, C.min_throttle, 1);
    const a0 = on ? C.off_threshold + (thr-C.min_throttle)/(1-C.min_throttle)*(1-C.off_threshold) : -1;
    const T = on ? thr*C.max_thrust : 0;
    const fade = CLIP((h-3)/Math.max(p.h_fade, 1e-3), 0, 1);
    let ax = (-p.kx*x - p.kvx*vx)*fade, az = (-p.kx*z - p.kvx*vz)*fade;
    const ah = Math.hypot(ax, az), ahMax = C.g*Math.tan(p.theta_max);
    if (ah > ahMax) { ax*=ahMax/ah; az*=ahMax/ah; }
    const un = Math.hypot(ax, C.g, az)||1, ud = [ax/un, C.g/un, az/un];
    const ew = [u[1]*ud[2]-u[2]*ud[1], u[2]*ud[0]-u[0]*ud[2], u[0]*ud[1]-u[1]*ud[0]];
    const eb = [R[0][0]*ew[0]+R[1][0]*ew[1]+R[2][0]*ew[2], 0, R[0][2]*ew[0]+R[1][2]*ew[1]+R[2][2]*ew[2]];
    const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcg**2 + fuel*C.tank_len**2/12 + fuel*(C.tank_center-zcg)**2;
    const iroll = 0.5*mass*C.body_radius**2;
    const tx = ilat*(p.kp_th*eb[0] - p.kd_th*om[0]), tz = ilat*(p.kp_th*eb[2] - p.kd_th*om[2]), ty = -iroll*p.kd_roll*om[1];
    const le=HH_RL+zcg, lr=HH_RL-zcg, sgm=Math.sin(GM);
    const sx = CLIP(tz/(le*Math.max(T,1)), -sgm, sgm), sz = CLIP(-tx/(le*Math.max(T,1)), -sgm, sgm);
    const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
    const txr = tx - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tz - (on ? le*T*Math.sin(a1*GM) : 0);
    const wx0=obs[24]*8, wz0=obs[25]*8, vrx=vx-wx0, vrz=vz-wz0, vmag=Math.hypot(vrx,vy,vrz);
    this.diag = { kind: "pid3d", neurons: [], pidThr: thrCmd, rlThr: 0, cbfActive: false, thrDeltaCbf: 0, pidAx: ax, pidAz: az, rlAx: 0, rlAz: 0, dragX: -C.drag_k*vmag*vrx/500, dragZ: -C.drag_k*vmag*vrz/500, hgt: h, vy, vSafe: -Math.max(0.95, Math.sqrt(2*2.2*Math.max(h-1.2,0))), thr: on?thr:0, ud };
    return [F32(a0), F32(a1), F32(a2), F32(CLIP(-tzr/(lr*C.rcs_force),-1,1)), F32(CLIP(txr/(lr*C.rcs_force),-1,1)), F32(CLIP(ty/(C.rcs_roll_arm*C.rcs_force),-1,1))];
  }
}
class LQR3D {
  constructor(tbl) { this.tbl = tbl; this.diag = null; }
  act(obs) {
    const x=obs[0]*50, y=obs[1]*100, z=obs[2]*50, vx=obs[3]*10, vy=obs[4]*20, vz=obs[5]*10;
    const q=obs.slice(6,10), om=obs.slice(10,13), fuel=obs[13]*C.fuel_mass;
    const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
    const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
    const h = Math.max(y - (HH_RL + zcg)*Math.max(u[1], 0), 0);
    const idx = CLIP(Math.round(fuel/C.fuel_mass*10), 0, 10);
    const Kl = this.tbl.K_lat[idx], Kv = this.tbl.K_vert[idx];
    const vt = -Math.max(Math.sqrt(2*1.75*Math.max(h-1,0)), 1.45);
    const ades = -Kv[1]*(vy - vt);
    const Tcmd = mass*(C.g + ades)/Math.max(u[1], 0.7), thrCmd = Tcmd/C.max_thrust, on = thrCmd > 0.30;
    const thr = CLIP(thrCmd, C.min_throttle, 1);
    const a0 = on ? C.off_threshold + (thr-C.min_throttle)/(1-C.min_throttle)*(1-C.off_threshold) : -1;
    const T = on ? thr*C.max_thrust : 0;
    const tx_d = Math.asin(CLIP(u[0], -1, 1)), tz_d = Math.asin(CLIP(u[2], -1, 1));
    const ow = [R[0][0]*om[0]+R[0][1]*om[1]+R[0][2]*om[2], R[1][0]*om[0]+R[1][1]*om[1]+R[1][2]*om[2], R[2][0]*om[0]+R[2][1]*om[1]+R[2][2]*om[2]];
    const fade = CLIP((h-2.5)/2.5, 0, 1);
    const tzw = Kl[0]*(x*fade) + Kl[1]*(vx*fade) + Kl[2]*tx_d + Kl[3]*(-ow[2]);
    const txw = -(Kl[0]*(z*fade) + Kl[1]*(vz*fade) + Kl[2]*tz_d + Kl[3]*ow[0]);
    const tb0 = R[0][0]*txw + R[2][0]*tzw, tb2 = R[0][2]*txw + R[2][2]*tzw;
    const tb1 = -0.5*mass*C.body_radius**2 * 4.0 * om[1];
    const le=HH_RL+zcg, lr=HH_RL-zcg, sgm=Math.sin(GM);
    const sx = CLIP(tb2/(le*Math.max(T,1)), -sgm, sgm), sz = CLIP(-tb0/(le*Math.max(T,1)), -sgm, sgm);
    const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
    const txr = tb0 - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tb2 - (on ? le*T*Math.sin(a1*GM) : 0);
    const wx0=obs[24]*8, wz0=obs[25]*8, vrx=vx-wx0, vrz=vz-wz0, vmag=Math.hypot(vrx,vy,vrz);
    this.diag = { kind: "lqr3d", neurons: [], pidThr: thrCmd, rlThr: 0, cbfActive: false, thrDeltaCbf: 0, pidAx: txw*0.02, pidAz: tzw*0.02, rlAx: 0, rlAz: 0, dragX: -C.drag_k*vmag*vrx/500, dragZ: -C.drag_k*vmag*vrz/500, hgt: h, vy, vSafe: -Math.max(0.95, Math.sqrt(2*2.2*Math.max(h-1.2,0))), thr: on?thr:0, ud: [0,1,0] };
    return [F32(a0), F32(a1), F32(a2), F32(CLIP(-tzr/(lr*C.rcs_force),-1,1)), F32(CLIP(txr/(lr*C.rcs_force),-1,1)), F32(CLIP(tb1/(C.rcs_roll_arm*C.rcs_force),-1,1))];
  }
}
const CTL_LIST = [
  { id: "Res-PPO", label: "AI Terminal: Res-PPO (SOTA Hybrid + CBF)" },
  { id: "PID-3D", label: "AI Terminal: PID-3D (Classic)" },
  { id: "LQR-3D", label: "AI Terminal: LQR-3D (Optimal)" },
  { id: "SAC", label: "AI Terminal: SAC (Off-Policy RL)" },
  { id: "PPO", label: "AI Terminal: PPO (On-Policy RL)" },
];
function buildCtl(id) {
  if (id === "PID-3D") return new PID3D(DATA.pid);
  if (id === "LQR-3D") return new LQR3D(DATA.lqr);
  if (id === "Res-PPO" && !DATA.rl["Res-PPO"]) return makeRL(DATA.rl["PPO"]);
  return makeRL(DATA.rl[id]);
}

// Micro 6-DoF Sandbox Driver used during final 150 m Terminal Chopstick Catch & Ship Flip-Land (with optional Sim-to-Real lag & mass shift!)
class TerminalRLRunner {
  constructor(ctlId, wind, gsig, opts = {}) {
    this.ctl = buildCtl(ctlId);
    this.wind = [...wind]; this.gsig = gsig; this.gust = [0, 0];
    this.delaySteps = opts.delaySteps || 0;
    this.massScale = opts.massScale || 1.0;
    this.thrustScale = opts.thrustScale || 1.0;
    this.actQueue = Array.from({ length: this.delaySteps + 1 }, () => [0,0,0,0,0,0]);
    this.fuel = C.fuel_mass;
    this.pos = [0, 140, 0]; this.vel = [0, -14, 0];
    this.quat = [1, 0, 0, 0]; this.omega = [0, 0, 0];
    this.prev_act = [0,0,0,0,0,0];
    this.thr = 0.5; this.gx = 0; this.gz = 0;
    this.settle = 0; this.done = false; this.ok = false; this.td = null;
    this.lastDiag = null; this.traceHV = []; this.cbfCount = 0;
  }
  init(xOff, yRel, zOff, vx, vy, vz, tiltDeg, azRad, opts = null) {
    if (opts) {
      if (opts.delaySteps !== undefined) this.delaySteps = opts.delaySteps;
      if (opts.massScale !== undefined) this.massScale = opts.massScale;
      if (opts.thrustScale !== undefined) this.thrustScale = opts.thrustScale;
    }
    this.actQueue = Array.from({ length: this.delaySteps + 1 }, () => [0,0,0,0,0,0]);
    this.pos = [xOff, yRel, zOff];
    this.vel = [vx, vy, vz];
    this.quat = axisAngleQuat([Math.cos(azRad), 0, Math.sin(azRad)], tiltDeg * D2R);
    this.omega = [0, 0, 0];
    this.fuel = C.fuel_mass;
    this.settle = 0; this.done = false; this.ok = false; this.td = null;
    this.lastDiag = null; this.traceHV = []; this.cbfCount = 0;
  }
  obs() {
    const R = quatToMat(this.quat);
    const dm = C.dry_mass * this.massScale;
    const yg = this.pos[1] - R[1][1] * (this.fuel * C.tank_center / (dm + this.fuel));
    const L = C.leg_span;
    const legs = [yg+R[1][0]*L-R[1][1]*HH_RL, yg-R[1][0]*L-R[1][1]*HH_RL, yg+R[1][2]*L-R[1][1]*HH_RL, yg-R[1][2]*L-R[1][1]*HH_RL];
    const flags = legs.map(y => y < C.leg_sense_height ? 1 : 0);
    return [
      this.pos[0]/50, this.pos[1]/100, this.pos[2]/50,
      this.vel[0]/10, this.vel[1]/20, this.vel[2]/10,
      ...this.quat, ...this.omega, this.fuel / C.fuel_mass, ...flags, ...this.prev_act,
      (this.wind[0]+this.gust[0])/8, (this.wind[1]+this.gust[1])/8
    ].map(F32);
  }
  step(z1, z2) {
    if (this.done) return;
    const dt = C.dt, g = C.g;
    const aCmd = this.ctl.act(this.obs()).map(v => CLIP(v, -1, 1));
    let a = aCmd;
    if (this.delaySteps > 0) {
      this.actQueue.push(aCmd);
      a = this.actQueue.shift();
    }
    this.lastDiag = this.ctl.diag;
    if (this.lastDiag) {
      if (this.lastDiag.cbfActive) this.cbfCount++;
      this.traceHV.push([this.lastDiag.hgt, Math.abs(this.vel[1]), this.lastDiag.cbfActive]);
      if (this.traceHV.length > 350) this.traceHV.shift();
    }
    const hasFuel = this.fuel > 0;
    const on = a[0] >= C.off_threshold && hasFuel;
    const thr = on ? C.min_throttle + (1 - C.min_throttle)*(a[0] - C.off_threshold)/(1 - C.off_threshold) : 0;
    const gx = a[1]*GM, gz = a[2]*GM;
    const rx = hasFuel ? a[3] : 0, rz = hasFuel ? a[4] : 0, rr = hasFuel ? a[5] : 0;
    const dm = C.dry_mass * this.massScale;
    const mass = dm + this.fuel, zcgOld = this.fuel*C.tank_center/mass;
    const T = thr*C.max_thrust*this.thrustScale, Frx = rx*C.rcs_force, Frz = rz*C.rcs_force, Frr = rr*C.rcs_force;
    const FthB = [T*Math.sin(gx)*Math.cos(gz), T*Math.cos(gx)*Math.cos(gz), T*Math.sin(gz)];
    const Fb = [FthB[0]+Frx, FthB[1], FthB[2]+Frz];
    const R = quatToMat(this.quat);
    const Fw = [R[0][0]*Fb[0]+R[0][1]*Fb[1]+R[0][2]*Fb[2], R[1][0]*Fb[0]+R[1][1]*Fb[1]+R[1][2]*Fb[2], R[2][0]*Fb[0]+R[2][1]*Fb[1]+R[2][2]*Fb[2]];
    this.gust[0] += (-this.gust[0]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z1;
    this.gust[1] += (-this.gust[1]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z2;
    const rvx = this.vel[0]-(this.wind[0]+this.gust[0]), rvy = this.vel[1], rvz = this.vel[2]-(this.wind[1]+this.gust[1]);
    const rs = Math.hypot(rvx, rvy, rvz);
    const FaeroW = [-C.drag_k*rs*rvx, -C.drag_k*rs*rvy, -C.drag_k*rs*rvz];
    Fw[0]+=FaeroW[0]; Fw[1]+=FaeroW[1]; Fw[2]+=FaeroW[2];
    const FaeroB = [R[0][0]*FaeroW[0]+R[1][0]*FaeroW[1]+R[2][0]*FaeroW[2], R[0][1]*FaeroW[0]+R[1][1]*FaeroW[1]+R[2][1]*FaeroW[2], R[0][2]*FaeroW[0]+R[1][2]*FaeroW[1]+R[2][2]*FaeroW[2]];
    const r_eng=-(HH_RL+zcgOld), r_rcs=HH_RL-zcgOld, r_cp=C.z_cp-zcgOld;
    const taux = r_eng*FthB[2] + r_rcs*Frz + r_cp*FaeroB[2], tauy = C.rcs_roll_arm*Frr, tauz = -r_eng*FthB[0] - r_rcs*Frx - r_cp*FaeroB[0];
    const ilat = dm*C.height**2/12 + dm*zcgOld**2 + this.fuel*C.tank_len**2/12 + this.fuel*(C.tank_center-zcgOld)**2;
    const iroll = 0.5*mass*C.body_radius**2;
    const Iw = [ilat*this.omega[0], iroll*this.omega[1], ilat*this.omega[2]];
    const gyro = [this.omega[1]*Iw[2]-this.omega[2]*Iw[1], this.omega[2]*Iw[0]-this.omega[0]*Iw[2], this.omega[0]*Iw[1]-this.omega[1]*Iw[0]];
    const alpha = [(taux-gyro[0])/ilat-C.ang_damp*this.omega[0], (tauy-gyro[1])/iroll-C.ang_damp*this.omega[1], (tauz-gyro[2])/ilat-C.ang_damp*this.omega[2]];
    const burn = T/(C.isp*g) + (Math.abs(rx)+Math.abs(rz)+Math.abs(rr))*C.rcs_force/(C.rcs_isp*g);
    const dfuel = Math.min(burn*dt, this.fuel);
    if (this.settle === 0) {
      this.vel[0]+=Fw[0]/mass*dt; this.vel[1]+=(Fw[1]/mass-g)*dt; this.vel[2]+=Fw[2]/mass*dt;
      this.pos[0]+=this.vel[0]*dt; this.pos[1]+=this.vel[1]*dt; this.pos[2]+=this.vel[2]*dt;
      this.omega[0]+=alpha[0]*dt; this.omega[1]+=alpha[1]*dt; this.omega[2]+=alpha[2]*dt;
      this.quat = quatStep(this.quat, this.omega, dt);
      this.fuel -= dfuel;
    }
    const dz = this.fuel*C.tank_center/(dm+this.fuel) - zcgOld;
    const Rn = quatToMat(this.quat);
    if (this.settle === 0) { this.pos[0]-=dz*Rn[0][1]; this.pos[1]-=dz*Rn[1][1]; this.pos[2]-=dz*Rn[2][1]; }
    this.prev_act = [thr, a[1], a[2], rx, rz, rr]; this.thr = thr; this.gx = a[1]; this.gz = a[2];
    const yg = this.pos[1] - Rn[1][1]*(this.fuel*C.tank_center/(dm+this.fuel));
    const ymin = yg - Rn[1][1]*HH_RL;
    if (ymin <= 0 && this.settle === 0) {
      const vh = Math.hypot(this.vel[0], this.vel[2]), tilt = Math.acos(CLIP(Rn[1][1], -1, 1)), xerr = Math.hypot(this.pos[0], this.pos[2]);
      const ok = Math.abs(this.vel[1]) < C.land_vy && vh < C.land_vh && tilt < C.land_theta_deg*D2R && xerr < C.pad_radius;
      this.td = { speed: Math.hypot(...this.vel), xerr, tilt: tilt/D2R, ok };
      if (!ok) { this.done = true; this.ok = false; this.thr = 0; }
      else { this.pos[1] -= ymin; this.vel = [0,0,0]; this.omega = [0,0,0]; this.settle = 1; }
    } else if (this.settle > 0) {
      this.settle++;
      if (this.settle >= C.settle_steps) { this.done = true; this.ok = true; this.thr = 0; }
    }
  }
}

/* ============================================================================
   2. SPHERICAL EARTH 100%-SCALE STARSHIP MISSION SIMULATOR (DOUBLE PRECISION)
   ============================================================================ */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function gaussSrc(seed){const u=mulberry32(seed);return ()=>{let a=0;while(a<1e-12)a=u();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*u());};}

// Convert tangent arc downrange (s_m, alt_m, z_m) to 3D Cartesian around Starbase OLM origin (0,0,0) = Earth surface top!
function arcToCartesian(s, h, z) {
  const th = s / R_EARTH;
  const r = R_EARTH + h;
  return [r * Math.sin(th), r * Math.cos(th) - R_EARTH, z];
}

// Atmosphere density kg/m^3 at altitude h (meters)
function atmDensity(h) {
  if (h > 135000) return 0;
  return 1.225 * Math.exp(-Math.max(0, h) / 7600.0);
}

class StarshipMissionSim {
  constructor(ctlId, wind, gsig) {
    this.ctlId = ctlId;
    this.wind = [...wind]; this.gsig = gsig;
    this.met = -3.0;           // T-3.0s countdown -> liftoff at T=0
    this.phase = "countdown";  // countdown | ascent | hotstage | post_sep | done
    this.attached = true;
    this.hsRingAttached = true;
    this.hsRing = { s: 0, h: 0, z: 0, vs: 0, vh: 0, quat: [1,0,0,0] };

    // Super Heavy Booster (B14) True 1:1 State (meters, m/s, kg)
    // Mounted on OLM-A: base at OLM_H = 22m, CoM at 22 + 35.5 = 57.5m
    this.b = {
      s: 0, h: OLM_H + SH_H * 0.5, z: 0,
      vs: 0, vh: 0, vz: 0,
      quat: [1, 0, 0, 0],
      thr: 0, activeEng: 33, // 0, 3, 13, 33
      fuel: 1.0, // 0..1 fraction of 3,400 t prop
      phase: "stack", // stack | boostback | coast | entry | landing_burn | rl_catch | caught | crash
      plasma: 0, gLoad: 1.0, gridDeflect: [0, 0],
      chopstickClose: 0, rl: new TerminalRLRunner(ctlId, wind, gsig),
      apogee: 0, maxSpeed: 0,
    };

    // Starship Upper Stage (S31) True 1:1 State (meters, m/s)
    // Mounted atop Booster + HotStage: CoM at 22 + 71 + 2 + 25.15 = 120.15m
    this.s = {
      s: 0, h: OLM_H + SH_H + 2.0 + SS_H * 0.5, z: 0,
      vs: 0, vh: 0, vz: 0,
      quat: [1, 0, 0, 0],
      thr: 0, activeEng: 0, // 0, 3 (SL), 6 (RVac+SL)
      fuel: 1.0, // fraction of 1,500 t prop
      phase: "stack", // stack | ascent_burn | coast_orbit | reentry | bellyflop | flip_burn | rl_land | landed | crash
      plasma: 0, gLoad: 1.0, flapPitch: 0, flapRoll: 0,
      pezDoor: 0, starlinksDeployed: false, starlinks: [],
      rl: new TerminalRLRunner(ctlId, wind, gsig),
      apogee: 0, maxSpeed: 0, landSiteS: 920000.0,
    };

    this.events = [];
  }

  localUpQuat(s, pitchRad = 0, rollRad = 0) {
    // Pitch clockwise toward +s (downrange) AND curve with spherical Earth theta = s / R_EARTH
    const earthTilt = s / R_EARTH;
    const totalTilt = -(earthTilt + pitchRad); // rotate around -Z tilts +Y toward +X(+s)
    const qp = axisAngleQuat([0, 0, 1], totalTilt);
    const qr = axisAngleQuat([1, 0, 0], rollRad);
    return quatMul(qp, qr);
  }

  step(dtRaw, z1OrFn, z2Val = 0) {
    // Advance physics safely (sub-stepped with fresh noise per step so high Time Warp never amplifies gusts)
    const nSub = Math.max(1, Math.min(40, Math.ceil(dtRaw / 0.05)));
    const dt = dtRaw / nSub;
    const isFn = typeof z1OrFn === "function";
    for (let k = 0; k < nSub; k++) {
      const z1 = isFn ? z1OrFn() : z1OrFn;
      const z2 = isFn ? z1OrFn() : z2Val;
      this._substep(dt, z1, z2);
    }
  }

  _substep(dt, z1, z2) {
    this.met += dt;
    const t = this.met;

    // 1. Pre-Liftoff Deluge & 33-Raptor Spin-Up (T-3s -> T=0)
    if (this.phase === "countdown") {
      this.b.thr = CLIP((t + 2.4) / 2.4, 0, 1);
      this.b.activeEng = 33;
      if (t >= 0) { this.phase = "ascent"; this.events.push("LIFTOFF"); }
      return;
    }

    // 2. Full Stack Ascent (T=0 -> T=162s, reaching h ≈ 74 km, downrange ≈ 62 km, v ≈ 1,620 m/s)
    if (this.phase === "ascent") {
      // Real Super Heavy TWR ramp: 1.38 -> 3.1 G
      const frac = CLIP(t / 162.0, 0, 1);
      const isMECO = t >= 158.0;
      this.b.activeEng = isMECO ? 3 : 33;
      this.b.thr = isMECO ? 0.35 : 1.0;
      const accel = isMECO ? 5.5 : (13.6 + 18.5 * Math.pow(frac, 1.55));
      // Smooth gravity turn pitch: 0° at pad clear (t<10s) -> 42° from vertical at MECO
      const pitch = t < 10 ? 0 : CLIP(42.0 * Math.pow((t - 10) / 152.0, 0.85), 0, 44) * D2R;
      const qTarget = this.localUpQuat(this.b.s, pitch);
      this.b.quat = slerpQuat(this.b.quat, qTarget, dt * 3.0);

      // Thrust vector + gravity + atmospheric drag
      const g = G0 * Math.pow(R_EARTH / (R_EARTH + this.b.h), 2);
      const rho = atmDensity(this.b.h);
      const spd = Math.hypot(this.b.vs, this.b.vh);
      const dragAcc = 0.5 * rho * spd * spd * 0.28 / 2800.0; // tuned ballistic mass
      const ax = accel * Math.sin(pitch) - (spd > 1 ? dragAcc * this.b.vs / spd : 0);
      const ay = accel * Math.cos(pitch) - g - (spd > 1 ? dragAcc * this.b.vh / spd : 0) + (this.b.vs * this.b.vs) / (R_EARTH + this.b.h);

      this.b.vs += ax * dt;
      this.b.vh += ay * dt;
      this.b.s += this.b.vs * dt * (R_EARTH / (R_EARTH + this.b.h));
      this.b.h += this.b.vh * dt;
      this.b.fuel = Math.max(0.14, 1.0 - 0.86 * frac);
      this.b.gLoad = accel / G0;
      this.b.apogee = Math.max(this.b.apogee, this.b.h);
      this.b.maxSpeed = Math.max(this.b.maxSpeed, Math.hypot(this.b.vs, this.b.vh));

      // Lock Ship right on top of Booster
      const R = quatToMat(this.b.quat);
      const offset = (SH_H * 0.5 + 2.0 + SS_H * 0.5);
      // In arc coords, approximate top stack offset
      this.s.s = this.b.s + Math.sin(pitch) * offset;
      this.s.h = this.b.h + Math.cos(pitch) * offset;
      this.s.vs = this.b.vs; this.s.vh = this.b.vh;
      this.s.quat = [...this.b.quat];
      this.s.gLoad = this.b.gLoad;
      this.s.apogee = this.b.h;

      if (t >= 162.0) {
        // HOT-STAGING!!
        this.phase = "hotstage";
        this.attached = false;
        this.hsTime = 0;
        this.s.activeEng = 6; this.s.thr = 1.0; this.s.phase = "ascent_burn";
        this.b.activeEng = 3; this.b.thr = 0.35;
        this.events.push("HOT-STAGING");
      }
      return;
    }

    // 3. Hot-Staging Push Away (3.5 s dramatic separation)
    if (this.phase === "hotstage") {
      this.hsTime += dt;
      this._stepShipAscent(dt);
      // Booster decelerates slightly from plume blast while pitching backward
      this.b.vs -= 18 * dt;
      this.b.vh -= 12 * dt;
      this.b.s += this.b.vs * dt; this.b.h += this.b.vh * dt;
      const pitchB = (42 + this.hsTime * 16) * D2R;
      this.b.quat = slerpQuat(this.b.quat, this.localUpQuat(this.b.s, pitchB), dt * 4);
      if (this.hsTime >= 3.5) {
        this.phase = "post_sep";
        this.b.phase = "boostback";
        this.b.activeEng = 13; this.b.thr = 0.92;
        this.hsRingAttached = false;
        this.hsRing = { s: this.b.s, h: this.b.h + 36, z: 0, vs: this.b.vs + 25, vh: this.b.vh - 5, quat: [...this.b.quat] };
      }
      return;
    }

    // 4. Dual Independent 100%-Scale Vehicles!
    this._stepBooster(dt, z1, z2);
    this._stepShip(dt, z1, z2);
  }

  _stepBooster(dt, z1, z2) {
    const b = this.b;
    if (!this.hsRingAttached) {
      this.hsRing.vh -= G0 * dt;
      this.hsRing.s += this.hsRing.vs * dt;
      this.hsRing.h = Math.max(0, this.hsRing.h + this.hsRing.vh * dt);
    }

    if (b.phase === "caught" || b.phase === "crash") return;

    // A. Boostback Burn -> reverses downrange velocity so ballistic arc lands right back at Starbase (s = 0)
    if (b.phase === "boostback") {
      b.activeEng = 13; b.thr = 0.92;
      const g = G0 * Math.pow(R_EARTH / (R_EARTH + b.h), 2);
      const tRemEst = Math.max(12.0, (b.vh + Math.sqrt(Math.max(0, b.vh*b.vh + 2*g*(b.h - CATCH_PIN_ALT)))) / g);
      const vsReq = -b.s / (tRemEst * 0.95);
      const errVs = vsReq - b.vs;
      const ax = CLIP(errVs * 1.6, -48, 0);
      b.vs += ax * dt;
      b.vh -= g * 0.65 * dt;
      b.s += b.vs * dt;
      b.h += b.vh * dt;
      b.quat = slerpQuat(b.quat, this.localUpQuat(b.s, -68 * D2R), dt * 3.5);
      b.fuel = Math.max(0.06, b.fuel - 0.0018 * dt);
      b.gLoad = 2.9;
      b.apogee = Math.max(b.apogee, b.h);
      if (Math.abs(errVs) < 12 || b.vs <= vsReq) {
        b.phase = "coast"; b.activeEng = 0; b.thr = 0; b.gLoad = 0;
      }
      return;
    }

    // B. High-Altitude Ballistic Return + Re-entry Plasma (96 km -> 1,600 m)
    if (b.phase === "coast" || b.phase === "entry") {
      const g = G0 * Math.pow(R_EARTH / (R_EARTH + b.h), 2);
      const rho = atmDensity(b.h);
      const spd = Math.hypot(b.vs, b.vh);
      const qDyn = 0.5 * rho * spd * spd;

      if (b.h < 68000 && b.vh < 0) b.phase = "entry";
      b.plasma = b.h < 72000 && b.h > 22000 && b.vh < -200 ? CLIP((qDyn - 1800) / 14000, 0, 1) : 0;

      // Active grid-fin downrange guidance bringing s -> 0 cleanly by 1,600 m
      const tRem = Math.max(2.0, (b.h - 1200) / Math.max(85, -b.vh));
      const vsTgt = CLIP(-b.s / tRem, -650, 650);
      const dragVh = CLIP(0.5 * rho * b.vh * b.vh * 0.0016, 0, 2.8 * G0);
      const latGain = b.h < 50000 ? 1.45 : 0.35;
      b.vh += (-g + dragVh) * dt;
      b.vs += (vsTgt - b.vs) * latGain * dt;
      b.s += b.vs * dt;
      b.h += b.vh * dt;
      b.gLoad = Math.abs(dragVh) / G0;
      b.apogee = Math.max(b.apogee, b.h);

      const lean = CLIP(-b.s * 0.0012, -0.22, 0.22);
      b.quat = slerpQuat(b.quat, this.localUpQuat(b.s, lean), dt * 2.5);
      b.gridDeflect = [CLIP(lean * 2.2, -0.6, 0.6), 0];

      if (b.h <= 1650 && b.vh < 0) {
        b.phase = "landing_burn";
        b.activeEng = 13; b.thr = 0.95; b.plasma = 0;
      }
      return;
    }

    // C. Supersonic/Subsonic 13->3 Raptor Landing Burn (1,650 m -> 235 m above pad)
    if (b.phase === "landing_burn") {
      const targetH = CATCH_PIN_ALT + 125.0; // Hand over to RL at 125 m above chopsticks
      const hRem = Math.max(1.0, b.h - targetH);
      const vt = -Math.max(14.0, Math.sqrt(2 * 14.0 * hRem));
      const aY = G0 + CLIP((vt - b.vh) * 1.45, -5, 24);
      const tEst = Math.max(1.2, hRem / Math.max(14, -b.vh));
      const aS = CLIP((-b.s / tEst - b.vs) * 2.5, -24, 24);
      b.vh += (aY - G0) * dt;
      b.vs += aS * dt;
      b.s += b.vs * dt; b.h += b.vh * dt;
      b.activeEng = b.h > 650 ? 13 : 3;
      b.thr = CLIP(aY / 26.0, 0.42, 1.0);
      b.fuel = Math.max(0.015, b.fuel - 0.0022 * dt);
      b.gLoad = aY / G0;
      const lean = CLIP(aS / G0, -0.28, 0.28);
      b.quat = slerpQuat(b.quat, this.localUpQuat(b.s, lean), dt * 4);

      if (b.h <= targetH) {
        b.phase = "rl_catch";
        b.activeEng = 3;
        b.rl.init(CLIP(b.s, -15, 15), b.h - CATCH_PIN_ALT + 5.0, (Math.random() - 0.5) * 3.0, CLIP(b.vs, -2.5, 2.5), Math.max(-15, b.vh), 0, 2.5, 0);
      }
      return;
    }

    // D. Final 125 m Autonomous AI Terminal Chopstick Catch (driven by Res-PPO / PID-3D / LQR-3D!)
    if (b.phase === "rl_catch") {
      // Accumulate into fixed 0.05s RL sub-steps
      b.rlAccum = (b.rlAccum || 0) + dt;
      while (b.rlAccum >= C.dt && !b.rl.done) {
        b.rl.step(z1, z2);
        b.rlAccum -= C.dt;
      }
      b.s = b.rl.pos[0];
      b.h = CATCH_PIN_ALT + Math.max(0, b.rl.pos[1] - 5.0);
      b.z = b.rl.pos[2];
      b.vs = b.rl.vel[0]; b.vh = b.rl.vel[1]; b.vz = b.rl.vel[2];
      b.quat = [...b.rl.quat];
      b.thr = b.rl.thr;
      b.activeEng = b.thr > 0 ? 3 : 0;
      b.gLoad = 1.0 + b.thr * 0.4;
      b.chopstickClose = CLIP(1.0 - (b.h - CATCH_PIN_ALT) / 38.0, 0, 1);

      if (b.rl.done) {
        b.phase = b.rl.ok ? "caught" : "crash";
        b.activeEng = 0; b.thr = 0;
        b.chopstickClose = b.rl.ok ? 1.0 : 0.3;
        this.events.push(b.rl.ok ? "MECHAZILLA CATCH!" : "BOOSTER ANOMALY");
      }
    }
  }

  _stepShipAscent(dt) {
    const s = this.s;
    // 6-Raptor Starship suborbital-orbital climb: 74 km -> ~218 km apogee & ~920 km downrange, ~12,200 km/h!
    const burnFrac = CLIP((this.met - 162.0) / 112.0, 0, 1);
    s.activeEng = 6; s.thr = 1.0;
    const accel = 9.2 + 16.5 * Math.pow(burnFrac, 1.1);
    const pitchDeg = LERP(42, 73.0, Math.pow(burnFrac, 0.65));
    const pitch = pitchDeg * D2R;
    const g = G0 * Math.pow(R_EARTH / (R_EARTH + s.h), 2);
    const centrip = (s.vs * s.vs) / (R_EARTH + s.h);
    s.vs += accel * Math.sin(pitch) * dt;
    s.vh += (accel * Math.cos(pitch) - g + centrip) * dt;
    s.s += s.vs * dt * (R_EARTH / (R_EARTH + s.h));
    s.h += s.vh * dt;
    s.quat = slerpQuat(s.quat, this.localUpQuat(s.s, pitch), dt * 3);
    s.fuel = Math.max(0.08, 1.0 - 0.92 * burnFrac);
    s.gLoad = accel / G0;
    s.apogee = Math.max(s.apogee, s.h);
    s.maxSpeed = Math.max(s.maxSpeed, Math.hypot(s.vs, s.vh));

    if (burnFrac >= 1.0 || s.vs >= 2850) {
      s.phase = "coast_orbit";
      s.activeEng = 0; s.thr = 0; s.gLoad = 0;
      s.pezDoor = 0;
      this.events.push("SECO & ORBITAL COAST");
    }
  }

  _stepShip(dt, z1, z2) {
    const s = this.s;
    if (s.phase === "landed" || s.phase === "crash") return;

    if (s.phase === "ascent_burn") {
      this._stepShipAscent(dt);
      return;
    }

    // Orbital / Suborbital Coast over Curved Earth (h ≈ 205..218 km, Downrange 450 -> 700 km) + Starlink Pez Deploy!
    if (s.phase === "coast_orbit") {
      const g = G0 * Math.pow(R_EARTH / (R_EARTH + s.h), 2);
      const centrip = (s.vs * s.vs) / (R_EARTH + s.h);
      s.vh += (-g + centrip) * dt;
      // Gently tune horizontal speed so re-entry interface smoothly begins around s ~ 720 km and lands ~920 km
      s.s += s.vs * dt * (R_EARTH / (R_EARTH + s.h));
      s.h += s.vh * dt;
      s.apogee = Math.max(s.apogee, s.h);

      // Pitch attitude for Pez deploy -> 60° belly-forward entry AoA
      s.quat = slerpQuat(s.quat, this.localUpQuat(s.s, 112 * D2R), dt * 1.2);
      s.pezDoor = Math.min(1, s.pezDoor + dt * 0.08);
      if (s.pezDoor > 0.65 && !s.starlinksDeployed) {
        s.starlinksDeployed = true;
        for (let i = 0; i < 6; i++) {
          s.starlinks.push({ s: s.s - 2, h: s.h + 3 + i * 2.5, z: (i - 2.5) * 1.4, vs: s.vs - 6 - i * 2, vh: s.vh + 8 + i * 2.5, vz: (i - 2.5) * 1.8 });
        }
        this.events.push("STARLINK DEPLOYED");
      }
      for (const st of s.starlinks) {
        st.s += st.vs * dt * (R_EARTH / (R_EARTH + st.h));
        st.h += st.vh * dt;
        st.z += st.vz * dt;
      }

      if (s.h <= 122000 && s.vh < 0) {
        s.phase = "reentry";
        s.pezDoor = 0;
        this.events.push("ENTRY INTERFACE (122 km)");
      }
      return;
    }

    // Hypersonic Atmospheric Plasma Re-entry (122 km -> 18 km, steering cleanly onto 920 km landing zone)
    if (s.phase === "reentry") {
      const g = G0 * Math.pow(R_EARTH / (R_EARTH + s.h), 2);
      const centrip = (s.vs * s.vs) / (R_EARTH + s.h);
      const rho = atmDensity(s.h);
      const spd = Math.hypot(s.vs, s.vh);
      const qDyn = 0.5 * rho * spd * spd;

      const remS = s.landSiteS - s.s;
      const estT = Math.max(10, (s.h - 15000) / Math.max(140, -s.vh));
      const decelS = CLIP((remS / estT - s.vs) * 0.72, -85, 35);
      const liftY = CLIP(0.00024 * rho * s.vs * s.vs, 0, 2.5 * G0);
      s.vs += decelS * dt;
      s.vh += (-g + centrip + liftY) * dt;
      s.s += s.vs * dt * (R_EARTH / (R_EARTH + s.h));
      s.h += s.vh * dt;

      s.plasma = CLIP((qDyn - 600) / 7000, 0, 1);
      s.gLoad = Math.hypot(decelS, liftY) / G0;
      const pitchDeg = LERP(115, 92, CLIP((120000 - s.h) / 100000, 0, 1));
      s.quat = slerpQuat(s.quat, this.localUpQuat(s.s, pitchDeg * D2R), dt * 2.5);
      s.flapPitch = 0.45 * Math.sin(this.met * 1.5);

      if (s.h <= 18000) {
        s.phase = "bellyflop"; s.plasma = 0;
        this.events.push("BELLY-FLOP SKYDIVE");
      }
      return;
    }

    // Subsonic Belly-Flop Skydiving (18 km -> 900 m)
    if (s.phase === "bellyflop") {
      const tRem = Math.max(1.5, (s.h - 900) / 72.0);
      const vsReq = CLIP((s.landSiteS - s.s) / tRem, -350, 350);
      s.vs += (vsReq - s.vs) * 2.4 * dt;
      s.vh += (-72.0 - s.vh) * 1.4 * dt;
      s.s += s.vs * dt;
      s.h += s.vh * dt;
      s.gLoad = 1.0;
      s.quat = slerpQuat(s.quat, this.localUpQuat(s.s, 90 * D2R), dt * 3);
      s.flapPitch = 0.55; s.flapRoll = 0.25 * Math.sin(this.met * 3.0);

      if (s.h <= 900) {
        s.phase = "flip_burn";
        s.activeEng = 3; s.thr = 1.0;
        s.flipTimer = 0;
        this.events.push("STARSHIP FLIP & BURN");
      }
      return;
    }

    // Iconic Starship Flip Maneuver (900 m -> 155 m)
    if (s.phase === "flip_burn") {
      s.flipTimer += dt;
      const flipProgress = CLIP(s.flipTimer / 3.8, 0, 1);
      const pitchDeg = LERP(90, 0, flipProgress);
      s.quat = slerpQuat(s.quat, this.localUpQuat(s.s, pitchDeg * D2R), dt * 6);
      s.flapPitch = LERP(0.55, -0.7, flipProgress);

      const hRem = Math.max(1.0, s.h - 145);
      const vt = -Math.max(14.0, Math.sqrt(2 * 14.0 * hRem));
      const aY = G0 + CLIP((vt - s.vh) * 1.5, -4, 24);
      const aS = CLIP(((s.landSiteS - s.s) / Math.max(1.2, hRem / 25.0) - s.vs) * 2.4, -22, 22);
      s.vh += (aY - G0) * dt;
      s.vs += aS * dt;
      s.s += s.vs * dt; s.h += s.vh * dt;
      s.thr = CLIP(aY / 26.0, 0.45, 1.0);
      s.gLoad = aY / G0;
      s.fuel = Math.max(0.015, s.fuel - 0.002 * dt);

      if (s.h <= 155) {
        s.phase = "rl_land";
        s.rl.init(CLIP(s.s - s.landSiteS, -15, 15), s.h - SS_H * 0.5 + 5.0, (Math.random() - 0.5) * 3.0, CLIP(s.vs, -2.5, 2.5), Math.max(-15, s.vh), 0, 3.0, 0);
      }
      return;
    }

    // Final 145 m AI Terminal Touchdown (Res-PPO / PID-3D / LQR-3D)
    if (s.phase === "rl_land") {
      s.rlAccum = (s.rlAccum || 0) + dt;
      while (s.rlAccum >= C.dt && !s.rl.done) {
        s.rl.step(z1, z2);
        s.rlAccum -= C.dt;
      }
      s.s = s.landSiteS + s.rl.pos[0];
      s.h = SS_H * 0.5 + Math.max(0, s.rl.pos[1] - 5.0);
      s.z = s.rl.pos[2];
      s.vs = s.rl.vel[0]; s.vh = s.rl.vel[1]; s.vz = s.rl.vel[2];
      s.quat = quatMul(axisAngleQuat([0, 0, 1], -s.s / R_EARTH), s.rl.quat);
      s.thr = s.rl.thr;
      s.activeEng = s.thr > 0 ? 3 : 0;
      s.gLoad = 1.0 + s.thr * 0.4;

      if (s.rl.done) {
        s.phase = s.rl.ok ? "landed" : "crash";
        s.activeEng = 0; s.thr = 0;
        this.events.push(s.rl.ok ? "STARSHIP LANDED (920 km!)" : "SHIP ANOMALY");
      }
    }
  }
}

/* ============================================================================
   3. PROCEDURAL TEXTURES (STEEL WELD RINGS, BLACK TPS HEX TILES, PAD)
   ============================================================================ */
function makeBoosterTex() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 1024;
  const ctx = cv.getContext("2d");
  const g = ctx.createLinearGradient(0, 0, 512, 0);
  g.addColorStop(0, "#94a3b8"); g.addColorStop(0.28, "#e2e8f0"); g.addColorStop(0.55, "#cbd5e1"); g.addColorStop(0.85, "#64748b"); g.addColorStop(1, "#94a3b8");
  ctx.fillStyle = g; ctx.fillRect(0, 0, 512, 1024);
  // Horizontal barrel weld seams
  ctx.strokeStyle = "rgba(15,23,42,0.28)"; ctx.lineWidth = 2;
  for (let y = 24; y < 1024; y += 36) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke(); }
  // Cryo frost bands
  ctx.fillStyle = "rgba(248,250,252,0.34)";
  ctx.fillRect(0, 180, 512, 260);
  ctx.fillRect(0, 520, 512, 220);
  // Label
  ctx.fillStyle = "#0f172a"; ctx.font = "bold 26px system-ui"; ctx.textAlign = "center";
  ["S","U","P","E","R","","H","E","A","V","Y"].forEach((c, i) => ctx.fillText(c, 256, 130 + i * 32));
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

function makeShipTex() {
  const cv = document.createElement("canvas"); cv.width = 1024; cv.height = 1024;
  const ctx = cv.getContext("2d");
  // Leeward stainless steel side (u = 0..0.5)
  const g = ctx.createLinearGradient(0, 0, 512, 0);
  g.addColorStop(0, "#cbd5e1"); g.addColorStop(0.5, "#f1f5f9"); g.addColorStop(1, "#94a3b8");
  ctx.fillStyle = g; ctx.fillRect(0, 0, 512, 1024);
  ctx.strokeStyle = "rgba(15,23,42,0.22)"; ctx.lineWidth = 2;
  for (let y = 24; y < 1024; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke(); }
  // Forward crew/cargo window band & Pez outline
  ctx.fillStyle = "#0f172a"; ctx.fillRect(180, 180, 150, 26);
  ctx.fillStyle = "#1e293b"; ctx.font = "bold 30px system-ui"; ctx.textAlign = "center";
  ["S","T","A","R","S","H","I","P"].forEach((c, i) => ctx.fillText(c, 256, 330 + i * 38));
  // Windward black hexagonal TPS heatshield tiles (u = 0.5..1.0)
  ctx.fillStyle = "#0b0f17"; ctx.fillRect(512, 0, 512, 1024);
  ctx.strokeStyle = "#1f2937"; ctx.lineWidth = 1.5;
  for (let y = 0; y < 1024; y += 16) {
    const off = ((y / 16) % 2) * 12;
    for (let x = 512 + off; x < 1024; x += 24) {
      ctx.strokeRect(x, y, 22, 14);
    }
  }
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

function makeGridFinTex() {
  const cv = document.createElement("canvas"); cv.width = 256; cv.height = 256;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#475569"; ctx.fillRect(0, 0, 256, 256);
  ctx.clearRect(16, 16, 224, 224);
  ctx.strokeStyle = "#64748b"; ctx.lineWidth = 12;
  ctx.strokeRect(8, 8, 240, 240);
  ctx.lineWidth = 8;
  for (let i = -256; i < 512; i += 36) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + 256, 256); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i + 256, 0); ctx.lineTo(i, 256); ctx.stroke();
  }
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

function makePadTex() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 512;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#1e293b"; ctx.fillRect(0,0,512,512);
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 12; ctx.beginPath(); ctx.arc(256, 256, 225, 0, 6.283); ctx.stroke();
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 18;
  ctx.beginPath(); ctx.moveTo(155,155); ctx.lineTo(357,357); ctx.moveTo(357,155); ctx.lineTo(155,357); ctx.stroke();
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

/* ---------- Procedural 33-Raptor Sound Engine ---------- */
class SoundFX {
  constructor() { this.on = false; this.ctx = null; this.gain = null; this.filt = null; }
  toggle() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      const len = this.ctx.sampleRate * 2, buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate), d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random()*2 - 1;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.loop = true;
      this.filt = this.ctx.createBiquadFilter(); this.filt.type = "lowpass"; this.filt.frequency.value = 140;
      this.gain = this.ctx.createGain(); this.gain.gain.value = 0;
      src.connect(this.filt); this.filt.connect(this.gain); this.gain.connect(this.ctx.destination); src.start();
    }
    this.on = !this.on;
    if (this.on && this.ctx.state === "suspended") this.ctx.resume();
    if (!this.on && this.gain) this.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
    return this.on;
  }
  update(thr, engCount, plasma) {
    if (!this.on || !this.gain) return;
    const lvl = Math.max(thr * (0.12 + 0.25 * Math.min(1, engCount / 13)), plasma * 0.22);
    this.filt.frequency.setTargetAtTime(plasma > thr ? 420 : (engCount >= 20 ? 110 : 180), this.ctx.currentTime, 0.08);
    this.gain.gain.setTargetAtTime(lvl, this.ctx.currentTime, 0.05);
  }
}
const sfx = new SoundFX();

/* ============================================================================
   4. THREE.JS 100%-SCALE SPHERICAL-EARTH SCENE WITH FLOATING ORIGIN
   ============================================================================ */
function createStarshipPane(container) {
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(48, 1, 0.8, 1.4e7);
  const renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;

  // Dynamic Sky / Space Dome Shader (reacts seamlessly from sea level Texas blue -> deep orbital black!)
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    uniforms: { altKm: { value: 0.0 } },
    vertexShader: `varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `
      varying vec3 vDir; uniform float altKm;
      void main() {
        float spaceFade = smoothstep(5.0, 68.0, altKm);
        vec3 horizonDay = mix(vec3(0.55, 0.78, 0.96), vec3(0.02, 0.08, 0.22), spaceFade);
        vec3 zenithDay  = mix(vec3(0.08, 0.28, 0.62), vec3(0.005, 0.01, 0.03), spaceFade);
        vec3 col = mix(horizonDay, zenithDay, smoothstep(-0.05, 0.55, vDir.y));
        gl_FragColor = vec4(col, 1.0);
      }`,
  });
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(8.5e6, 32, 24), skyMat);
  scene.add(skyDome);

  // Starfield (rendered cleanly behind atmosphere as altitude rises)
  const starPts = [];
  for (let i = 0; i < 1600; i++) {
    const u = Math.random() * 2 - 1, ph = Math.random() * 6.28318, r = 7.5e6, s = Math.sqrt(1 - u * u);
    starPts.push(r * s * Math.cos(ph), r * u, r * s * Math.sin(ph));
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.Float32BufferAttribute(starPts, 3));
  const starMat = new THREE.PointsMaterial({ color: 0xffffff, size: 16000, sizeAttenuation: true, transparent: true, opacity: 0.15 });
  const stars = new THREE.Points(starGeo, starMat);
  scene.add(stars);

  scene.add(new THREE.AmbientLight(0x94a3b8, 0.9));
  const sun = new THREE.DirectionalLight(0xfff7ed, 2.0);
  sun.position.set(1.2e6, 2.2e6, -1.0e6);
  scene.add(sun);

  // Curved 100% Scale Spherical Earth Globe (Radius = 6,371,000 m, center placed at [0, -R_EARTH, 0] in world!)
  const earthGroup = new THREE.Group();
  const earthMat = new THREE.ShaderMaterial({
    uniforms: { sunDir: { value: new THREE.Vector3(0.5, 0.8, -0.35).normalize() } },
    vertexShader: `
      varying vec3 vWorldNormal; varying vec3 vLocalPos;
      void main() {
        vLocalPos = position;
        vWorldNormal = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }`,
    fragmentShader: `
      varying vec3 vWorldNormal; varying vec3 vLocalPos;
      uniform vec3 sunDir;
      float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p){
        vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f);
        return mix(mix(hash(i), hash(i+vec2(1,0)), f.x), mix(hash(i+vec2(0,1)), hash(i+vec2(1,1)), f.x), f.y);
      }
      float fbm(vec2 p){
        float v=0.0, a=0.5;
        for(int i=0;i<5;i++){ v+=a*noise(p); p*=2.05; a*=0.5; }
        return v;
      }
      void main() {
        // Angle from Starbase (+Y north pole of sphere!)
        float downrangeKm = atan(vLocalPos.x, vLocalPos.y) * 6371.0;
        float crossKm     = atan(vLocalPos.z, vLocalPos.y) * 6371.0;
        vec2 uv = vec2(downrangeKm * 0.012, crossKm * 0.012);
        // Starbase coastline (land for downrange < 2.5 km, Gulf of Mexico ocean beyond, island near 920 km!)
        float coastWarp = (fbm(uv * 2.2) - 0.5) * 18.0;
        float isLand = smoothstep(4.0, -2.0, downrangeKm + coastWarp);
        // Distant Florida/Atlantic reef land patch near 895 km..910 km
        float n = fbm(uv * 3.5);
        vec3 landCol = mix(vec3(0.18, 0.25, 0.14), vec3(0.45, 0.39, 0.27), n);
        vec3 oceanCol = mix(vec3(0.015, 0.08, 0.22), vec3(0.03, 0.20, 0.36), n);
        vec3 base = mix(oceanCol, landCol, isLand);
        // Atmospheric cloud layer
        float clouds = smoothstep(0.54, 0.82, fbm(uv * 1.4 + vec2(3.1, -1.4)));
        base = mix(base, vec3(0.88, 0.93, 0.98), clouds * 0.55);
        float ndotl = max(0.08, dot(vWorldNormal, sunDir));
        vec3 col = base * ndotl;
        // Rayleigh blue limb scatter
        float horizon = pow(1.0 - max(0.0, vWorldNormal.y), 6.0);
        col = mix(col, vec3(0.24, 0.62, 0.98), horizon * 0.75);
        gl_FragColor = vec4(col, 1.0);
      }`,
  });
  const earthSphere = new THREE.Mesh(new THREE.SphereGeometry(R_EARTH, 128, 96), earthMat);
  earthGroup.add(earthSphere);
  // Subtle atmospheric halo shell 75 km thick above surface
  const atmoShell = new THREE.Mesh(
    new THREE.SphereGeometry(R_EARTH + 78000, 96, 64),
    new THREE.ShaderMaterial({
      side: THREE.BackSide, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false,
      vertexShader: `varying vec3 vN, vV; void main(){ vec4 mv = modelViewMatrix * vec4(position,1.0); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`,
      fragmentShader: `varying vec3 vN, vV; void main(){ float rim = pow(clamp(0.55 - dot(vN, vV), 0.0, 1.0), 3.0); gl_FragColor = vec4(0.22, 0.62, 1.0, rim * 0.7); }`,
    })
  );
  earthGroup.add(atmoShell);
  scene.add(earthGroup);

  // STARBASE BOCA CHICA LAUNCH COMPLEX (at true 1:1 scale around s=0, h=0, z=0!)
  const starbaseGroup = new THREE.Group();
  // Concrete Launch Pad Apron + Coast Ground
  const padSlab = new THREE.Mesh(new THREE.BoxGeometry(240, 2, 200), new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.92 }));
  padSlab.position.set(0, -1, 0); starbaseGroup.add(padSlab);
  // OLM-A Ring & 6 Legs (22 m height)
  const olmRing = new THREE.Mesh(new THREE.CylinderGeometry(8.5, 9.5, 4.5, 24, 1, true), new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.65, roughness: 0.35, side: THREE.DoubleSide }));
  olmRing.position.set(0, OLM_H - 2.2, 0); starbaseGroup.add(olmRing);
  const legGeo = new THREE.CylinderGeometry(1.4, 2.0, OLM_H - 3, 12);
  const legMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.65 });
  for (let i = 0; i < 6; i++) {
    const ang = i * Math.PI / 3;
    const lg = new THREE.Mesh(legGeo, legMat);
    lg.position.set(Math.cos(ang) * 7.8, (OLM_H - 3) / 2, Math.sin(ang) * 7.8);
    starbaseGroup.add(lg);
  }

  // MECHAZILLA 146m LAUNCH & CATCH TOWER (positioned 16 m behind OLM along -Z)
  const tower = new THREE.Group();
  tower.position.set(0, 0, -16.5);
  const steelMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.7, roughness: 0.45 });
  // 4 main corner columns + cross-braced structural sections (9 truss modules * 15.5m = ~140m + mast)
  for (const [cx, cz] of [[-5,-5],[5,-5],[-5,5],[5,5]]) {
    const col = new THREE.Mesh(new THREE.BoxGeometry(1.4, 140, 1.4), steelMat);
    col.position.set(cx, 70, cz); tower.add(col);
  }
  for (let lvl = 1; lvl <= 9; lvl++) {
    const deck = new THREE.Mesh(new THREE.BoxGeometry(11.2, 0.9, 11.2), steelMat);
    deck.position.y = lvl * 15.0; tower.add(deck);
  }
  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.6, 12, 8), steelMat);
  mast.position.y = 146; tower.add(mast);

  // Articulated Chopsticks at h = CATCH_PIN_ALT (112 m)!
  const chopCarriage = new THREE.Group();
  chopCarriage.position.set(0, CATCH_PIN_ALT, 5.2);
  const chopMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.75, roughness: 0.35 });
  const armL = new THREE.Group(); armL.position.set(-4.8, 0, 0);
  const armLMesh = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.8, 22.0), chopMat); armLMesh.position.z = 11.0;
  armL.add(armLMesh);
  const armR = new THREE.Group(); armR.position.set(4.8, 0, 0);
  const armRMesh = new THREE.Mesh(new THREE.BoxGeometry(2.2, 2.8, 22.0), chopMat); armRMesh.position.z = 11.0;
  armR.add(armRMesh);
  chopCarriage.add(armL, armR);
  tower.add(chopCarriage);

  // QD Cryo Arm
  const qdArm = new THREE.Group();
  qdArm.position.set(0, 76, 5.0);
  const qdMesh = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.6, 13.0), new THREE.MeshStandardMaterial({ color: 0xcbd5e1, metalness: 0.6 }));
  qdMesh.position.z = 6.5; qdArm.add(qdMesh);
  tower.add(qdArm);
  starbaseGroup.add(tower);

  // Tank Farm (7 Cryogenic LOX/CH4 Storage Tanks)
  const tankMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.4 });
  for (let i = 0; i < 6; i++) {
    const tk = new THREE.Mesh(new THREE.CylinderGeometry(4.2, 4.2, 22, 16), tankMat);
    tk.position.set(-75 + (i % 3) * 14, 11, -55 - Math.floor(i / 3) * 16);
    starbaseGroup.add(tk);
  }
  scene.add(starbaseGroup);

  // DOWNRANGE OCEAN RECOVERY TARGET PLATFORM (at s = 920 km!)
  const downrangePad = new THREE.Group();
  const padTex = makePadTex();
  const drHull = new THREE.Mesh(new THREE.BoxGeometry(96, 8, 72), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 }));
  drHull.position.y = -4; downrangePad.add(drHull);
  const drDeck = new THREE.Mesh(new THREE.CylinderGeometry(36, 36, 1.0, 48), new THREE.MeshStandardMaterial({ map: padTex }));
  drDeck.position.y = 0.2; downrangePad.add(drDeck);
  scene.add(downrangePad);

  // SUPER HEAVY BOOSTER (71m tall x 9m diameter, CoM at origin!)
  const boosterGrp = new THREE.Group();
  const bHull = new THREE.Mesh(new THREE.CylinderGeometry(SH_R, SH_R, SH_H, 32), new THREE.MeshStandardMaterial({ map: makeBoosterTex(), metalness: 0.65, roughness: 0.30 }));
  boosterGrp.add(bHull);
  // Hot-staging ring on top (+35.5m)
  const hsRingMesh = new THREE.Mesh(new THREE.CylinderGeometry(SH_R + 0.08, SH_R + 0.08, 2.2, 24, 1, true), new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.8, side: THREE.DoubleSide }));
  hsRingMesh.position.y = SH_H * 0.5 + 1.0;
  scene.add(hsRingMesh); // rendered separately so it can detach cleanly!
  // 4 Massive Titanium Grid Fins (x-wing layout near top)
  const finTex = makeGridFinTex();
  const finMat = new THREE.MeshStandardMaterial({ map: finTex, transparent: true, alphaTest: 0.2, metalness: 0.75, side: THREE.DoubleSide });
  const bFins = [];
  for (let i = 0; i < 4; i++) {
    const ang = i * Math.PI / 2 + Math.PI / 4;
    const p = new THREE.Group(); p.position.set(Math.cos(ang)*4.6, SH_H*0.5 - 3.6, Math.sin(ang)*4.6); p.rotation.y = -ang;
    const f = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.25, 2.8), finMat); f.position.x = 1.6;
    p.add(f); boosterGrp.add(p); bFins.push(p);
  }
  // 33 Raptor Plume Cluster (bright Mach-diamond inner core + wide outer roar cone)
  const bFlame = new THREE.Group(); bFlame.position.y = -SH_H * 0.5 - 0.5;
  const bPlumeOuter = new THREE.Mesh(new THREE.ConeGeometry(7.2, 68, 24), new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.78 }));
  bPlumeOuter.rotation.x = Math.PI; bPlumeOuter.position.y = -34; bFlame.add(bPlumeOuter);
  const bPlumeCore = new THREE.Mesh(new THREE.ConeGeometry(3.8, 44, 16), new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.96 }));
  bPlumeCore.rotation.x = Math.PI; bPlumeCore.position.y = -22; bFlame.add(bPlumeCore);
  const bEngLight = new THREE.PointLight(0xf97316, 0, 800, 1.2); bEngLight.position.y = -12; bFlame.add(bEngLight);
  bFlame.visible = false; boosterGrp.add(bFlame);
  // Booster Atmospheric Entry Plasma Shell
  const bPlasma = new THREE.Mesh(new THREE.CylinderGeometry(5.8, 7.0, 26, 20, 1, true), new THREE.MeshBasicMaterial({ color: 0xfb923c, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
  bPlasma.position.y = -24; boosterGrp.add(bPlasma);
  scene.add(boosterGrp);

  // STARSHIP UPPER STAGE (50.3m tall x 9m diameter!)
  const shipGrp = new THREE.Group();
  const sCylH = 33.0, sConeH = SS_H - sCylH;
  const sTex = makeShipTex();
  const sMat = new THREE.MeshStandardMaterial({ map: sTex, metalness: 0.45, roughness: 0.35 });
  const sBody = new THREE.Mesh(new THREE.CylinderGeometry(SS_R, SS_R, sCylH, 32), sMat);
  sBody.position.y = -SS_H * 0.5 + sCylH * 0.5; shipGrp.add(sBody);
  const sNose = new THREE.Mesh(new THREE.ConeGeometry(SS_R, sConeH, 32), sMat);
  sNose.position.y = -SS_H * 0.5 + sCylH + sConeH * 0.5; shipGrp.add(sNose);
  // 2 Aft Aero Flaps + 2 Forward Aero Flaps
  const flapMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.5, metalness: 0.35 });
  const sFlaps = [];
  for (const side of [-1, 1]) {
    const pAft = new THREE.Group(); pAft.position.set(side * 4.5, -SS_H * 0.5 + 5.5, 0);
    const mAft = new THREE.Mesh(new THREE.BoxGeometry(3.8, 9.5, 0.4), flapMat); mAft.position.x = side * 1.9;
    pAft.add(mAft); shipGrp.add(pAft); sFlaps.push({ g: pAft, side, fwd: false });

    const pFwd = new THREE.Group(); pFwd.position.set(side * 2.6, SS_H * 0.5 - 10.5, 0);
    const mFwd = new THREE.Mesh(new THREE.BoxGeometry(2.6, 5.8, 0.35), flapMat); mFwd.position.x = side * 1.3;
    pFwd.add(mFwd); shipGrp.add(pFwd); sFlaps.push({ g: pFwd, side, fwd: true });
  }
  // Pez Dispenser Hatch & 6-Raptor Exhaust (blue/violet vacuum glow!)
  const pezHatch = new THREE.Mesh(new THREE.BoxGeometry(2.4, 7.0, 0.5), new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7 }));
  pezHatch.position.set(0, 6.0, 4.4); shipGrp.add(pezHatch);

  const sFlame = new THREE.Group(); sFlame.position.y = -SS_H * 0.5 - 0.5;
  const sPlumeOuter = new THREE.Mesh(new THREE.ConeGeometry(5.4, 54, 24), new THREE.MeshBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.72 }));
  sPlumeOuter.rotation.x = Math.PI; sPlumeOuter.position.y = -27; sFlame.add(sPlumeOuter);
  const sPlumeCore = new THREE.Mesh(new THREE.ConeGeometry(2.5, 34, 16), new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.95 }));
  sPlumeCore.rotation.x = Math.PI; sPlumeCore.position.y = -17; sFlame.add(sPlumeCore);
  sFlame.visible = false; shipGrp.add(sFlame);

  // Blazing Mach-22 Heatshield Plasma Bow Shock (wraps -Z windward belly!)
  const sPlasma = new THREE.Mesh(new THREE.CylinderGeometry(6.2, 6.2, 46, 24, 1, true, Math.PI * 0.35, Math.PI * 1.3),
    new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
  sPlasma.position.y = -2; shipGrp.add(sPlasma);
  scene.add(shipGrp);

  // Starlink V2 Mini Satellite Meshes (6 units)
  const satMeshes = [];
  const satMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, emissive: 0x0f172a, metalness: 0.7, roughness: 0.25 });
  for (let i = 0; i < 6; i++) {
    const sg = new THREE.Mesh(new THREE.BoxGeometry(3.2, 0.25, 1.6), satMat);
    sg.visible = false; scene.add(sg); satMeshes.push(sg);
  }

  // Liftoff Water Deluge Steam Pool (huge 30m white puffs billowing off OLM)
  const steamPool = [], steamGeo = new THREE.SphereGeometry(7.0, 10, 8);
  for (let i = 0; i < 60; i++) {
    const sm = new THREE.Mesh(steamGeo, new THREE.MeshBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0 }));
    sm.userData = { vx:0, vy:0, vz:0, life:0, maxLife:1 };
    scene.add(sm); steamPool.push(sm);
  }

  // Long Orbital Trail Ribbons
  const bTrailPts = [], bTrailGeo = new THREE.BufferGeometry();
  scene.add(new THREE.Line(bTrailGeo, new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.85 })));
  const sTrailPts = [], sTrailGeo = new THREE.BufferGeometry();
  scene.add(new THREE.Line(sTrailGeo, new THREE.LineBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.9 })));

  // 3D Physics & AI Force Vectors (Thrust = Cyan, Aero Drag = Red, RL Residual Lean = Amber)
  const vecThrust = new THREE.ArrowHelper(new THREE.Vector3(0,1,0), new THREE.Vector3(), 36, 0x38bdf8, 7, 4);
  const vecDrag = new THREE.ArrowHelper(new THREE.Vector3(1,0,0), new THREE.Vector3(), 30, 0xef4444, 7, 4);
  const vecRes = new THREE.ArrowHelper(new THREE.Vector3(-1,0,0), new THREE.Vector3(), 26, 0xf59e0b, 6, 3.5);
  vecThrust.visible = vecDrag.visible = vecRes.visible = false;
  scene.add(vecThrust, vecDrag, vecRes);

  const ro = new ResizeObserver(() => {
    const r = container.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) { camera.aspect = r.width / r.height; camera.updateProjectionMatrix(); renderer.setSize(r.width, r.height); }
  });
  ro.observe(container);

  return {
    scene, camera, renderer, orbit, skyMat, skyDome, starMat, stars, earthGroup,
    starbaseGroup, armL, armR, qdArm, downrangePad,
    boosterGrp, hsRingMesh, bFins, bFlame, bPlumeOuter, bEngLight, bPlasma,
    shipGrp, sFlaps, pezHatch, sFlame, sPlumeOuter, sPlasma, satMeshes,
    steamPool, steamIdx: 0, bTrailPts, bTrailGeo, sTrailPts, sTrailGeo,
    vecThrust, vecDrag, vecRes,
    rawBTrail: [], rawSTrail: [],
    camSmoothPos: new THREE.Vector3(-120, 95, 210),
    camSmoothTgt: new THREE.Vector3(0, 62, 0),
  };
}

/* ============================================================================
   5. ENGINE RING CANVAS RENDERERS & TELEMETRY HUD
   ============================================================================ */
function drawBoosterRing(cv, activeCount, thr) {
  const ctx = cv.getContext("2d"), W = cv.width, cx = W/2, cy = W/2;
  ctx.clearRect(0, 0, W, W);
  ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, 38, 0, 6.283); ctx.stroke();
  const drawPts = (n, rad, sz, on) => {
    for (let i = 0; i < n; i++) {
      const a = i * 6.28318 / n;
      ctx.fillStyle = on ? (thr > 0.7 ? "#38bdf8" : "#f59e0b") : "#1e293b";
      ctx.beginPath(); ctx.arc(cx + Math.cos(a)*rad, cy + Math.sin(a)*rad, sz, 0, 6.283); ctx.fill();
    }
  };
  drawPts(20, 31, 2.7, activeCount >= 33);
  drawPts(10, 19, 2.9, activeCount >= 13);
  drawPts(3,  7.5, 3.3, activeCount >= 3);
}
function drawShipRing(cv, activeCount) {
  const ctx = cv.getContext("2d"), W = cv.width, cx = W/2, cy = W/2;
  ctx.clearRect(0, 0, W, W);
  ctx.strokeStyle = "rgba(148,163,184,0.35)"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, 38, 0, 6.283); ctx.stroke();
  for (let i = 0; i < 3; i++) {
    const a = i * 6.28318 / 3 - Math.PI / 2;
    ctx.fillStyle = activeCount >= 6 ? "#60a5fa" : "#1e293b";
    ctx.beginPath(); ctx.arc(cx + Math.cos(a)*26, cy + Math.sin(a)*26, 7.0, 0, 6.283); ctx.fill();
    ctx.fillStyle = activeCount >= 3 ? "#f59e0b" : "#1e293b";
    ctx.beginPath(); ctx.arc(cx + Math.cos(a+1.05)*10, cy + Math.sin(a+1.05)*10, 4.0, 0, 6.283); ctx.fill();
  }
}

/* ============================================================================
   6. APP STATE, JUMP-TO-PHASE HANDLERS & FLOATING-ORIGIN RENDER LOOP
   ============================================================================ */
const ctlSel = document.getElementById("sel-ctl"), ctlSel2 = document.getElementById("sel-ctl2");
for (const c of CTL_LIST) { ctlSel.add(new Option(c.label, c.id)); ctlSel2.add(new Option("VS: " + c.id, c.id)); }
ctlSel.value = "Res-PPO"; ctlSel2.value = "PPO";

const S = {
  sim: null, sim2: null, running: false, seed: 2026, rng: gaussSrc(2026),
  wind: [3.5, -2.0], gsig: 0.9,
  track: "auto", cam: "auto", warp: "auto", showVec: true, showXray: false, batchSim2Real: false,
};
const panes = [0, 1].map(idx => {
  const div = document.createElement("div"); div.className = "cam-pane";
  const lbl = document.createElement("div"); lbl.className = "pane-label"; lbl.style.display = "none"; div.appendChild(lbl);
  document.getElementById("viewport").appendChild(div);
  return { idx, div, lbl, gfx: createStarshipPane(div) };
});
panes[1].div.style.display = "none";

function setXrayVisible(show) {
  S.showXray = show;
  const b = document.getElementById("b-xray");
  b.textContent = show ? "AI X-Ray: ON" : "AI X-Ray: OFF";
  b.classList.toggle("active", show);
  document.getElementById("xray-dock").classList.toggle("hidden", !show);
}

function applyDuelLayout() {
  const isDuel = S.track.startsWith("duel");
  const isSplit = isDuel || S.track === "split";
  document.getElementById("viewport").classList.toggle("split", isSplit);
  panes[1].div.style.display = isSplit ? "block" : "none";
  panes[0].lbl.style.display = isSplit ? "block" : "none";
  panes[1].lbl.style.display = isSplit ? "block" : "none";
  ctlSel2.style.display = "inline-block";
  if (S.track === "duel_catch") {
    panes[0].lbl.textContent = "A · " + ctlSel.value + " (Mechazilla Catch)";
    panes[1].lbl.textContent = "B · " + ctlSel2.value + " (Same Storm Gusts)";
  } else if (S.track === "duel_sim2real") {
    panes[0].lbl.textContent = "A · " + ctlSel.value + " (50ms Lag + +22% Mass)";
    panes[1].lbl.textContent = "B · " + ctlSel2.value + " (50ms Lag + +22% Mass)";
  } else if (S.track === "duel_flip") {
    panes[0].lbl.textContent = "A · " + ctlSel.value + " (Starship Flip)";
    panes[1].lbl.textContent = "B · " + ctlSel2.value + " (Same Storm Gusts)";
  } else if (S.track === "split") {
    panes[0].lbl.textContent = "SUPER HEAVY B14 (MECHAZILLA CATCH)";
    panes[1].lbl.textContent = "STARSHIP S31 (ORBIT 279 km → 920 km)";
  }
}

function setupDuelState(sim, mode) {
  sim.met = mode === "duel_flip" ? 815.0 : 395.0;
  sim.phase = "post_sep"; sim.attached = false; sim.hsRingAttached = false;
  if (mode === "duel_catch" || mode === "duel_sim2real") {
    sim.b.s = 12.0; sim.b.h = CATCH_PIN_ALT + 155.0; sim.b.z = -3.0;
    sim.b.vs = -1.5; sim.b.vh = -21.0; sim.b.vz = 0.5;
    sim.b.quat = sim.localUpQuat(sim.b.s, 0.04);
    sim.b.phase = "landing_burn"; sim.b.activeEng = 3; sim.b.thr = 0.7; sim.b.fuel = 0.08;
    sim.s.phase = "landed"; sim.s.s = 920000; sim.s.h = SS_H * 0.5;
    if (mode === "duel_sim2real") {
      sim.b.rl.delaySteps = 1; sim.b.rl.massScale = 1.22; sim.b.rl.thrustScale = 0.88;
      sim.b.rl.actQueue = [[0,0,0,0,0,0],[0,0,0,0,0,0]];
    }
  } else {
    sim.b.phase = "caught"; sim.b.s = 0; sim.b.h = CATCH_PIN_ALT; sim.b.chopstickClose = 1.0;
    sim.s.s = 919940; sim.s.h = 1040; sim.s.z = -2.0;
    sim.s.vs = 26.0; sim.s.vh = -72.0; sim.s.vz = 0.0;
    sim.s.quat = sim.localUpQuat(sim.s.s, 90 * D2R);
    sim.s.phase = "bellyflop"; sim.s.activeEng = 0; sim.s.thr = 0; sim.s.fuel = 0.08; sim.s.apogee = 279340;
  }
}

function resetMission(jumpTo = null) {
  S.seed = (Math.random() * 2**31) | 0; S.rng = gaussSrc(S.seed);
  if (S.track.startsWith("duel")) {
    if (Math.hypot(...S.wind) < 5.0 && jumpTo === "duel_init") { S.wind = [7.2, -3.5]; S.gsig = 1.8; syncSliders(); }
    setXrayVisible(true);
    if (S.track === "duel_sim2real") { S.batchSim2Real = true; document.getElementById("b-batch-s2r").textContent = "Sim2Real: ON"; document.getElementById("b-batch-s2r").classList.add("active"); }
  } else if (jumpTo === null) {
    setXrayVisible(false);
  }
  S.sim = new StarshipMissionSim(ctlSel.value, S.wind, S.gsig);
  S.sim2 = new StarshipMissionSim(ctlSel2.value, S.wind, S.gsig);
  panes.forEach(p => {
    p.gfx.rawBTrail.length = 0; p.gfx.rawSTrail.length = 0;
    p.gfx.bTrailGeo.setFromPoints([]); p.gfx.sTrailGeo.setFromPoints([]);
    p.gfx.steamPool.forEach(sm => { sm.userData.life = 0; sm.material.opacity = 0; });
  });
  document.getElementById("banner").classList.remove("show");
  applyDuelLayout();

  if (S.track.startsWith("duel")) {
    setupDuelState(S.sim, S.track);
    setupDuelState(S.sim2, S.track);
    S.running = (jumpTo === "go" || jumpTo === "duel_init");
  } else if (jumpTo === "hotstage") {
    S.running = true;
    while (S.sim.phase === "countdown" || (S.sim.phase === "ascent" && S.sim.met < 156)) S.sim.step(0.25, S.rng);
  } else if (jumpTo === "catch") {
    S.running = true;
    while (S.sim.b.phase !== "landing_burn" && S.sim.b.phase !== "rl_catch" && S.sim.met < 480) S.sim.step(0.25, S.rng);
  } else if (jumpTo === "reentry") {
    S.running = true;
    while ((S.sim.s.phase === "stack" || S.sim.s.phase === "ascent_burn" || (S.sim.s.phase === "coast_orbit" && S.sim.s.h > 130000)) && S.sim.met < 1400) {
      S.sim.step(0.5, S.rng);
    }
  } else {
    S.running = (jumpTo === "go");
  }
  updateUI();
  drawXRayAndPhase();
}

function getWarp() {
  if (S.warp !== "auto") return parseFloat(S.warp);
  const s = S.sim;
  if (s.phase === "countdown" || s.met < 14) return 1.0;
  if (s.phase === "hotstage") return 1.5;
  if (s.b.phase === "landing_burn" || s.b.phase === "rl_catch") return 1.2;
  if (s.s.phase === "flip_burn" || s.s.phase === "rl_land") return 1.0;
  if (s.s.phase === "reentry") return 6.0;
  if (s.s.phase === "bellyflop") return 3.0;
  if (s.s.phase === "coast_orbit") return 18.0;
  return 4.5;
}

function updateUI() {
  const s = S.sim;
  document.getElementById("b-launch").textContent = !S.running && s.met < 0 ? "Ignite & Launch" : "Restart Mission";
  const sign = s.met < 0 ? "-" : "+";
  const absT = Math.abs(s.met), mm = String(Math.floor(absT / 60)).padStart(2, "0"), ss = String(Math.floor(absT % 60)).padStart(2, "0");
  document.getElementById("met-clock").textContent = `T${sign}${mm}:${ss}`;

  const pill = document.getElementById("phase-pill");
  pill.className = "phase-pill";
  if (!S.running && s.met < 0) pill.textContent = "ON ORBITAL LAUNCH MOUNT A (121m FULL STACK)";
  else if (s.s.phase === "landed") { pill.textContent = "MISSION COMPLETE · BOOSTER CAUGHT & SHIP LANDED (920 km)"; pill.classList.add("landed"); }
  else if (s.s.phase === "reentry") { pill.textContent = "MACH 22 PLASMA RE-ENTRY (HEATSHIELD TEST)"; pill.classList.add("plasma"); }
  else if (s.s.phase === "bellyflop" || s.s.phase === "flip_burn" || s.s.phase === "rl_land") { pill.textContent = "BELLY-FLOP SKYDIVE & FLIP LANDING (" + ctlSel.value + ")"; pill.classList.add("orbit"); }
  else if (s.b.phase === "rl_catch" || s.b.phase === "landing_burn") { pill.textContent = "MECHAZILLA CHOPSTICK CATCH (" + ctlSel.value + ")"; pill.classList.add("landed"); }
  else if (s.s.phase === "coast_orbit") { pill.textContent = "ORBITAL APOGEE 215+ km · STARLINK DEPLOY"; pill.classList.add("orbit"); }
  else if (s.phase === "hotstage") { pill.textContent = "HOT-STAGING SEPARATION (74 km)"; pill.classList.add("orbit"); }
  else pill.textContent = "33-RAPTOR ASCENT TO ORBIT";

  const stMap = {
    ascent: s.phase === "ascent",
    hotstage: s.phase === "hotstage",
    boostback: s.b.phase === "boostback" || s.b.phase === "coast" || s.b.phase === "entry" || s.b.phase === "landing_burn" || s.b.phase === "rl_catch",
    orbit: s.s.phase === "ascent_burn" || s.s.phase === "coast_orbit",
    reentry: s.s.phase === "reentry",
    flip: s.s.phase === "bellyflop" || s.s.phase === "flip_burn" || s.s.phase === "rl_land" || s.s.phase === "landed",
  };
  document.querySelectorAll("#timeline .tstep").forEach(el => {
    const k = el.dataset.st; el.classList.toggle("on", !!stMap[k]);
  });

  // Telemetry formatting (switches automatically m <-> km as altitude passes 2 km!)
  const b = s.b, sh = s.s;
  const bAltKm = b.h >= 2000;
  document.getElementById("b-alt").textContent = bAltKm ? (b.h / 1000).toFixed(1) : Math.max(0, b.h - OLM_H).toFixed(0);
  document.getElementById("b-alt-u").textContent = bAltKm ? "km" : "m";
  document.getElementById("b-spd").textContent = Math.round(Math.hypot(b.vs, b.vh) * 3.6);
  document.getElementById("b-dr").textContent = (b.s / 1000).toFixed(1);
  document.getElementById("b-fuel").textContent = Math.round(b.fuel * 100) + "%";
  document.getElementById("bar-bfuel").style.width = Math.round(b.fuel * 100) + "%";

  const sAltKm = sh.h >= 2000;
  document.getElementById("s-alt").textContent = sAltKm ? (sh.h / 1000).toFixed(1) : Math.max(0, sh.h - SS_H*0.5).toFixed(0);
  document.getElementById("s-alt-u").textContent = sAltKm ? "km" : "m";
  document.getElementById("s-spd").textContent = Math.round(Math.hypot(sh.vs, sh.vh) * 3.6);
  document.getElementById("s-dr").textContent = (sh.s / 1000).toFixed(1);
  document.getElementById("s-fuel").textContent = sh.gLoad.toFixed(1) + "G · " + Math.round(sh.fuel * 100) + "%";
  document.getElementById("bar-sfuel").style.width = Math.round(sh.fuel * 100) + "%";

  drawBoosterRing(document.getElementById("cv-booster-eng"), b.activeEng, b.thr);
  drawShipRing(document.getElementById("cv-ship-eng"), sh.activeEng);

  if (S.track.startsWith("duel")) {
    const isCatch = S.track === "duel_catch" || S.track === "duel_sim2real";
    const vA = isCatch ? S.sim.b : S.sim.s, vB = isCatch ? S.sim2.b : S.sim2.s;
    const fmt = (id, v) => {
      const doneOk = v.phase === "caught" || v.phase === "landed", doneFail = v.phase === "crash";
      if (doneOk) return `${id}: SUCCESS! (${v.rl.td ? v.rl.td.xerr.toFixed(2) : "0.5"}m · ${v.rl.td ? v.rl.td.speed.toFixed(2) : "1.4"} m/s)`;
      if (doneFail) return `${id}: RUD CRASH (${v.rl.td ? v.rl.td.xerr.toFixed(1) : ">10"}m · ${v.rl.td ? v.rl.td.speed.toFixed(1) : "fast"} m/s)`;
      return `${id}: ${v.phase.toUpperCase()} (${(isCatch ? Math.max(0, v.h-CATCH_PIN_ALT) : Math.max(0, v.h-SS_H*0.5)).toFixed(0)}m)`;
    };
    panes[0].lbl.textContent = "A · " + fmt(ctlSel.value, vA);
    panes[1].lbl.textContent = "B · " + fmt(ctlSel2.value, vB);
    const doneA = vA.phase === "caught" || vA.phase === "landed" || vA.phase === "crash";
    const doneB = vB.phase === "caught" || vB.phase === "landed" || vB.phase === "crash";
    if (doneA && doneB && !s._duelBanner) {
      s._duelBanner = true;
      const bn = document.getElementById("banner");
      bn.textContent = `DUEL RESULT → ${fmt(ctlSel.value, vA)}  |  ${fmt(ctlSel2.value, vB)}`;
      bn.style.borderColor = "#38bdf8"; bn.style.color = "#f8fafc"; bn.classList.add("show");
    }
  } else {
    if (s.b.phase === "caught" && !s._bBanner) {
      s._bBanner = true;
      const bn = document.getElementById("banner");
      bn.textContent = `BOOSTER CAUGHT BY MECHAZILLA! (${ctlSel.value} · ${s.b.rl.td ? s.b.rl.td.xerr.toFixed(2) : "0.2"}m ERR · Apogee ${(s.b.apogee/1000).toFixed(1)} km)`;
      bn.style.borderColor = "#10b981"; bn.style.color = "#34d399"; bn.classList.add("show");
    }
    if (s.s.phase === "landed" && !s._sBanner) {
      s._sBanner = true;
      const bn = document.getElementById("banner");
      bn.textContent = `STARSHIP TOUCHDOWN AT ${(s.s.s/1000).toFixed(0)} km DOWNRANGE! · APOGEE ${(s.s.apogee/1000).toFixed(1)} km · PEAK ${(s.s.maxSpeed*3.6).toFixed(0)} km/h`;
      bn.style.borderColor = "#f59e0b"; bn.style.color = "#fde68a"; bn.classList.add("show");
    }
  }
}

function drawXRayAndPhase() {
  if (!S.showXray) return;
  const isShipFocus = S.track === "duel_flip" || (S.track !== "booster" && S.track !== "duel_catch" && S.track !== "duel_sim2real" && (S.sim.s.phase === "flip_burn" || S.sim.s.phase === "rl_land" || S.sim.s.phase === "landed"));
  const rlA = isShipFocus ? S.sim.s.rl : S.sim.b.rl;
  const rlB = S.track.startsWith("duel") ? (isShipFocus ? S.sim2.s.rl : S.sim2.b.rl) : null;

  // 1. CBF Phase-Space Envelope Canvas (h [0..145m] vs |vy| [0..22 m/s])
  const cp = document.getElementById("cv-phase"), ctx = cp.getContext("2d"), W = cp.width, H = cp.height;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(148,163,184,0.16)"; ctx.lineWidth = 1;
  ctx.strokeRect(24, 8, W - 32, H - 24);
  const toX = vyAbs => 24 + CLIP(vyAbs / 22.0, 0, 1) * (W - 32);
  const toY = hgt => (H - 16) - CLIP(hgt / 145.0, 0, 1) * (H - 24);

  // Safe touchdown zone (h < 6, |vy| < 2.0)
  ctx.fillStyle = "rgba(16,185,129,0.22)";
  ctx.fillRect(toX(0), toY(10), toX(2.0) - toX(0), toY(0) - toY(10));

  // CBF Safety Boundary: |v_safe(h)| = max(0.95, sqrt(2*2.2*max(h-1.2,0)))
  ctx.strokeStyle = "#ef4444"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let hg = 0; hg <= 145; hg += 2) {
    const vs = Math.max(0.95, Math.sqrt(2 * 2.2 * Math.max(hg - 1.2, 0)));
    const px = toX(vs), py = toY(hg);
    if (hg === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  }
  ctx.stroke(); ctx.setLineDash([]);

  const drawTrace = (tr, col) => {
    if (!tr || tr.length < 2) return;
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath();
    tr.forEach((pt, idx) => { const px = toX(pt[1]), py = toY(pt[0]); if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py); });
    ctx.stroke();
    const last = tr.at(-1);
    ctx.fillStyle = last[2] ? "#f97316" : col;
    ctx.beginPath(); ctx.arc(toX(last[1]), toY(last[0]), 3.5, 0, 6.283); ctx.fill();
  };
  if (rlB) drawTrace(rlB.traceHV, "#f59e0b");
  drawTrace(rlA.traceHV, "#38bdf8");

  ctx.fillStyle = "#94a3b8"; ctx.font = "9px system-ui";
  ctx.fillText("h (m)", 3, 14); ctx.fillText("CBF Limit", toX(13.5), 18); ctx.fillText("|vy| (m/s) →", W - 58, H - 4);

  // 2. Neural Activations & Guidance Split Canvas
  const cx = document.getElementById("cv-xray"), xctx = cx.getContext("2d"), XW = cx.width, XH = cx.height;
  xctx.clearRect(0, 0, XW, XH);
  const d = rlA.lastDiag;
  const pill = document.getElementById("cbf-pill");
  if (d && d.cbfActive) { pill.textContent = `CBF ACTIVE (+${(d.thrDeltaCbf*100).toFixed(0)}%)`; pill.classList.add("active"); }
  else { pill.textContent = rlA.cbfCount > 0 ? `CBF SAVED (${rlA.cbfCount})` : "CBF: STANDBY"; pill.classList.remove("active"); }

  xctx.fillStyle = "#94a3b8"; xctx.font = "9.5px system-ui";
  xctx.fillText(`Policy A (${ctlSel.value}) Layer-1 Neurons:`, 6, 12);
  if (d && d.neurons && d.neurons.length > 0) {
    const bw = (XW - 12) / d.neurons.length;
    d.neurons.forEach((v, i) => {
      const mag = CLIP(v, -1, 1);
      xctx.fillStyle = mag >= 0 ? "#38bdf8" : "#f59e0b";
      const bh = Math.abs(mag) * 18;
      xctx.fillRect(6 + i * bw, 35 - (mag >= 0 ? bh : 0), Math.max(2, bw - 2), bh);
    });
  } else {
    xctx.fillStyle = "#475569"; xctx.fillText("Waiting for AI terminal phase / Classical loop (no NN)", 8, 36);
  }

  // Guidance Split Bars (PID Base vs Res-PPO Residual)
  const pidT = d ? CLIP(d.pidThr, 0, 1) : 0, rlT = d ? CLIP(d.rlThr, -0.5, 0.5) : 0;
  const rlLat = d ? Math.hypot(d.rlAx, d.rlAz) : 0;
  xctx.fillStyle = "#cbd5e1";
  xctx.fillText(`PID Base Thr: ${(pidT*100).toFixed(0)}%`, 6, 68);
  xctx.fillStyle = "rgba(148,163,184,0.2)"; xctx.fillRect(92, 61, 148, 8);
  xctx.fillStyle = "#38bdf8"; xctx.fillRect(92, 61, 148 * pidT, 8);

  xctx.fillStyle = "#cbd5e1";
  xctx.fillText(`RL Wind-Lean: ${rlLat.toFixed(2)} m/s²`, 6, 84);
  xctx.fillStyle = "rgba(148,163,184,0.2)"; xctx.fillRect(92, 77, 148, 8);
  xctx.fillStyle = "#f59e0b"; xctx.fillRect(92, 77, 148 * CLIP(rlLat / 3.5, 0, 1), 8);

  xctx.fillStyle = "#cbd5e1";
  xctx.fillText(`RL Thr Res Δ: ${(rlT>=0?"+":"")}${(rlT*100).toFixed(1)}%`, 6, 100);
}

function runStormBatch() {
  const N = 20, idA = ctlSel.value, idB = ctlSel2.value, s2r = S.batchSim2Real;
  const rng = gaussSrc(9001);
  const runOne = (id, cond) => {
    const r = new TerminalRLRunner(id, [cond.wx, cond.wz], cond.gsig, {
      delaySteps: s2r ? 1 : 0, massScale: cond.massScale, thrustScale: cond.thrustScale
    });
    r.init(cond.x, cond.y, cond.z, cond.vx, cond.vy, cond.vz, cond.tilt, cond.az);
    for (let t = 0; t < 500 && !r.done; t++) r.step(cond.z1[t], cond.z2[t]);
    const xerr = r.td ? r.td.xerr : Math.hypot(r.pos[0], r.pos[2]);
    const spd = r.td ? r.td.speed : Math.hypot(...r.vel);
    return { ok: r.ok, xerr, spd, fuel: C.fuel_mass - r.fuel };
  };
  const resA = [], resB = [];
  const baseWx = Math.hypot(...S.wind) > 2 ? S.wind[0] : 6.5, baseWz = Math.hypot(...S.wind) > 2 ? S.wind[1] : -3.5;
  for (let i = 0; i < N; i++) {
    const cond = {
      x: (rng() * 8), y: 125 + rng() * 12, z: (rng() * 8),
      vx: rng() * 1.4, vy: -14 + rng() * 2, vz: rng() * 1.4,
      tilt: 2.0 + Math.abs(rng()) * 1.5, az: (i / N) * 6.283,
      wx: baseWx + rng() * 2.2, wz: baseWz + rng() * 2.2, gsig: Math.max(1.2, S.gsig),
      massScale: s2r ? (0.85 + (i % 5) * 0.09) : 1.0,
      thrustScale: s2r ? (0.90 + (i % 3) * 0.09) : 1.0,
      z1: Array.from({ length: 500 }, () => rng()), z2: Array.from({ length: 500 }, () => rng()),
    };
    resA.push(runOne(idA, cond));
    resB.push(runOne(idB, cond));
  }
  const okA = resA.filter(r => r.ok).length, okB = resB.filter(r => r.ok).length;
  const errA = resA.reduce((s, r) => s + r.xerr, 0) / N, errB = resB.reduce((s, r) => s + r.xerr, 0) / N;
  document.getElementById("batch-summary").innerHTML =
    `<span style="color:#94a3b8">${s2r ? "Sim2Real (50ms+Mass)" : "Storm Crosswind"} · 20 eps:</span><br>` +
    `<span style="color:#38bdf8"><b>${idA}: ${okA}/${N} (${Math.round(okA/N*100)}%)</b></span> · avg ${errA.toFixed(1)}m<br>` +
    `<span style="color:#f59e0b"><b>${idB}: ${okB}/${N} (${Math.round(okB/N*100)}%)</b></span> · avg ${errB.toFixed(1)}m`;

  const cb = document.getElementById("cv-batch"); cb.style.display = "block";
  const bctx = cb.getContext("2d"), BW = cb.width, BH = cb.height;
  bctx.clearRect(0, 0, BW, BH);
  const px = e => 20 + CLIP(e / 15.0, 0, 1) * (BW - 28), py = sp => (BH - 14) - CLIP(sp / 4.0, 0, 1) * (BH - 20);
  // Safe 10m x 2.0 m/s landing box
  bctx.fillStyle = "rgba(16,185,129,0.16)"; bctx.fillRect(px(0), py(2.0), px(10) - px(0), py(0) - py(2.0));
  bctx.strokeStyle = "rgba(16,185,129,0.5)"; bctx.setLineDash([3,2]); bctx.strokeRect(px(0), py(2.0), px(10) - px(0), py(0) - py(2.0)); bctx.setLineDash([]);
  resB.forEach(r => { bctx.fillStyle = r.ok ? "rgba(245,158,11,0.85)" : "rgba(239,68,68,0.8)"; bctx.fillRect(px(r.xerr)-2, py(r.spd)-2, 4, 4); });
  resA.forEach(r => { bctx.fillStyle = r.ok ? "#38bdf8" : "#ef4444"; bctx.beginPath(); bctx.arc(px(r.xerr), py(r.spd), 3.0, 0, 6.283); bctx.fill(); });
  bctx.fillStyle = "#94a3b8"; bctx.font = "8.5px system-ui"; bctx.fillText("10m", px(10)-8, BH-3); bctx.fillText("2m/s", 2, py(2.0)+3);
}

/* ---------- Render One Pane Relative to Tracked Vehicle (Floating Origin!) ---------- */
function renderPane(pane, simObj, dtr, followMode) {
  const g = pane.gfx, s = simObj, b = s.b, sh = s.s;

  // Choose active tracked body for this pane
  let target = "ship";
  if (followMode === "booster") target = "booster";
  else if (followMode === "auto") {
    if (s.phase === "countdown" || s.phase === "ascent" || s.phase === "hotstage") target = "ship";
    else if (b.phase === "landing_burn" || b.phase === "rl_catch" || (b.phase === "caught" && sh.phase === "coast_orbit")) target = "booster";
    else target = "ship";
  }

  const bCart = arcToCartesian(b.s, b.h, b.z);
  const sCart = arcToCartesian(sh.s, sh.h, sh.z);
  const origin = target === "booster" ? bCart : sCart; // Double-precision Floating Origin!
  const focusAlt = target === "booster" ? b.h : sh.h;

  // Place Earth & Starbase & Pad & Vehicles relative to Floating Origin -> ZERO Float32 jitter at 1,000 km!!
  g.earthGroup.position.set(-origin[0], -R_EARTH - origin[1], -origin[2]);
  g.starbaseGroup.position.set(-origin[0], -origin[1], -origin[2]);
  const drPadCart = arcToCartesian(sh.landSiteS, 0, 0);
  const drRotZ = -(sh.landSiteS / R_EARTH);
  g.downrangePad.position.set(drPadCart[0] - origin[0], drPadCart[1] - origin[1], drPadCart[2] - origin[2]);
  g.downrangePad.rotation.z = drRotZ;

  // Sky & stars follow origin + respond smoothly to true altitude km
  g.skyDome.position.set(0, 0, 0);
  g.stars.position.set(0, 0, 0);
  g.skyMat.uniforms.altKm.value = focusAlt / 1000.0;
  g.starMat.opacity = CLIP((focusAlt - 8000) / 38000, 0.08, 0.95);

  // Booster mesh + grid fins + Mechazilla chopsticks + QD arm
  g.boosterGrp.position.set(bCart[0] - origin[0], bCart[1] - origin[1], bCart[2] - origin[2]);
  g.boosterGrp.quaternion.set(b.quat[1], b.quat[2], b.quat[3], b.quat[0]);
  g.bFins.forEach(fn => { fn.rotation.x = b.gridDeflect[0]; });
  g.bFlame.visible = b.thr > 0.01 && b.activeEng > 0;
  if (g.bFlame.visible) {
    const fl = 0.9 + Math.random() * 0.22, esc = b.activeEng >= 20 ? 1.0 : (b.activeEng >= 10 ? 0.72 : 0.45);
    g.bFlame.scale.set(esc, esc * (0.6 + 0.7*b.thr) * fl, esc);
    g.bEngLight.intensity = 28 * b.thr * esc;
  } else g.bEngLight.intensity = 0;
  g.bPlasma.material.opacity = b.plasma * 0.75;

  const chopOpen = LERP(0.55, 0.04, b.chopstickClose); // Swings shut when catching!
  g.armL.rotation.y = chopOpen;
  g.armR.rotation.y = -chopOpen;
  g.qdArm.rotation.y = s.phase === "countdown" ? 0 : -0.65;

  // Hot-stage collar
  if (s.hsRingAttached) {
    g.hsRingMesh.position.set(bCart[0] - origin[0], bCart[1] - origin[1], bCart[2] - origin[2]);
    g.hsRingMesh.quaternion.copy(g.boosterGrp.quaternion);
    const R = quatToMat(b.quat);
    g.hsRingMesh.position.x += R[0][1]*(SH_H*0.5+1.0);
    g.hsRingMesh.position.y += R[1][1]*(SH_H*0.5+1.0);
    g.hsRingMesh.position.z += R[2][1]*(SH_H*0.5+1.0);
  } else {
    const hc = arcToCartesian(s.hsRing.s, s.hsRing.h, s.hsRing.z);
    g.hsRingMesh.position.set(hc[0] - origin[0], hc[1] - origin[1], hc[2] - origin[2]);
    g.hsRingMesh.rotation.x += dtr * 0.8;
  }

  // Starship mesh + aero flaps + Pez hatch + vacuum blue flames + Mach-22 Plasma bow shock!
  g.shipGrp.position.set(sCart[0] - origin[0], sCart[1] - origin[1], sCart[2] - origin[2]);
  g.shipGrp.quaternion.set(sh.quat[1], sh.quat[2], sh.quat[3], sh.quat[0]);
  g.sFlaps.forEach(fp => {
    const a = fp.fwd ? sh.flapPitch * 0.75 : sh.flapPitch + fp.side * sh.flapRoll;
    fp.g.rotation.z = fp.side * (-0.25 + a);
  });
  g.pezHatch.position.y = 6.0 + sh.pezDoor * 3.5;
  g.pezHatch.rotation.x = -sh.pezDoor * 0.8;
  g.sFlame.visible = sh.thr > 0.01 && sh.activeEng > 0;
  if (g.sFlame.visible) {
    const fl = 0.9 + Math.random() * 0.2, esc = sh.activeEng >= 6 ? 1.15 : 0.68;
    // Vacuum plumes expand dramatically wide at high altitude!
    const vacExpand = LERP(1.0, 2.8, CLIP((sh.h - 35000)/55000, 0, 1));
    g.sFlame.scale.set(esc * vacExpand, esc * (0.65 + 0.55*sh.thr) * fl * LERP(1.0, 1.8, (vacExpand-1)/1.8), esc * vacExpand);
    g.sPlumeOuter.material.color.setHex(sh.h > 40000 ? 0x818cf8 : 0x38bdf8);
  }
  g.sPlasma.material.opacity = sh.plasma * 0.82;

  // Starlink satellites
  sh.starlinks.forEach((st, i) => {
    const sm = g.satMeshes[i]; if (!sm) return;
    sm.visible = true;
    const sc = arcToCartesian(st.s, st.h, st.z);
    sm.position.set(sc[0] - origin[0], sc[1] - origin[1], sc[2] - origin[2]);
    sm.rotation.y += dtr * 0.4;
  });

  // Pad Water Deluge Steam & Landing Plume
  const burningNearPad = (b.thr > 0.1 && b.h < 180) || (sh.thr > 0.1 && sh.h < 180);
  if (burningNearPad && S.running && Math.random() < 0.92) {
    const sm = g.steamPool[g.steamIdx++ % g.steamPool.length];
    const base = sh.h < 180 && sh.phase === "rl_land" ? sCart : [0, 0, 0];
    const ang = Math.random() * 6.283, spd = 12 + Math.random() * 34;
    sm._worldPos = [base[0] + (Math.random()-0.5)*14, base[1] + 2, base[2] + (Math.random()-0.5)*14];
    sm.scale.setScalar(1.0);
    sm.userData = { vx: Math.cos(ang)*spd, vy: 4 + Math.random()*9, vz: Math.sin(ang)*spd, life: 0.01, maxLife: 2.2 };
  }
  for (const sm of g.steamPool) {
    if (sm.userData.life > 0) {
      sm.userData.life += dtr; const k = sm.userData.life / sm.userData.maxLife;
      if (k >= 1) { sm.userData.life = 0; sm.material.opacity = 0; }
      else {
        sm._worldPos[0] += sm.userData.vx * dtr; sm._worldPos[1] += sm.userData.vy * dtr; sm._worldPos[2] += sm.userData.vz * dtr;
        sm.position.set(sm._worldPos[0] - origin[0], sm._worldPos[1] - origin[1], sm._worldPos[2] - origin[2]);
        sm.scale.setScalar(1.0 + k * 6.5);
        sm.material.opacity = (1 - k) * 0.42;
      }
    }
  }

  // Update Trail Lines relative to current Floating Origin!
  if (S.running) {
    if (g.rawBTrail.length === 0 || Math.hypot(bCart[0]-g.rawBTrail.at(-1)[0], bCart[1]-g.rawBTrail.at(-1)[1]) > 150) {
      g.rawBTrail.push([...bCart]); if (g.rawBTrail.length > 900) g.rawBTrail.shift();
    }
    if (g.rawSTrail.length === 0 || Math.hypot(sCart[0]-g.rawSTrail.at(-1)[0], sCart[1]-g.rawSTrail.at(-1)[1]) > 400) {
      g.rawSTrail.push([...sCart]); if (g.rawSTrail.length > 1400) g.rawSTrail.shift();
    }
  }
  g.bTrailGeo.setFromPoints(g.rawBTrail.map(pt => new THREE.Vector3(pt[0]-origin[0], pt[1]-origin[1], pt[2]-origin[2])));
  g.sTrailGeo.setFromPoints(g.rawSTrail.map(pt => new THREE.Vector3(pt[0]-origin[0], pt[1]-origin[1], pt[2]-origin[2])));

  // 3D Physical Force Vectors (Thrust = Cyan, Wind Drag = Red, RL Residual Lean = Amber)
  const actVeh = target === "booster" ? b : sh;
  const showVecs = S.showVec && (actVeh.phase === "rl_catch" || actVeh.phase === "rl_land" || actVeh.phase === "landing_burn" || actVeh.phase === "flip_burn");
  g.vecThrust.visible = g.vecDrag.visible = g.vecRes.visible = showVecs;
  if (showVecs) {
    const vPos = target === "booster" ? g.boosterGrp.position : g.shipGrp.position;
    const dg = actVeh.rl && actVeh.rl.lastDiag ? actVeh.rl.lastDiag : null;
    const R = quatToMat(actVeh.quat);
    g.vecThrust.position.copy(vPos);
    g.vecThrust.setDirection(new THREE.Vector3(R[0][1], R[1][1], R[2][1]).normalize());
    g.vecThrust.setLength(Math.max(18, 52 * actVeh.thr), 7, 4);
    const dx = dg ? dg.dragX * 500 : -S.wind[0] * 18, dz = dg ? dg.dragZ * 500 : -S.wind[1] * 18;
    const dMag = Math.hypot(dx, dz) || 1;
    g.vecDrag.position.copy(vPos);
    g.vecDrag.setDirection(new THREE.Vector3(dx / dMag, 0, dz / dMag));
    g.vecDrag.setLength(CLIP(dMag * 0.08, 14, 48), 6, 3.5);
    const rx = dg ? dg.rlAx : 0, rz = dg ? dg.rlAz : 0, rMag = Math.hypot(rx, rz);
    g.vecRes.visible = rMag > 0.08;
    if (g.vecRes.visible) {
      g.vecRes.position.copy(vPos);
      g.vecRes.setDirection(new THREE.Vector3(rx / rMag, 0, rz / rMag));
      g.vecRes.setLength(CLIP(rMag * 12, 12, 42), 6, 3.5);
    }
  }

  // Camera Director (100% scale: adapts from ~160 m closeup at tower -> wide orbital vista over curved Earth!)
  let cam = S.cam;
  if (cam === "auto") cam = (focusAlt > 2000 && focusAlt < 120000 && s.phase === "ascent") ? "chase" : "chase";
  if (cam === "chase") {
    const distScale = focusAlt > 30000 ? 220 : (focusAlt < 600 ? 155 : 185);
    const desPos = new THREE.Vector3(-distScale * 0.72, 22 + distScale * 0.14, distScale);
    const desTgt = new THREE.Vector3(0, focusAlt < 120 ? -10 : 0, 0);
    if (s.phase === "countdown") { desPos.set(-130, 35, 220); desTgt.set(0, -15, 0); }
    g.camSmoothPos.lerp(desPos, 0.08); g.camSmoothTgt.lerp(desTgt, 0.1);
    g.camera.position.copy(g.camSmoothPos); g.orbit.target.copy(g.camSmoothTgt);
  } else if (cam === "tower") {
    g.camera.position.set(140 - origin[0], 90 - origin[1], 195 - origin[2]);
    g.orbit.target.set(0, 0, 0);
  } else if (cam === "onboard") {
    g.camera.position.set(-14, 34, 18);
    g.orbit.target.set(0, -45, 0);
  }
  g.orbit.update();
  g.renderer.render(g.scene, g.camera);
}

/* ---------- Event Listeners & Animation Loop ---------- */
const sl = { wx: document.getElementById("s-wx"), wz: document.getElementById("s-wz"), gsig: document.getElementById("s-gust") };
function syncSliders() {
  sl.wx.value = S.wind[0]; sl.wz.value = S.wind[1]; sl.gsig.value = S.gsig;
  document.getElementById("o-wx").textContent = S.wind[0].toFixed(1)+" m/s";
  document.getElementById("o-wz").textContent = S.wind[1].toFixed(1)+" m/s";
  document.getElementById("o-gust").textContent = S.gsig.toFixed(1);
}
for (const k of ["wx","wz","gsig"]) sl[k].oninput = () => {
  if (k === "wx") S.wind[0] = +sl.wx.value;
  else if (k === "wz") S.wind[1] = +sl.wz.value;
  else S.gsig = +sl.gsig.value;
  if (S.sim) {
    S.sim.b.rl.wind = [...S.wind]; S.sim.b.rl.gsig = S.gsig;
    S.sim.s.rl.wind = [...S.wind]; S.sim.s.rl.gsig = S.gsig;
  }
  if (S.sim2) {
    S.sim2.b.rl.wind = [...S.wind]; S.sim2.b.rl.gsig = S.gsig;
    S.sim2.s.rl.wind = [...S.wind]; S.sim2.s.rl.gsig = S.gsig;
  }
  syncSliders();
};

document.getElementById("sel-track").onchange = e => {
  S.track = e.target.value;
  if (S.track.startsWith("duel")) resetMission("duel_init");
  else { setXrayVisible(false); applyDuelLayout(); }
};
document.getElementById("sel-cam").onchange = e => { S.cam = e.target.value; };
document.getElementById("sel-warp").onchange = e => { S.warp = e.target.value; };
document.getElementById("b-vec").onclick = e => { S.showVec = !S.showVec; e.target.textContent = S.showVec ? "Vectors: ON" : "Vectors: OFF"; e.target.classList.toggle("active", S.showVec); };
document.getElementById("b-xray").onclick = () => setXrayVisible(!S.showXray);
document.getElementById("b-batch-s2r").onclick = e => { S.batchSim2Real = !S.batchSim2Real; e.target.textContent = S.batchSim2Real ? "Sim2Real: ON" : "Sim2Real: OFF"; e.target.classList.toggle("active", S.batchSim2Real); };
document.getElementById("b-batch").onclick = runStormBatch;
document.getElementById("b-audio").onclick = e => { const on = sfx.toggle(); e.target.textContent = on ? "Audio: ON" : "Audio: OFF"; e.target.classList.toggle("active", on); };
document.getElementById("b-launch").onclick = () => resetMission("go");
document.getElementById("b-skip-hs").onclick = () => { if (S.track.startsWith("duel")) { S.track = "auto"; document.getElementById("sel-track").value = "auto"; } resetMission("hotstage"); };
document.getElementById("b-skip-catch").onclick = () => { if (S.track.startsWith("duel")) { S.track = "booster"; document.getElementById("sel-track").value = "booster"; } resetMission("catch"); };
document.getElementById("b-skip-entry").onclick = () => { if (S.track.startsWith("duel")) { S.track = "ship"; document.getElementById("sel-track").value = "ship"; } resetMission("reentry"); };
ctlSel.onchange = ctlSel2.onchange = () => resetMission(S.track.startsWith("duel") ? "duel_init" : null);

let tPrev = performance.now();
function animate(now) {
  const dtr = Math.min(0.05, (now - tPrev) / 1000); tPrev = now;
  if (S.running) {
    const warp = S.track.startsWith("duel") ? 1.0 : getWarp();
    const nSub = Math.max(1, Math.min(40, Math.ceil(dtr * warp / 0.05))), dt = (dtr * warp) / nSub;
    for (let k = 0; k < nSub; k++) {
      const z1 = S.rng(), z2 = S.rng();
      S.sim.step(dt, z1, z2);
      if (S.track.startsWith("duel")) S.sim2.step(dt, z1, z2);
    }
    updateUI();
    drawXRayAndPhase();
  }
  if (S.track === "duel_catch" || S.track === "duel_sim2real") {
    renderPane(panes[0], S.sim, dtr, "booster");
    renderPane(panes[1], S.sim2, dtr, "booster");
  } else if (S.track === "duel_flip") {
    renderPane(panes[0], S.sim, dtr, "ship");
    renderPane(panes[1], S.sim2, dtr, "ship");
  } else if (S.track === "split") {
    renderPane(panes[0], S.sim, dtr, "booster");
    renderPane(panes[1], S.sim, dtr, "ship");
  } else {
    renderPane(panes[0], S.sim, dtr, S.track);
  }
  const activeV = (S.track === "booster" || S.track === "duel_catch" || S.track === "duel_sim2real") ? S.sim.b : S.sim.s;
  sfx.update(S.running ? Math.max(S.sim.b.thr, S.sim.s.thr) : 0, Math.max(S.sim.b.activeEng, S.sim.s.activeEng), activeV.plasma);
  requestAnimationFrame(animate);
}

syncSliders();
resetMission(null);
requestAnimationFrame(animate);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    with open(args.policies, "r", encoding="utf-8") as f:
        pol = json.load(f)

    cfg = Rocket3DConfig()
    lqr = LQR3DController(cfg)
    pol["lqr"] = {
        "K_lat": np.asarray(lqr.K_lat_table).tolist(),
        "K_vert": np.asarray(lqr.K_vert_table).tolist(),
    }

    html = STARSHIP_HTML.replace("__SPACEX_JSON__", json.dumps(pol))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated 100%-Scale SpaceX Starship 3D Demo -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
