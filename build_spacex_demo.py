"""Generate an epic SpaceX-style 3D Full Mission Demo: Liftoff -> Stage Sep -> Satellite Deploy -> RL Landing."""

from __future__ import annotations

import argparse
import json
import os
import numpy as np

from rocket3d.config import Rocket3DConfig
from rocket3d.controllers import LQR3DController

SPACEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpaceX-Style 3D Mission: Launch, Deploy Satellite &amp; Land · Group 18 HUST</title>
<style>
:root{
  --bg:#060b16;--panel:rgba(10,18,34,0.80);--border:rgba(148,163,184,0.24);
  --cyan:#38bdf8;--amber:#f59e0b;--red:#ef4444;--green:#10b981;--text:#f1f5f9;--muted:#94a3b8;
}
*{box-sizing:border-box;user-select:none}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow:hidden}
#viewport{position:fixed;inset:0;display:grid;grid-template-columns:1fr}
#viewport.split{grid-template-columns:1fr 1fr;gap:2px;background:#0f172a}
.cam-pane{position:relative;width:100%;height:100%;overflow:hidden}
.cam-pane canvas{display:block;width:100%;height:100%}

.topbar{
  position:fixed;top:14px;left:16px;right:16px;display:flex;justify-content:space-between;align-items:center;
  pointer-events:none;z-index:20;gap:12px;flex-wrap:wrap;
}
.brand,.top-controls{
  pointer-events:auto;background:var(--panel);backdrop-filter:blur(12px);
  border:1px solid var(--border);border-radius:10px;padding:8px 14px;display:flex;align-items:center;gap:12px;
}
.dot{width:9px;height:9px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
.brand h1{font-size:14px;letter-spacing:.10em;text-transform:uppercase;margin:0;font-weight:700}
.brand span{font-size:12px;color:var(--muted)}
.phase-pill{
  padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  background:rgba(56,189,248,0.16);color:var(--cyan);border:1px solid rgba(56,189,248,0.35);
}
.phase-pill.landed{background:rgba(16,185,129,0.2);color:var(--green);border-color:rgba(16,185,129,0.5)}
.phase-pill.crash{background:rgba(239,68,68,0.2);color:var(--red);border-color:rgba(239,68,68,0.5)}
.phase-pill.orbit{background:rgba(245,158,11,0.2);color:var(--amber);border-color:rgba(245,158,11,0.5)}

select,button{
  font:inherit;font-size:12px;color:var(--text);background:rgba(15,23,42,0.9);
  border:1px solid var(--border);border-radius:6px;padding:6px 10px;cursor:pointer;transition:.15s;
}
select:hover,button:hover:not(:disabled){border-color:var(--cyan);background:rgba(30,41,59,0.95)}
button:disabled{opacity:.4;cursor:default}
button.primary{background:linear-gradient(135deg,#0284c7,#0b2a5b);border-color:rgba(56,189,248,0.6);font-weight:700;padding:6px 14px}
button.active{background:rgba(56,189,248,0.22);border-color:var(--cyan);color:var(--cyan);font-weight:600}

.hud-bottom{
  position:fixed;bottom:14px;left:16px;right:16px;display:flex;justify-content:space-between;align-items:flex-end;
  gap:14px;pointer-events:none;z-index:20;flex-wrap:wrap;
}
.hud-card{
  pointer-events:auto;background:var(--panel);backdrop-filter:blur(14px);
  border:1px solid var(--border);border-radius:12px;padding:12px 16px;
}
.telem-grid{display:grid;grid-template-columns:repeat(5,minmax(78px,1fr));gap:14px;align-items:center}
.gauge{display:flex;flex-direction:column;gap:2px}
.gauge .lbl{font-size:10px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted)}
.gauge .val{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums;color:#fff}
.gauge .unit{font-size:11px;color:var(--cyan);margin-left:2px}
.bar-wrap{width:100%;height:6px;background:rgba(255,255,255,0.1);border-radius:3px;overflow:hidden;margin-top:4px}
.bar-fill{height:100%;width:0%;background:linear-gradient(90deg,#f59e0b,#ef4444);transition:width .05s}
.bar-fill.fuel{background:linear-gradient(90deg,#10b981,#38bdf8)}

.horizon-wrap{display:flex;align-items:center;gap:14px}
canvas.horizon{width:76px;height:76px;border-radius:50%;border:2px solid rgba(56,189,248,0.45);background:#091326}

.mission-ctrl{display:flex;flex-direction:column;gap:8px;min-width:340px}
.slider-row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.sl{display:flex;flex-direction:column;gap:2px}
.sl label{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.sl output{color:var(--cyan);font-weight:600;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--cyan);margin:0}
.btn-row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}

/* Timeline pills */
.timeline{
  position:fixed;top:68px;left:16px;z-index:18;display:flex;gap:6px;pointer-events:none;flex-wrap:wrap;
}
.tstep{
  font-size:11px;padding:4px 9px;border-radius:6px;background:rgba(10,18,34,0.72);
  border:1px solid var(--border);color:var(--muted);letter-spacing:.04em;
}
.tstep.on{color:#fff;border-color:var(--cyan);background:rgba(2,132,199,0.28);font-weight:700}
.tstep.done{color:var(--green);border-color:rgba(16,185,129,0.45)}

.banner{
  position:fixed;top:106px;left:50%;transform:translateX(-50%);z-index:25;pointer-events:none;
  background:rgba(6,11,22,0.88);backdrop-filter:blur(10px);border:1px solid var(--border);
  border-radius:999px;padding:8px 22px;font-size:14px;font-weight:700;letter-spacing:.06em;
  opacity:0;transition:opacity .3s;white-space:nowrap;
}
.banner.show{opacity:1}
.pane-label{
  position:absolute;top:106px;left:16px;z-index:15;background:var(--panel);border:1px solid var(--border);
  padding:4px 10px;border-radius:6px;font-size:12px;font-weight:700;color:var(--cyan);pointer-events:none;
}
</style>
</head>
<body>

<div id="viewport"></div>

<div class="topbar">
  <div class="brand">
    <div class="dot" id="live-dot"></div>
    <div>
      <h1>GROUP 18 · HUST-SAT 18 LAUNCH &amp; RECOVERY</h1>
      <span>Liftoff · Stage Separation · Satellite Deployment · 6-DoF RL Landing</span>
    </div>
    <span class="phase-pill" id="phase-pill">ON LAUNCH PAD LC-39A</span>
  </div>

  <div class="top-controls">
    <select id="sel-mission" title="Flight profile">
      <option value="full">Mission: Launch → Deploy Satellite → Land</option>
      <option value="spacex">Mission: High-Altitude Entry &amp; Land (280m)</option>
      <option value="randomized">Mission: Storm Crosswind Test (165m)</option>
      <option value="nominal">Mission: Nominal Precision Drop (135m)</option>
    </select>
    <select id="sel-site" title="Landing Site">
      <option value="droneship">Site: OCISLY Ocean Drone Ship</option>
      <option value="lz1">Site: LZ-1 Coastal Landing Pad</option>
    </select>
    <select id="sel-cam" title="Camera Angle">
      <option value="auto">Cam: Auto Mission Director</option>
      <option value="chase">Cam: Booster Chase</option>
      <option value="sat">Cam: Payload / Satellite</option>
      <option value="pad">Cam: Drone Ship Up-View</option>
      <option value="onboard">Cam: Booster Onboard</option>
      <option value="orbit">Cam: Free Orbit</option>
    </select>
    <button id="b-split" title="Compare 2 controllers side-by-side">Split Duel</button>
    <button id="b-audio" title="Synthesized rocket engine audio">Audio: OFF</button>
    <a href="starship_demo_3d.html" style="text-decoration:none"><button type="button" class="primary" title="Launch 100%-Scale SpaceX Starship (920 km)">Starship 100% Scale</button></a>
  </div>
</div>

<div class="timeline" id="timeline">
  <span class="tstep" data-st="ascent">1. Liftoff</span>
  <span class="tstep" data-st="sep">2. MECO &amp; Stage Sep</span>
  <span class="tstep" data-st="deploy">3. Fairing &amp; Sat Deploy</span>
  <span class="tstep" data-st="entry">4. Boostback &amp; Entry</span>
  <span class="tstep" data-st="land">5. RL Terminal Landing</span>
</div>

<div class="banner" id="banner"></div>

<div class="hud-bottom">
  <div class="hud-card horizon-wrap">
    <canvas id="horizon-cv" class="horizon" width="152" height="152"></canvas>
    <div class="telem-grid">
      <div class="gauge">
        <span class="lbl">Altitude</span>
        <div><span class="val" id="h-alt">0.0</span><span class="unit">m</span></div>
      </div>
      <div class="gauge">
        <span class="lbl">Speed</span>
        <div><span class="val" id="h-spd">0.0</span><span class="unit">m/s</span></div>
      </div>
      <div class="gauge">
        <span class="lbl">Tilt</span>
        <div><span class="val" id="h-tilt">0.0</span><span class="unit">°</span></div>
      </div>
      <div class="gauge">
        <span class="lbl">Throttle</span>
        <div><span class="val" id="h-thr">0</span><span class="unit">%</span></div>
        <div class="bar-wrap"><div class="bar-fill" id="b-thr"></div></div>
      </div>
      <div class="gauge">
        <span class="lbl">Landing Fuel</span>
        <div><span class="val" id="h-fuel">100</span><span class="unit">%</span></div>
        <div class="bar-wrap"><div class="bar-fill fuel" id="b-fuel"></div></div>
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
      <select id="sel-ctl1"></select>
      <select id="sel-ctl2" style="display:none"></select>
      <button id="b-launch" class="primary">Ignite &amp; Launch</button>
      <button id="b-random">New Seed</button>
      <button id="b-poke">Crosswind Gust!</button>
      <button id="b-speed">1x</button>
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

const DATA = window.SPACEX_DATA;
const C = DATA.cfg;
const RUNNING = 0, LANDED = 1, CRASH = 2, OOB = 3, TIMEOUT = 4;
const D2R = Math.PI / 180;
const hh = C.height / 2, L = C.leg_span, GM = C.gimbal_max_deg * D2R;
const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const f32 = Math.fround;

/* ---------- Math & Quaternion helpers ---------- */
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

/* ---------- 6-DoF Physics + Full Ascent/Deploy/Return State ---------- */
class Sim3D {
  constructor(init) {
    this.pos = [...init.pos]; this.vel = [...init.vel];
    this.quat = [...init.quat]; this.omega = [...init.omega];
    this.wind = [...init.wind]; this.gsig = init.gsig;
    this.gust = [0, 0]; this.fuel = C.fuel_mass; this.fuel_used = 0;
    this.prev_act = [0,0,0,0,0,0];
    this.thr = 0; this.gx = 0; this.gz = 0; this.rcs = [0,0,0];
    this.t = 0; this.settle = 0; this.outcome = RUNNING; this.td = null;
    this.legDeploy = 0;
    this.stage = init.stage || "terminal"; // "ascent", "sep", "deploy", "entry", "terminal"
    this.entryMode = init.entryMode || false;

    // Stage 2 + Fairing + Satellite state (world space)
    this.s2Attached = init.s2Attached || false;
    this.s2Pos = [...this.pos]; this.s2Vel = [0,0,0]; this.s2Quat = [...this.quat];
    this.s2Burn = false;
    this.fairingOpen = 0;     // 0 -> 1
    this.satDeployed = false;
    this.satPos = [...this.pos]; this.satVel = [0,0,0];
    this.solarDeploy = 0;     // 0 -> 1
    this.satTimer = 0;
    this.padX = init.pos[0]; this.padZ = init.pos[2];
    this.ascentTime = 0;
    this.sepFlash = 0;
  }
  zcg() { return this.fuel * C.tank_center / (C.dry_mass + this.fuel); }
  legsAndNose(R) {
    const yg = this.pos[1] - R[1][1] * this.zcg();
    const legs = [
      yg + R[1][0]*L - R[1][1]*hh, yg - R[1][0]*L - R[1][1]*hh,
      yg + R[1][2]*L - R[1][1]*hh, yg - R[1][2]*L - R[1][1]*hh,
    ];
    return { legs, nose: yg + R[1][1]*hh };
  }
  obs() {
    const R = quatToMat(this.quat);
    const { legs } = this.legsAndNose(R);
    const flags = legs.map(y => y < C.leg_sense_height ? 1 : 0);
    return [
      this.pos[0]/50, this.pos[1]/100, this.pos[2]/50,
      this.vel[0]/10, this.vel[1]/20, this.vel[2]/10,
      ...this.quat, ...this.omega,
      this.fuel / C.fuel_mass, ...flags, ...this.prev_act,
      (this.wind[0]+this.gust[0])/8, (this.wind[1]+this.gust[1])/8
    ].map(f32);
  }
  stepAscentAndDeploy(z1, z2) {
    const dt = C.dt;
    this.t++;
    // Advance Stage 2 & Satellite kinematics if detached
    if (!this.s2Attached) {
      this.s2Pos[0] += this.s2Vel[0]*dt; this.s2Pos[1] += this.s2Vel[1]*dt; this.s2Pos[2] += this.s2Vel[2]*dt;
      if (this.s2Burn) {
        this.s2Vel[0] += 3.6*dt; this.s2Vel[1] += 13.5*dt; this.s2Vel[2] -= 2.2*dt;
      }
      if (this.stage === "deploy" || this.satDeployed) {
        this.fairingOpen = Math.min(1, this.fairingOpen + dt * 0.9);
        this.satTimer += dt;
        if (this.fairingOpen > 0.65 && !this.satDeployed) {
          this.satDeployed = true;
          this.satPos = [this.s2Pos[0], this.s2Pos[1] + 2.2, this.s2Pos[2]];
          this.satVel = [this.s2Vel[0] + 1.8, this.s2Vel[1] + 5.5, this.s2Vel[2] - 1.2];
        }
        if (this.satDeployed) {
          this.satPos[0] += this.satVel[0]*dt; this.satPos[1] += this.satVel[1]*dt; this.satPos[2] += this.satVel[2]*dt;
          this.solarDeploy = Math.min(1, this.solarDeploy + dt * 0.65);
        }
      }
    }
    if (this.sepFlash > 0) this.sepFlash = Math.max(0, this.sepFlash - dt);

    if (this.stage === "ascent") {
      this.ascentTime += dt;
      // Strong upright liftoff -> gentle gravity turn back toward (0, 0, 0) pad
      const t = this.ascentTime;
      const pitchTarget = t < 1.8 ? 0 : clip((t - 1.8) * 0.036, 0, 0.22);
      const qTarget = axisAngleQuat([-0.48, 0, -0.88], pitchTarget); // tilts +Y toward (+X, -Z)
      // Smoothly slerp orientation toward gravity-turn profile
      for (let i = 0; i < 4; i++) this.quat[i] += (qTarget[i] - this.quat[i]) * Math.min(1, dt * 3.0);
      const qn = Math.hypot(...this.quat) || 1; this.quat = this.quat.map(v => v / qn);
      const R = quatToMat(this.quat);
      const thr = 1.0;
      const accelMag = 16.0; // controlled 9-engine liftoff thrust
      this.vel[0] += R[0][1]*accelMag*dt;
      this.vel[1] += (R[1][1]*accelMag - C.g)*dt;
      this.vel[2] += R[2][1]*accelMag*dt;
      this.pos[0] += this.vel[0]*dt;
      this.pos[1] += this.vel[1]*dt;
      this.pos[2] += this.vel[2]*dt;
      this.thr = thr; this.gx = 0; this.gz = 0; this.rcs = [0,0,0];
      this.s2Pos = [...this.pos]; this.s2Vel = [...this.vel]; this.s2Quat = [...this.quat];
      if (this.pos[1] >= 235) {
        // MECO & Stage Separation!
        this.stage = "sep";
        this.thr = 0;
        this.s2Attached = false;
        this.s2Burn = true;
        this.sepFlash = 0.6;
        const Rsep = quatToMat(this.quat);
        this.s2Pos = [this.pos[0] + Rsep[0][1]*6.5, this.pos[1] + Rsep[1][1]*6.5, this.pos[2] + Rsep[2][1]*6.5];
        this.s2Vel = [this.vel[0] + Rsep[0][1]*4.0, this.vel[1] + Rsep[1][1]*4.0, this.vel[2] + Rsep[2][1]*4.0];
        this.ascentTime = 0;
      }
      return RUNNING;
    }

    if (this.stage === "sep" || this.stage === "deploy") {
      this.ascentTime += dt;
      // Stage 1 coasts ballistic arc & RCS rotates back upright toward pad
      this.vel[1] -= C.g * dt;
      this.pos[0] += this.vel[0] * 0.45 * dt;
      this.pos[1] += this.vel[1] * dt;
      this.pos[2] += this.vel[2] * 0.45 * dt;
      const qUpright = [1, 0, 0, 0];
      for (let i = 0; i < 4; i++) this.quat[i] += (qUpright[i] - this.quat[i]) * Math.min(1, dt * 1.6);
      const qn = Math.hypot(...this.quat) || 1; this.quat = this.quat.map(v => v / qn);
      this.thr = 0;
      this.rcs = [0.6, -0.5, 0];
      // Switch to deploy after 1.5s of Stage 2 burn
      if (this.stage === "sep" && this.ascentTime >= 1.5) {
        this.stage = "deploy";
        this.s2Burn = false;
      }
      // Once satellite unfolds solar wings, hand off Stage 1 to Boostback & Entry!
      if (this.stage === "deploy" && this.solarDeploy >= 0.98) {
        this.stage = "entry";
        this.entryMode = true;
        this.fuel = C.fuel_mass; // fresh landing propellant reserve budgeted for Stage 1 recovery
        this.fuel_used = 0;
        this.quat = [1, 0, 0, 0];
        this.omega = [0, 0, 0];
        this.vel = [clip(-this.pos[0]*0.15, -8, 8), Math.min(this.vel[1], -12.0), clip(-this.pos[2]*0.15, -8, 8)];
      }
      return RUNNING;
    }
    return RUNNING;
  }
  step(a, z1, z2) {
    const dt = C.dt, g = C.g;
    // Update Stage 2 / Satellite drift in background during entry & terminal
    if (!this.s2Attached) {
      this.s2Pos[0] += this.s2Vel[0]*dt; this.s2Pos[1] += this.s2Vel[1]*dt; this.s2Pos[2] += this.s2Vel[2]*dt;
      if (this.satDeployed) {
        this.satPos[0] += this.satVel[0]*dt; this.satPos[1] += this.satVel[1]*dt; this.satPos[2] += this.satVel[2]*dt;
      }
    }
    const act = a.map(v => clip(v, -1, 1));
    const frozen = this.settle > 0, active = !frozen, hasFuel = this.fuel > 0;
    const on = act[0] >= C.off_threshold && hasFuel;
    const thr = on ? C.min_throttle + (1 - C.min_throttle)*(act[0] - C.off_threshold)/(1 - C.off_threshold) : 0;
    const gx = act[1]*GM, gz = act[2]*GM;
    const rx = hasFuel ? act[3] : 0, rz = hasFuel ? act[4] : 0, rr = hasFuel ? act[5] : 0;
    const mass = C.dry_mass + this.fuel, zcgOld = this.zcg();
    const T = thr*C.max_thrust, Frx = rx*C.rcs_force, Frz = rz*C.rcs_force, Frr = rr*C.rcs_force;
    const FthB = [T*Math.sin(gx)*Math.cos(gz), T*Math.cos(gx)*Math.cos(gz), T*Math.sin(gz)];
    const Fb = [FthB[0]+Frx, FthB[1], FthB[2]+Frz];
    const R = quatToMat(this.quat);
    const Fw = [
      R[0][0]*Fb[0]+R[0][1]*Fb[1]+R[0][2]*Fb[2],
      R[1][0]*Fb[0]+R[1][1]*Fb[1]+R[1][2]*Fb[2],
      R[2][0]*Fb[0]+R[2][1]*Fb[1]+R[2][2]*Fb[2],
    ];
    this.gust[0] += (-this.gust[0]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z1;
    this.gust[1] += (-this.gust[1]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z2;
    const rvx = this.vel[0] - (this.wind[0]+this.gust[0]), rvy = this.vel[1], rvz = this.vel[2] - (this.wind[1]+this.gust[1]);
    const rs = Math.hypot(rvx, rvy, rvz);
    const FaeroW = [-C.drag_k*rs*rvx, -C.drag_k*rs*rvy, -C.drag_k*rs*rvz];
    Fw[0]+=FaeroW[0]; Fw[1]+=FaeroW[1]; Fw[2]+=FaeroW[2];
    const FaeroB = [
      R[0][0]*FaeroW[0]+R[1][0]*FaeroW[1]+R[2][0]*FaeroW[2],
      R[0][1]*FaeroW[0]+R[1][1]*FaeroW[1]+R[2][1]*FaeroW[2],
      R[0][2]*FaeroW[0]+R[1][2]*FaeroW[1]+R[2][2]*FaeroW[2],
    ];
    const r_eng=-(hh+zcgOld), r_rcs=hh-zcgOld, r_cp=C.z_cp-zcgOld;
    const taux = r_eng*FthB[2] + r_rcs*Frz + r_cp*FaeroB[2];
    const tauy = C.rcs_roll_arm * Frr;
    const tauz = -r_eng*FthB[0] - r_rcs*Frx - r_cp*FaeroB[0];
    const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcgOld**2 + this.fuel*C.tank_len**2/12 + this.fuel*(C.tank_center-zcgOld)**2;
    const iroll = 0.5*mass*C.body_radius**2;
    const Iw = [ilat*this.omega[0], iroll*this.omega[1], ilat*this.omega[2]];
    const gyro = [this.omega[1]*Iw[2]-this.omega[2]*Iw[1], this.omega[2]*Iw[0]-this.omega[0]*Iw[2], this.omega[0]*Iw[1]-this.omega[1]*Iw[0]];
    const alpha = [(taux-gyro[0])/ilat-C.ang_damp*this.omega[0], (tauy-gyro[1])/iroll-C.ang_damp*this.omega[1], (tauz-gyro[2])/ilat-C.ang_damp*this.omega[2]];
    const rcsL1 = Math.abs(rx)+Math.abs(rz)+Math.abs(rr);
    const burn = T/(C.isp*g) + rcsL1*C.rcs_force/(C.rcs_isp*g);
    const dfuel = Math.min(burn*dt, this.fuel);
    if (active) {
      this.vel[0]+=Fw[0]/mass*dt; this.vel[1]+=(Fw[1]/mass-g)*dt; this.vel[2]+=Fw[2]/mass*dt;
      this.pos[0]+=this.vel[0]*dt; this.pos[1]+=this.vel[1]*dt; this.pos[2]+=this.vel[2]*dt;
      this.omega[0]+=alpha[0]*dt; this.omega[1]+=alpha[1]*dt; this.omega[2]+=alpha[2]*dt;
      this.quat = quatStep(this.quat, this.omega, dt);
      this.fuel -= dfuel; this.fuel_used += dfuel;
    }
    const dz = this.zcg() - zcgOld;
    const Rn = quatToMat(this.quat);
    if (active) { this.pos[0]-=dz*Rn[0][1]; this.pos[1]-=dz*Rn[1][1]; this.pos[2]-=dz*Rn[2][1]; }
    this.prev_act = [thr, act[1], act[2], rx, rz, rr];
    this.thr = thr; this.gx = act[1]; this.gz = act[2]; this.rcs = [rx, rz, rr];
    this.t++;

    const { legs, nose } = this.legsAndNose(Rn);
    const minLeg = Math.min(...legs);
    if (minLeg < 35) this.legDeploy = Math.min(1, this.legDeploy + dt * 1.5);

    const ymin = Math.min(minLeg, nose);
    const contact = active && ymin <= 0;
    const vh = Math.hypot(this.vel[0], this.vel[2]);
    const tilt = Math.acos(clip(Rn[1][1], -1, 1));
    const xerr = Math.hypot(this.pos[0], this.pos[2]);
    const fast = !(Math.abs(this.vel[1]) < C.land_vy);
    const side = !(vh < C.land_vh);
    const tilted = !(tilt < C.land_theta_deg * D2R);
    const offpad = !(xerr < C.pad_radius);
    const noseLow = !(nose > 0.5*hh);
    const ok = !fast && !side && !tilted && !offpad && !noseLow;
    if (contact) this.td = { speed: Math.hypot(...this.vel), xerr, tilt, vy: this.vel[1], vh, fast, side, tilted, offpad, noseLow, ok };
    if (contact && !ok) this.outcome = CRASH;
    if (contact && ok) { this.pos[1] -= ymin; this.vel = [0,0,0]; this.omega = [0,0,0]; }
    this.settle = (contact && ok) ? 1 : (frozen ? this.settle + 1 : this.settle);
    if (frozen && this.settle >= C.settle_steps) this.outcome = LANDED;
    if (this.outcome === RUNNING && (Math.abs(this.pos[0]) > 300 || Math.abs(this.pos[2]) > 300 || this.pos[1] > 800)) this.outcome = OOB;
    if (this.outcome === RUNNING && this.t >= C.max_steps * 3) this.outcome = TIMEOUT;
    return this.outcome;
  }
}

/* ---------- Controllers ---------- */
function makeRL(spec) {
  let integ = 0;
  return {
    reset() { integ = 0; },
    act(obs) {
      let feat = obs;
      if (spec.kind === "res_ppo_pid_cbf") {
        const R = quatToMat(obs.slice(6, 10));
        const uy = R[1][1], y = obs[1]*100, vx = obs[3]*10, vy = obs[4]*20, vz = obs[5]*10;
        const fuel = obs[13]*C.fuel_mass, mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
        const h = Math.max(y - (hh + zcg)*Math.max(uy, 0), 0);
        const wx = obs[24]*8, wz = obs[25]*8, vrx = vx - wx, vrz = vz - wz;
        const vmag = Math.hypot(vrx, vy, vrz);
        const dx = -C.drag_k*vmag*vrx/500, dz = -C.drag_k*vmag*vrz/500;
        const db0 = R[0][0]*dx + R[2][0]*dz, db2 = R[0][2]*dx + R[2][2]*dz;
        feat = [...obs, h/100, vrx/15, vrz/15, dx, dz, db0, db2, h < 15 ? 1 : 0].map(f32);
      }
      let h = feat.map((o, i) => f32(clip((o - spec.obs_mean[i])/Math.sqrt(spec.obs_var[i]+spec.obs_eps), -spec.obs_clip, spec.obs_clip)));
      const layers = spec.actor, isRelu = spec.kind.includes("relu");
      for (let l = 0; l < layers.length; l++) {
        const { W, b } = layers[l], o = new Array(W.length);
        for (let r = 0; r < W.length; r++) {
          let s = f32(b[r]); const row = W[r];
          for (let c = 0; c < row.length; c++) s += f32(row[c]) * h[c];
          s = f32(s);
          o[r] = l < layers.length - 1 ? (isRelu ? Math.max(0, s) : f32(Math.tanh(s))) : s;
        }
        h = o;
      }
      if (spec.kind === "res_ppo_pid_cbf") {
        const p = spec.pid_params, d0 = clip(h[0], -1, 1), d1 = clip(h[1], -1, 1), d2 = clip(h[2], -1, 1);
        const x = obs[0]*50, y = obs[1]*100, z = obs[2]*50, vx = obs[3]*10, vy = obs[4]*20, vz = obs[5]*10;
        const q = obs.slice(6, 10), om = obs.slice(10, 13), fuel = obs[13]*C.fuel_mass;
        const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
        const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
        const hgt = Math.max(y - (hh + zcg)*Math.max(u[1], 0), 0);
        const vt = -Math.max(Math.sqrt(2*p.a_dec*Math.max(hgt - 1, 0)), p.v_floor);
        const ev = vt - vy;
        integ = clip(integ + ev*C.dt, -3, 3) * 0.995;
        const Tcmd = mass*(C.g + p.kp_v*ev + p.ki_v*integ) / Math.max(u[1], 0.7);
        let thrCmd = Tcmd / C.max_thrust + spec.thr_scale * d0;
        if (spec.use_cbf) {
          const vs = -Math.max(1.45, Math.sqrt(2*4.2*Math.max(hgt - 0.6, 0)));
          if (hgt < 35 && vy < vs) {
            const tr = clip(mass*(C.g + 4.5*(vs - vy))/(Math.max(u[1], 0.65)*C.max_thrust), p.off_thr + 0.05, 1);
            thrCmd = Math.max(thrCmd, tr);
          }
        }
        const on = thrCmd > p.off_thr, thr = clip(thrCmd, C.min_throttle, 1);
        const a0 = on ? C.off_threshold + (thr - C.min_throttle)/(1 - C.min_throttle)*(1 - C.off_threshold) : -1;
        const T = on ? thr*C.max_thrust : 0;
        const fade = clip((hgt - 3)/Math.max(p.h_fade, 1e-3), 0, 1);
        let ax = (-p.kx*x - p.kvx*vx)*fade + spec.lat_scale * d1;
        let az = (-p.kx*z - p.kvx*vz)*fade + spec.lat_scale * d2;
        const ah = Math.hypot(ax, az), thLim = hgt < 6 ? 9.0*D2R : p.theta_max, ahMax = C.g*Math.tan(thLim);
        if (ah > ahMax) { ax *= ahMax/ah; az *= ahMax/ah; }
        const un = Math.hypot(ax, C.g, az) || 1, ud = [ax/un, C.g/un, az/un];
        const ew = [u[1]*ud[2]-u[2]*ud[1], u[2]*ud[0]-u[0]*ud[2], u[0]*ud[1]-u[1]*ud[0]];
        const eb = [R[0][0]*ew[0]+R[1][0]*ew[1]+R[2][0]*ew[2], 0, R[0][2]*ew[0]+R[1][2]*ew[1]+R[2][2]*ew[2]];
        const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcg**2 + fuel*C.tank_len**2/12 + fuel*(C.tank_center-zcg)**2;
        const iroll = 0.5*mass*C.body_radius**2;
        const tx = ilat*(p.kp_th*eb[0] - p.kd_th*om[0]), tz = ilat*(p.kp_th*eb[2] - p.kd_th*om[2]), ty = -iroll*p.kd_roll*om[1];
        const le = hh+zcg, lr = hh-zcg, sgm = Math.sin(GM);
        const sx = clip(tz/(le*Math.max(T,1)), -sgm, sgm), sz = clip(-tx/(le*Math.max(T,1)), -sgm, sgm);
        const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
        const txr = tx - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tz - (on ? le*T*Math.sin(a1*GM) : 0);
        return [f32(a0), f32(a1), f32(a2), f32(clip(-tzr/(lr*C.rcs_force),-1,1)), f32(clip(txr/(lr*C.rcs_force),-1,1)), f32(clip(ty/(C.rcs_roll_arm*C.rcs_force),-1,1))];
      }
      if (spec.kind === "sac_relu_tanh") return h.slice(0, C.act_dim).map(v => f32(Math.tanh(v)));
      if (spec.kind === "td3_relu_tanh") return h.map(v => f32(Math.tanh(v)));
      return h;
    }
  };
}
class PID3D {
  constructor(params) { this.p = params; this.integ = 0; }
  act(obs) {
    const p = this.p;
    const x=obs[0]*50, y=obs[1]*100, z=obs[2]*50, vx=obs[3]*10, vy=obs[4]*20, vz=obs[5]*10;
    const q=obs.slice(6,10), om=obs.slice(10,13), fuel=obs[13]*C.fuel_mass;
    const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
    const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
    const h = Math.max(y - (hh + zcg)*Math.max(u[1], 0), 0);
    const vt = -Math.max(Math.sqrt(2*p.a_dec*Math.max(h-1, 0)), p.v_floor);
    const ev = vt - vy; this.integ = clip(this.integ + ev*C.dt, -3, 3)*0.995;
    const Tcmd = mass*(C.g + p.kp_v*ev + p.ki_v*this.integ)/Math.max(u[1], 0.7);
    const thrCmd = Tcmd/C.max_thrust, on = thrCmd > p.off_thr, thr = clip(thrCmd, C.min_throttle, 1);
    const a0 = on ? C.off_threshold + (thr-C.min_throttle)/(1-C.min_throttle)*(1-C.off_threshold) : -1;
    const T = on ? thr*C.max_thrust : 0;
    const fade = clip((h-3)/Math.max(p.h_fade, 1e-3), 0, 1);
    let ax = (-p.kx*x - p.kvx*vx)*fade, az = (-p.kx*z - p.kvx*vz)*fade;
    const ah = Math.hypot(ax, az), ahMax = C.g*Math.tan(p.theta_max);
    if (ah > ahMax) { ax*=ahMax/ah; az*=ahMax/ah; }
    const un = Math.hypot(ax, C.g, az)||1, ud = [ax/un, C.g/un, az/un];
    const ew = [u[1]*ud[2]-u[2]*ud[1], u[2]*ud[0]-u[0]*ud[2], u[0]*ud[1]-u[1]*ud[0]];
    const eb = [R[0][0]*ew[0]+R[1][0]*ew[1]+R[2][0]*ew[2], 0, R[0][2]*ew[0]+R[1][2]*ew[1]+R[2][2]*ew[2]];
    const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcg**2 + fuel*C.tank_len**2/12 + fuel*(C.tank_center-zcg)**2;
    const iroll = 0.5*mass*C.body_radius**2;
    const tx = ilat*(p.kp_th*eb[0] - p.kd_th*om[0]), tz = ilat*(p.kp_th*eb[2] - p.kd_th*om[2]), ty = -iroll*p.kd_roll*om[1];
    const le=hh+zcg, lr=hh-zcg, sgm=Math.sin(GM);
    const sx = clip(tz/(le*Math.max(T,1)), -sgm, sgm), sz = clip(-tx/(le*Math.max(T,1)), -sgm, sgm);
    const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
    const txr = tx - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tz - (on ? le*T*Math.sin(a1*GM) : 0);
    return [f32(a0), f32(a1), f32(a2), f32(clip(-tzr/(lr*C.rcs_force),-1,1)), f32(clip(txr/(lr*C.rcs_force),-1,1)), f32(clip(ty/(C.rcs_roll_arm*C.rcs_force),-1,1))];
  }
}
class LQR3D {
  constructor(tbl) { this.tbl = tbl; }
  act(obs) {
    const x=obs[0]*50, y=obs[1]*100, z=obs[2]*50, vx=obs[3]*10, vy=obs[4]*20, vz=obs[5]*10;
    const q=obs.slice(6,10), om=obs.slice(10,13), fuel=obs[13]*C.fuel_mass;
    const R = quatToMat(q), u = [R[0][1], R[1][1], R[2][1]];
    const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
    const h = Math.max(y - (hh + zcg)*Math.max(u[1], 0), 0);
    const idx = clip(Math.round(fuel/C.fuel_mass*10), 0, 10);
    const Kl = this.tbl.K_lat[idx], Kv = this.tbl.K_vert[idx];
    const vt = -Math.max(Math.sqrt(2*1.75*Math.max(h-1,0)), 1.45);
    const ades = -Kv[1]*(vy - vt);
    const Tcmd = mass*(C.g + ades)/Math.max(u[1], 0.7), thrCmd = Tcmd/C.max_thrust, on = thrCmd > 0.30;
    const thr = clip(thrCmd, C.min_throttle, 1);
    const a0 = on ? C.off_threshold + (thr-C.min_throttle)/(1-C.min_throttle)*(1-C.off_threshold) : -1;
    const T = on ? thr*C.max_thrust : 0;
    const tx_d = Math.asin(clip(u[0], -1, 1)), tz_d = Math.asin(clip(u[2], -1, 1));
    const ow = [
      R[0][0]*om[0]+R[0][1]*om[1]+R[0][2]*om[2],
      R[1][0]*om[0]+R[1][1]*om[1]+R[1][2]*om[2],
      R[2][0]*om[0]+R[2][1]*om[1]+R[2][2]*om[2]
    ];
    const fade = clip((h-2.5)/2.5, 0, 1);
    const tzw = Kl[0]*(x*fade) + Kl[1]*(vx*fade) + Kl[2]*tx_d + Kl[3]*(-ow[2]);
    const txw = -(Kl[0]*(z*fade) + Kl[1]*(vz*fade) + Kl[2]*tz_d + Kl[3]*ow[0]);
    const tb0 = R[0][0]*txw + R[2][0]*tzw, tb2 = R[0][2]*txw + R[2][2]*tzw;
    const tb1 = -0.5*mass*C.body_radius**2 * 4.0 * om[1];
    const le=hh+zcg, lr=hh-zcg, sgm=Math.sin(GM);
    const sx = clip(tb2/(le*Math.max(T,1)), -sgm, sgm), sz = clip(-tb0/(le*Math.max(T,1)), -sgm, sgm);
    const a1 = on ? Math.asin(sx)/GM : 0, a2 = on ? Math.asin(sz)/GM : 0;
    const txr = tb0 - (on ? -le*T*Math.sin(a2*GM) : 0), tzr = tb2 - (on ? le*T*Math.sin(a1*GM) : 0);
    return [f32(a0), f32(a1), f32(a2), f32(clip(-tzr/(lr*C.rcs_force),-1,1)), f32(clip(txr/(lr*C.rcs_force),-1,1)), f32(clip(tb1/(C.rcs_roll_arm*C.rcs_force),-1,1))];
  }
}

const CTL_LIST = [
  { id: "Res-PPO", label: "Res-PPO (SOTA Hybrid RL + CBF · Proposed)" },
  { id: "PPO", label: "PPO (Vanilla RL · 92.2% Nom / 31.8kg Fuel)" },
  { id: "SAC", label: "SAC (Vanilla RL · 93.0% Nom / 63.2% Rand)" },
  { id: "PID-3D", label: "PID-3D (Classic · 88.4% Rand)" },
  { id: "LQR-3D", label: "LQR-3D (Optimal · 71.2% Rand)" },
  { id: "TD3", label: "TD3 (Vanilla RL · 34.4% Nom)" },
];
function buildCtl(id) {
  if (id === "PID-3D") return new PID3D(DATA.pid);
  if (id === "LQR-3D") return new LQR3D(DATA.lqr);
  if (id === "Res-PPO" && !DATA.rl["Res-PPO"]) return makeRL(DATA.rl["PPO"]);
  return makeRL(DATA.rl[id]);
}

/* ---------- Procedural Textures ---------- */
function makeRocketTexture() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 512;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#f8fafc"; ctx.fillRect(0,0,512,512);
  ctx.fillStyle = "#0f172a"; ctx.fillRect(0, 0, 512, 85);
  const grd = ctx.createLinearGradient(0, 340, 0, 512);
  grd.addColorStop(0, "rgba(15,23,42,0)"); grd.addColorStop(1, "rgba(15,23,42,0.55)");
  ctx.fillStyle = grd; ctx.fillRect(0, 340, 512, 172);
  ctx.fillStyle = "#0B2A5B"; ctx.font = "bold 28px system-ui"; ctx.textAlign = "center";
  ["H","U","S","T","·","1","8"].forEach((ch, idx) => ctx.fillText(ch, 128, 145 + idx*34));
  ctx.fillStyle = "#C8102E"; ctx.fillRect(380, 110, 14, 240);
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}
function makePadTexture() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 512;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#1e293b"; ctx.fillRect(0,0,512,512);
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 10; ctx.beginPath(); ctx.arc(256, 256, 230, 0, 6.283); ctx.stroke();
  ctx.strokeStyle = "rgba(248,250,252,0.65)"; ctx.lineWidth = 5; ctx.beginPath(); ctx.arc(256, 256, 145, 0, 6.283); ctx.stroke();
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 18;
  ctx.beginPath(); ctx.moveTo(155,155); ctx.lineTo(357,357); ctx.moveTo(357,155); ctx.lineTo(155,357); ctx.stroke();
  const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; return tex;
}

class SoundFX {
  constructor() { this.on = false; this.ctx = null; this.gain = null; }
  toggle() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      const len = this.ctx.sampleRate * 2, buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate), d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random()*2 - 1;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.loop = true;
      const filt = this.ctx.createBiquadFilter(); filt.type = "lowpass"; filt.frequency.value = 180;
      this.gain = this.ctx.createGain(); this.gain.gain.value = 0;
      src.connect(filt); filt.connect(this.gain); this.gain.connect(this.ctx.destination); src.start();
    }
    this.on = !this.on;
    if (this.on && this.ctx.state === "suspended") this.ctx.resume();
    if (!this.on && this.gain) this.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
    return this.on;
  }
  update(thr) {
    if (!this.on || !this.gain) return;
    this.gain.gain.setTargetAtTime(thr > 0 ? 0.08 + 0.24*thr : 0.0, this.ctx.currentTime, 0.04);
  }
}
const sfx = new SoundFX();

/* ---------- Three.js Scene Factory ---------- */
function createScenePane(container, accentColor) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0b172a, 0.0018);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 1800);
  camera.position.set(-15, 22, 62);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;

  // Sky dome gradient
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: { topCol: { value: new THREE.Color(0x020617) }, midCol: { value: new THREE.Color(0x0f2747) }, botCol: { value: new THREE.Color(0xea580c) } },
    vertexShader: `varying vec3 vPos; void main(){ vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `varying vec3 vPos; uniform vec3 topCol,midCol,botCol; void main(){ float h = normalize(vPos).y; vec3 c = mix(botCol, midCol, smoothstep(-0.04, 0.16, h)); c = mix(c, topCol, smoothstep(0.16, 0.58, h)); gl_FragColor = vec4(c,1.0); }`,
  });
  scene.add(new THREE.Mesh(new THREE.SphereGeometry(1000, 32, 24), skyMat));

  const starPts = [];
  for (let i = 0; i < 700; i++) {
    const th = Math.random()*6.283, ph = Math.acos(Math.random()*0.95 + 0.05);
    starPts.push(920*Math.sin(ph)*Math.cos(th), 920*Math.cos(ph), 920*Math.sin(ph)*Math.sin(th));
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.Float32BufferAttribute(starPts, 3));
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 1.9, transparent: true, opacity: 0.75 })));

  scene.add(new THREE.AmbientLight(0x94a3b8, 0.8));
  const sun = new THREE.DirectionalLight(0xffedd5, 1.5);
  sun.position.set(120, 180, -80); sun.castShadow = true; scene.add(sun);

  // Ocean + Drone Ship (0,0,0)
  const oceanGeo = new THREE.PlaneGeometry(1600, 1600, 48, 48); oceanGeo.rotateX(-Math.PI / 2);
  const ocean = new THREE.Mesh(oceanGeo, new THREE.MeshStandardMaterial({ color: 0x07243f, roughness: 0.28, metalness: 0.35, flatShading: true }));
  ocean.position.y = -1.6; scene.add(ocean);

  const padTex = makePadTexture();
  const shipGroup = new THREE.Group();
  const hull = new THREE.Mesh(new THREE.BoxGeometry(28, 2.2, 22), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 }));
  hull.position.y = -1.1; shipGroup.add(hull);
  const deck = new THREE.Mesh(new THREE.CylinderGeometry(C.pad_radius, C.pad_radius, 0.25, 48), new THREE.MeshStandardMaterial({ map: padTex, roughness: 0.8 }));
  deck.position.y = 0.05; deck.receiveShadow = true; shipGroup.add(deck);
  const boxMat = new THREE.MeshStandardMaterial({ color: 0x334155 });
  for (const [bx, bz] of [[-11.5,-8.5],[11.5,-8.5],[-11.5,8.5],[11.5,8.5]]) {
    const cbox = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.4, 2.6), boxMat); cbox.position.set(bx, 0.7, bz); shipGroup.add(cbox);
    const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.28, 8, 8), new THREE.MeshBasicMaterial({ color: 0xf59e0b })); beacon.position.set(bx, 1.5, bz); shipGroup.add(beacon);
  }
  scene.add(shipGroup);

  const lzGroup = new THREE.Group();
  const lzGround = new THREE.Mesh(new THREE.CylinderGeometry(200, 200, 0.4, 48), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.95 }));
  lzGround.position.y = -0.35; lzGroup.add(lzGround);
  const lzPad = new THREE.Mesh(new THREE.CylinderGeometry(C.pad_radius, C.pad_radius, 0.25, 48), new THREE.MeshStandardMaterial({ map: padTex }));
  lzPad.position.y = 0.05; lzGroup.add(lzPad); lzGroup.visible = false; scene.add(lzGroup);

  // LC-39A Launch Complex Platform & Strongback Tower at (-48, 0, 26)
  const launchPadGroup = new THREE.Group();
  launchPadGroup.position.set(-48, 0, 26);
  const lpBase = new THREE.Mesh(new THREE.BoxGeometry(16, 1.2, 16), new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.8 }));
  lpBase.position.y = -0.4; launchPadGroup.add(lpBase);
  const lpMount = new THREE.Mesh(new THREE.CylinderGeometry(2.8, 3.4, 1.2, 20), new THREE.MeshStandardMaterial({ color: 0x475569 }));
  lpMount.position.y = 0.6; launchPadGroup.add(lpMount);
  const strongback = new THREE.Group();
  strongback.position.set(-3.2, 0.5, 0);
  const towerMesh = new THREE.Mesh(new THREE.BoxGeometry(1.4, 15.5, 1.4), new THREE.MeshStandardMaterial({ color: 0xc8102e, metalness: 0.4, roughness: 0.5 }));
  towerMesh.position.y = 7.75; strongback.add(towerMesh);
  const arm = new THREE.Mesh(new THREE.BoxGeometry(2.6, 0.5, 0.8), new THREE.MeshStandardMaterial({ color: 0x94a3b8 }));
  arm.position.set(1.2, 12.2, 0); strongback.add(arm);
  launchPadGroup.add(strongback);
  scene.add(launchPadGroup);

  // Clouds
  const clouds = [];
  const cloudMat = new THREE.MeshBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.14 });
  for (let i = 0; i < 24; i++) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(6 + Math.random()*8, 10, 8), cloudMat);
    m.scale.set(2.2, 0.45, 1.6); m.position.set((Math.random()-0.5)*280, 45 + Math.random()*190, (Math.random()-0.5)*280);
    scene.add(m); clouds.push(m);
  }

  // Stage 1 Booster
  const rocket = new THREE.Group();
  const bodyTex = makeRocketTexture();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.80, 8.8, 24), new THREE.MeshStandardMaterial({ map: bodyTex, roughness: 0.35, metalness: 0.15 }));
  body.castShadow = true; rocket.add(body);
  const interstage = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 1.3, 24), new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.5 }));
  interstage.position.y = 4.95; rocket.add(interstage);
  const engineSkirt = new THREE.Mesh(new THREE.CylinderGeometry(0.78, 0.55, 0.7, 16), new THREE.MeshStandardMaterial({ color: 0x111827, metalness: 0.7, roughness: 0.3 }));
  engineSkirt.position.y = -4.65; rocket.add(engineSkirt);

  const fins = [];
  const finMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8, roughness: 0.3 });
  for (let i = 0; i < 4; i++) {
    const ang = i * Math.PI / 2;
    const pivot = new THREE.Group(); pivot.position.set(Math.cos(ang)*0.82, 3.6, Math.sin(ang)*0.82); pivot.rotation.y = -ang;
    const fin = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.12, 0.75), finMat); fin.position.x = 0.55;
    pivot.add(fin); rocket.add(pivot); fins.push(pivot);
  }

  const legs = [];
  const legMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4, metalness: 0.25 });
  for (let i = 0; i < 4; i++) {
    const ang = i * Math.PI / 2 + Math.PI / 4;
    const pivot = new THREE.Group(); pivot.position.set(Math.cos(ang)*0.78, -4.0, Math.sin(ang)*0.78); pivot.rotation.y = -ang;
    const strut = new THREE.Mesh(new THREE.BoxGeometry(0.18, 2.5, 0.32), legMat); strut.position.y = 1.25;
    pivot.add(strut); rocket.add(pivot); legs.push(pivot);
  }

  const flameGroup = new THREE.Group(); flameGroup.position.y = -5.0;
  const flameOuter = new THREE.Mesh(new THREE.ConeGeometry(0.95, 9.5, 16), new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.85 }));
  flameOuter.rotation.x = Math.PI; flameOuter.position.y = -4.75; flameGroup.add(flameOuter);
  const flameCore = new THREE.Mesh(new THREE.ConeGeometry(0.48, 6.2, 12), new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.96 }));
  flameCore.rotation.x = Math.PI; flameCore.position.y = -3.1; flameGroup.add(flameCore);
  const engLight = new THREE.PointLight(0xf97316, 0, 110, 1.4); engLight.position.y = -1.5; flameGroup.add(engLight);
  flameGroup.visible = false; rocket.add(flameGroup);

  const rcsPuffs = [];
  const rcsMat = new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.75 });
  for (const dir of [[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]) {
    const p = new THREE.Mesh(new THREE.ConeGeometry(0.26, 2.2, 8), rcsMat);
    p.position.set(dir[0]*1.9, 4.1, dir[2]*1.9);
    if (dir[0] !== 0) p.rotation.z = -dir[0] * Math.PI/2;
    if (dir[2] !== 0) p.rotation.x = dir[2] * Math.PI/2;
    p.visible = false; rocket.add(p); rcsPuffs.push(p);
  }
  scene.add(rocket);

  // Stage 2 (Upper Stage + Fairing Clamshells)
  const stage2 = new THREE.Group();
  const s2Body = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.75, 2.8, 20), new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.35 }));
  stage2.add(s2Body);
  const s2Flame = new THREE.Mesh(new THREE.ConeGeometry(0.55, 5.2, 14), new THREE.MeshBasicMaterial({ color: 0x60a5fa, transparent: true, opacity: 0.85 }));
  s2Flame.rotation.x = Math.PI; s2Flame.position.y = -3.8; s2Flame.visible = false; stage2.add(s2Flame);
  // Clamshell fairing halves
  const fairMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.4, side: THREE.DoubleSide });
  const fairLeft = new THREE.Group(); fairLeft.position.y = 1.4;
  const fLMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.92, 3.2, 16, 1, false, 0, Math.PI), fairMat);
  fLMesh.position.y = 1.6; fairLeft.add(fLMesh); stage2.add(fairLeft);
  const fairRight = new THREE.Group(); fairRight.position.y = 1.4;
  const fRMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.42, 0.92, 3.2, 16, 1, false, Math.PI, Math.PI), fairMat);
  fRMesh.position.y = 1.6; fairRight.add(fRMesh); stage2.add(fairRight);
  scene.add(stage2);

  // HUST-SAT 18 Satellite (Gold bus + Unfolding Blue Solar Wings + Dish)
  const satGroup = new THREE.Group();
  const satBus = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.3, 1.1), new THREE.MeshStandardMaterial({ color: 0xfbbf24, metalness: 0.85, roughness: 0.25 }));
  satGroup.add(satBus);
  const satDish = new THREE.Mesh(new THREE.ConeGeometry(0.55, 0.4, 16, 1, true), new THREE.MeshStandardMaterial({ color: 0xf8fafc, side: THREE.DoubleSide, metalness: 0.5 }));
  satDish.position.y = 0.85; satDish.rotation.x = Math.PI; satGroup.add(satDish);
  const panelMat = new THREE.MeshStandardMaterial({ color: 0x1d4ed8, emissive: 0x0f172a, metalness: 0.6, roughness: 0.2 });
  const wingL = new THREE.Group(); wingL.position.x = -0.58;
  const wingLMesh = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.06, 1.0), panelMat); wingLMesh.position.x = -1.7; wingL.add(wingLMesh);
  const wingR = new THREE.Group(); wingR.position.x = 0.58;
  const wingRMesh = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.06, 1.0), panelMat); wingRMesh.position.x = 1.7; wingR.add(wingRMesh);
  satGroup.add(wingL); satGroup.add(wingR);
  satGroup.visible = false;
  scene.add(satGroup);

  // Trails (Booster cyan/amber + Satellite gold)
  const trailPts = [], trailGeo = new THREE.BufferGeometry();
  scene.add(new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: accentColor, transparent: true, opacity: 0.78 })));
  const satTrailPts = [], satTrailGeo = new THREE.BufferGeometry();
  scene.add(new THREE.Line(satTrailGeo, new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.85 })));

  // Smoke particles
  const smokePool = [], smokeGeo = new THREE.SphereGeometry(1.1, 8, 8);
  for (let i = 0; i < 55; i++) {
    const sm = new THREE.Mesh(smokeGeo, new THREE.MeshBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0 }));
    sm.userData = { vx:0, vy:0, vz:0, life:0, maxLife:1 };
    scene.add(sm); smokePool.push(sm);
  }

  const ro = new ResizeObserver(() => {
    const r = container.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) { camera.aspect = r.width / r.height; camera.updateProjectionMatrix(); renderer.setSize(r.width, r.height); }
  });
  ro.observe(container);

  return {
    scene, camera, renderer, orbit, ocean, shipGroup, lzGroup, launchPadGroup, strongback, clouds,
    rocket, fins, legs, flameGroup, engLight, rcsPuffs,
    stage2, s2Flame, fairLeft, fairRight, satGroup, wingL, wingR,
    trailPts, trailGeo, satTrailPts, satTrailGeo, smokePool, smokeIdx: 0,
    camSmoothPos: new THREE.Vector3(-15, 22, 62),
    camSmoothTarget: new THREE.Vector3(-48, 8, 26),
  };
}

/* ---------- Mission State & Setup ---------- */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function gaussSrc(seed){const u=mulberry32(seed);return ()=>{let a=0;while(a<1e-12)a=u();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*u());};}

const S = {
  phase: "setup", speed: 1, split: false, site: "droneship", camMode: "auto", mission: "full",
  seed: 42, rng: null, acc: 0,
  cond: null,
};

function generateMissionCond() {
  const m = S.mission, rnd = (a, b) => a + Math.random()*(b - a);
  if (m === "full") {
    return {
      x: -48, y: 5.5, z: 26, vx: 0, vy: 0, vz: 0, tilt: 0, az: 0,
      wx: rnd(-4.0, 4.0), wz: rnd(-4.0, 4.0), gsig: rnd(0.4, 1.2),
      stage: "ascent", entryMode: false, s2Attached: true
    };
  }
  if (m === "spacex") {
    const ang = rnd(0, 6.283), rad = rnd(32, 52);
    return {
      x: Math.cos(ang)*rad, y: rnd(245, 290), z: Math.sin(ang)*rad,
      vx: -Math.cos(ang)*rnd(3, 6), vy: rnd(-24, -18), vz: -Math.sin(ang)*rnd(3, 6),
      tilt: rnd(12, 20), az: ang + Math.PI/2, wx: rnd(-6, 6), wz: rnd(-6, 6), gsig: rnd(0.8, 1.8),
      stage: "entry", entryMode: true, s2Attached: false
    };
  }
  if (m === "nominal") {
    return { x: rnd(-9,9), y: rnd(120,150), z: rnd(-9,9), vx: rnd(-1,1), vy: rnd(-14,-9), vz: rnd(-1,1), tilt: rnd(0,2), az: rnd(0,6.283), wx: rnd(-1,1), wz: rnd(-1,1), gsig: 0, stage: "terminal", entryMode: false, s2Attached: false };
  }
  return { x: rnd(-24,24), y: rnd(115,175), z: rnd(-24,24), vx: rnd(-3.5,3.5), vy: rnd(-17,-7), vz: rnd(-3.5,3.5), tilt: rnd(2,6), az: rnd(0,6.283), wx: rnd(-7.5,7.5), wz: rnd(-7.5,7.5), gsig: rnd(0.5,2.2), stage: "terminal", entryMode: false, s2Attached: false };
}

function toInit(c) {
  return {
    pos: [c.x, c.y, c.z], vel: [c.vx, c.vy, c.vz],
    quat: axisAngleQuat([Math.cos(c.az), 0, Math.sin(c.az)], c.tilt*D2R),
    omega: [0, 0, 0], wind: [c.wx, c.wz], gsig: c.gsig,
    stage: c.stage, entryMode: c.entryMode, s2Attached: c.s2Attached,
  };
}

const viewport = document.getElementById("viewport");
const panes = [0, 1].map(idx => {
  const div = document.createElement("div"); div.className = "cam-pane";
  const lbl = document.createElement("div"); lbl.className = "pane-label"; div.appendChild(lbl);
  viewport.appendChild(div);
  return { idx, div, lbl, gfx: createScenePane(div, idx === 0 ? 0x38bdf8 : 0xf59e0b), sim: null, ctl: null, done: false };
});
panes[1].div.style.display = "none";

const sel1 = document.getElementById("sel-ctl1"), sel2 = document.getElementById("sel-ctl2");
for (const c of CTL_LIST) { sel1.add(new Option(c.label, c.id)); sel2.add(new Option(c.label, c.id)); }
sel1.value = "Res-PPO"; sel2.value = "PID-3D";

function entryGuidance(sim) {
  const R = quatToMat(sim.quat), u = [R[0][1], R[1][1], R[2][1]];
  const ax = clip(-0.35*sim.pos[0] - 0.95*sim.vel[0], -5.5, 5.5);
  const az = clip(-0.35*sim.pos[2] - 0.95*sim.vel[2], -5.5, 5.5);
  const un = Math.hypot(ax, C.g, az)||1, ud = [ax/un, C.g/un, az/un];
  const ew = [u[1]*ud[2]-u[2]*ud[1], u[2]*ud[0]-u[0]*ud[2], u[0]*ud[1]-u[1]*ud[0]];
  const eb = [R[0][0]*ew[0]+R[1][0]*ew[1]+R[2][0]*ew[2], 0, R[0][2]*ew[0]+R[1][2]*ew[1]+R[2][2]*ew[2]];
  const vtEntry = -14.0;
  const thr = sim.vel[1] < vtEntry ? clip((vtEntry - sim.vel[1]) * 0.25, -0.45, 0.8) : -1.0;
  const a1 = thr >= C.off_threshold ? clip(eb[2]*2.4 - sim.omega[2]*1.4, -1, 1) : 0;
  const a2 = thr >= C.off_threshold ? clip(-eb[0]*2.4 + sim.omega[0]*1.4, -1, 1) : 0;
  const a3 = clip(-eb[2]*5.0 + sim.omega[2]*3.5, -1, 1);
  const a4 = clip(eb[0]*5.0 - sim.omega[0]*3.5, -1, 1);
  const a5 = clip(-sim.omega[1]*3.0, -1, 1);
  return [thr, a1, a2, a3, a4, a5];
}

function buildSims() {
  const init = toInit(S.cond);
  const ids = [sel1.value, sel2.value];
  panes.forEach((p, i) => {
    p.sim = new Sim3D(init); p.ctl = buildCtl(ids[i]); p.done = false; p.lbl.textContent = ids[i];
    p.gfx.trailPts.length = 0; p.gfx.trailGeo.setFromPoints([]);
    p.gfx.satTrailPts.length = 0; p.gfx.satTrailGeo.setFromPoints([]);
    p.gfx.smokePool.forEach(s => { s.material.opacity = 0; s.userData.life = 0; });
    p.gfx.launchPadGroup.visible = (S.mission === "full");
    p.gfx.strongback.rotation.z = 0;
  });
  document.getElementById("banner").classList.remove("show");
  updateTimelineAndPill();
}

function updateTimelineAndPill() {
  const pill = document.getElementById("phase-pill"), s = panes[0].sim;
  const order = ["ascent", "sep", "deploy", "entry", "terminal"];
  const curIdx = order.indexOf(s.stage);
  document.querySelectorAll("#timeline .tstep").forEach(el => {
    const st = el.dataset.st, idx = order.indexOf(st === "land" ? "terminal" : st);
    el.classList.remove("on", "done");
    if (S.phase === "setup") return;
    if (s.outcome === LANDED) { el.classList.add("done"); return; }
    if (idx < curIdx) el.classList.add("done");
    else if (idx === curIdx) el.classList.add("on");
  });

  pill.className = "phase-pill";
  if (S.phase === "setup") { pill.textContent = S.mission === "full" ? "ON LAUNCH PAD LC-39A" : "READY ON APPROACH"; return; }
  if (s.outcome === LANDED) { pill.textContent = "MISSION ACCOMPLISHED · BOOSTER LANDED"; pill.classList.add("landed"); return; }
  if (s.outcome === CRASH) { pill.textContent = "RUD · IMPACT ANOMALY"; pill.classList.add("crash"); return; }
  if (s.stage === "ascent") { pill.textContent = "STAGE 1 ASCENT · MAX-Q"; }
  else if (s.stage === "sep") { pill.textContent = "MECO & STAGE SEPARATION"; pill.classList.add("orbit"); }
  else if (s.stage === "deploy") { pill.textContent = "FAIRING OPEN · HUST-SAT 18 DEPLOY"; pill.classList.add("orbit"); }
  else if (s.stage === "entry") { pill.textContent = "BOOSTBACK & GRID-FIN ENTRY"; }
  else if (s.legDeploy > 0.05) { pill.textContent = "LEG DEPLOY · FINAL TOUCHDOWN"; }
  else { pill.textContent = "TERMINAL LANDING BURN (" + sel1.value + ")"; }
}

function launch() {
  S.seed = (Math.random()*2**31)|0; S.rng = gaussSrc(S.seed); S.acc = 0; S.phase = "flying";
  buildSims(); syncUI();
}
function poke() {
  if (S.phase !== "flying") return;
  const az = Math.random()*6.283;
  panes.forEach(p => {
    if (!p.done && (p.sim.stage === "entry" || p.sim.stage === "terminal")) {
      p.sim.vel[0] += Math.cos(az)*3.6; p.sim.vel[2] += Math.sin(az)*3.6;
      p.sim.omega[0] += Math.sin(az)*0.09; p.sim.omega[2] -= Math.cos(az)*0.09;
    }
  });
}

function stepAll() {
  const z1 = S.rng(), z2 = S.rng(), activeCount = S.split ? 2 : 1;
  for (let i = 0; i < activeCount; i++) {
    const p = panes[i], s = p.sim;
    if (p.done) continue;
    let oc = RUNNING;
    if (s.stage === "ascent" || s.stage === "sep" || s.stage === "deploy") {
      oc = s.stepAscentAndDeploy(z1, z2);
      if (i === 0 && s.satDeployed && !p._satBannerShown) {
        p._satBannerShown = true;
        const b = document.getElementById("banner");
        b.textContent = "PAYLOAD DEPLOYED · HUST-SAT 18 UNFOLDING SOLAR WINGS!";
        b.style.borderColor = "#f59e0b"; b.style.color = "#fde68a"; b.classList.add("show");
      }
    } else {
      let act;
      if (s.stage === "entry" && s.pos[1] > 165) act = entryGuidance(s);
      else {
        if (s.stage === "entry") { s.stage = "terminal"; s.entryMode = false; if (i === 0) document.getElementById("banner").classList.remove("show"); }
        act = p.ctl.act(s.obs());
      }
      oc = s.step(act, z1, z2);
    }
    p.gfx.trailPts.push(new THREE.Vector3(...s.pos));
    if (p.gfx.trailPts.length > 1400) p.gfx.trailPts.shift();
    p.gfx.trailGeo.setFromPoints(p.gfx.trailPts);
    if (s.satDeployed) {
      p.gfx.satTrailPts.push(new THREE.Vector3(...s.satPos));
      if (p.gfx.satTrailPts.length > 500) p.gfx.satTrailPts.shift();
      p.gfx.satTrailGeo.setFromPoints(p.gfx.satTrailPts);
    }
    if (oc !== RUNNING) {
      p.done = true;
      if (i === 0) {
        const b = document.getElementById("banner");
        if (oc === LANDED) {
          b.textContent = (s.satDeployed ? "SATELLITE IN ORBIT & " : "") + `BOOSTER LANDED · ${s.td.speed.toFixed(2)} m/s · ${s.fuel_used.toFixed(1)} kg FUEL · ${s.td.xerr.toFixed(2)} m ERR`;
          b.style.borderColor = "#10b981"; b.style.color = "#34d399";
        } else {
          b.textContent = `LANDING ANOMALY (${oc === CRASH ? "CRASH" : "OOB"})`;
          b.style.borderColor = "#ef4444"; b.style.color = "#f87171";
        }
        b.classList.add("show");
      }
    }
  }
  updateTimelineAndPill();
  if (panes.slice(0, activeCount).every(p => p.done)) { S.phase = "done"; syncUI(); }
}

const hcv = document.getElementById("horizon-cv"), hctx = hcv.getContext("2d");
function drawHorizon(R) {
  const W=152, H=152, cx=76, cy=76; hctx.clearRect(0,0,W,H);
  const pitch = Math.asin(clip(R[2][1], -1, 1)), roll = Math.atan2(R[0][1], R[1][1]);
  hctx.save(); hctx.translate(cx, cy); hctx.rotate(-roll);
  const py = pitch * 110;
  hctx.fillStyle = "#0c4a6e"; hctx.fillRect(-120,-160+py,240,160);
  hctx.fillStyle = "#451a03"; hctx.fillRect(-120,py,240,160);
  hctx.strokeStyle = "#38bdf8"; hctx.lineWidth = 2.5; hctx.beginPath(); hctx.moveTo(-100,py); hctx.lineTo(100,py); hctx.stroke();
  hctx.restore();
  hctx.strokeStyle = "#f59e0b"; hctx.lineWidth = 3;
  hctx.beginPath(); hctx.moveTo(cx-24,cy); hctx.lineTo(cx-8,cy); hctx.lineTo(cx,cy+7); hctx.lineTo(cx+8,cy); hctx.lineTo(cx+24,cy); hctx.stroke();
}

const sl = { wx: document.getElementById("s-wx"), wz: document.getElementById("s-wz"), gsig: document.getElementById("s-gust") };
function syncUI() {
  sl.wx.value = S.cond.wx; sl.wz.value = S.cond.wz; sl.gsig.value = S.cond.gsig;
  document.getElementById("o-wx").textContent = S.cond.wx.toFixed(1)+" m/s";
  document.getElementById("o-wz").textContent = S.cond.wz.toFixed(1)+" m/s";
  document.getElementById("o-gust").textContent = S.cond.gsig.toFixed(1);
  document.getElementById("b-launch").textContent = S.phase === "setup" ? "Ignite & Launch" : (S.phase === "flying" ? "Restart" : "Fly Again");
  document.getElementById("b-poke").disabled = S.phase !== "flying";
  document.getElementById("b-speed").textContent = S.speed + "x";
}
for (const k of Object.keys(sl)) sl[k].addEventListener("input", () => {
  S.cond[k] = +sl[k].value;
  panes.forEach(p => { if (p.sim) { p.sim.wind = [S.cond.wx, S.cond.wz]; p.sim.gsig = S.cond.gsig; } });
  syncUI();
});
document.getElementById("sel-mission").onchange = e => { S.mission = e.target.value; S.cond = generateMissionCond(); S.phase = "setup"; buildSims(); syncUI(); };
document.getElementById("sel-site").onchange = e => {
  S.site = e.target.value;
  panes.forEach(p => { p.gfx.shipGroup.visible = S.site === "droneship"; p.gfx.ocean.visible = S.site === "droneship"; p.gfx.lzGroup.visible = S.site === "lz1"; });
};
document.getElementById("sel-cam").onchange = e => { S.camMode = e.target.value; };
document.getElementById("b-split").onclick = e => {
  S.split = !S.split; e.target.classList.toggle("active", S.split); viewport.classList.toggle("split", S.split);
  panes[1].div.style.display = S.split ? "block" : "none"; sel2.style.display = S.split ? "inline-block" : "none";
  S.phase = "setup"; buildSims(); syncUI();
};
document.getElementById("b-audio").onclick = e => { const on = sfx.toggle(); e.target.textContent = on ? "Audio: ON" : "Audio: OFF"; e.target.classList.toggle("active", on); };
document.getElementById("b-launch").onclick = launch;
document.getElementById("b-random").onclick = () => { S.cond = generateMissionCond(); S.phase = "setup"; buildSims(); syncUI(); };
document.getElementById("b-poke").onclick = poke;
document.getElementById("b-speed").onclick = () => { S.speed = S.speed === 1 ? 2 : 1; syncUI(); };
sel1.onchange = sel2.onchange = () => { S.phase = "setup"; buildSims(); syncUI(); };
addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); launch(); }
  else if (e.key === "r" || e.key === "R") { S.cond = generateMissionCond(); S.phase = "setup"; buildSims(); syncUI(); }
  else if (e.key === "p" || e.key === "P") poke();
});

let tPrev = performance.now();
function animate(now) {
  const dtr = Math.min(0.08, (now - tPrev)/1000); tPrev = now;
  if (S.phase === "flying") {
    S.acc += dtr * S.speed;
    let n = 0;
    while (S.acc >= C.dt && n++ < 10 && S.phase === "flying") { stepAll(); S.acc -= C.dt; }
  }

  const activeCount = S.split ? 2 : 1;
  for (let i = 0; i < activeCount; i++) {
    const p = panes[i], s = p.sim, g = p.gfx;
    const R = quatToMat(s.quat), zg = s.zcg();
    const rx = s.pos[0] - R[0][1]*zg, ry = s.pos[1] - R[1][1]*zg, rz = s.pos[2] - R[2][1]*zg;
    g.rocket.position.set(rx, ry, rz);
    g.rocket.quaternion.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]);

    // Strongback retracts at liftoff
    if (S.mission === "full") {
      const targetRot = S.phase === "setup" ? 0 : 0.35;
      g.strongback.rotation.z += (targetRot - g.strongback.rotation.z) * 0.08;
    }

    // Stage 2 & Fairing & Satellite visuals
    if (s.s2Attached) {
      g.stage2.visible = true;
      g.stage2.position.set(rx + R[0][1]*6.8, ry + R[1][1]*6.8, rz + R[2][1]*6.8);
      g.stage2.quaternion.copy(g.rocket.quaternion);
      g.s2Flame.visible = false;
      g.fairLeft.position.set(0, 1.4, 0); g.fairLeft.rotation.z = 0;
      g.fairRight.position.set(0, 1.4, 0); g.fairRight.rotation.z = 0;
      g.satGroup.visible = false;
    } else if (S.mission === "full") {
      g.stage2.visible = true;
      g.stage2.position.set(...s.s2Pos);
      g.stage2.quaternion.set(s.s2Quat[1], s.s2Quat[2], s.s2Quat[3], s.s2Quat[0]);
      g.s2Flame.visible = s.s2Burn;
      if (s.s2Burn) g.s2Flame.scale.set(1, 0.8 + Math.random()*0.4, 1);
      g.fairLeft.position.set(-s.fairingOpen * 2.2, 1.4 + s.fairingOpen * 0.6, 0);
      g.fairLeft.rotation.z = s.fairingOpen * 0.85;
      g.fairRight.position.set(s.fairingOpen * 2.2, 1.4 + s.fairingOpen * 0.6, 0);
      g.fairRight.rotation.z = -s.fairingOpen * 0.85;
      g.satGroup.visible = s.satDeployed;
      if (s.satDeployed) {
        g.satGroup.position.set(...s.satPos);
        g.satGroup.rotation.y += dtr * 0.5;
        g.wingL.scale.x = Math.max(0.05, s.solarDeploy);
        g.wingR.scale.x = Math.max(0.05, s.solarDeploy);
      }
    } else {
      g.stage2.visible = false; g.satGroup.visible = false;
    }

    // Grid fins & landing legs
    g.fins[0].rotation.x = s.gx * 0.6; g.fins[1].rotation.x = -s.gx * 0.6;
    g.fins[2].rotation.x = s.gz * 0.6; g.fins[3].rotation.x = -s.gz * 0.6;
    const legAng = -s.legDeploy * 2.15;
    g.legs.forEach(lg => { lg.rotation.z = legAng; });

    // Exhaust Flame + Pad/Deck Smoke
    const burning = !p.done && s.thr > 0;
    g.flameGroup.visible = burning;
    if (burning) {
      const flick = 0.92 + Math.random()*0.18;
      g.flameGroup.scale.set(0.8 + 0.4*s.thr, (0.4 + 1.25*s.thr)*flick, 0.8 + 0.4*s.thr);
      g.flameGroup.rotation.z = s.gx * GM; g.flameGroup.rotation.x = -s.gz * GM;
      g.engLight.intensity = 24 * s.thr * flick;
      if (ry < 28 && Math.random() < 0.8) {
        const sm = g.smokePool[g.smokeIdx++ % g.smokePool.length];
        const ang = Math.random()*6.283, spd = 5 + Math.random()*12;
        sm.position.set(rx + (Math.random()-0.5)*2, 0.5, rz + (Math.random()-0.5)*2);
        sm.scale.setScalar(0.8);
        sm.userData = { vx: Math.cos(ang)*spd + s.wind[0]*0.3, vy: 1.8 + Math.random()*2.8, vz: Math.sin(ang)*spd + s.wind[1]*0.3, life: 0.01, maxLife: 1.5 };
      }
    } else {
      g.engLight.intensity = 0;
    }

    g.rcsPuffs[0].visible = !p.done && s.rcs[0] > 0.15; g.rcsPuffs[1].visible = !p.done && s.rcs[0] < -0.15;
    g.rcsPuffs[2].visible = !p.done && s.rcs[1] > 0.15; g.rcsPuffs[3].visible = !p.done && s.rcs[1] < -0.15;

    for (const sm of g.smokePool) {
      if (sm.userData.life > 0) {
        sm.userData.life += dtr; const k = sm.userData.life / sm.userData.maxLife;
        if (k >= 1) { sm.userData.life = 0; sm.material.opacity = 0; }
        else { sm.position.x += sm.userData.vx*dtr; sm.position.y += sm.userData.vy*dtr; sm.position.z += sm.userData.vz*dtr; sm.scale.setScalar(0.8+k*4.8); sm.material.opacity = (1-k)*0.45; }
      }
    }
    for (const cl of g.clouds) {
      cl.position.x += s.wind[0]*dtr*0.8; cl.position.z += s.wind[1]*dtr*0.8;
      if (cl.position.x > 140) cl.position.x = -140; if (cl.position.x < -140) cl.position.x = 140;
      if (cl.position.z > 140) cl.position.z = -140; if (cl.position.z < -140) cl.position.z = 140;
    }
    if (g.ocean.visible) {
      g.ocean.position.y = -1.6 + Math.sin(now * 0.0012)*0.25;
      g.shipGroup.rotation.z = Math.sin(now * 0.0009)*0.012; g.shipGroup.rotation.x = Math.cos(now * 0.0011)*0.010;
    }

    // Camera Director
    let camMode = S.camMode;
    if (camMode === "auto") {
      if (S.phase === "setup") camMode = "chase";
      else if (s.stage === "sep" || s.stage === "deploy") camMode = "sat";
      else camMode = "chase";
    }
    if (camMode === "sat" && S.mission === "full") {
      const tgt = s.satDeployed ? s.satPos : s.s2Pos;
      g.camSmoothPos.lerp(new THREE.Vector3(tgt[0] + 12, tgt[1] + 5, tgt[2] + 16), 0.08);
      g.camSmoothTarget.lerp(new THREE.Vector3(tgt[0], tgt[1], tgt[2]), 0.12);
      g.camera.position.copy(g.camSmoothPos); g.orbit.target.copy(g.camSmoothTarget);
    } else if (camMode === "chase") {
      const desiredPos = new THREE.Vector3(rx + 26, Math.max(8, ry + 12), rz + 38);
      const desiredTgt = new THREE.Vector3(rx * 0.85, Math.max(4, ry * 0.85), rz * 0.85);
      g.camSmoothPos.lerp(desiredPos, 0.07); g.camSmoothTarget.lerp(desiredTgt, 0.09);
      g.camera.position.copy(g.camSmoothPos); g.orbit.target.copy(g.camSmoothTarget);
    } else if (camMode === "pad") {
      g.camera.position.lerp(new THREE.Vector3(18, 2.5, 22), 0.08);
      g.orbit.target.lerp(new THREE.Vector3(rx, ry, rz), 0.14);
    } else if (camMode === "onboard") {
      g.camera.position.set(rx + R[0][2]*2.2, ry + R[1][1]*3.8 + R[1][2]*2.2, rz + R[2][2]*2.2);
      g.orbit.target.set(0, 0, 0);
    }
    g.orbit.update();
    g.renderer.render(g.scene, g.camera);
  }

  const s0 = panes[0].sim, R0 = quatToMat(s0.quat);
  const { legs: legs0 } = s0.legsAndNose(R0);
  const alt0 = Math.max(Math.min(...legs0), 0);
  const tilt0 = Math.acos(clip(R0[1][1], -1, 1)) / D2R;
  const thr0 = panes[0].done ? 0 : s0.thr;
  document.getElementById("h-alt").textContent = alt0.toFixed(1);
  document.getElementById("h-spd").textContent = Math.hypot(...s0.vel).toFixed(1);
  document.getElementById("h-tilt").textContent = tilt0.toFixed(1);
  document.getElementById("h-thr").textContent = (thr0 * 100).toFixed(0);
  document.getElementById("b-thr").style.width = (thr0 * 100).toFixed(0) + "%";
  const fuelPct = clip(s0.fuel / C.fuel_mass * 100, 0, 100);
  document.getElementById("h-fuel").textContent = fuelPct.toFixed(0);
  document.getElementById("b-fuel").style.width = fuelPct.toFixed(0) + "%";
  drawHorizon(R0);
  sfx.update(S.phase === "flying" ? thr0 : 0);

  requestAnimationFrame(animate);
}

S.cond = generateMissionCond();
buildSims();
syncUI();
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

    html = SPACEX_HTML.replace("__SPACEX_JSON__", json.dumps(pol))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated SpaceX Full Mission 3D Demo -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
