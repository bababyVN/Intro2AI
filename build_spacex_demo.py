"""Generate an epic SpaceX-style interactive 3D Falcon-9-inspired Rocket Landing Demo (HTML + Three.js)."""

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
<title>SpaceX-Style 3D Rocket Landing Mission · Group 18 HUST</title>
<style>
:root{
  --bg:#060b16;--panel:rgba(10,18,34,0.78);--border:rgba(148,163,184,0.22);
  --cyan:#38bdf8;--amber:#f59e0b;--red:#ef4444;--green:#10b981;--text:#f1f5f9;--muted:#94a3b8;
}
*{box-sizing:border-box;user-select:none}
html,body{height:100%;margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;overflow:hidden}
#viewport{position:fixed;inset:0;display:grid;grid-template-columns:1fr}
#viewport.split{grid-template-columns:1fr 1fr;gap:2px;background:#0f172a}
.cam-pane{position:relative;width:100%;height:100%;overflow:hidden}
.cam-pane canvas{display:block;width:100%;height:100%}

/* Top Mission Header */
.topbar{
  position:fixed;top:14px;left:16px;right:16px;display:flex;justify-content:space-between;align-items:center;
  pointer-events:none;z-index:20;gap:12px;flex-wrap:wrap;
}
.brand,.top-controls{
  pointer-events:auto;background:var(--panel);backdrop-filter:blur(12px);
  border:1px solid var(--border);border-radius:10px;padding:8px 14px;display:flex;align-items:center;gap:12px;
}
.dot{width:9px;height:9px;border-radius:50%;background:var(--green);box-shadow:0 0 10px var(--green)}
.brand h1{font-size:14px;letter-spacing:.12em;text-transform:uppercase;margin:0;font-weight:700}
.brand span{font-size:12px;color:var(--muted)}
.phase-pill{
  padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;
  background:rgba(56,189,248,0.16);color:var(--cyan);border:1px solid rgba(56,189,248,0.35);
}
.phase-pill.landed{background:rgba(16,185,129,0.2);color:var(--green);border-color:rgba(16,185,129,0.5)}
.phase-pill.crash{background:rgba(239,68,68,0.2);color:var(--red);border-color:rgba(239,68,68,0.5)}

select,button{
  font:inherit;font-size:12px;color:var(--text);background:rgba(15,23,42,0.9);
  border:1px solid var(--border);border-radius:6px;padding:6px 10px;cursor:pointer;transition:.15s;
}
select:hover,button:hover:not(:disabled){border-color:var(--cyan);background:rgba(30,41,59,0.95)}
button:disabled{opacity:.4;cursor:default}
button.primary{background:linear-gradient(135deg,#0284c7,#0b2a5b);border-color:rgba(56,189,248,0.6);font-weight:700;padding:6px 14px}
button.active{background:rgba(56,189,248,0.22);border-color:var(--cyan);color:var(--cyan);font-weight:600}

/* Telemetry HUD Overlay (SpaceX broadcast style) */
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

/* Artificial Horizon */
.horizon-wrap{display:flex;align-items:center;gap:14px}
canvas.horizon{width:76px;height:76px;border-radius:50%;border:2px solid rgba(56,189,248,0.45);background:#091326}

/* Sliders panel */
.mission-ctrl{display:flex;flex-direction:column;gap:8px;min-width:320px}
.slider-row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.sl{display:flex;flex-direction:column;gap:2px}
.sl label{display:flex;justify-content:space-between;font-size:11px;color:var(--muted)}
.sl output{color:var(--cyan);font-weight:600;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--cyan);margin:0}
.btn-row{display:flex;gap:6px;flex-wrap:wrap;align-items:center}

/* Banner */
.banner{
  position:fixed;top:76px;left:50%;transform:translateX(-50%);z-index:25;pointer-events:none;
  background:rgba(6,11,22,0.86);backdrop-filter:blur(10px);border:1px solid var(--border);
  border-radius:999px;padding:8px 22px;font-size:14px;font-weight:700;letter-spacing:.06em;
  opacity:0;transition:opacity .3s;
}
.banner.show{opacity:1}
.pane-label{
  position:absolute;top:70px;left:16px;z-index:15;background:var(--panel);border:1px solid var(--border);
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
      <h1>GROUP 18 · FALCON-STYLE 3D RECOVERY</h1>
      <span>HUST Intro to AI · 6-DoF Quaternion Physics + GPU Deep RL</span>
    </div>
    <span class="phase-pill" id="phase-pill">READY ON APPROACH</span>
  </div>

  <div class="top-controls">
    <select id="sel-mission" title="Flight profile">
      <option value="spacex">Mission: SpaceX High-Altitude Glide (280m)</option>
      <option value="randomized">Mission: Storm Crosswind Test (165m)</option>
      <option value="nominal">Mission: Nominal Precision Drop (135m)</option>
    </select>
    <select id="sel-site" title="Landing Site">
      <option value="droneship">Site: OCISLY Ocean Drone Ship</option>
      <option value="lz1">Site: LZ-1 Coastal Landing Pad</option>
    </select>
    <select id="sel-cam" title="Camera Angle">
      <option value="chase">Cam: Drone Chase</option>
      <option value="pad">Cam: Pad Up-View</option>
      <option value="onboard">Cam: Booster Onboard</option>
      <option value="orbit">Cam: Free Orbit</option>
    </select>
    <button id="b-split" title="Compare 2 controllers side-by-side">Split Duel</button>
    <button id="b-audio" title="Synthesized rocket engine & RCS audio">Audio: OFF</button>
  </div>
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
        <span class="lbl">Propellant</span>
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
      <button id="b-launch" class="primary">Launch Sequence</button>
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

/* ---------- 6-DoF Physics Simulation ---------- */
class Sim3D {
  constructor(init) {
    this.pos = [...init.pos]; this.vel = [...init.vel];
    this.quat = [...init.quat]; this.omega = [...init.omega];
    this.wind = [...init.wind]; this.gsig = init.gsig;
    this.gust = [0, 0]; this.fuel = C.fuel_mass; this.fuel_used = 0;
    this.prev_act = [0,0,0,0,0,0];
    this.thr = 0; this.gx = 0; this.gz = 0; this.rcs = [0,0,0];
    this.t = 0; this.settle = 0; this.outcome = RUNNING; this.td = null;
    this.legDeploy = 0; this.entryMode = init.entryMode || false;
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
  step(a, z1, z2) {
    const dt = C.dt, g = C.g;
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
    if (minLeg < 35) this.legDeploy = Math.min(1, this.legDeploy + dt * 1.4);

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
    if (this.outcome === RUNNING && (Math.abs(this.pos[0]) > C.oob_xy || Math.abs(this.pos[2]) > C.oob_xy || this.pos[1] > C.oob_y)) this.outcome = OOB;
    if (this.outcome === RUNNING && this.t >= C.max_steps * 2) this.outcome = TIMEOUT;
    return this.outcome;
  }
}

/* ---------- Controllers (RL + PID-3D + LQR-3D + High-Alt Entry Glide) ---------- */
function makeRL(spec) {
  return {
    act(obs) {
      let h = obs.map((o, i) => f32(clip((o - spec.obs_mean[i])/Math.sqrt(spec.obs_var[i]+spec.obs_eps), -spec.obs_clip, spec.obs_clip)));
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
  { id: "SAC", label: "SAC (Deep RL · 93.0% Nom / 63.2% Rand)" },
  { id: "PPO", label: "PPO (Deep RL · 92.2% Nom / 31.8kg Fuel)" },
  { id: "PID-3D", label: "PID-3D (Classic · 88.4% Rand)" },
  { id: "LQR-3D", label: "LQR-3D (Optimal · 71.2% Rand)" },
  { id: "TD3", label: "TD3 (Deep RL · 34.4% Nom)" },
];
function buildCtl(id) {
  if (id === "PID-3D") return new PID3D(DATA.pid);
  if (id === "LQR-3D") return new LQR3D(DATA.lqr);
  return makeRL(DATA.rl[id]);
}

/* ---------- Procedural Textures ---------- */
function makeRocketTexture() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 512;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#f8fafc"; ctx.fillRect(0,0,512,512);
  // Dark interstage band near top
  ctx.fillStyle = "#0f172a"; ctx.fillRect(0, 0, 512, 85);
  // Subtle panel lines & soot gradient near engine
  const grd = ctx.createLinearGradient(0, 340, 0, 512);
  grd.addColorStop(0, "rgba(15,23,42,0)"); grd.addColorStop(1, "rgba(15,23,42,0.55)");
  ctx.fillStyle = grd; ctx.fillRect(0, 340, 512, 172);
  // Vertical SpaceX-inspired lettering
  ctx.fillStyle = "#0B2A5B"; ctx.font = "bold 28px system-ui"; ctx.textAlign = "center";
  ["H","U","S","T","·","1","8"].forEach((ch, idx) => ctx.fillText(ch, 128, 145 + idx*34));
  ctx.fillStyle = "#C8102E"; ctx.fillRect(380, 110, 14, 240);
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
function makePadTexture() {
  const cv = document.createElement("canvas"); cv.width = 512; cv.height = 512;
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#1e293b"; ctx.fillRect(0,0,512,512);
  ctx.strokeStyle = "#facc15"; ctx.lineWidth = 10;
  ctx.beginPath(); ctx.arc(256, 256, 230, 0, 6.283); ctx.stroke();
  ctx.strokeStyle = "rgba(248,250,252,0.65)"; ctx.lineWidth = 5;
  ctx.beginPath(); ctx.arc(256, 256, 145, 0, 6.283); ctx.stroke();
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 18;
  ctx.beginPath(); ctx.moveTo(155,155); ctx.lineTo(357,357); ctx.moveTo(357,155); ctx.lineTo(155,357); ctx.stroke();
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/* ---------- Web Audio Engine (toggleable synthesized rocket rumble) ---------- */
class SoundFX {
  constructor() { this.on = false; this.ctx = null; this.gain = null; this.rcsGain = null; }
  toggle() {
    if (!this.ctx) {
      this.ctx = new (window.AudioContext || window.webkitAudioContext)();
      const len = this.ctx.sampleRate * 2;
      const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random()*2 - 1;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.loop = true;
      const filt = this.ctx.createBiquadFilter(); filt.type = "lowpass"; filt.frequency.value = 180;
      this.gain = this.ctx.createGain(); this.gain.gain.value = 0;
      src.connect(filt); filt.connect(this.gain); this.gain.connect(this.ctx.destination);
      src.start();
    }
    this.on = !this.on;
    if (this.on && this.ctx.state === "suspended") this.ctx.resume();
    if (!this.on && this.gain) this.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.05);
    return this.on;
  }
  update(thr) {
    if (!this.on || !this.gain) return;
    this.gain.gain.setTargetAtTime(thr > 0 ? 0.08 + 0.22*thr : 0.0, this.ctx.currentTime, 0.04);
  }
}
const sfx = new SoundFX();

/* ---------- Three.js Scene Factory ---------- */
function createScenePane(container, accentColor) {
  const scene = new THREE.Scene();
  scene.fog = new THREE.FogExp2(0x0b172a, 0.0022);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 1600);
  camera.position.set(42, 48, 65);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  container.appendChild(renderer.domElement);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true;

  // Sky dome gradient
  const skyGeo = new THREE.SphereGeometry(900, 32, 24);
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    uniforms: {
      topCol: { value: new THREE.Color(0x030712) },
      midCol: { value: new THREE.Color(0x0f2747) },
      botCol: { value: new THREE.Color(0xea580c) },
    },
    vertexShader: `varying vec3 vPos; void main(){ vPos = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
    fragmentShader: `varying vec3 vPos; uniform vec3 topCol,midCol,botCol; void main(){ float h = normalize(vPos).y; vec3 c = mix(botCol, midCol, smoothstep(-0.04, 0.18, h)); c = mix(c, topCol, smoothstep(0.18, 0.65, h)); gl_FragColor = vec4(c,1.0); }`,
  });
  scene.add(new THREE.Mesh(skyGeo, skyMat));

  // Stars
  const starPts = [];
  for (let i = 0; i < 600; i++) {
    const th = Math.random()*6.283, ph = Math.acos(Math.random()*0.95 + 0.05);
    starPts.push(820*Math.sin(ph)*Math.cos(th), 820*Math.cos(ph), 820*Math.sin(ph)*Math.sin(th));
  }
  const starGeo = new THREE.BufferGeometry();
  starGeo.setAttribute("position", new THREE.Float32BufferAttribute(starPts, 3));
  scene.add(new THREE.Points(starGeo, new THREE.PointsMaterial({ color: 0xffffff, size: 1.8, transparent: true, opacity: 0.7 })));

  // Lights
  scene.add(new THREE.AmbientLight(0x94a3b8, 0.75));
  const sun = new THREE.DirectionalLight(0xffedd5, 1.5);
  sun.position.set(120, 180, -80);
  sun.castShadow = true;
  scene.add(sun);

  // Site: Ocean + Drone Ship OR LZ-1 Ground
  const oceanGeo = new THREE.PlaneGeometry(1400, 1400, 48, 48);
  oceanGeo.rotateX(-Math.PI / 2);
  const oceanMat = new THREE.MeshStandardMaterial({ color: 0x07243f, roughness: 0.28, metalness: 0.35, flatShading: true });
  const ocean = new THREE.Mesh(oceanGeo, oceanMat);
  ocean.position.y = -1.6;
  scene.add(ocean);

  const shipGroup = new THREE.Group();
  const hull = new THREE.Mesh(new THREE.BoxGeometry(28, 2.2, 22), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.7 }));
  hull.position.y = -1.1;
  shipGroup.add(hull);
  const padTex = makePadTexture();
  const deck = new THREE.Mesh(new THREE.CylinderGeometry(C.pad_radius, C.pad_radius, 0.25, 48), new THREE.MeshStandardMaterial({ map: padTex, roughness: 0.8 }));
  deck.position.y = 0.05;
  deck.receiveShadow = true;
  shipGroup.add(deck);
  // Deck containers / blast walls
  const boxMat = new THREE.MeshStandardMaterial({ color: 0x334155 });
  for (const [bx, bz] of [[-11.5, -8.5], [11.5, -8.5], [-11.5, 8.5], [11.5, 8.5]]) {
    const cbox = new THREE.Mesh(new THREE.BoxGeometry(2.6, 1.4, 2.6), boxMat);
    cbox.position.set(bx, 0.7, bz);
    shipGroup.add(cbox);
    const beacon = new THREE.Mesh(new THREE.SphereGeometry(0.28, 8, 8), new THREE.MeshBasicMaterial({ color: 0xf59e0b }));
    beacon.position.set(bx, 1.5, bz);
    shipGroup.add(beacon);
  }
  scene.add(shipGroup);

  const lzGroup = new THREE.Group();
  const lzGround = new THREE.Mesh(new THREE.CylinderGeometry(180, 180, 0.4, 48), new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.95 }));
  lzGround.position.y = -0.35;
  lzGroup.add(lzGround);
  const lzPad = new THREE.Mesh(new THREE.CylinderGeometry(C.pad_radius, C.pad_radius, 0.25, 48), new THREE.MeshStandardMaterial({ map: padTex }));
  lzPad.position.y = 0.05;
  lzGroup.add(lzPad);
  lzGroup.visible = false;
  scene.add(lzGroup);

  // Wind clouds
  const clouds = [];
  const cloudMat = new THREE.MeshBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.14 });
  for (let i = 0; i < 24; i++) {
    const m = new THREE.Mesh(new THREE.SphereGeometry(6 + Math.random()*8, 10, 8), cloudMat);
    m.scale.set(2.2, 0.45, 1.6);
    m.position.set((Math.random()-0.5)*260, 45 + Math.random()*190, (Math.random()-0.5)*260);
    scene.add(m);
    clouds.push(m);
  }

  // Falcon-style Booster Group
  const rocket = new THREE.Group();
  const bodyTex = makeRocketTexture();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.80, 8.8, 24), new THREE.MeshStandardMaterial({ map: bodyTex, roughness: 0.35, metalness: 0.15 }));
  body.castShadow = true;
  rocket.add(body);
  const nose = new THREE.Mesh(new THREE.CylinderGeometry(0.72, 0.75, 1.2, 24), new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.5 }));
  nose.position.y = 4.9;
  rocket.add(nose);
  const engineSkirt = new THREE.Mesh(new THREE.CylinderGeometry(0.78, 0.55, 0.7, 16), new THREE.MeshStandardMaterial({ color: 0x111827, metalness: 0.7, roughness: 0.3 }));
  engineSkirt.position.y = -4.65;
  rocket.add(engineSkirt);

  // 4 Titanium Grid Fins
  const fins = [];
  const finMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8, roughness: 0.3 });
  for (let i = 0; i < 4; i++) {
    const ang = i * Math.PI / 2;
    const pivot = new THREE.Group();
    pivot.position.set(Math.cos(ang)*0.82, 3.6, Math.sin(ang)*0.82);
    pivot.rotation.y = -ang;
    const fin = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.12, 0.75), finMat);
    fin.position.x = 0.55;
    pivot.add(fin);
    rocket.add(pivot);
    fins.push(pivot);
  }

  // 4 Articulated Landing Legs
  const legs = [];
  const legMat = new THREE.MeshStandardMaterial({ color: 0x0f172a, roughness: 0.4, metalness: 0.25 });
  for (let i = 0; i < 4; i++) {
    const ang = i * Math.PI / 2 + Math.PI / 4;
    const pivot = new THREE.Group();
    pivot.position.set(Math.cos(ang)*0.78, -4.0, Math.sin(ang)*0.78);
    pivot.rotation.y = -ang;
    const strut = new THREE.Mesh(new THREE.BoxGeometry(0.18, 2.5, 0.32), legMat);
    strut.position.y = 1.25; // folded upward initially
    pivot.add(strut);
    rocket.add(pivot);
    legs.push(pivot);
  }

  // Exhaust Flame (Core + Outer) + Engine Glow Light
  const flameGroup = new THREE.Group();
  flameGroup.position.y = -5.0;
  const flameOuter = new THREE.Mesh(new THREE.ConeGeometry(0.85, 8.5, 16), new THREE.MeshBasicMaterial({ color: 0xf97316, transparent: true, opacity: 0.82 }));
  flameOuter.rotation.x = Math.PI; flameOuter.position.y = -4.25;
  flameGroup.add(flameOuter);
  const flameCore = new THREE.Mesh(new THREE.ConeGeometry(0.45, 5.5, 12), new THREE.MeshBasicMaterial({ color: 0xfef08a, transparent: true, opacity: 0.95 }));
  flameCore.rotation.x = Math.PI; flameCore.position.y = -2.75;
  flameGroup.add(flameCore);
  const engLight = new THREE.PointLight(0xf97316, 0, 90, 1.5);
  engLight.position.y = -1.5;
  flameGroup.add(engLight);
  flameGroup.visible = false;
  rocket.add(flameGroup);

  // Cold-gas RCS Puffs at top interstage
  const rcsPuffs = [];
  const rcsMat = new THREE.MeshBasicMaterial({ color: 0xe0f2fe, transparent: true, opacity: 0.7 });
  for (const dir of [[1,0,0],[-1,0,0],[0,0,1],[0,0,-1]]) {
    const p = new THREE.Mesh(new THREE.ConeGeometry(0.26, 2.2, 8), rcsMat);
    p.position.set(dir[0]*1.9, 4.1, dir[2]*1.9);
    if (dir[0] !== 0) p.rotation.z = -dir[0] * Math.PI/2;
    if (dir[2] !== 0) p.rotation.x = dir[2] * Math.PI/2;
    p.visible = false;
    rocket.add(p);
    rcsPuffs.push(p);
  }
  scene.add(rocket);

  // Trajectory ribbon
  const trailPts = [];
  const trailGeo = new THREE.BufferGeometry();
  const trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: accentColor, transparent: true, opacity: 0.75 }));
  scene.add(trailLine);

  // Deck smoke particles pool
  const smokePool = [];
  const smokeGeo = new THREE.SphereGeometry(1.1, 8, 8);
  for (let i = 0; i < 45; i++) {
    const sm = new THREE.Mesh(smokeGeo, new THREE.MeshBasicMaterial({ color: 0xe2e8f0, transparent: true, opacity: 0 }));
    sm.userData = { vx: 0, vy: 0, vz: 0, life: 0, maxLife: 1 };
    scene.add(sm);
    smokePool.push(sm);
  }

  const ro = new ResizeObserver(() => {
    const r = container.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) {
      camera.aspect = r.width / r.height;
      camera.updateProjectionMatrix();
      renderer.setSize(r.width, r.height);
    }
  });
  ro.observe(container);

  return {
    scene, camera, renderer, orbit, ocean, shipGroup, lzGroup, clouds,
    rocket, fins, legs, flameGroup, flameOuter, flameCore, engLight, rcsPuffs,
    trailPts, trailGeo, smokePool, smokeIdx: 0,
    camSmoothPos: new THREE.Vector3(42, 48, 65),
    camSmoothTarget: new THREE.Vector3(0, 40, 0),
  };
}

/* ---------- Mission State & Setup ---------- */
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function gaussSrc(seed){const u=mulberry32(seed);return ()=>{let a=0;while(a<1e-12)a=u();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*u());};}

const S = {
  phase: "setup", speed: 1, split: false, site: "droneship", camMode: "chase", mission: "spacex",
  seed: 42, rng: null, acc: 0,
  cond: { x: 35, y: 265, z: -28, vx: -4.5, vy: -22, vz: 3.8, tilt: 16, az: 0.7, wx: 4.5, wz: -3.2, gsig: 1.4 },
};

function generateMissionCond() {
  const m = S.mission;
  const rnd = (a, b) => a + Math.random()*(b - a);
  if (m === "spacex") {
    const ang = rnd(0, 6.283), rad = rnd(32, 52);
    return {
      x: Math.cos(ang)*rad, y: rnd(245, 290), z: Math.sin(ang)*rad,
      vx: -Math.cos(ang)*rnd(3, 6), vy: rnd(-24, -18), vz: -Math.sin(ang)*rnd(3, 6),
      tilt: rnd(12, 20), az: ang + Math.PI/2, wx: rnd(-6, 6), wz: rnd(-6, 6), gsig: rnd(0.8, 1.8), entryMode: true,
    };
  }
  if (m === "nominal") {
    return { x: rnd(-9,9), y: rnd(120,150), z: rnd(-9,9), vx: rnd(-1,1), vy: rnd(-14,-9), vz: rnd(-1,1), tilt: rnd(0,2), az: rnd(0,6.283), wx: rnd(-1,1), wz: rnd(-1,1), gsig: 0, entryMode: false };
  }
  return { x: rnd(-24,24), y: rnd(115,175), z: rnd(-24,24), vx: rnd(-3.5,3.5), vy: rnd(-17,-7), vz: rnd(-3.5,3.5), tilt: rnd(2,6), az: rnd(0,6.283), wx: rnd(-7.5,7.5), wz: rnd(-7.5,7.5), gsig: rnd(0.5,2.2), entryMode: false };
}

function toInit(c) {
  return {
    pos: [c.x, c.y, c.z], vel: [c.vx, c.vy, c.vz],
    quat: axisAngleQuat([Math.cos(c.az), 0, Math.sin(c.az)], c.tilt*D2R),
    omega: [0, 0, 0], wind: [c.wx, c.wz], gsig: c.gsig, entryMode: c.entryMode,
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

// Populate controller dropdowns
const sel1 = document.getElementById("sel-ctl1"), sel2 = document.getElementById("sel-ctl2");
for (const c of CTL_LIST) {
  sel1.add(new Option(c.label, c.id));
  sel2.add(new Option(c.label, c.id));
}
sel1.value = "SAC";
sel2.value = "PID-3D";

function entryGuidance(sim) {
  // Aerodynamic grid-fin + RCS + supersonic entry burn steering smoothly into terminal RL/PID box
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
    p.sim = new Sim3D(init);
    p.ctl = buildCtl(ids[i]);
    p.done = false;
    p.lbl.textContent = ids[i];
    p.gfx.trailPts.length = 0;
    p.gfx.trailGeo.setFromPoints([]);
    p.gfx.smokePool.forEach(s => { s.material.opacity = 0; s.userData.life = 0; });
  });
  document.getElementById("banner").classList.remove("show");
  updatePhasePill();
}

function updatePhasePill() {
  const pill = document.getElementById("phase-pill");
  const p = panes[0];
  pill.className = "phase-pill";
  if (S.phase === "setup") { pill.textContent = "READY ON APPROACH"; return; }
  if (p.sim.outcome === LANDED) { pill.textContent = "THE BOOSTER HAS LANDED"; pill.classList.add("landed"); return; }
  if (p.sim.outcome === CRASH) { pill.textContent = "RUD · IMPACT ANOMALY"; pill.classList.add("crash"); return; }
  if (p.sim.pos[1] > 170) pill.textContent = "GRID-FIN AERODYNAMIC GLIDE";
  else if (p.sim.legDeploy > 0.05) pill.textContent = "LANDING LEG DEPLOY · FINAL TOUCHDOWN";
  else pill.textContent = "TERMINAL LANDING BURN (" + sel1.value + ")";
}

function launch() {
  S.seed = (Math.random()*2**31)|0;
  S.rng = gaussSrc(S.seed); S.acc = 0; S.phase = "flying";
  buildSims(); syncUI();
}
function poke() {
  if (S.phase !== "flying") return;
  const az = Math.random()*6.283;
  panes.forEach(p => {
    if (!p.done) {
      p.sim.vel[0] += Math.cos(az)*3.8; p.sim.vel[2] += Math.sin(az)*3.8;
      p.sim.omega[0] += Math.sin(az)*0.10; p.sim.omega[2] -= Math.cos(az)*0.10;
    }
  });
}

function stepAll() {
  const z1 = S.rng(), z2 = S.rng();
  const activeCount = S.split ? 2 : 1;
  for (let i = 0; i < activeCount; i++) {
    const p = panes[i];
    if (p.done) continue;
    const s = p.sim;
    let act;
    if (s.entryMode && s.pos[1] > 165) act = entryGuidance(s);
    else { s.entryMode = false; act = p.ctl.act(s.obs()); }
    const oc = s.step(act, z1, z2);
    p.gfx.trailPts.push(new THREE.Vector3(...s.pos));
    if (p.gfx.trailPts.length > 900) p.gfx.trailPts.shift();
    p.gfx.trailGeo.setFromPoints(p.gfx.trailPts);
    if (oc !== RUNNING) {
      p.done = true;
      if (i === 0) {
        const b = document.getElementById("banner");
        if (oc === LANDED) {
          b.textContent = `TOUCHDOWN CONFIRMED · ${s.td.speed.toFixed(2)} m/s · ${s.fuel_used.toFixed(1)} kg FUEL · ${s.td.xerr.toFixed(2)} m OFF CENTER`;
          b.style.borderColor = "#10b981"; b.style.color = "#34d399";
        } else {
          b.textContent = `LANDING ANOMALY (${oc === CRASH ? "CRASH" : "OOB"})`;
          b.style.borderColor = "#ef4444"; b.style.color = "#f87171";
        }
        b.classList.add("show");
      }
    }
  }
  updatePhasePill();
  if (panes.slice(0, activeCount).every(p => p.done)) { S.phase = "done"; syncUI(); }
}

/* ---------- Draw Artificial Horizon ---------- */
const hcv = document.getElementById("horizon-cv"), hctx = hcv.getContext("2d");
function drawHorizon(R) {
  const W = 152, H = 152, cx = 76, cy = 76;
  hctx.clearRect(0,0,W,H);
  const pitch = Math.asin(clip(R[2][1], -1, 1));
  const roll = Math.atan2(R[0][1], R[1][1]);
  hctx.save();
  hctx.translate(cx, cy); hctx.rotate(-roll);
  const py = pitch * 110;
  hctx.fillStyle = "#0c4a6e"; hctx.fillRect(-120, -160+py, 240, 160);
  hctx.fillStyle = "#451a03"; hctx.fillRect(-120, py, 240, 160);
  hctx.strokeStyle = "#38bdf8"; hctx.lineWidth = 2.5;
  hctx.beginPath(); hctx.moveTo(-100, py); hctx.lineTo(100, py); hctx.stroke();
  hctx.restore();
  hctx.strokeStyle = "#f59e0b"; hctx.lineWidth = 3;
  hctx.beginPath(); hctx.moveTo(cx-24, cy); hctx.lineTo(cx-8, cy); hctx.lineTo(cx, cy+7); hctx.lineTo(cx+8, cy); hctx.lineTo(cx+24, cy); hctx.stroke();
}

/* ---------- UI Sync ---------- */
const sl = { wx: document.getElementById("s-wx"), wz: document.getElementById("s-wz"), gsig: document.getElementById("s-gust") };
function syncUI() {
  sl.wx.value = S.cond.wx; sl.wz.value = S.cond.wz; sl.gsig.value = S.cond.gsig;
  document.getElementById("o-wx").textContent = S.cond.wx.toFixed(1)+" m/s";
  document.getElementById("o-wz").textContent = S.cond.wz.toFixed(1)+" m/s";
  document.getElementById("o-gust").textContent = S.cond.gsig.toFixed(1);
  document.getElementById("b-launch").textContent = S.phase === "setup" ? "Launch Sequence" : (S.phase === "flying" ? "Restart" : "Fly Again");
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
  panes.forEach(p => {
    p.gfx.shipGroup.visible = S.site === "droneship";
    p.gfx.ocean.visible = S.site === "droneship";
    p.gfx.lzGroup.visible = S.site === "lz1";
  });
};
document.getElementById("sel-cam").onchange = e => { S.camMode = e.target.value; };
document.getElementById("b-split").onclick = e => {
  S.split = !S.split;
  e.target.classList.toggle("active", S.split);
  viewport.classList.toggle("split", S.split);
  panes[1].div.style.display = S.split ? "block" : "none";
  sel2.style.display = S.split ? "inline-block" : "none";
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

/* ---------- Render Loop ---------- */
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

    // Articulated Grid Fins
    g.fins[0].rotation.x = s.gx * 0.6; g.fins[1].rotation.x = -s.gx * 0.6;
    g.fins[2].rotation.x = s.gz * 0.6; g.fins[3].rotation.x = -s.gz * 0.6;

    // Articulated Carbon Landing Legs (unfold smoothly from folded up -> 118 deg outward)
    const legAng = -s.legDeploy * 2.15;
    g.legs.forEach(lg => { lg.rotation.z = legAng; });

    // Exhaust Flame + Flicker + PointLight
    const burning = !p.done && s.thr > 0;
    g.flameGroup.visible = burning;
    if (burning) {
      const flick = 0.92 + Math.random()*0.18;
      g.flameGroup.scale.set(0.8 + 0.35*s.thr, (0.35 + 1.15*s.thr)*flick, 0.8 + 0.35*s.thr);
      g.flameGroup.rotation.z = s.gx * GM;
      g.flameGroup.rotation.x = -s.gz * GM;
      g.engLight.intensity = 22 * s.thr * flick;

      // Spawn deck smoke when close to pad
      if (ry < 28 && Math.random() < 0.75) {
        const sm = g.smokePool[g.smokeIdx++ % g.smokePool.length];
        const ang = Math.random()*6.283, spd = 5 + Math.random()*11;
        sm.position.set(rx + (Math.random()-0.5)*2, 0.4, rz + (Math.random()-0.5)*2);
        sm.scale.setScalar(0.7);
        sm.userData = { vx: Math.cos(ang)*spd + s.wind[0]*0.3, vy: 1.5 + Math.random()*2.5, vz: Math.sin(ang)*spd + s.wind[1]*0.3, life: 0.01, maxLife: 1.4 };
      }
    } else {
      g.engLight.intensity = 0;
    }

    // Cold-Gas RCS Puffs
    g.rcsPuffs[0].visible = !p.done && s.rcs[0] > 0.15;
    g.rcsPuffs[1].visible = !p.done && s.rcs[0] < -0.15;
    g.rcsPuffs[2].visible = !p.done && s.rcs[1] > 0.15;
    g.rcsPuffs[3].visible = !p.done && s.rcs[1] < -0.15;

    // Update smoke particles
    for (const sm of g.smokePool) {
      if (sm.userData.life > 0) {
        sm.userData.life += dtr;
        const k = sm.userData.life / sm.userData.maxLife;
        if (k >= 1) { sm.userData.life = 0; sm.material.opacity = 0; }
        else {
          sm.position.x += sm.userData.vx * dtr;
          sm.position.y += sm.userData.vy * dtr;
          sm.position.z += sm.userData.vz * dtr;
          sm.scale.setScalar(0.8 + k * 4.5);
          sm.material.opacity = (1 - k) * 0.45;
        }
      }
    }

    // Drift wind clouds
    for (const cl of g.clouds) {
      cl.position.x += s.wind[0] * dtr * 0.8;
      cl.position.z += s.wind[1] * dtr * 0.8;
      if (cl.position.x > 130) cl.position.x = -130; if (cl.position.x < -130) cl.position.x = 130;
      if (cl.position.z > 130) cl.position.z = -130; if (cl.position.z < -130) cl.position.z = 130;
    }

    // Ocean wave gentle motion
    if (g.ocean.visible) {
      g.ocean.position.y = -1.6 + Math.sin(now * 0.0012) * 0.25;
      g.shipGroup.rotation.z = Math.sin(now * 0.0009) * 0.012;
      g.shipGroup.rotation.x = Math.cos(now * 0.0011) * 0.010;
    }

    // Cinematic Camera Modes
    if (S.camMode === "chase") {
      const desiredPos = new THREE.Vector3(rx + 26, Math.max(8, ry + 14), rz + 38);
      const desiredTgt = new THREE.Vector3(rx * 0.7, Math.max(4, ry * 0.7), rz * 0.7);
      g.camSmoothPos.lerp(desiredPos, 0.06);
      g.camSmoothTarget.lerp(desiredTgt, 0.08);
      g.camera.position.copy(g.camSmoothPos);
      g.orbit.target.copy(g.camSmoothTarget);
    } else if (S.camMode === "pad") {
      g.camera.position.lerp(new THREE.Vector3(18, 2.5, 22), 0.08);
      g.orbit.target.lerp(new THREE.Vector3(rx, ry, rz), 0.14);
    } else if (S.camMode === "onboard") {
      const camWorld = new THREE.Vector3(rx + R[0][2]*2.2, ry + R[1][1]*3.8 + R[1][2]*2.2, rz + R[2][2]*2.2);
      g.camera.position.copy(camWorld);
      g.orbit.target.set(0, 0, 0);
    }
    g.orbit.update();
    g.renderer.render(g.scene, g.camera);
  }

  // Update main telemetry HUD from pane 0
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
    print(f"Generated SpaceX 3D Demo -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
