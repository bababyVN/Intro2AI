"""Generate self-contained interactive 3D Three.js Rocket Landing Sandbox HTML."""

from __future__ import annotations

import argparse
import json
import os

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D Rocket Landing Sandbox: RL vs Classic Control</title>
<style>
:root{--navy:#0B2A5B;--red:#C8102E;--green:#059669;--amber:#D97706;--purple:#7C3AED;--slate:#4B5563;--ink:#1f2430;--grey:#6b7280;--line:#d8dde6;--bg:#ffffff}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:14px;color:var(--ink);background:var(--bg);
  display:grid;grid-template-rows:auto minmax(0,1fr) auto auto;gap:8px;padding:10px 18px;overflow:hidden}
header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:21px;font-weight:700;margin:0;color:var(--navy)}
.hint{margin:0;color:var(--grey);font-size:13px}
main{display:grid;grid-template-columns:1fr 1fr;gap:14px;min-height:0}
.panel{border:1px solid var(--line);border-radius:6px;display:grid;grid-template-rows:auto minmax(0,1fr) auto auto auto;min-height:0;overflow:hidden;background:#fafbfd}
.phead{display:flex;justify-content:space-between;align-items:center;padding:6px 12px;border-bottom:1px solid var(--line);background:#fff}
.phead select{font:inherit;font-weight:600;padding:3px 8px;border:1px solid var(--line);border-radius:4px;color:var(--navy)}
.badge{font-size:12px;color:var(--grey)}
.cwrap{position:relative;min-height:0;background:linear-gradient(180deg,#eef3fa 0%,#f8fafc 75%,#e5e9f0 100%)}
canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.hud{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:6px 12px 2px;border-top:1px solid var(--line);background:#fff}
.m{display:flex;flex-direction:column}
.l{font-size:11px;color:var(--grey);text-transform:uppercase;letter-spacing:.05em}
.v{font-size:20px;font-weight:600;color:var(--navy);font-variant-numeric:tabular-nums}
.thr{display:grid;grid-template-columns:auto 1fr 3.5em;gap:10px;align-items:center;padding:3px 12px 6px;background:#fff}
.track{height:5px;background:#e6e9ef;border-radius:3px;overflow:hidden}
.fill{height:100%;width:0;background:#F59E0B}
.tv{font-size:12px;color:var(--grey);text-align:right;font-variant-numeric:tabular-nums}
.rline{padding:6px 12px;border-top:1px solid var(--line);font-size:13px;background:#fff;min-height:2.2em}
.controls{display:flex;gap:14px;align-items:center;flex-wrap:wrap;padding-top:2px}
.sliders{flex:1;display:grid;grid-template-columns:repeat(5,minmax(95px,1fr));gap:12px;min-width:0}
.sl label{display:flex;justify-content:space-between;font-size:12px;color:var(--grey);white-space:nowrap}
.sl output{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
input[type=range]{width:100%;accent-color:var(--navy);margin:2px 0 0}
.btns{display:flex;gap:8px;align-items:center}
button{font:inherit;font-size:14px;cursor:pointer;border:1px solid var(--line);background:#f1f3f7;color:var(--ink);padding:6px 12px;border-radius:4px}
button:hover:not(:disabled){background:#e5e8ef}
button:disabled{opacity:.45;cursor:default}
button.primary{background:var(--navy);border-color:var(--navy);color:#fff;font-weight:600;min-width:90px}
.foot{color:var(--grey);font-size:12px;display:flex;justify-content:space-between}
</style>
</head>
<body>
<header>
  <h1>3D 6-DoF Rocket Landing Sandbox (Group 18 · HUST)</h1>
  <p class="hint">Drag to orbit camera · Compare any two controllers side-by-side in 3D wind &amp; gusts · Push mid-flight</p>
</header>
<main id="stage"></main>
<section class="controls">
  <div class="sliders">
    <div class="sl"><label>Wind X <output id="o-wx"></output></label><input id="s-wx" type="range" min="-8" max="8" step="0.2"></div>
    <div class="sl"><label>Wind Z <output id="o-wz"></output></label><input id="s-wz" type="range" min="-8" max="8" step="0.2"></div>
    <div class="sl"><label>Gusts <output id="o-gust"></output></label><input id="s-gust" type="range" min="0" max="2.5" step="0.1"></div>
    <div class="sl"><label>Start Tilt <output id="o-tilt"></output></label><input id="s-tilt" type="range" min="0" max="6" step="0.5"></div>
    <div class="sl"><label>Start Vy <output id="o-vy"></output></label><input id="s-vy" type="range" min="-18" max="-6" step="0.5"></div>
  </div>
  <div class="btns">
    <button id="b-go" class="primary">Launch</button>
    <button id="b-random">Random</button>
    <button id="b-poke">Push 3D</button>
    <button id="b-speed">1x</button>
  </div>
</section>
<div class="foot"><span id="startinfo"></span><span>Space: launch/pause · R: random · P: push 3D · Three.js 6-DoF simulation</span></div>

<script type="importmap">
{
  "imports": {
    "three": "https://unpkg.com/three@0.160.0/build/three.module.js",
    "three/addons/": "https://unpkg.com/three@0.160.0/examples/jsm/"
  }
}
</script>
<script>
window.POLICIES_3D = __POLICIES_JSON__;
</script>
<script type="module">
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const P = window.POLICIES_3D;
const C = P.cfg;
const RND = C.randomized;
const RUNNING = 0, LANDED = 1, CRASH = 2, OOB = 3, TIMEOUT = 4;
const D2R = Math.PI / 180;
const hh = C.height / 2, L = C.leg_span, GM = C.gimbal_max_deg * D2R;
const clip = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
const f32 = Math.fround;

function quatToMat(q) {
  const [w, x, y, z] = q;
  const xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z, wx = w*x, wy = w*y, wz = w*z;
  return [
    [1 - 2*(yy+zz), 2*(xy-wz), 2*(xz+wy)],
    [2*(xy+wz), 1 - 2*(xx+zz), 2*(yz-wx)],
    [2*(xz-wy), 2*(yz+wx), 1 - 2*(xx+yy)]
  ];
}
function quatMul(a, b) {
  return [
    a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
    a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
    a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
    a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0],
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
  let q = [Math.cos(h), ax[0]*s, ax[1]*s, ax[2]*s];
  return q[0] < 0 ? q.map(v => -v) : q;
}

class Sim3D {
  constructor(init) {
    this.pos = [...init.pos];
    this.vel = [...init.vel];
    this.quat = [...init.quat];
    this.omega = [...init.omega];
    this.wind = [...init.wind];
    this.gsig = init.gsig;
    this.gust = [0, 0];
    this.fuel = C.fuel_mass;
    this.fuel_used = 0;
    this.prev_act = [0, 0, 0, 0, 0, 0];
    this.thr = 0; this.gx = 0; this.gz = 0; this.rcs = [0,0,0];
    this.t = 0; this.settle = 0; this.outcome = RUNNING; this.td = null;
  }
  zcg() { return this.fuel * C.tank_center / (C.dry_mass + this.fuel); }
  legsAndNose(R) {
    const yg = this.pos[1] - R[1][1] * this.zcg();
    const legs = [
      yg + R[1][0]*L - R[1][1]*hh,
      yg - R[1][0]*L - R[1][1]*hh,
      yg + R[1][2]*L - R[1][1]*hh,
      yg - R[1][2]*L - R[1][1]*hh,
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
    const frozen = this.settle > 0;
    const active = !frozen;
    const hasFuel = this.fuel > 0;
    const on = act[0] >= C.off_threshold && hasFuel;
    const thr = on ? C.min_throttle + (1 - C.min_throttle)*(act[0] - C.off_threshold)/(1 - C.off_threshold) : 0;
    const gx = act[1] * GM, gz = act[2] * GM;
    const rx = hasFuel ? act[3] : 0, rz = hasFuel ? act[4] : 0, rr = hasFuel ? act[5] : 0;
    const mass = C.dry_mass + this.fuel;
    const zcgOld = this.zcg();
    const T = thr * C.max_thrust;
    const Frx = rx * C.rcs_force, Frz = rz * C.rcs_force, Frr = rr * C.rcs_force;
    const FthB = [T*Math.sin(gx)*Math.cos(gz), T*Math.cos(gx)*Math.cos(gz), T*Math.sin(gz)];
    const Fb = [FthB[0] + Frx, FthB[1], FthB[2] + Frz];
    const R = quatToMat(this.quat);
    const Fw = [
      R[0][0]*Fb[0] + R[0][1]*Fb[1] + R[0][2]*Fb[2],
      R[1][0]*Fb[0] + R[1][1]*Fb[1] + R[1][2]*Fb[2],
      R[2][0]*Fb[0] + R[2][1]*Fb[1] + R[2][2]*Fb[2],
    ];
    this.gust[0] += (-this.gust[0]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z1;
    this.gust[1] += (-this.gust[1]/C.gust_tau)*dt + this.gsig*Math.sqrt(2*dt/C.gust_tau)*z2;
    const rvx = this.vel[0] - (this.wind[0]+this.gust[0]);
    const rvy = this.vel[1];
    const rvz = this.vel[2] - (this.wind[1]+this.gust[1]);
    const rs = Math.hypot(rvx, rvy, rvz);
    const FaeroW = [-C.drag_k*rs*rvx, -C.drag_k*rs*rvy, -C.drag_k*rs*rvz];
    Fw[0] += FaeroW[0]; Fw[1] += FaeroW[1]; Fw[2] += FaeroW[2];
    const FaeroB = [
      R[0][0]*FaeroW[0] + R[1][0]*FaeroW[1] + R[2][0]*FaeroW[2],
      R[0][1]*FaeroW[0] + R[1][1]*FaeroW[1] + R[2][1]*FaeroW[2],
      R[0][2]*FaeroW[0] + R[1][2]*FaeroW[1] + R[2][2]*FaeroW[2],
    ];
    const r_eng = -(hh + zcgOld), r_rcs = hh - zcgOld, r_cp = C.z_cp - zcgOld;
    const taux = r_eng*FthB[2] + r_rcs*Frz + r_cp*FaeroB[2];
    const tauy = C.rcs_roll_arm * Frr;
    const tauz = -r_eng*FthB[0] - r_rcs*Frx - r_cp*FaeroB[0];
    const ilat = C.dry_mass*C.height**2/12 + C.dry_mass*zcgOld**2 + this.fuel*C.tank_len**2/12 + this.fuel*(C.tank_center - zcgOld)**2;
    const iroll = 0.5 * mass * C.body_radius**2;
    const Iw = [ilat*this.omega[0], iroll*this.omega[1], ilat*this.omega[2]];
    const gyro = [
      this.omega[1]*Iw[2] - this.omega[2]*Iw[1],
      this.omega[2]*Iw[0] - this.omega[0]*Iw[2],
      this.omega[0]*Iw[1] - this.omega[1]*Iw[0],
    ];
    const alpha = [
      (taux - gyro[0])/ilat - C.ang_damp*this.omega[0],
      (tauy - gyro[1])/iroll - C.ang_damp*this.omega[1],
      (tauz - gyro[2])/ilat - C.ang_damp*this.omega[2],
    ];
    const rcsL1 = Math.abs(rx) + Math.abs(rz) + Math.abs(rr);
    const burn = T/(C.isp*g) + rcsL1*C.rcs_force/(C.rcs_isp*g);
    const dfuel = Math.min(burn*dt, this.fuel);
    if (active) {
      this.vel[0] += Fw[0]/mass*dt; this.vel[1] += (Fw[1]/mass - g)*dt; this.vel[2] += Fw[2]/mass*dt;
      this.pos[0] += this.vel[0]*dt; this.pos[1] += this.vel[1]*dt; this.pos[2] += this.vel[2]*dt;
      this.omega[0] += alpha[0]*dt; this.omega[1] += alpha[1]*dt; this.omega[2] += alpha[2]*dt;
      this.quat = quatStep(this.quat, this.omega, dt);
      this.fuel -= dfuel; this.fuel_used += dfuel;
    }
    const dz = this.zcg() - zcgOld;
    const Rn = quatToMat(this.quat);
    if (active) {
      this.pos[0] -= dz*Rn[0][1]; this.pos[1] -= dz*Rn[1][1]; this.pos[2] -= dz*Rn[2][1];
    }
    this.prev_act = [thr, act[1], act[2], rx, rz, rr];
    this.thr = thr; this.gx = act[1]; this.gz = act[2]; this.rcs = [rx, rz, rr];
    this.t++;
    const { legs, nose } = this.legsAndNose(Rn);
    const ymin = Math.min(...legs, nose);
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
    if (contact) {
      this.td = { speed: Math.hypot(...this.vel), xerr, tilt, vy: this.vel[1], vh, fast, side, tilted, offpad, noseLow, ok };
    }
    if (contact && !ok) this.outcome = CRASH;
    if (contact && ok) { this.pos[1] -= ymin; this.vel = [0,0,0]; this.omega = [0,0,0]; }
    this.settle = (contact && ok) ? 1 : (frozen ? this.settle + 1 : this.settle);
    if (frozen && this.settle >= C.settle_steps) this.outcome = LANDED;
    if (this.outcome === RUNNING && (Math.abs(this.pos[0]) > C.oob_xy || Math.abs(this.pos[2]) > C.oob_xy || this.pos[1] > C.oob_y)) this.outcome = OOB;
    if (this.outcome === RUNNING && this.t >= C.max_steps) this.outcome = TIMEOUT;
    return this.outcome;
  }
}

function makeRLController(spec) {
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
      let h = feat.map((o, i) => f32(clip((o - spec.obs_mean[i]) / Math.sqrt(spec.obs_var[i] + spec.obs_eps), -spec.obs_clip, spec.obs_clip)));
      const layers = spec.actor;
      const isRelu = spec.kind.includes("relu");
      for (let l = 0; l < layers.length; l++) {
        const { W, b } = layers[l];
        const o = new Array(W.length);
        for (let r = 0; r < W.length; r++) {
          let s = f32(b[r]); const row = W[r];
          for (let c = 0; c < row.length; c++) s += f32(row[c]) * h[c];
          s = f32(s);
          if (l < layers.length - 1) o[r] = isRelu ? Math.max(0, s) : f32(Math.tanh(s));
          else o[r] = s;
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
    const x = obs[0]*50, y = obs[1]*100, z = obs[2]*50;
    const vx = obs[3]*10, vy = obs[4]*20, vz = obs[5]*10;
    const q = obs.slice(6,10), om = obs.slice(10,13), fuel = obs[13]*C.fuel_mass;
    const R = quatToMat(q);
    const u = [R[0][1], R[1][1], R[2][1]];
    const mass = C.dry_mass + fuel, zcg = fuel*C.tank_center/mass;
    const h = Math.max(y - (hh + zcg)*Math.max(u[1], 0), 0);
    const vt = -Math.max(Math.sqrt(2*p.a_dec*Math.max(h-1, 0)), p.v_floor);
    const ev = vt - vy;
    this.integ = clip(this.integ + ev*C.dt, -3, 3) * 0.995;
    const Tcmd = mass*(C.g + p.kp_v*ev + p.ki_v*this.integ) / Math.max(u[1], 0.7);
    const thrCmd = Tcmd / C.max_thrust, on = thrCmd > p.off_thr;
    const thr = clip(thrCmd, C.min_throttle, 1);
    const a0 = on ? C.off_threshold + (thr - C.min_throttle)/(1 - C.min_throttle)*(1 - C.off_threshold) : -1;
    const T = on ? thr*C.max_thrust : 0;
    const fade = clip((h - 3)/Math.max(p.h_fade, 1e-3), 0, 1);
    let ax = (-p.kx*x - p.kvx*vx)*fade, az = (-p.kx*z - p.kvx*vz)*fade;
    const ah = Math.hypot(ax, az), ahMax = C.g*Math.tan(p.theta_max);
    if (ah > ahMax) { ax *= ahMax/ah; az *= ahMax/ah; }
    const un = Math.hypot(ax, C.g, az) || 1;
    const ud = [ax/un, C.g/un, az/un];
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
}

const CTL_NAMES = [...Object.keys(P.rl), "PID-3D"];
function buildCtl(name) {
  if (name === "PID-3D") return new PID3D(P.pid);
  return makeRLController(P.rl[name]);
}

// RNG
function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
function gaussSrc(seed){const u=mulberry32(seed);return ()=>{let a=0;while(a<1e-12)a=u();return Math.sqrt(-2*Math.log(a))*Math.cos(2*Math.PI*u());};}

const S = {
  phase: "setup", paused: false, speed: 1, seed: 1, rng: null, acc: 0,
  cond: { x: 12, y: 145, z: -10, vx: 1.2, vy: -12, vz: -1.0, tilt: 3, az: 0.6, wx: 4, wz: -3, gsig: 1.2 },
  launchCond: null
};
const rnd = (lo, hi) => lo + Math.random()*(hi - lo);
const randomCond = () => ({
  x: rnd(...RND.xz), y: rnd(...RND.y), z: rnd(...RND.xz),
  vx: rnd(...RND.vh), vy: rnd(...RND.vy), vz: rnd(...RND.vh),
  tilt: rnd(...RND.theta_deg), az: rnd(0, 6.283),
  wx: rnd(...RND.wind), wz: rnd(...RND.wind), gsig: rnd(...RND.gust_sigma)
});
function toInit(c) {
  const ax = [Math.cos(c.az), 0, Math.sin(c.az)];
  return { pos: [c.x, c.y, c.z], vel: [c.vx, c.vy, c.vz], quat: axisAngleQuat(ax, c.tilt*D2R), omega: [0,0,0], wind: [c.wx, c.wz], gsig: c.gsig };
}

function makeThreeScene(container, accent) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf2f6fc);
  scene.fog = new THREE.Fog(0xf2f6fc, 160, 420);
  const camera = new THREE.PerspectiveCamera(48, 1, 0.5, 800);
  camera.position.set(55, 75, 85);
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  container.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 40, 0);
  controls.enableDamping = true;

  scene.add(new THREE.AmbientLight(0xffffff, 0.75));
  const dir = new THREE.DirectionalLight(0xffffff, 0.9);
  dir.position.set(60, 120, 40);
  scene.add(dir);

  const grid = new THREE.GridHelper(240, 24, 0xc4ccd8, 0xdce2ec);
  scene.add(grid);
  const padGeo = new THREE.CylinderGeometry(C.pad_radius, C.pad_radius, 0.5, 40);
  const padMat = new THREE.MeshStandardMaterial({ color: 0x1f2937 });
  const pad = new THREE.Mesh(padGeo, padMat);
  pad.position.y = -0.25;
  scene.add(pad);
  const ring = new THREE.Mesh(new THREE.RingGeometry(C.pad_radius-0.4, C.pad_radius, 48), new THREE.MeshBasicMaterial({ color: 0xC8102E, side: THREE.DoubleSide }));
  ring.rotation.x = -Math.PI/2; ring.position.y = 0.05;
  scene.add(ring);

  // Rocket group
  const rocket = new THREE.Group();
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.75, 0.85, 8.2, 20), new THREE.MeshStandardMaterial({ color: accent }));
  rocket.add(body);
  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.75, 1.8, 20), new THREE.MeshStandardMaterial({ color: 0xffffff }));
  nose.position.y = 5.0;
  rocket.add(nose);
  const legMat = new THREE.MeshStandardMaterial({ color: 0x374151 });
  for (const [lx, lz] of [[1.3,0],[-1.3,0],[0,1.3],[0,-1.3]]) {
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.08, 0.08, 2.4, 8), legMat);
    leg.position.set(lx*0.8, -4.3, lz*0.8);
    leg.rotation.z = -lx * 0.45; leg.rotation.x = lz * 0.45;
    rocket.add(leg);
  }
  const flame = new THREE.Mesh(new THREE.ConeGeometry(0.65, 5.5, 14), new THREE.MeshBasicMaterial({ color: 0xF59E0B, transparent: true, opacity: 0.9 }));
  flame.rotation.x = Math.PI;
  flame.position.y = -6.8;
  flame.visible = false;
  rocket.add(flame);
  scene.add(rocket);

  // Trail
  const trailPts = [];
  const trailGeo = new THREE.BufferGeometry();
  const trailLine = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ color: accent, transparent: true, opacity: 0.6 }));
  scene.add(trailLine);

  const ro = new ResizeObserver(() => {
    const r = container.getBoundingClientRect();
    if (r.width > 10 && r.height > 10) {
      camera.aspect = r.width / r.height;
      camera.updateProjectionMatrix();
      renderer.setSize(r.width, r.height);
    }
  });
  ro.observe(container);

  return { scene, camera, renderer, controls, rocket, flame, trailPts, trailGeo };
}

const stage = document.getElementById("stage");
const defaultChoices = [CTL_NAMES.includes("Res-PPO") ? "Res-PPO" : (CTL_NAMES.includes("SAC") ? "SAC" : CTL_NAMES[0]), "PID-3D"];
const accentMap = { "Res-PPO": 0x0284C7, PPO: 0x0B2A5B, SAC: 0x059669, TD3: 0xD97706, A2C: 0x7C3AED, "PID-3D": 0xC8102E };
const panels = [0, 1].map(idx => {
  const el = document.createElement("section");
  el.className = "panel";
  const opts = CTL_NAMES.map(n => `<option value="${n}" ${n===defaultChoices[idx]?"selected":""}>${n}</option>`).join("");
  el.innerHTML = `<div class="phead"><select data-k="sel">${opts}</select><span class="badge" data-k="badge">3D 6-DoF</span></div>
    <div class="cwrap"></div>
    <div class="hud">
      <div class="m"><span class="l">Altitude</span><span class="v" data-k="alt">0</span></div>
      <div class="m"><span class="l">Speed</span><span class="v" data-k="spd">0</span></div>
      <div class="m"><span class="l">Tilt</span><span class="v" data-k="tilt">0</span></div>
      <div class="m"><span class="l">Fuel Used</span><span class="v" data-k="fuel">0</span></div>
    </div>
    <div class="thr"><span class="l">Throttle</span><div class="track"><div class="fill" data-k="thr"></div></div><span class="tv" data-k="thrv">off</span></div>
    <div class="rline" data-k="res">&nbsp;</div>`;
  stage.appendChild(el);
  const q = k => el.querySelector(`[data-k="${k}"]`);
  const sel = q("sel");
  const three = makeThreeScene(el.querySelector(".cwrap"), accentMap[sel.value] || 0x0B2A5B);
  const p = { idx, sel, el, three, sim: null, ctl: null, done: false, hud: { alt: q("alt"), spd: q("spd"), tilt: q("tilt"), fuel: q("fuel"), thr: q("thr"), thrv: q("thrv"), res: q("res") } };
  sel.onchange = () => { toSetup(); };
  return p;
});

function buildSims() {
  for (const p of panels) {
    p.sim = new Sim3D(toInit(S.cond));
    p.ctl = buildCtl(p.sel.value);
    p.done = false;
    p.three.trailPts.length = 0;
    p.three.trailGeo.setFromPoints([]);
    p.hud.res.innerHTML = "&nbsp;";
  }
}
function launch(again) {
  if (again && S.launchCond) S.cond = { ...S.launchCond };
  else { S.seed = (Math.random()*2**31)|0; S.launchCond = { ...S.cond }; }
  S.rng = gaussSrc(S.seed); S.acc = 0; S.paused = false;
  buildSims(); S.phase = "flying"; syncUI();
}
function toSetup(c) { S.phase = "setup"; S.paused = false; if (c) S.cond = c; buildSims(); syncUI(); }
function poke() {
  if (S.phase !== "flying") return;
  const az = Math.random()*6.283;
  for (const p of panels) if (!p.done) {
    p.sim.vel[0] += Math.cos(az)*3.0; p.sim.vel[2] += Math.sin(az)*3.0;
    p.sim.omega[0] += Math.sin(az)*0.08; p.sim.omega[2] -= Math.cos(az)*0.08;
  }
}
function describe(p) {
  const s = p.sim, td = s.td;
  if (s.outcome === LANDED) return `Landed · ${td.speed.toFixed(2)} m/s · ${s.fuel_used.toFixed(1)} kg fuel · ${td.xerr.toFixed(2)} m pad err`;
  if (s.outcome === CRASH) {
    const why = [];
    if (td.fast) why.push(`vy=${Math.abs(td.vy).toFixed(1)} m/s`);
    if (td.side) why.push(`vh=${td.vh.toFixed(1)} m/s`);
    if (td.tilted) why.push(`tilt=${(td.tilt/D2R).toFixed(0)}°`);
    if (td.offpad) why.push(`offpad=${td.xerr.toFixed(1)} m`);
    if (td.noseLow) why.push("toppled");
    return "Crashed: " + why.join(", ");
  }
  return s.outcome === OOB ? "Out of bounds" : "Timeout";
}
function stepAll() {
  const z1 = S.rng(), z2 = S.rng();
  for (const p of panels) {
    if (p.done) continue;
    const oc = p.sim.step(p.ctl.act(p.sim.obs()), z1, z2);
    p.three.trailPts.push(new THREE.Vector3(...p.sim.pos));
    if (p.three.trailPts.length > 600) p.three.trailPts.shift();
    p.three.trailGeo.setFromPoints(p.three.trailPts);
    if (oc !== RUNNING) { p.done = true; p.hud.res.textContent = describe(p); }
  }
  if (panels.every(p => p.done)) { S.phase = "done"; syncUI(); }
}

const sl = { wx: document.getElementById("s-wx"), wz: document.getElementById("s-wz"), gsig: document.getElementById("s-gust"), tilt: document.getElementById("s-tilt"), vy: document.getElementById("s-vy") };
function syncUI() {
  const c = S.cond;
  sl.wx.value = c.wx; sl.wz.value = c.wz; sl.gsig.value = c.gsig; sl.tilt.value = c.tilt; sl.vy.value = c.vy;
  document.getElementById("o-wx").textContent = c.wx.toFixed(1) + " m/s";
  document.getElementById("o-wz").textContent = c.wz.toFixed(1) + " m/s";
  document.getElementById("o-gust").textContent = c.gsig.toFixed(1);
  document.getElementById("o-tilt").textContent = c.tilt.toFixed(1) + "°";
  document.getElementById("o-vy").textContent = (-c.vy).toFixed(1) + " m/s";
  sl.tilt.disabled = sl.vy.disabled = S.phase !== "setup";
  document.getElementById("startinfo").textContent = `Start (${c.x.toFixed(1)}, ${c.y.toFixed(0)}, ${c.z.toFixed(1)}) m · Wind (${c.wx.toFixed(1)}, ${c.wz.toFixed(1)}) m/s`;
  document.getElementById("b-go").textContent = S.phase === "setup" ? "Launch" : S.phase === "flying" ? (S.paused ? "Resume" : "Pause") : "Try again";
  document.getElementById("b-poke").disabled = S.phase !== "flying";
  document.getElementById("b-speed").textContent = S.speed + "x";
}
for (const k of Object.keys(sl)) sl[k].addEventListener("input", () => {
  const v = +sl[k].value; S.cond[k] = v;
  if (S.phase === "flying") { for (const p of panels) { p.sim.wind = [S.cond.wx, S.cond.wz]; p.sim.gsig = S.cond.gsig; } syncUI(); }
  else if (S.phase === "setup") { buildSims(); syncUI(); }
});
const goAction = () => { if (S.phase === "setup") launch(false); else if (S.phase === "flying") { S.paused = !S.paused; syncUI(); } else launch(true); };
document.getElementById("b-go").onclick = goAction;
document.getElementById("b-random").onclick = () => toSetup(randomCond());
document.getElementById("b-poke").onclick = poke;
document.getElementById("b-speed").onclick = () => { S.speed = S.speed === 1 ? 2 : 1; syncUI(); };
addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); goAction(); }
  else if (e.key === "r" || e.key === "R") toSetup(randomCond());
  else if (e.key === "p" || e.key === "P") poke();
});

let tPrev = performance.now();
function animate(now) {
  const dtr = Math.min(0.1, (now - tPrev)/1000); tPrev = now;
  if (S.phase === "flying" && !S.paused) {
    S.acc += dtr * S.speed;
    let n = 0;
    while (S.acc >= C.dt && n++ < 10 && S.phase === "flying") { stepAll(); S.acc -= C.dt; }
  }
  for (const p of panels) {
    const s = p.sim, R = quatToMat(s.quat);
    const zg = s.zcg();
    p.three.rocket.position.set(s.pos[0] - R[0][1]*zg, s.pos[1] - R[1][1]*zg, s.pos[2] - R[2][1]*zg);
    p.three.rocket.quaternion.set(s.quat[1], s.quat[2], s.quat[3], s.quat[0]);
    p.three.flame.visible = !p.done && s.thr > 0;
    if (p.three.flame.visible) {
      p.three.flame.scale.set(1, 0.4 + 1.2*s.thr, 1);
      p.three.flame.rotation.z = s.gx * GM;
      p.three.flame.rotation.x = Math.PI + s.gz * GM;
    }
    p.three.controls.target.lerp(new THREE.Vector3(s.pos[0]*0.5, Math.max(10, s.pos[1]*0.5), s.pos[2]*0.5), 0.08);
    p.three.controls.update();
    p.three.renderer.render(p.three.scene, p.three.camera);

    const { legs } = s.legsAndNose(R);
    const alt = Math.max(Math.min(...legs), 0);
    const tilt = Math.acos(clip(R[1][1], -1, 1)) / D2R;
    p.hud.alt.textContent = alt.toFixed(1) + " m";
    p.hud.spd.textContent = Math.hypot(...s.vel).toFixed(1) + " m/s";
    p.hud.tilt.textContent = tilt.toFixed(1) + "°";
    p.hud.fuel.textContent = s.fuel_used.toFixed(1) + " kg";
    const thr = p.done ? 0 : s.thr;
    p.hud.thr.style.width = (thr*100).toFixed(0) + "%";
    p.hud.thrv.textContent = thr > 0 ? (thr*100).toFixed(0) + "%" : "off";
  }
  requestAnimationFrame(animate);
}
toSetup(randomCond());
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

    html = HTML_TEMPLATE.replace("__POLICIES_JSON__", json.dumps(pol))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated 3D sandbox HTML -> {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
