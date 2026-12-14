"""Generate HUST LaTeX PDF report, Beamer PDF slides, and PowerPoint (.pptx) from benchmark results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

ROOT = os.path.dirname(os.path.abspath(__file__))

TEAM = [
    ("Nguyễn Anh Triết", "202517064", "3D Simulator Architecture, MDP Design & Presentation"),
    ("Lê Quang Huy", "20235503", "Kaggle GPU Pipeline, PPO/A2C Training & GitHub Integration"),
    ("Nguyễn Lê Đức Anh", "20235472", "SAC/TD3 Baselines, Hyperparameter Tuning & Evaluation"),
    ("Nguyễn Ngọc Linh", "20235520", "PID-3D / LQR-3D Baselines, Failure Analysis & Slides"),
    ("Nguyễn Tuấn Sơn", "202416748", "3D Three.js Sandbox Demo, Plotting & LaTeX Report"),
]


def fmt_table_rows(res: dict) -> str:
    order = ["Res-PPO", "PPO", "SAC", "TD3", "A2C", "PID-3D", "LQR-3D"]
    lines = []
    for cond_label, key in [("Nominal", "nominal"), ("Randomized", "randomized")]:
        block = res[key]
        present = [a for a in order if a in block]
        for idx, name in enumerate(present):
            r = block[name]
            cond_cell = f"\\multirow{{{len(present)}}}{{*}}{{{cond_label}}}" if idx == 0 else ""
            disp = r"\textbf{Res-PPO}" if name == "Res-PPO" else name
            lines.append(
                f"{cond_cell} & {disp} & {r['success_rate']:.1f}\\% & {r['crash_rate']:.1f}\\% & "
                f"{r['fuel_mean']:.1f} $\\pm$ {r['fuel_std']:.1f} & {r['touchdown_speed_mean']:.2f} & "
                f"{r['pad_error_mean']:.2f} & {r['tilt_deg_mean']:.2f}$^\\circ$ \\\\"
            )
        if cond_label == "Nominal":
            lines.append("\\midrule")
    return "\n".join(lines)


def fmt_fail_rows(res: dict) -> str:
    order = ["Res-PPO", "PPO", "SAC", "TD3", "A2C", "PID-3D", "LQR-3D"]
    lines = []
    block = res["randomized"]
    for name in order:
        if name not in block:
            continue
        r = block[name]
        fb = r["fail_breakdown"]
        disp = r"\textbf{Res-PPO}" if name == "Res-PPO" else name
        lines.append(
            f"{disp} & {r['crash_rate']:.1f}\\% & {r['oob_rate']:.1f}\\% & {r['timeout_rate']:.1f}\\% & "
            f"{fb['too_fast']} & {fb['too_sideways']} & {fb['too_tilted']} & {fb['off_pad']} \\\\"
        )
    return "\n".join(lines)


def fmt_times_rows(res: dict, curves: dict | None = None) -> str:
    times = res.get("train_times_sec", {})
    type_map = {
        "Res-PPO": "Hybrid Residual RL (OU-PPO + CBF)",
        "PPO": "On-policy (Clipped)",
        "A2C": "On-policy (Vanilla)",
        "SAC": "Off-policy (DAgger + Max-Ent RL)",
        "TD3": "Off-policy (DAgger + Twin Det. RL)",
    }
    lines = []
    for k in ("Res-PPO", "PPO", "A2C", "SAC", "TD3"):
        if k in times:
            sec = times[k]
            steps = curves[k]["steps"][-1] if (curves and k in curves and curves[k]["steps"]) else 0
            steps_str = f"{steps/1e6:.2f}M" if steps else "—"
            lines.append(f"{k} & {type_map[k]} & {steps_str} & {sec/60.0:.2f} min ({sec:.0f} s) \\\\")
    return "\n".join(lines)


def fmt_wind_rows(res: dict) -> str:
    order = ["Res-PPO", "PID-3D", "LQR-3D", "SAC", "PPO", "TD3", "A2C"]
    ws = res.get("wind_sweep", {})
    lines = []
    for name in order:
        if name not in ws:
            continue
        vals = ws[name]["success"]
        cells = " & ".join(f"{v:.1f}\\%" for v in vals)
        disp = r"\textbf{Res-PPO}" if name == "Res-PPO" else name
        lines.append(f"{disp} & {cells} \\\\")
    return "\n".join(lines)


def fmt_ablation_rows(res: dict) -> str:
    ab = res.get("ablation", {})
    lines = []
    for name, block in ab.items():
        rr = block["randomized"]
        rs = block["sim2real"]
        disp = rf"\textbf{{{name}}}" if "Full" in name else name
        lines.append(
            f"{disp} & {rr['success_rate']:.1f}\\% & {rr['fuel_mean']:.1f} kg & "
            f"{rs['success_rate']:.1f}\\% & {rs['fail_breakdown']['too_fast']} \\\\"
        )
    return "\n".join(lines)


def fmt_sim2real_rows(res: dict) -> str:
    order = ["Res-PPO", "PID-3D", "LQR-3D", "SAC", "TD3", "PPO", "A2C"]
    s2r = res.get("sim2real", {})
    lines = []
    for name in order:
        if name not in s2r:
            continue
        r = s2r[name]
        fb = r["fail_breakdown"]
        disp = r"\textbf{Res-PPO}" if name == "Res-PPO" else name
        lines.append(
            f"{disp} & {r['success_rate']:.1f}\\% & {r['fuel_mean']:.1f} kg & "
            f"{r['touchdown_speed_mean']:.2f} m/s & {r['pad_error_mean']:.2f} m & {fb['too_fast']} & {fb['too_sideways']} \\\\"
        )
    return "\n".join(lines)


def build_report_tex(res: dict, out_dir: str, curves: dict | None = None) -> str:
    gpu_info = f"Kaggle GPU ({res['gpu_name']})" if res.get("gpu_name") else "PyTorch CPU (Local) / Kaggle GPU Ready"
    n_eps = res["randomized"]["PPO"]["n_episodes"]
    team_rows = "\n".join([f"{n} & {sid} & " + role.replace("&", r"\&") + r" \\" for n, sid, role in TEAM])

    pol_path = os.path.join(out_dir, "policies_3d.json")
    pid_p = {
        "a_dec": 1.77, "v_floor": 1.50, "kp_v": 12.73, "ki_v": 0.40,
        "kx": 0.22, "kvx": 0.59, "theta_max": 0.61, "kp_th": 13.31,
        "kd_th": 7.77, "kd_roll": 4.00, "h_fade": 2.12, "off_thr": 0.30,
    }
    if os.path.exists(pol_path):
        with open(pol_path, "r", encoding="utf-8") as pf:
            pid_p = json.load(pf).get("pid", pid_p)

    return rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T5]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,multirow,array}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{geometry}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\geometry{{margin=1.9cm}}
\setlength{{\tabcolsep}}{{4pt}}

\definecolor{{hustnavy}}{{HTML}}{{0B2A5B}}
\definecolor{{hustred}}{{HTML}}{{C8102E}}

\hypersetup{{colorlinks=true,linkcolor=hustnavy,urlcolor=hustnavy,citecolor=hustnavy}}

\begin{{document}}

\begin{{titlepage}}
\centering
\vspace*{{0.4cm}}
{{\Large\bfseries\color{{hustnavy}} HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY}}\\[0.2cm]
{{\large School of Information and Communication Technology}}\\[1.3cm]
\rule{{\textwidth}}{{1.5pt}}\\[0.45cm]
{{\Huge\bfseries\color{{hustnavy}} 3D 6-DoF Rocket Descent Using\\ Deep Reinforcement Learning}}\\[0.35cm]
{{\large\color{{hustred}} Classical Control vs.\ Vanilla DRL vs.\ Physics-Informed Hybrid Residual RL}}\\[0.25cm]
\rule{{\textwidth}}{{1.5pt}}\\[1.2cm]

{{\large\textbf{{Course:}} Introduction to Artificial Intelligence}}\\[0.28cm]
{{\large\textbf{{Instructor:}} Prof.\ Pham Van Hai}}\\[0.28cm]
{{\large\textbf{{Group:}} Group 18}}\\[1.0cm]

\begin{{tabular}}{{ll}}
\toprule
\textbf{{Student Name}} & \textbf{{Student ID}} \\
\midrule
Nguyễn Anh Triết & 202517064 \\
Lê Quang Huy & 20235503 \\
Nguyễn Lê Đức Anh & 20235472 \\
Nguyễn Ngọc Linh & 20235520 \\
Nguyễn Tuấn Sơn & 202416748 \\
\bottomrule
\end{{tabular}}

\vfill
{{\large Compute Platform: {gpu_info}}}\\[0.18cm]
{{\large Repository: \texttt{{https://github.com/bababyVN/Intro2AI}}}}\\[0.18cm]
{{\large Hanoi, December 2026}}
\end{{titlepage}}

\tableofcontents
\vspace{{0.25cm}}
\listoftables
\vspace{{0.2cm}}
\listoffigures
\newpage

\begin{{abstract}}
Autonomous vertical landing of reusable orbital rocket boosters (exemplified by SpaceX Falcon~9) is a challenging non-linear continuous control problem characterized by time-varying mass, shifting center of gravity ($z_{{\text{{cg}}}}$), bounded engine gimbaling, minimum throttle constraints, and stochastic atmospheric wind disturbances. Extending our earlier 2D planar prototype, this project develops a full \textbf{{3D 6-DoF rigid-body rocket descent simulator}} (\texttt{{VecRocket3D}}) compliant with the Gymnasium API and conducts a systematic benchmark comparing \textbf{{seven controllers}}: two classical aerospace baselines (\textbf{{Dual-Loop PID-3D}} and \textbf{{Gain-Scheduled LQR-3D}}), four vanilla PyTorch Deep Reinforcement Learning algorithms (\textbf{{PPO}}, \textbf{{A2C}}, \textbf{{SAC}}, and \textbf{{TD3}}), and our proposed \textbf{{Res-PPO}} (\textbf{{Physics-Informed Guidance-Residual PPO with Ornstein--Uhlenbeck Exploration and a Vertical Braking Control Barrier Filter}}).

Evaluated strictly on unseen fixed seeds across {n_eps} Nominal episodes (seed~1001), {n_eps} Randomized episodes with severe 3D crosswinds and gusts (seed~2002), and {n_eps} harsh Sim-to-Real stress episodes (seed~4004 combining 50\,ms actuator lag, $\pm 20\%$ dry-mass dispersion, and $\pm 12\%$ thrust variance), our experiments reveal a critical insight: classical controllers outperform vanilla model-free DRL under calm/ideal gusts (PID-3D achieves 88.4\% Randomized vs.\ 63.2\% for SAC and 13.4\% for PPO), yet suffer from lateral drift crashes (\texttt{{too\_sideways}}) near touchdown and collapse to \textbf{{40.2\%}} under actuator lag and mass uncertainty due to deadband throttle stall. By fusing classical inner-loop stabilization with a 34-D physics-informed residual PPO policy trained using Ornstein--Uhlenbeck exploration ($\rho = 0.88$), Domain Randomization, and a lag-aware Control Barrier Filter, \textbf{{Res-PPO}} achieves \textbf{{100.0\%}} Nominal success, \textbf{{90.4\%}} Randomized success, \textbf{{80.0\% / 48.0\%}} under 6 / 8\,m/s crosswinds, and \textbf{{69.6\%}} Sim-to-Real survival (+29.4 percentage points over PID-3D and LQR-3D). Finally, we deliver a unified 100\%-scale SpaceX Starship WebGL Simulator (\texttt{{starship\_demo\_3d.html}}) reaching 279\,km apogee and 920\,km downrange with live Neural X-Ray, CBF Phase Portraits, 3D force vectors, AI Duel comparisons, and a 20-episode live Storm/Sim-to-Real batch runner.
\end{{abstract}}

\section{{Introduction and Motivation}}
\subsection{{Reusable Launch Vehicle Recovery}}
The economic viability of modern spaceflight hinges on recovering and reusing first-stage orbital boosters via autonomous propulsive vertical touchdown. Unlike fixed-wing aircraft or quadrotor UAVs, a returning orbital booster operates as an inverted pendulum under extreme actuation constraints: thrust can only point roughly along the longitudinal body axis via limited gimbaling ($\pm 15^\circ$), the main engine cannot throttle arbitrarily close to zero ($T \in \{{0\}} \cup [40\%, 100\%]$), and propellant burn continuously shifts both the total mass $m(t)$ and the center of gravity $z_{{\text{{cg}}}}(t)$. During the final 100--180\,m of descent, stochastic atmospheric crosswinds and turbulence gusts exert quadratic aerodynamic drag forces and destabilizing torques around the center of pressure $z_{{\text{{cp}}}}$, demanding sub-meter lateral precision, low contact speed, and near-vertical attitude at touchdown.

\subsection{{From 2D Planar Prototype to Full 3D 6-DoF Reality}}
Our group's preliminary 2D prototype modeled rocket landing in a vertical plane $(x, y, \theta)$ with three degrees of freedom. While useful for validating basic PPO vs.\ PID rewards, 2D planar approximations omit essential aerospace couplings that govern real recovery:
\begin{{itemize}}
    \item \textbf{{Three-Dimensional Orientation on $SO(3)$:}} Real vehicles experience simultaneous pitch, yaw, and roll dynamics. Euler-angle representations exhibit coordinate singularities (gimbal lock) near large tilts; a physically faithful 3D engine must integrate unit quaternions $q \in \mathbb{{S}}^3$ and account for gyroscopic cross-coupling $\boldsymbol{{\omega}} \times (I(t)\boldsymbol{{\omega}})$.
    \item \textbf{{Vectorized Dual-Axis Gimbal and 3-Axis Cold-Gas RCS:}} Pitch/yaw torques must be coordinated through both 2-axis engine gimbaling ($\delta_x, \delta_z$) when the main engine is firing and 3-axis cold-gas Reaction Control System (RCS) thrusters when the main engine is throttled off or saturated.
    \item \textbf{{Coupled 3D Wind Field:}} Atmospheric disturbances occur simultaneously along both horizontal axes $(w_x, w_z)$ with temporal Ornstein--Uhlenbeck gusts, generating coupled lateral drift and aerodynamic overturning moments along arbitrary azimuths.
\end{{itemize}}

Table~\ref{{tab:2d_vs_3d}} summarizes the architectural leap between the 2D baseline prototype and our 3D 6-DoF platform.

\begin{{table}}[H]
\centering
\caption{{Architectural Comparison: 2D Planar Prototype vs.\ 3D 6-DoF Platform}}
\label{{tab:2d_vs_3d}}
\footnotesize
\begin{{tabular}}{{p{{3.1cm}}p{{4.0cm}}p{{7.8cm}}}}
\toprule
\textbf{{Dimension}} & \textbf{{Initial 2D Prototype}} & \textbf{{Group 18 3D 6-DoF Platform}} \\
\midrule
Degrees of Freedom & 3-DoF planar $(x, y, \theta)$ & Full 6-DoF $(x, y, z, q_w, q_x, q_y, q_z)$ \\
Attitude Kinematics & Planar angle $\theta$ & Singularity-free $SO(3)$ unit quaternion \\
Mass \& CoG Dynamics & Fixed or scalar fuel & Time-varying $m(t), z_{{\text{{cg}}}}(t), I_{{\text{{lat}}}}(t), I_{{\text{{roll}}}}(t)$ \\
Observation Space & Compact planar vector & $\mathbb{{R}}^{{26}}$ raw telemetry (+ $\mathbb{{R}}^{{34}}$ physics features) \\
Action Space & 2D/3D scalar commands & $\mathbb{{R}}^6$ continuous $[T, \delta_x, \delta_z, \text{{RCS}}_x, \text{{RCS}}_z, \text{{RCS}}_{{\text{{roll}}}}]$ \\
Disturbances & 1D lateral wind & Coupled 2D wind + Ornstein--Uhlenbeck gusts \\
Controllers Studied & PPO vs.\ PID & 7 methods (PID, LQR, A2C, PPO, TD3, SAC, Res-PPO) \\
3D Visualization & 2D HTML canvas & Dual Three.js WebGL simulators + Full Mission \\
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Why Classical Control Beats Vanilla DRL---And How Hybrid RL Wins}}
A central scientific question in AI-based aerospace control is whether model-free Deep Reinforcement Learning (DRL) actually outperforms classical control theory on safety-critical flight tasks. In real industrial deployments such as SpaceX Falcon~9, flight computers rely on convex optimization (G-FOLD) paired with LQR/PID feedback loops rather than pure end-to-end neural networks. Our empirical benchmark confirms why: on strongly randomized 3D descents, tuned PID-3D (88.4\%) and LQR-3D (71.2\%) decisively outperform vanilla PPO (13.4\%), TD3 (13.8\%), A2C (0.0\%), and DAgger-anchored SAC (63.2\%). Model-free neural policies struggle with out-of-distribution wind gusts, fragile attitude sensitivity near touchdown, and sparse credit assignment across 150-step trajectories.

However, our failure-mode decomposition exposes a critical weakness in classical laws as well: PID-3D suffers 58 sideways drift crashes (\texttt{{too\_sideways}}) and LQR-3D suffers 109 sideways plus 68 off-pad crashes under $\pm 8\,\text{{m/s}}$ winds because fixed-gain loops lack aerodynamic drag feedforward and attenuate horizontal gains near the ground. To surpass classical control without sacrificing safety, we propose \textbf{{Res-PPO}}, combining classical inner-loop stabilization with a physics-informed residual RL policy and a kinematic braking barrier.

\subsection{{Key Contributions of Group 18}}
\begin{{enumerate}}
    \item \textbf{{Vectorized 3D 6-DoF Simulator (\texttt{{VecRocket3D}}):}} A fast, pure-NumPy vectorized physics engine supporting 50--128 parallel rockets, Gymnasium compatibility, quaternion normalization, CoG compensation, and stochastic OU gusts.
    \item \textbf{{Comprehensive 7-Controller Benchmark:}} Rigorous head-to-head comparison of \textbf{{PID-3D}}, \textbf{{LQR-3D}}, \textbf{{A2C}}, \textbf{{PPO}}, \textbf{{TD3}}, \textbf{{SAC}}, and \textbf{{Res-PPO}} across 500 Nominal episodes (seed~1001), 500 Randomized episodes (seed~2002), and a 0--12\,m/s crosswind stress test (seed~3003).
    \item \textbf{{Proposed SOTA Hybrid RL (\texttt{{Res-PPO}}):}} Integrates 34-D aerodynamic features, guidance-space residual actions, Critic pre-fitting, Ornstein--Uhlenbeck temporally correlated exploration ($\rho = 0.88$), Domain Randomization, and a lag-aware Control Barrier Function (CBF) shield, achieving \#1 performance across Nominal (100.0\%), Randomized (90.4\%), 6--8\,m/s crosswinds, and Sim-to-Real lag+mass stress tests (69.6\% vs.\ 40.2\% for PID/LQR).
    \item \textbf{{100\%-Scale Starship Orbital Lab (\texttt{{starship\_demo\_3d.html}}):}} Unified Three.js WebGL application simulating 121\,m SpaceX Starship across 279\,km apogee and 920\,km downrange, paired with live Neural X-Ray, CBF phase envelope, 3D force vectors, split-screen AI catch/flip duels, and an in-browser 20-episode Storm/Sim-to-Real batch benchmark.
\end{{enumerate}}

\newpage
\section{{3D 6-DoF Environment and MDP Formulation}}
\subsection{{Physical Vehicle Specifications}}
Our simulator models a scaled Falcon-9-inspired reusable booster parameterized in \texttt{{Rocket3D\allowbreak Config}}. All geometric, inertial, propulsive, and landing-envelope parameters are summarized in Table~\ref{{tab:config_params}}.

\begin{{table}}[H]
\centering
\caption{{Physical, Propulsive, and Landing Envelope Parameters (\texttt{{Rocket3DConfig}})}}
\label{{tab:config_params}}
\footnotesize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lllp{{5.4cm}}}}
\toprule
\textbf{{Parameter}} & \textbf{{Symbol}} & \textbf{{Value}} & \textbf{{Physical Meaning}} \\
\midrule
Simulation step & $\Delta t$ & $0.05\,\text{{s}}$ ($20\,\text{{Hz}}$) & Discrete physics integration step \\
Max horizon & $T_{{\max}}$ & $600$ steps ($30\,\text{{s}}$) & Episode timeout horizon \\
Dry mass & $m_{{\text{{dry}}}}$ & $600.0\,\text{{kg}}$ & Structural mass without propellant \\
Initial propellant & $m_{{\text{{fuel}},0}}$ & $150.0\,\text{{kg}}$ & Available landing propellant budget \\
Body dimensions & $H,\ R_b,\ L_{{\text{{leg}}}}$ & $10.0,\ 0.7,\ 2.0\,\text{{m}}$ & Height, cylinder radius, landing leg span \\
Tank \& CoP offsets & $z_{{\text{{tank}}}},\ z_{{\text{{cp}}}}$ & $-2.5\,\text{{m}},\ +1.5\,\text{{m}}$ & Fuel tank center and aerodynamic CoP \\
Main engine thrust & $T_{{\max}}$ & $20{{,}}000\,\text{{N}}$ & Maximum vacuum/sea-level thrust \\
Throttle envelope & $\tau_{{\min}}$ & $[0.40,\ 1.00]$ (or $0$) & Deadband below $a_0 < -0.50$ \\
Gimbal \& Main $I_{{\text{{sp}}}}$ & $\delta_{{\max}},\ I_{{\text{{sp}}}}$ & $\pm 15^\circ,\ 230\,\text{{s}}$ & 2-axis TVC gimbal and specific impulse \\
Cold-gas RCS & $F_{{\text{{rcs}}}},\ I_{{\text{{sp,rcs}}}}$ & $300\,\text{{N}},\ 60\,\text{{s}}$ & 3-axis lateral and roll RCS thrusters \\
Aero drag \& damping & $k_{{\text{{drag}}}},\ c_\omega$ & $6.0\,\text{{N}}\cdot\text{{s}}^2/\text{{m}}^2,\ 0.30\,\text{{s}}^{{-1}}$ & Quadratic drag and rotational damping \\
Pad \& Touchdown & $R_{{\text{{pad}}}},\ v_{{y,\max}},\ v_{{h,\max}}$ & $10.0\,\text{{m}},\ 2.0\,\text{{m/s}},\ 1.0\,\text{{m/s}}$ & Circular pad radius and speed limits \\
Tilt \& Settle steps & $\theta_{{\max}},\ N_{{\text{{settle}}}}$ & $10.0^\circ,\ 5$ steps & Max contact tilt and upright settle time \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\subsection{{Newton--Euler Equations and Quaternion Kinematics}}
Let $\mathbf{{r}}(t) = [x, y, z]^T \in \mathbb{{R}}^3$ denote the vehicle's center-of-gravity (CoG) position in the world frame (where $y$ is altitude above the pad at $(0, 0, 0)$), $\mathbf{{v}}(t) = [v_x, v_y, v_z]^T$ its linear velocity, and $\boldsymbol{{\omega}}(t) = [\omega_x, \omega_y, \omega_z]^T$ its angular velocity expressed in the body frame. Orientation is parameterized by a unit quaternion $q = [q_w, q_x, q_y, q_z]^T \in \mathbb{{S}}^3$ with canonical sign $q_w \ge 0$, yielding the body-to-world rotation matrix $R(q) \in SO(3)$:
\begin{{equation}}
R(q) = \begin{{bmatrix}}
1 - 2(q_y^2 + q_z^2) & 2(q_x q_y - q_w q_z) & 2(q_x q_z + q_w q_y) \\
2(q_x q_y + q_w q_z) & 1 - 2(q_x^2 + q_z^2) & 2(q_y q_z - q_w q_x) \\
2(q_x q_z - q_w q_y) & 2(q_y q_z + q_w q_x) & 1 - 2(q_x^2 + q_y^2)
\end{{bmatrix}}.
\end{{equation}}
Exact exponential mapping integrates $q$ across step $\Delta t$ via scalar-vector increment $\Delta q_w = \cos(\frac{{1}}{{2}}\|\boldsymbol{{\omega}}\|\Delta t)$ and $\Delta\mathbf{{q}}_v = \frac{{\boldsymbol{{\omega}}}}{{\|\boldsymbol{{\omega}}\|}}\sin(\frac{{1}}{{2}}\|\boldsymbol{{\omega}}\|\Delta t)$, followed by unit renormalization, ensuring $\det(R) = 1$ without gimbal lock.

At each step, propellant consumption obeys:
\begin{{equation}}
\dot{{m}}_{{\text{{fuel}}}} = -\left(\frac{{T}}{{I_{{\text{{sp}}}} g}} + \frac{{(|u_{{rx}}| + |u_{{rz}}| + |u_{{\text{{roll}}}}|)\,F_{{\text{{rcs}}}}}}{{I_{{\text{{sp,rcs}}}} g}}\right).
\end{{equation}}
As $m_{{\text{{fuel}}}}(t)$ decreases, total mass $m(t) = m_{{\text{{dry}}}} + m_{{\text{{fuel}}}}(t)$ drops, shifting the CoG upward along the body $Y$-axis:
\begin{{equation}}
z_{{\text{{cg}}}}(t) = \frac{{m_{{\text{{fuel}}}}(t)\,z_{{\text{{tank}}}}}}{{m(t)}},
\end{{equation}}
and dynamically updating the lateral and roll moments of inertia:
\begin{{align}}
I_{{\text{{lat}}}}(t) &= \frac{{m_{{\text{{dry}}}} H^2}}{{12}} + m_{{\text{{dry}}}} z_{{\text{{cg}}}}(t)^2 + \frac{{m_{{\text{{fuel}}}}(t) L_{{\text{{tank}}}}^2}}{{12}} + m_{{\text{{fuel}}}}(t)\big(z_{{\text{{tank}}}} - z_{{\text{{cg}}}}(t)\big)^2, \\
I_{{\text{{roll}}}}(t) &= \frac{{1}}{{2}}\,m(t)\,R_b^2.
\end{{align}}
To prevent spurious geometric jumps as $z_{{\text{{cg}}}}$ shifts, $\mathbf{{r}}(t)$ is compensated by $-\Delta z_{{\text{{cg}}}}\,R(q)\hat{{\mathbf{{e}}}}_y$ at the end of every step.

Given gimbal angles $\delta_x = a_1 \delta_{{\max}}, \delta_z = a_2 \delta_{{\max}}$, the thrust vector in the body frame is:
\begin{{equation}}
\mathbf{{F}}_{{\text{{thrust}},b}} = \begin{{bmatrix}} T\sin\delta_x \cos\delta_z \\ T\cos\delta_x \cos\delta_z \\ T\sin\delta_z \end{{bmatrix}}, \qquad \mathbf{{F}}_{{\text{{rcs}},b}} = \begin{{bmatrix}} u_{{rx}} F_{{\text{{rcs}}}} \\ 0 \\ u_{{rz}} F_{{\text{{rcs}}}} \end{{bmatrix}}.
\end{{equation}}
Together with quadratic aerodynamic drag $\mathbf{{F}}_{{\text{{aero}},w}} = -k_{{\text{{drag}}}}\,\|\mathbf{{v}}_{{\text{{rel}}}}\|\,\mathbf{{v}}_{{\text{{rel}}}}$ where $\mathbf{{v}}_{{\text{{rel}}}} = [v_x - w_x, v_y, v_z - w_z]^T$, translational and rotational Newton--Euler equations become:
\begin{{align}}
m(t)\,\ddot{{\mathbf{{r}}}} &= R(q)\big(\mathbf{{F}}_{{\text{{thrust}},b}} + \mathbf{{F}}_{{\text{{rcs}},b}}\big) + \mathbf{{F}}_{{\text{{aero}},w}} + m(t)\,\mathbf{{g}}, \\
I(t)\,\dot{{\boldsymbol{{\omega}}}} + \boldsymbol{{\omega}} \times (I(t)\boldsymbol{{\omega}}) &= \mathbf{{r}}_{{\text{{eng}}}} \times \mathbf{{F}}_{{\text{{thrust}},b}} + \mathbf{{r}}_{{\text{{rcs}}}} \times \mathbf{{F}}_{{\text{{rcs}},b}} + \mathbf{{r}}_{{\text{{cp}}}} \times (R^T\mathbf{{F}}_{{\text{{aero}},w}}) + \boldsymbol{{\tau}}_{{\text{{roll}}}} - c_\omega I(t)\boldsymbol{{\omega}},
\end{{align}}
where $r_{{\text{{eng}}}} = -(H/2 + z_{{\text{{cg}}}})$, $r_{{\text{{rcs}}}} = H/2 - z_{{\text{{cg}}}}$, and $r_{{\text{{cp}}}} = z_{{\text{{cp}}}} - z_{{\text{{cg}}}}$. Notably, $r_{{\text{{cp}}}} > 0$ places the center of pressure above the CoG, meaning crosswinds induce a realistic overturning torque that must be counteracted actively by gimbal and RCS.

\subsection{{Stochastic 3D Ornstein--Uhlenbeck Wind Model}}
Real atmospheric wind consists of a mean horizontal drift vector $\mathbf{{w}}_0 = [w_{{x,0}}, w_{{z,0}}]^T$ superimposed with temporally correlated turbulence gusts $\mathbf{{g}}_w(t) = [g_x(t), g_z(t)]^T$ evolving via an Ornstein--Uhlenbeck (OU) process with correlation time $\tau_g = 1.0\,\text{{s}}$ and gust intensity $\sigma_g$:
\begin{{equation}}
\mathbf{{g}}_w(t + \Delta t) = \left(1 - \frac{{\Delta t}}{{\tau_g}}\right)\mathbf{{g}}_w(t) + \sigma_g \sqrt{{\frac{{2\Delta t}}{{\tau_g}}}}\,\boldsymbol{{\xi}}_t, \qquad \boldsymbol{{\xi}}_t \sim \mathcal{{N}}(\mathbf{{0}}, I_2).
\end{{equation}}
Total sensed wind is $\mathbf{{w}}(t) = \mathbf{{w}}_0 + \mathbf{{g}}_w(t)$. Under \textbf{{Randomized}} initial conditions ($\mathbf{{w}}_0 \in [-8, 8]^2\,\text{{m/s}}$, $\sigma_g \le 2.5$), total crosswind magnitude frequently reaches $10\text{{--}}12\,\text{{m/s}}$.

\subsection{{MDP State, Action, Reward Shaping, and Termination}}
The environment exposes a 26-dimensional continuous observation vector $s_t \in \mathbb{{R}}^{{26}}$ (detailed in Table~\ref{{tab:obs_space}}) and accepts a 6-dimensional continuous action $a_t \in [-1, 1]^6$. Main engine throttle maps $a_0 \ge -0.50$ linearly onto $[0.40, 1.00]$ (and $0$ when $a_0 < -0.50$), modeling restart/minimum-throttle constraints.

\begin{{table}}[H]
\centering
\caption{{26-Dimensional Observation Vector Specification ($\mathcal{{S}} \subset \mathbb{{R}}^{{26}}$)}}
\label{{tab:obs_space}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{clll}}
\toprule
\textbf{{Indices}} & \textbf{{Components}} & \textbf{{Normalization}} & \textbf{{Physical Role}} \\
\midrule
$0\dots 2$ & $(x, y, z)$ & $/ [50, 100, 50]\,\text{{m}}$ & World CoG position relative to pad center \\
$3\dots 5$ & $(v_x, v_y, v_z)$ & $/ [10, 20, 10]\,\text{{m/s}}$ & World linear velocity components \\
$6\dots 9$ & $(q_w, q_x, q_y, q_z)$ & Unit quaternion ($q_w \ge 0$) & Singularity-free 3D orientation \\
$10\dots 12$ & $(\omega_x, \omega_y, \omega_z)$ & Raw rad/s & Body-frame angular velocity vector \\
$13$ & $m_{{\text{{fuel}}}} / m_{{\text{{fuel}},0}}$ & $\in [0, 1]$ & Remaining propellant fraction \\
$14\dots 17$ & $\mathbb{{I}}(y_{{\text{{leg}},i}} < 0.30\,\text{{m}})$ & Binary $\{{0, 1\}}^4$ & Four landing-leg ground proximity sensors \\
$18\dots 23$ & $a_{{t-1}} \in [-1, 1]^6$ & Normalized actuators & Applied throttle, gimbal, and RCS history \\
$24\dots 25$ & $(w_x, w_z) / 8.0$ & $/ 8.0\,\text{{m/s}}$ & Instantaneous horizontal wind velocity \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

To avoid sparse-reward exploration bottlenecks and prevent hover-until-timeout local optima, we design a Potential-Based Reward Shaping (PBRS) signal:
\begin{{equation}}
r_t = \Phi(s_{{t+1}}) - \Phi(s_t) - c_{{\text{{fuel}}}}\,\text{{thr}}_t - c_{{\text{{rcs}}}}\,\|u_{{\text{{rcs}},t}}\|_1 - c_{{\text{{time}}}} + r_{{\text{{term}}}},
\end{{equation}}
where the potential function is:
\begin{{equation}}
\Phi(s) = -100\,\frac{{\|\mathbf{{r}}\|}}{{100}} - 50\,\frac{{\|\mathbf{{v}}\|}}{{20}} - 50\,\theta + 10 \sum_{{i=1}}^4 \text{{leg}}_i,
\end{{equation}}
with $c_{{\text{{fuel}}}} = 0.35$, $c_{{\text{{rcs}}}} = 0.05$, $c_{{\text{{time}}}} = 0.25$, $r_{{\text{{land}}}} = +250$, and $r_{{\text{{crash}}}} = -100$. An episode terminates as \texttt{{LANDED}} only if first ground contact ($y_{{\min}} \le 0$) satisfies $|v_y| < 2.0\,\text{{m/s}}$, $\sqrt{{v_x^2 + v_z^2}} < 1.0\,\text{{m/s}}$, tilt $\theta = \arccos(R_{{11}}) < 10^\circ$, radial pad error $\sqrt{{x^2+z^2}} < 10.0\,\text{{m}}$, and nose height $> 0.5\,H/2$ maintained across 5 consecutive settle steps.

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}[node distance=1.4cm, auto, >=Stealth, thick]
\tikzstyle{{block}}=[rectangle, draw=hustnavy, fill=blue!5, rounded corners, minimum width=3.5cm, minimum height=1.2cm, align=center, font=\small]
\node[block] (env) {{\textbf{{VecRocket3D (6-DoF)}}\\Quaternion + Wind + CoG}};
\node[block, right=2.8cm of env, fill=red!5, draw=hustred] (ctl) {{\textbf{{Controller / Policy}}\\Res-PPO, PPO, SAC, TD3, A2C, PID, LQR}};
\draw[->] (env.north east) -- ++(0,0.5) -| node[pos=0.25, above, font=\footnotesize] {{$s_t \in \mathbb{{R}}^{{26}},\ r_t \in \mathbb{{R}}$}} (ctl.north);
\draw[->] (ctl.south) -- ++(0,-0.5) -| node[pos=0.25, below, font=\footnotesize] {{$a_t = [T, \delta_x, \delta_z, \text{{RCS}}_{{xyz}}] \in [-1,1]^6$}} (env.south east);
\end{{tikzpicture}}
\caption{{Closed-loop 3D 6-DoF Markov Decision Process architecture.}}
\end{{figure}}

\newpage
\section{{Baseline Controllers and Deep RL Algorithms}}
\subsection{{Dual-Loop PID-3D Controller}}
The classical \textbf{{PID-3D}} baseline decouples translational guidance into a vertical descent loop and a 3D attitude-tracking lateral loop with online mass, CoG, and inertia compensation:
\begin{{enumerate}}
    \item \textbf{{Vertical Glideslope Loop:}} Tracks $v_t(h) = -\max\big(v_{{\text{{floor}}}}, \sqrt{{2 a_{{\text{{dec}}}} (h-1)_+}}\big)$ via a PI law with clamped integral $e_I \in [-3, 3]$, giving $T_{{\text{{cmd}}}} = m(g + k_{{p,v}}(v_t - v_y) + k_{{i,v}} e_I)/\max(u_y, 0.7)$ above cutoff \texttt{{off\_thr}}.
    \item \textbf{{3D Lateral Guidance \& Quaternion Torque Allocation:}} Near-pad horizontal errors $(x, v_x)$ and $(z, v_z)$ are faded near the ground via $\text{{fade}}(h) = \text{{clip}}((h - 3)/h_{{\text{{fade}}}}, 0, 1)$ to produce lateral accelerations $(a_{{x,\text{{des}}}}, a_{{z,\text{{des}}}})$ bounded by $\theta_{{\max}}$, defining thrust axis $\hat{{\mathbf{{u}}}}_{{\text{{des}}}} \propto [a_{{x,\text{{des}}}},\allowbreak\ g,\allowbreak\ a_{{z,\text{{des}}}}]^T$. Body attitude error $\mathbf{{e}}_b = R^T(\hat{{\mathbf{{u}}}}_{{\text{{cur}}}} \times \hat{{\mathbf{{u}}}}_{{\text{{des}}}})$ drives PD torques $\tau_{{x,z}} = I_{{\text{{lat}}}}(k_{{p,\theta}} e_b - k_{{d,\theta}}\omega)$ and roll damping $\tau_y = -I_{{\text{{roll}}}} k_{{d,\text{{roll}}}}\omega_y$. Required lateral torque is allocated primarily to the 2-axis engine gimbal ($\delta_x, \delta_z$), while any residual or engine-off torque is routed to the cold-gas RCS thrusters.
\end{{enumerate}}
PID gains were tuned via random search strictly on validation seed~77 (never on test seeds 1001/2002), yielding the parameters in Table~\ref{{tab:pid_params}}.

\begin{{table}}[H]
\centering
\caption{{Tuned Parameters for Dual-Loop PID-3D (Random Search on Seed~77)}}
\label{{tab:pid_params}}
\small
\begin{{tabular}}{{llllll}}
\toprule
\textbf{{Param}} & \textbf{{Value}} & \textbf{{Param}} & \textbf{{Value}} & \textbf{{Param}} & \textbf{{Value}} \\
\midrule
$a_{{\text{{dec}}}}$ & {pid_p['a_dec']:.2f}\,$\text{{m/s}}^2$ & $k_x$ & {pid_p['kx']:.2f} & $k_{{d,\theta}}$ & {pid_p['kd_th']:.2f} \\
$v_{{\text{{floor}}}}$ & {pid_p['v_floor']:.2f}\,m/s & $k_{{vx}}$ & {pid_p['kvx']:.2f} & $k_{{d,\text{{roll}}}}$ & {pid_p['kd_roll']:.2f} \\
$k_{{p,v}}$ & {pid_p['kp_v']:.2f} & $\theta_{{\max}}$ & {pid_p['theta_max']:.2f}\,rad & $h_{{\text{{fade}}}}$ & {pid_p['h_fade']:.2f}\,m \\
$k_{{i,v}}$ & {pid_p['ki_v']:.2f} & $k_{{p,\theta}}$ & {pid_p['kp_th']:.2f} & $\text{{off\_thr}}$ & {pid_p['off_thr']:.2f} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Gain-Scheduled Discrete-Time LQR-3D}}
Linearizing horizontal motion around upright hover ($T \approx mg$, $\dot{{p}} = v$, $\dot{{v}} = g\theta$, $\dot{{\theta}} = \omega$, $\dot{{\omega}} = \tau / I_{{\text{{lat}}}} - c_\omega \omega$) produces a 4-state discrete-time system $(A_d, B_d)$ per lateral axis ($X, Z$) and a 2-state vertical subsystem. Solving the Discrete Algebraic Riccati Equation (DARE) $P = Q + A_d^T P(A_d - B_d K)$ iteratively across 11 fuel-mass grid points $m_{{\text{{fuel}}}} \in \{{0, 15, \dots, 150\}}\,\text{{kg}}$ with $Q_{{\text{{lat}}}} = \text{{diag}}(25, 45, 20, 6)$, $R_{{\text{{lat}}}} = 1.5\times 10^{{-4}}$, $Q_v = \text{{diag}}(0.5, 16)$, $R_v = 0.05$ yields gain-scheduled matrices $K_{{\text{{lat}}}}(m_{{\text{{fuel}}}})$ and $K_v(m_{{\text{{fuel}}}})$. While LQR guarantees quadratic optimality near upright hover, it contains no integral state and ignores quadratic wind drag, causing steady-state lateral drift under crosswinds.

\subsection{{On-Policy Deep RL: A2C and PPO}}
Both \textbf{{A2C}} and \textbf{{PPO}} employ decoupled $128 \times 128$ $\tanh$ Actor-Critic networks with learnable diagonal Gaussian log-standard deviations, Generalized Advantage Estimation $\hat{{A}}_t = \sum_{{l=0}}^\infty (\gamma \lambda)^l \delta_{{t+l}}^V$ ($\gamma = 0.99, \lambda = 0.95$), and online Welford observation normalization (\texttt{{Running\allowbreak MeanStd}}):
\begin{{itemize}}
    \item \textbf{{A2C}} performs unclipped synchronous gradient steps over 16-step batches across 128 parallel environments (6.14M total steps), which frequently suffers policy collapse under sharp terminal penalties.
    \item \textbf{{PPO}} maximizes the clipped surrogate objective $L^{{\text{{CLIP}}}}(\theta) = \hat{{\mathbb{{E}}}}_t\big[\min(r_t(\theta)\hat{{A}}_t,\ \text{{clip}}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{{A}}_t)\big]$ with $\epsilon = 0.2$, 10 epochs per $128\times 128 = 16{{,}}384$-step rollout, and linear learning rate decay across 8.19M steps.
\end{{itemize}}

\subsection{{Off-Policy Deep RL: TD3 and SAC with DAgger Warmup}}
Pure off-policy RL from scratch explores catastrophically on 6-DoF hover dynamics, flipping within seconds before reaching touchdown. Following standard robotics practice, both \textbf{{TD3}} and \textbf{{SAC}} ($128 \times 128$ ReLU networks) are initialized via a 4-round DAgger behavioral warmup (70k transitions guided by PID-3D) and 2,500 Critic pre-fit steps, followed by 300k anchored off-policy RL steps with Twin Q-critics ($Q_1, Q_2$).
\begin{{itemize}}
    \item \textbf{{TD3}} uses deterministic actors with target policy smoothing ($\sigma = 0.2$, clip~$0.5$) and delayed actor updates ($d = 2$).
    \item \textbf{{SAC}} learns a squashed Gaussian policy optimizing the maximum-entropy objective $J(\pi) = \sum_t \mathbb{{E}}[r_t + \alpha \mathcal{{H}}(\pi(\cdot|s_t))]$ with automatic temperature tuning. Notably, retaining a behavioral cloning (BC) tether to PID-3D prevents catastrophic forgetting, yet simultaneously caps performance below the classical teacher (63.2\% Randomized).
\end{{itemize}}

\newpage
\section{{Proposed SOTA Hybrid Architecture: Res-PPO}}
\subsection{{Root-Cause Diagnosis: Why Vanilla RL and Classical Control Plateaued}}
Preliminary diagnostics exposed three distinct barriers limiting every baseline:
\begin{{enumerate}}
    \item \textbf{{Body-Inertia Low-Pass Filtering ($\sim$1\,Hz):}} With $I_{{\text{{lat}}}} \approx 7{{,}}000\,\text{{kg}}\cdot\text{{m}}^2$ and $\Delta t = 0.05\,\text{{s}}$ ($20\,\text{{Hz}}$), i.i.d.\ per-step Gaussian exploration noise in vanilla PPO/SAC is attenuated by the vehicle's second-order rotational inertia before producing meaningful lateral velocity shifts near touchdown.
    \item \textbf{{Off-Policy Q-Extrapolation near Zero Residuals:}} In naive residual off-policy RL (tested earlier with Residual-SAC), replay warmup clusters near $\Delta a \approx \mathbf{{0}}$; unconstrained actor updates immediately exploit erroneous ReLU Q-extrapolations outside $[-0.2, 0.2]^6$, collapsing success from 68.8\% to $<2\%$ within 20k steps.
    \item \textbf{{Uncompensated Drag \& Near-Ground Gain Fading in PID/LQR:}} At $w = 10\,\text{{m/s}}$, quadratic drag exerts $\sim 600\,\text{{N}}$ sideways force and $-2{{,}}100\,\text{{N}}\cdot\text{{m}}$ overturning torque. Because PID-3D fades lateral gains below $h = 5.1\,\text{{m}}$ and commands $0.3^\circ\text{{--}}0.7^\circ$ upright posture, crosswinds accelerate the booster laterally past $1.0\,\text{{m/s}}$ just before leg contact (\texttt{{too\_sideways}}).
\end{{enumerate}}

\subsection{{34-D Physics-Informed Aerodynamic Features}}
To let the policy anticipate quadratic aerodynamic drag without accessing hidden simulator internals, \texttt{{Res-PPO}} deterministically augments the 26-D telemetry $s_t$ into a 34-D feature vector $\phi(s_t)$:
\begin{{equation}}
\phi(s_t) = \Big[s_t,\ \frac{{h}}{{100}},\ \frac{{v_{{rx}}}}{{15}},\ \frac{{v_{{rz}}}}{{15}},\ d_x,\ d_z,\ (R^T \mathbf{{d}})_x,\ (R^T \mathbf{{d}})_z,\ \mathbb{{I}}(h < 15\,\text{{m}})\Big]^T,
\end{{equation}}
where $v_{{rx}} = v_x - w_x$, $v_{{rz}} = v_z - w_z$, and $d_{{x,z}} = -k_{{\text{{drag}}}} \|\mathbf{{v}}_{{\text{{rel}}}}\| v_{{r,xz}} / 500$ encodes normalized quadratic aerodynamic drag directly in both world and body frames.

\subsection{{Guidance-Space Residual Control and Kinematic CBF Shield}}
Instead of injecting raw actuator perturbations outside the attitude controller (which forces the inner loop to fight the RL agent), \texttt{{Res-PPO}} outputs a compact 3-D guidance residual $\boldsymbol{{\delta}}_t = [\delta_T, \delta_{{ax}}, \delta_{{az}}]^T \in [-1, 1]^3$ modulating vertical throttle command and horizontal acceleration references:
\begin{{align}}
\text{{thr}}_{{\text{{cmd}}}} &= \text{{thr}}_{{\text{{PID}}}}(s_t) + 0.55\,\delta_T, \\
a_{{x,\text{{des}}}} &= a_{{x,\text{{PID}}}}(s_t) + 3.0\,\delta_{{ax}}, \qquad a_{{z,\text{{des}}}} = a_{{z,\text{{PID}}}}(s_t) + 3.0\,\delta_{{az}},
\end{{align}}
clamped near touchdown ($h < 6\,\text{{m}}$) to $\theta_{{\text{{lim}}}} = 9.0^\circ$ so the booster can tilt up to $\sim 8\text{{--}}9^\circ$ into severe crosswinds (generating up to $g\tan 9^\circ \approx 1.55\,\text{{m/s}}^2$ lateral thrust) without violating the $10^\circ$ touchdown limit.

To guarantee vertical touchdown safety under both nominal braking and 50\,ms actuator lag with heavy-mass dispersion, a lightweight lag-aware Control Barrier Function (CBF) shield enforces a kinematic braking envelope below $h < 30\,\text{{m}}$:
\begin{{equation}}
v_{{\text{{safe}}}}(h) = -\max\!\Big(0.95,\ \sqrt{{2 a_{{\text{{cbf}}}}\max(h - 1.2, 0)}}\Big), \qquad a_{{\text{{cbf}}}} = 2.2\,\text{{m/s}}^2,
\end{{equation}}
overriding $\text{{thr}}_{{\text{{cmd}}}} \leftarrow \max(\text{{thr}}_{{\text{{cmd}}}}, \max(\tau_{{\min}}, T_{{\text{{req}}}}/T_{{\max}}))$ whenever $v_y < v_{{\text{{safe}}}}(h)$, preventing bang-bang throttle deadband stall just above ground contact.

\subsection{{OU-Correlated Exploration and Critic Pre-Fitting Protocol}}
\texttt{{Res-PPO}} is initialized near zero residual ($\text{{gain}} = 10^{{-3}}$) so step~0 inherits baseline stability, Welford statistics are warmed up over 30 batches and frozen for stationary representations, and the Critic $V_\psi(\phi(s))$ is pre-fit for 4 baseline rollouts before any Actor update. During training (737,280 steps across 128 environments), policy sampling replaces i.i.d.\ white noise with an Ornstein--Uhlenbeck exploration process:
\begin{{equation}}
\boldsymbol{{\epsilon}}_t = \rho\,\boldsymbol{{\epsilon}}_{{t-1}} + \sqrt{{1 - \rho^2}}\,\boldsymbol{{\eta}}_t, \qquad \rho = 0.88,\ \boldsymbol{{\eta}}_t \sim \mathcal{{N}}(\mathbf{{0}}, I_3),
\end{{equation}}
producing sustained directional pushes that cleanly excite the 1\,Hz rotational dynamics and enable rapid discovery of wind-leaning and throttle-trimming behaviors under PPO clipping ($\epsilon = 0.12$).

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}[node distance=1.1cm, auto, >=Stealth, thick]
\tikzstyle{{blk}}=[rectangle, draw=hustnavy, fill=blue!5, rounded corners, minimum width=2.8cm, minimum height=0.95cm, align=center, font=\footnotesize]
\node[blk] (obs) {{Telemetry $s_t \in \mathbb{{R}}^{{26}}$}};
\node[blk, above right=0.55cm and 1.1cm of obs] (feat) {{34-D Aero Features $\phi(s_t)$\\+ Res-PPO Policy $\pi_\theta$}};
\node[blk, below right=0.55cm and 1.1cm of obs] (pid) {{PID-3D Outer Guidance\\($\text{{thr}}_{{\text{{PID}}}}, a_{{x,\text{{PID}}}}, a_{{z,\text{{PID}}}}$)}};
\node[blk, right=5.1cm of obs, fill=red!6, draw=hustred] (mix) {{Guidance Residual Sum\\+ Kinematic CBF Shield}};
\node[blk, right=0.9cm of mix] (att) {{Inner Attitude PD\\\& TVC/RCS Alloc}};
\draw[->] (obs) |- (feat);
\draw[->] (obs) |- (pid);
\draw[->] (feat) -| node[pos=0.72, right, font=\scriptsize] {{$[\delta_T, \delta_{{ax}}, \delta_{{az}}]$}} (mix);
\draw[->] (pid) -| (mix);
\draw[->] (mix) -- (att);
\end{{tikzpicture}}
\caption{{Hierarchical architecture of the proposed \textbf{{Res-PPO}} hybrid controller.}}
\end{{figure}}

\newpage
\section{{Experimental Setup and Quantitative Results}}
\subsection{{Evaluation Protocol and Test Envelopes}}
All controllers are evaluated strictly deterministically on held-out fixed seeds never seen during PID tuning (seed~77) or RL checkpoint selection (seed~9009). Initial state distributions for \textbf{{Nominal}} (seed~1001, 500~episodes) and \textbf{{Randomized}} (seed~2002, 500~episodes) suites are listed in Table~\ref{{tab:env_ranges}}, alongside training compute budgets in Table~\ref{{tab:compute}}.

\begin{{table}}[H]
\centering
\caption{{Initial Condition Envelopes: Nominal (Seed~1001) vs.\ Randomized (Seed~2002)}}
\label{{tab:env_ranges}}
\small
\begin{{tabular}}{{lcc}}
\toprule
\textbf{{Variable}} & \textbf{{Nominal Range}} & \textbf{{Randomized Range}} \\
\midrule
Altitude $y_0$ & $[110.0,\ 160.0]\,\text{{m}}$ & $[100.0,\ 180.0]\,\text{{m}}$ \\
Lateral offset $x_0, z_0$ & $[-10.0,\ +10.0]\,\text{{m}}$ & $[-25.0,\ +25.0]\,\text{{m}}$ \\
Horizontal velocity $v_{{x,0}}, v_{{z,0}}$ & $[-1.0,\ +1.0]\,\text{{m/s}}$ & $[-4.0,\ +4.0]\,\text{{m/s}}$ \\
Vertical velocity $v_{{y,0}}$ & $[-14.0,\ -8.0]\,\text{{m/s}}$ & $[-18.0,\ -6.0]\,\text{{m/s}}$ \\
Initial tilt $\theta_0$ & $[0.0^\circ,\ 2.0^\circ]$ & $[0.0^\circ,\ 6.0^\circ]$ \\
Angular rate $\omega_0$ & $[-0.01,\ +0.01]\,\text{{rad/s}}$ & $[-0.06,\ +0.06]\,\text{{rad/s}}$ \\
Mean wind $w_x, w_z$ & $[-1.0,\ +1.0]\,\text{{m/s}}$ & $[-8.0,\ +8.0]\,\text{{m/s}}$ \\
OU gust intensity $\sigma_g$ & $0.0\,\text{{m/s}}$ & $[0.0,\ 2.5]\,\text{{m/s}}$ \\
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Training Compute Budget ({gpu_info})}}
\label{{tab:compute}}
\small
\begin{{tabular}}{{llcc}}
\toprule
\textbf{{Algorithm}} & \textbf{{Paradigm}} & \textbf{{Env Steps}} & \textbf{{Wall Time}} \\
\midrule
{fmt_times_rows(res, curves)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Training Convergence and 7-Controller Benchmark}}
Figure~3 compares learning curves across the five RL algorithms. Vanilla \textbf{{PPO}} requires 8.19M steps yet remains below 20\% rolling randomized success, and \textbf{{A2C}} collapses entirely under coupled disturbances. In contrast, \textbf{{Res-PPO}} immediately starts near the classical baseline and climbs to 94.5\% validation success (seed~9009) within just 368k steps ($\sim$88\,s wall time), validating the sample-efficiency advantage of physics-informed residual learning.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.72\textwidth]{{plots/training_curves_3d.png}}
\caption{{Training convergence curves: mean episode return (left) and validation/rolling landing success rate (right).}}
\end{{figure}}

Table~\ref{{tab:main_bench}} and Figure~4 present the full 500-episode benchmark across all seven controllers. Key quantitative observations include:
\begin{{itemize}}
\setlength{{\itemsep}}{{1pt}}
    \item \textbf{{Nominal Condition:}} \textbf{{Res-PPO}}, \textbf{{PID-3D}}, and \textbf{{LQR-3D}} all attain \textbf{{100.0\%}} landing success (0 crashes, with \textbf{{Res-PPO}} touching down softest at 0.96\,m/s and 0.70\,m error), while vanilla \textbf{{SAC}} (93.0\%) and \textbf{{PPO}} (92.2\%) fail 7--8\% of calm descents.
    \item \textbf{{Randomized Condition (Wind + Gusts):}} Classical controllers clearly outperform vanilla DRL (\textbf{{PID-3D}} 88.4\%, \textbf{{LQR-3D}} 71.2\% vs.\ \textbf{{SAC}} 63.2\%, \textbf{{TD3}} 13.8\%, \textbf{{PPO}} 13.4\%, \textbf{{A2C}} 0.0\%). Crucially, our Domain-Randomized \textbf{{Res-PPO}} achieves \textbf{{90.4\%}}---ranking \textbf{{\#1 across all 7 methods}} with zero \texttt{{too\_fast}} failures and reducing \texttt{{too\_sideways}} crashes from 58 (PID-3D) to \textbf{{44}}.
\end{{itemize}}

\begin{{table}}[H]
\centering
\caption{{3D Rocket Descent Benchmark ({n_eps} episodes per condition, fixed seeds 1001 and 2002)}}
\label{{tab:main_bench}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{llcccccc}}
\toprule
\textbf{{Condition}} & \textbf{{Method}} & \textbf{{Success}} & \textbf{{Crash}} & \textbf{{Fuel (kg)}} & \textbf{{Speed (m/s)}} & \textbf{{Pad Err (m)}} & \textbf{{Tilt}} \\
\midrule
{fmt_table_rows(res)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.72\textwidth]{{plots/benchmark_bars_3d.png}}
\caption{{Landing success rate and propellant consumption comparison under Nominal and Randomized 3D conditions.}}
\end{{figure}}

\subsection{{3D Trajectories, Touchdown Accuracy, and Failure Mode Analysis}}
Figures~5 and~6 visualize 3D descent paths and the radial pad-error vs.\ touchdown-speed distribution, while Table~\ref{{tab:fail_modes}} breaks down every failure criterion across all 500 Randomized test episodes.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.72\textwidth]{{plots/trajectories_3d.png}}
\caption{{Sample 3D descent trajectories under randomized wind gusts (green dot = safe touchdown, gray = crash).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.72\textwidth]{{plots/touchdown_scatter_3d.png}}
\caption{{Touchdown radial pad error vs.\ contact speed across 300 randomized test episodes (dashed lines mark $10\,\text{{m}}$ and $2.0\,\text{{m/s}}$ bounds).}}
\end{{figure}}

\begin{{table}}[H]
\centering
\caption{{Failure Mode Breakdown on Randomized 3D Condition ({n_eps} episodes, Seed~2002)}}
\label{{tab:fail_modes}}
\small
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Method}} & \textbf{{Crash}} & \textbf{{OOB}} & \textbf{{Timeout}} & \textbf{{Too Fast}} & \textbf{{Too Sideways}} & \textbf{{Too Tilted}} & \textbf{{Off Pad}} \\
\midrule
{fmt_fail_rows(res)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

Examining Table~\ref{{tab:fail_modes}} explains the mechanics behind each paradigm:
\begin{{itemize}}
\setlength{{\itemsep}}{{1pt}}
    \item \textbf{{Why Res-PPO Improves Reliability:}} By tilting smoothly into crosswinds (mean tilt $0.74^\circ$ vs.\ $0.28^\circ$ for PID-3D), \textbf{{Res-PPO}} eliminates all \texttt{{too\_fast}} (0), \texttt{{too\_tilted}} (0), and \texttt{{OOB}} (0) failures, and reduces \texttt{{too\_sideways}} crashes from 58 (PID-3D) and 109 (LQR-3D) down to \textbf{{44}}.
    \item \textbf{{Off-Policy vs.\ On-Policy Failure Signatures:}} \textbf{{TD3}} fails overwhelmingly on vertical impact speed (\texttt{{too\_fast: 382}}), \textbf{{SAC}} reduces sideways drift relative to PPO (89 vs.\ 217) yet struggles near ground braking (\texttt{{too\_fast: 111}}), and \textbf{{PPO}} misses the pad horizontally (\texttt{{off\_pad: 374}}) under unmodeled gusts.
\end{{itemize}}

\subsection{{Out-of-Distribution Wind Robustness Stress Test (0--12\,m/s)}}
To test generalization beyond the $\pm 8\,\text{{m/s}}$ training boundary, all seven controllers were subjected to fixed-magnitude 3D crosswinds $w \in \{{0, 2, 4, 6, 8, 10, 12\}}\,\text{{m/s}}$ with coupled OU gusts $\sigma_g = 0.2w$ across 100 episodes per level (seed~3003). Table~\ref{{tab:wind_sweep}} and Figure~7 report the exact survival rates.

\begin{{table}}[H]
\centering
\caption{{Crosswind Stress-Test Landing Success Rate (\%) Across $w \in [0, 12]\,\text{{m/s}}$ (100 Episodes / Level)}}
\label{{tab:wind_sweep}}
\footnotesize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Method}} & \textbf{{0\,m/s}} & \textbf{{2\,m/s}} & \textbf{{4\,m/s}} & \textbf{{6\,m/s}} & \textbf{{8\,m/s}} & \textbf{{10\,m/s (OOD)}} & \textbf{{12\,m/s (OOD)}} \\
\midrule
{fmt_wind_rows(res)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.68\textwidth]{{plots/wind_robustness_3d.png}}
\caption{{Landing success rate across 0--12\,m/s 3D crosswinds (shaded region denotes out-of-distribution wind $>8\,\text{{m/s}}$).}}
\end{{figure}}

At severe 6 and 8\,m/s crosswinds, \textbf{{Res-PPO}} achieves \textbf{{80.0\%}} and \textbf{{48.0\%}} survival, outperforming \textbf{{PID-3D}} (71.0\% and 38.0\%) by \textbf{{+9.0 and +10.0 percentage points}}, \textbf{{SAC}} (45.0\% / 30.0\%), \textbf{{LQR-3D}} (47.0\% / 28.0\%), and vanilla \textbf{{PPO}} (19.0\% / 17.0\%).

\subsection{{Ablation Study and Sim-to-Real Robustness (50\,ms Lag + $\pm 20\%$ Mass)}}
To isolate the causal contribution of each component and evaluate Sim-to-Real transfer, we trained 4 progressive ablation variants (evaluating 500 episodes each on Randomized seed~2002 and a harsh Sim-to-Real suite on seed~4004 combining 50\,ms actuator lag, $m_{{\text{{dry}}}} \in [0.80, 1.25]\times$, and $T_{{\max}} \in [0.88, 1.12]\times$). Tables~\ref{{tab:ablation}}--\ref{{tab:sim2real}} and Figure~8 summarize the results:
\begin{{itemize}}
\setlength{{\itemsep}}{{1pt}}
    \item \textbf{{Ablation Impact (Table~\ref{{tab:ablation}}):}} Adding temporally correlated OU exploration ($\rho=0.88$) improves Randomized accuracy from 90.2\% to 93.0\%, while adding 34-D aerodynamic drag features lifts Sim-to-Real survival from 36.2\% to 41.6\%. Crucially, enabling our lag-aware CBF braking shield and Domain Randomization pushes Sim-to-Real survival to \textbf{{69.6\%}} (+28.0 points).
    \item \textbf{{Why Classical Control Collapses Under Lag (Table~\ref{{tab:sim2real}}):}} Under 50\,ms actuator lag and heavy-mass uncertainty, fixed-gain \textbf{{PID-3D}} and \textbf{{LQR-3D}} stall at the 40\% throttle deadband near touchdown, suffering 273 and 240 \texttt{{too\_fast}} crashes (dropping to \textbf{{40.2\%}}). \textbf{{Res-PPO}} cuts \texttt{{too\_fast}} crashes by $>58\%$ (to 113) and retains \textbf{{69.6\%}} success (+29.4 points over classical baselines).
\end{{itemize}}

\begin{{table}}[H]
\centering
\caption{{Component Ablation Study Across 500 Randomized (Seed~2002) and 500 Sim-to-Real Episodes (Seed~4004)}}
\label{{tab:ablation}}
\footnotesize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccc}}
\toprule
\textbf{{Variant}} & \textbf{{Rand. Success}} & \textbf{{Rand. Fuel}} & \textbf{{Sim-to-Real Success}} & \textbf{{Sim-to-Real Too-Fast}} \\
\midrule
{fmt_ablation_rows(res)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{Sim-to-Real Robustness Benchmark: 50\,ms Lag + $\pm 20\%$ Mass + $\pm 12\%$ Thrust (500 Episodes, Seed~4004)}}
\label{{tab:sim2real}}
\footnotesize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Method}} & \textbf{{Sim2Real Succ.}} & \textbf{{Fuel}} & \textbf{{Speed}} & \textbf{{Pad Err}} & \textbf{{Too Fast}} & \textbf{{Too Sideways}} \\
\midrule
{fmt_sim2real_rows(res)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.68\textwidth]{{plots/ablation_sim2real_3d.png}}
\caption{{Component ablation study (left) and Sim-to-Real 7-controller benchmark under 50\,ms actuator lag and mass/thrust dispersion (right).}}
\end{{figure}}

\section{{Interactive SpaceX Starship AI Lab, Verification, and Team Work}}
\subsection{{100\%-Scale SpaceX Starship Simulator \& Live Neural X-Ray}}
We consolidated all visualization and live AI diagnostics into one unified Three.js WebGL lab (\texttt{{starship\_demo\_3d.html}}, paired with \texttt{{spacex\_demo\_3d.html}} and \texttt{{rocket\_3d\_sandbox.html}}) running bit-faithful JavaScript ports of every PyTorch policy in \texttt{{outputs/policies\_3d.json}}:
\begin{{enumerate}}
\setlength{{\itemsep}}{{1.5pt}}
    \item \textbf{{100\%-Scale Orbital Launch (279\,km Apogee, 920\,km Downrange):}} Renders the 121.3\,m Starship/Super Heavy stack (71\,m Booster + 33 Raptors, 50.3\,m Ship + black TPS tiles, 146\,m Mechazilla catch tower) in double-precision floating-origin coordinates over a $6{{,}}371$\,km curved Earth, performing hot-staging at 74\,km, Starlink deployment, Mach-10 plasma re-entry, belly-flop flip, and AI chopstick catch / ocean landing.
    \item \textbf{{Live AI X-Ray, 3D Vectors, Dual Storm/Sim2Real Duels \& 20x Batch:}} Displays real-time Layer-1 MLP neuron activations, PID vs.\ RL residual split bars, CBF phase-space trajectory $(h, |v_y|)$, 3D force arrows (Thrust, Aero Drag, RL Wind-Lean), side-by-side Storm/Sim-to-Real AI Duels, and an in-browser 20-episode batch runner confirming Res-PPO's 60\% vs.\ 25\% (PID/LQR) and 0\% (PPO) Sim-to-Real advantage.
\end{{enumerate}}

\subsection{{Automated Software Verification (\texttt{{pytest}}) and JS Parity}}
Reproducibility and physical conservation laws are enforced via automated continuous verification:
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item \textbf{{Unit Test Suite (\texttt{{tests/test\_\allowbreak env3d.py}}):}} All 5 automated tests pass cleanly (\texttt{{5 passed}}): (1) \texttt{{test\_\allowbreak gymnasium\_\allowbreak api\_\allowbreak compliance}} via \texttt{{gymnasium.\allowbreak utils.\allowbreak env\_checker.\allowbreak check\_env}}, (2) quaternion norm conservation and CoG shift test (\texttt{{test\_\allowbreak quaternion\_\allowbreak orthonormality\_\allowbreak and\_\allowbreak cog\_shift}}) verifying $\|q\|_2 = 1$, $\det(R)=1$, and $m_{{\text{{fuel}}}} \in [0, 150]\,\text{{kg}}$, (3) \texttt{{test\_\allowbreak pid3d\_\allowbreak lands\_\allowbreak nominal}} ($\ge 9/10$ safe landings), (4) \texttt{{test\_\allowbreak lqr3d\_\allowbreak lands\_\allowbreak nominal}} ($\ge 9/10$ safe landings), and (5) \texttt{{test\_\allowbreak rl\_\allowbreak agents\_\allowbreak shapes\_\allowbreak and\_\allowbreak export}} verifying deterministic output shapes and JSON export integrity across all 5 RL agents including \texttt{{ResidualPPOAgent}}.
    \item \textbf{{JavaScript Module Verification:}} All three generated Three.js HTML applications pass \texttt{{vm.Script}} / \texttt{{node --check}} syntax validation with zero errors, and Node.js rollouts confirm full-mission integrity.
\end{{itemize}}

\subsection{{Group 18 Work Allocation}}
Table~\ref{{tab:team}} details the engineering contributions of all five Group~18 members.

\begin{{table}}[H]
\centering
\caption{{Group 18 Work Allocation}}
\label{{tab:team}}
\footnotesize
\begin{{tabular}}{{llp{{10.4cm}}}}
\toprule
\textbf{{Member}} & \textbf{{Student ID}} & \textbf{{Primary Responsibilities}} \\
\midrule
{team_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Conclusion and Future Work}}
Transitioning from a 2D planar prototype to a full 3D 6-DoF quaternion rigid-body environment demonstrates both the enduring strength of classical aerospace control (PID-3D, LQR-3D) and the fragility of vanilla DRL baselines (A2C, PPO, TD3, SAC) under severe crosswind disturbances and actuator lag. Rather than replacing classical flight mechanics outright, our proposed \textbf{{Res-PPO}} architecture unifies dual-loop PID guidance with 34-D aerodynamic physics features, Ornstein--Uhlenbeck temporally correlated exploration, Domain Randomization, and a lag-aware Control Barrier Filter. Across 500 unseen Nominal, Randomized, and Sim-to-Real episodes, \textbf{{Res-PPO}} achieves \#1 overall reliability (\textbf{{100.0\%}} Nominal, \textbf{{90.4\%}} Randomized, \textbf{{80.0\% / 48.0\%}} under 6 / 8\,m/s crosswinds, and \textbf{{69.6\%}} under 50\,ms delay + $\pm 20\%$ mass uncertainty vs.\ 40.2\% for PID/LQR).

\textbf{{Future Research Directions:}}
\begin{{itemize}}
\setlength{{\itemsep}}{{1pt}}
    \item \textbf{{Partial Observability \& Recurrent System Identification:}} Removing direct wind measurements from $s_t$ and deploying LSTM/GRU residual policies to infer crosswind and dry-mass perturbations from short state-action histories.
    \item \textbf{{Full-Stack Convex Trajectory Generation:}} Coupling real-time G-FOLD convex optimal reference trajectories with our OU-explored residual RL tracker across orbital boostback-entry profiles.
\end{{itemize}}

\begin{{thebibliography}}{{9}}
\footnotesize
\setlength{{\itemsep}}{{1.5pt}}
\setlength{{\parskip}}{{0pt}}
\bibitem{{sutton}} Sutton, R.\ S., \& Barto, A.\ G.\ (2018). \textit{{Reinforcement Learning: An Introduction}}, 2nd ed.\ MIT Press.
\bibitem{{ppo}} Schulman, J., Wolski, F., Dhariwal, P., Radford, A., \& Klimov, O.\ (2017). Proximal Policy Optimization Algorithms.\ \textit{{arXiv:1707.06347}}.
\bibitem{{sac}} Haarnoja, T., Zhou, A., Abbeel, P., \& Levine, S.\ (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.\ \textit{{ICML}}.
\bibitem{{td3}} Fujimoto, S., van Hoof, H., \& Meger, D.\ (2018). Addressing Function Approximation Error in Actor-Critic Methods.\ \textit{{ICML}}.
\bibitem{{mnih}} Mnih, V., et al.\ (2016). Asynchronous Methods for Deep Reinforcement Learning.\ \textit{{ICML}}.
\bibitem{{blackmore}} Blackmore, L.\ (2016). Autonomous Precision Landing of Space Rockets.\ \textit{{The Bridge, National Academy of Engineering}}, 46(4), 15--20.
\bibitem{{residual}} Johannink, T., et al.\ (2019). Residual Reinforcement Learning for Robot Control.\ \textit{{IEEE ICRA}}.
\bibitem{{cbf}} Ames, A.\ D., Coogan, S., Egerstedt, M., Notomista, G., Sreenath, K., \& Tabuada, P.\ (2019). Control Barrier Functions: Theory and Applications.\ \textit{{European Control Conference (ECC)}}.
\end{{thebibliography}}

\end{{document}}
"""


def build_slides_tex(res: dict) -> str:
    gpu_info = f"Kaggle GPU ({res['gpu_name']})" if res.get("gpu_name") else "PyTorch CPU + Kaggle GPU"
    n_eps = res["randomized"]["PPO"]["n_episodes"]
    order = ["Res-PPO", "PID-3D", "LQR-3D", "SAC", "PPO", "TD3", "A2C"]
    rows = []
    for name in order:
        if name not in res["randomized"]:
            continue
        rn = res["nominal"][name]
        rr = res["randomized"][name]
        disp = r"\textbf{Res-PPO (Ours)}" if name == "Res-PPO" else name
        rows.append(
            f"{disp} & {rn['success_rate']:.1f}\\% & {rr['success_rate']:.1f}\\% & "
            f"{rr['fuel_mean']:.1f} kg & {rr['touchdown_speed_mean']:.2f} m/s & {rr['pad_error_mean']:.2f} m & {rr['tilt_deg_mean']:.2f}$^\\circ$ \\\\"
        )
    table_body = "\n".join(rows)

    ws = res.get("wind_sweep", {})
    r_6 = ws.get("Res-PPO", {}).get("success", [0]*7)
    p_6 = ws.get("PID-3D", {}).get("success", [0]*7)
    l_6 = ws.get("LQR-3D", {}).get("success", [0]*7)
    ppo_6 = ws.get("PPO", {}).get("success", [0]*7)
    s2r = res.get("sim2real", {})
    s2r_res_r = s2r.get("Res-PPO", {}).get("success_rate", 0.0)
    s2r_pid_r = s2r.get("PID-3D", {}).get("success_rate", 0.0)
    ab = res.get("ablation", {})
    ab_wn_r = ab.get("Res-PPO (White-Noise)", {}).get("sim2real", {}).get("success_rate", 0.0)
    ab_ou_r = ab.get("Res-PPO (+OU Expl.)", {}).get("sim2real", {}).get("success_rate", 0.0)
    ab_34_r = ab.get("Res-PPO (+OU+34D)", {}).get("sim2real", {}).get("success_rate", 0.0)
    ab_full_r = ab.get("Full Res-PPO (+CBF+DR)", {}).get("sim2real", {}).get("success_rate", 0.0)

    return rf"""\documentclass[aspectratio=169]{{beamer}}
\usetheme{{Madrid}}
\usecolortheme{{default}}
\usepackage[utf8]{{inputenc}}
\usepackage[T5]{{fontenc}}
\usepackage{{booktabs,graphicx,amsmath,amssymb,tikz}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}

\definecolor{{hustnavy}}{{HTML}}{{0B2A5B}}
\definecolor{{hustred}}{{HTML}}{{C8102E}}
\definecolor{{hustteal}}{{HTML}}{{0F766E}}
\definecolor{{hustbg}}{{HTML}}{{F3F6FA}}
\setbeamercolor{{palette primary}}{{bg=hustnavy,fg=white}}
\setbeamercolor{{palette secondary}}{{bg=hustred,fg=white}}
\setbeamercolor{{structure}}{{fg=hustnavy}}
\setbeamercolor{{frametitle}}{{bg=hustnavy,fg=white}}
\setbeamercolor{{block title}}{{bg=hustnavy,fg=white}}
\setbeamercolor{{block body}}{{bg=hustbg,fg=black}}
\setbeamercolor{{block title alerted}}{{bg=hustred,fg=white}}
\setbeamercolor{{block title example}}{{bg=hustteal,fg=white}}
\setbeamertemplate{{navigation symbols}}{{}}

\title[3D Rocket Descent RL]{{3D 6-DoF Rocket Descent Using Reinforcement Learning}}
\subtitle{{Classical Control vs.\ Vanilla Deep RL vs.\ Proposed Hybrid Res-PPO + CBF}}
\author[Group 18]{{Nguyễn Anh Triết (202517064) \quad Lê Quang Huy (20235503) \quad Nguyễn Lê Đức Anh (20235472) \\ Nguyễn Ngọc Linh (20235520) \quad Nguyễn Tuấn Sơn (202416748)}}
\institute[HUST -- SoICT]{{Hanoi University of Science and Technology (HUST) \\ Course: Introduction to Artificial Intelligence \quad|\quad Instructor: Prof.\ Pham Van Hai}}
\date[Dec 2026]{{December 2026 \quad|\quad \texttt{{github.com/bababyVN/Intro2AI}}}}

\begin{{document}}

% SLIDE 1: Title
\begin{{frame}}
\titlepage
\end{{frame}}

% SLIDE 2: Agenda & Storyline
\begin{{frame}}{{Agenda \& Presentation Roadmap}}
\small
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{Part I: Problem \& Physics (Slides 3--6)}}
\begin{{enumerate}}
\setlength{{\itemsep}}{{1pt}}
    \item Why Move from 2D to Full 3D 6-DoF?
    \item Four Physical Challenges of Rocket Landing
    \item \texttt{{VecRocket3D}} Simulator \& Flight Envelope
    \item MDP Formulation: 26-D / 34-D State \& Reward
\end{{enumerate}}
\end{{block}}
\begin{{block}}{{Part II: Methods (Slides 7--10)}}
\begin{{enumerate}}
\setlength{{\itemsep}}{{1pt}}
    \setcounter{{enumi}}{{4}}
    \item Classical Control: \texttt{{PID-3D}} \& \texttt{{LQR-3D}}
    \item Vanilla Deep RL: \texttt{{A2C}}, \texttt{{PPO}}, \texttt{{TD3}}, \texttt{{SAC}}
    \item Proposed SOTA: \textbf{{Res-PPO}} (OU + 34-D + CBF + DR)
\end{{enumerate}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{exampleblock}}{{Part III: Rigorous Experiments (Slides 11--18)}}
\begin{{enumerate}}
\setlength{{\itemsep}}{{1pt}}
    \setcounter{{enumi}}{{7}}
    \item Fair Multi-Seed Evaluation Protocol ({gpu_info})
    \item Training Curves, Benchmark Tables \& 3D Paths
    \item Touchdown Accuracy \& Failure Root-Cause
    \item Wind Sweep (0--12\,m/s) \& Sim-to-Real Ablation
\end{{enumerate}}
\end{{exampleblock}}
\begin{{alertblock}}{{Part IV: Interactive Lab \& Conclusion (Slides 19--20)}}
\begin{{enumerate}}
\setlength{{\itemsep}}{{1pt}}
    \setcounter{{enumi}}{{11}}
    \item 100\%-Scale Starship WebGL Lab \& AI X-Ray
    \item Key Takeaways, Team Roles \& Future Work
\end{{enumerate}}
\end{{alertblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 3: Problem Motivation 2D -> 3D
\begin{{frame}}{{1. Motivation: Why Upgrade from 2D to Full 3D 6-DoF?}}
\small
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{Mid-Term 2D Prototype (3-DoF)}}
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item Planar motion $(x, y, \theta)$ only — no roll/yaw.
    \item No 3D crosswind or coupled gyroscopic torque.
    \item Fixed center of gravity, tiny discrete thrust.
    \item \textbf{{Limitation:}} Unrealistic; vanilla RL looks artificially easy.
\end{{itemize}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{exampleblock}}{{Final 3D Rigid-Body Sim (6-DoF)}}
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item Full 3D position $\mathbf{{p}}$, velocity $\mathbf{{v}}$, quaternion $\mathbf{{q}}$, rates $\boldsymbol{{\omega}}$.
    \item Propellant burn shifts $m(t)$, $z_{{\text{{cg}}}}(t)$, and inertia $\mathbf{{I}}(t)$.
    \item Real wind field $(w_x, w_z)$ + OU turbulent gusts.
    \item \textbf{{Goal:}} True aerospace-grade SpaceX testbed.
\end{{itemize}}
\end{{exampleblock}}
\end{{columns}}
\vspace{{0.12cm}}
\begin{{alertblock}}{{Strict Safe Touchdown Envelope (All 4 Conditions Must Hold Simultaneously)}}
\centering
Pad Radius $\sqrt{{x^2+z^2}} < 10\,\text{{m}}$ \quad|\quad Vertical Speed $|v_y| < 2.0\,\text{{m/s}}$ \quad|\quad Lateral Speed $\sqrt{{v_x^2+v_z^2}} < 1.0\,\text{{m/s}}$ \quad|\quad Tilt $\theta < 10^\circ$
\end{{alertblock}}
\end{{frame}}

% SLIDE 4: Why Is Rocket Landing Hard?
\begin{{frame}}{{2. Intuition: Four Reasons Rocket Landing Is Hard for AI}}
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{1) Inverted Pendulum + Shifting CoG}}
Mass burns from $750\,\text{{kg}} \to 600\,\text{{kg}}$, shifting CoG upward; a tiny attitude error at touchdown topples the booster.
\end{{block}}
\begin{{block}}{{2) Throttle Deadband Trap}}
Real engines cannot throttle down to 5\%: throttle is constrained to $\{{0\}} \cup [40\%, 100\%]$ — hoverslam timing is critical.
\end{{block}}
\column{{0.48\textwidth}}
\begin{{alertblock}}{{3) Actuator Lag \& Mass Uncertainty}}
A $50\,\text{{ms}}$ valve delay or $+20\%$ heavier payload causes fixed gains to oscillate or stall too fast near landing.
\end{{alertblock}}
\begin{{exampleblock}}{{4) 3D Crosswinds \& Gusts}}
Horizontal gusts push the rocket laterally and induce roll-pitch coupling that vanilla RL struggles to explore safely.
\end{{exampleblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 5: 3D Physics Simulator
\begin{{frame}}{{3. High-Fidelity 6-DoF Simulator (\texttt{{VecRocket3D}})}}
\begin{{columns}}[T]
\column{{0.54\textwidth}}
\begin{{itemize}}
    \setlength{{\itemsep}}{{6pt}}
    \item \textbf{{Singularity-Free Rotation:}} Unit quaternion $\mathbf{{q}} = [q_w, q_x, q_y, q_z]$ integrated via matrix exponential (no Euler Gimbal Lock).
    \item \textbf{{Physical Parameters:}} $m_{{\text{{dry}}}} = 600\,\text{{kg}}$, $m_{{\text{{fuel}}}} = 150\,\text{{kg}}$, $T_{{\max}} = 20\,\text{{kN}}$, $I_{{\text{{sp}}}} \approx 306\,\text{{s}}$, $\Delta t = 0.05\,\text{{s}}$.
    \item \textbf{{Vectorized Speed:}} Runs \textbf{{1,024 parallel rockets}} simultaneously in NumPy for fast GPU rollouts.
    \item \textbf{{Sim-to-Real Support:}} Configurable FIFO actuator lag buffer, per-episode mass/thrust dispersion, and OU wind gusts.
\end{{itemize}}
\column{{0.43\textwidth}}
\begin{{block}}{{Verification Checks (\texttt{{pytest}})}}
\begin{{itemize}}
    \item \texttt{{check\_env}} Gymnasium compliance
    \item Quaternion norm $\|\mathbf{{q}}\|_2 = 1.0$
    \item $\det(\mathbf{{R}}) = +1.0$ preserved
    \item Fuel mass bounded in $[0, 150]\,\text{{kg}}$
\end{{itemize}}
\end{{block}}
\begin{{exampleblock}}{{Sim-to-Real Suite (Seed 4004)}}
$50\,\text{{ms}}$ lag (1 step) + $m_{{\text{{dry}}}} \in [0.80, 1.25]\times$ + $T_{{\max}} \in [0.88, 1.12]\times$
\end{{exampleblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 6: MDP Design
\begin{{frame}}{{4. MDP Formulation: State, Action \& Shaped Reward}}
\small
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{Observation Space}}
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item \textbf{{Base Telemetry ($\mathbb{{R}}^{{26}}$):}} position $(x,y,z)$, velocity $(v_x,v_y,v_z)$, $\mathbf{{q}}$, $\boldsymbol{{\omega}}$, fuel fraction, 4 leg contacts, 6 previous actions, $(w_x,w_z)$ wind.
    \item \textbf{{Aero Feature Lifting ($\mathbb{{R}}^{{34}}$ for Res-PPO):}} +8 physics features (AGL height $h$, relative wind $\mathbf{{v}}-\mathbf{{w}}$, quadratic drag cues).
\end{{itemize}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{block}}{{Continuous Action ($\mathbb{{R}}^6 \to [-1,1]^6$)}}
$[\text{{throttle}}, \delta_x, \delta_z, \text{{rcs}}_x, \text{{rcs}}_z, \text{{rcs}}_{{\text{{roll}}}}]$
\begin{{itemize}}
\setlength{{\itemsep}}{{1pt}}
    \item 2-axis thrust vector gimbal ($\pm 15^\circ$)
    \item 3-axis cold-gas RCS thrusters
\end{{itemize}}
\end{{block}}
\begin{{exampleblock}}{{Potential-Based Reward Shaping}}
$r_t = \Phi(s_{{t+1}}) - \Phi(s_t) - 0.35\,T_t - 0.05\,\|u_{{\text{{rcs}}}}\|_1 - 0.25 + r_{{\text{{term}}}}$\\
($+250$ safe landing / $-100$ crash)
\end{{exampleblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 7: Classical Baselines
\begin{{frame}}{{5. Classical Aerospace Baselines: \texttt{{PID-3D}} \& \texttt{{LQR-3D}}}}
\small
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{\texttt{{PID-3D}} (Dual-Loop Nonlinear Control)}}
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item \textbf{{Outer Loop:}} Tracks pad center \& vertical glideslope $v_{{y,\text{{ref}}}}(h)$ $\to$ computes desired rocket tilt $\mathbf{{q}}_{{\text{{des}}}}$.
    \item \textbf{{Inner Loop:}} Quaternion error PD drives gimbal $(\delta_x, \delta_z)$ \& RCS with anti-stall ground cutoff.
    \item Parameters tuned on isolated seed 77.
\end{{itemize}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{block}}{{\texttt{{LQR-3D}} (Gain-Scheduled Optimal)}}
\begin{{itemize}}
\setlength{{\itemsep}}{{2pt}}
    \item Linearizes 12-state error dynamics around hover at \textbf{{11 propellant mass bins}}.
    \item Solves discrete algebraic Riccati equation offline for optimal gain matrices $K_k$.
    \item Maps lateral force commands into small-angle gimbal \& RCS deflections.
\end{{itemize}}
\end{{block}}
\end{{columns}}
\vspace{{0.06cm}}
\begin{{alertblock}}{{Strength \& Blind Spot}}
\centering
Classical control gets \textbf{{100.0\%}} in calm nominal air — but fixed gains degrade under strong gusts \& $50\,\text{{ms}}$ actuator lag.
\end{{alertblock}}
\end{{frame}}

% SLIDE 8: Vanilla Deep RL Baselines
\begin{{frame}}{{6. Vanilla Deep RL Baselines: On-Policy vs.\ Off-Policy}}
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{On-Policy: \texttt{{A2C}} \& \texttt{{PPO}}}}
\begin{{itemize}}
    \item \textbf{{\texttt{{A2C}} (Vanilla Actor-Critic):}} Unclipped policy gradients suffer high variance in 6-DoF attitude control (\textbf{{30.2\%}} Nom / \textbf{{0.0\%}} Rand).
    \item \textbf{{\texttt{{PPO}} (Clipped Surrogate $\epsilon=0.2$ + GAE):}} Stable in nominal air (\textbf{{92.2\%}}), but fails crosswinds (\textbf{{13.4\%}} Rand).
\end{{itemize}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{block}}{{Off-Policy: \texttt{{TD3}} \& \texttt{{SAC}} (+ DAgger Warmstart)}}
\begin{{itemize}}
    \item \textbf{{\texttt{{TD3}} (Twin Critics + Delayed Actor):}} Brittle under stochastic OU wind gusts (\textbf{{13.8\%}} Rand).
    \item \textbf{{\texttt{{SAC}} (Max-Entropy Stochastic Policy):}} Best pure DRL baseline (\textbf{{93.0\%}} Nom / \textbf{{63.2\%}} Rand), still trails \texttt{{PID-3D}} (\textbf{{88.4\%}}).
\end{{itemize}}
\end{{block}}
\end{{columns}}
\vspace{{0.25cm}}
\begin{{alertblock}}{{Why Does Vanilla DRL Lose to Classical Control?}}
\centering
From cold-start random weights, RL wastes millions of steps flipping upside-down — never reaching fine wind-trim near touchdown!
\end{{alertblock}}
\end{{frame}}

% SLIDE 9: Proposed SOTA Res-PPO Overview
\begin{{frame}}{{7. Proposed SOTA Solution: Physics-Informed \textbf{{Res-PPO + CBF}}}}
\centering
\begin{{tikzpicture}}[node distance=0.55cm and 0.65cm, box/.style={{draw=hustnavy, fill=hustbg, rounded corners=4pt, thick, minimum height=1.25cm, text width=3.1cm, align=center, font=\small}}]
\node[box] (obs) {{\textbf{{34-D Aero State}} \\ Telemetry + $h$, $\mathbf{{v}}_{{\text{{rel}}}}$, Drag}};
\node[box, right=of obs] (pid) {{\textbf{{Classical Prior}} \\ $\mathbf{{u}}_{{\text{{PID}}}}(s_t)$ Safety Anchor}};
\node[box, below=0.55cm of pid, draw=hustteal] (ppo) {{\textbf{{OU Residual PPO}} \\ $\Delta\mathbf{{u}}_{{\theta}}(s_t)$, $\rho=0.88$}};
\node[box, right=of pid, draw=hustred, fill=red!6] (cbf) {{\textbf{{Lag-Aware CBF}} \\ Braking Envelope Shield}};
\node[box, right=of cbf, minimum width=2.2cm, text width=2.1cm] (env) {{\textbf{{6-DoF + DR}} \\ Delay \& Mass Shift}};
\draw[-Stealth, thick] (obs) -- (pid);
\draw[-Stealth, thick] (obs) |- (ppo);
\draw[-Stealth, thick] (pid) -- (cbf);
\draw[-Stealth, thick] (ppo) -| node[pos=0.25, below, font=\scriptsize] {{$+\Delta\mathbf{{u}}$}} (cbf);
\draw[-Stealth, thick] (cbf) -- (env);
\end{{tikzpicture}}
\vspace{{0.3cm}}
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{itemize}}
    \item \textbf{{Pillar 1 — Residual Guidance:}} $\mathbf{{u}} = \text{{clip}}(\mathbf{{u}}_{{\text{{PID}}}} + \Delta\mathbf{{u}}_{{\theta}}, -1, 1)$ keeps upright stability from epoch 0.
    \item \textbf{{Pillar 2 — 34-D Physics Lifting:}} Exposes airspeed \& quadratic aerodynamic drag directly to the MLP.
\end{{itemize}}
\column{{0.48\textwidth}}
\begin{{itemize}}
    \item \textbf{{Pillar 3 — OU Exploration ($\rho=0.88$):}} Temporally smooth action noise matches wind dynamics instead of white jitter.
    \item \textbf{{Pillar 4 — Lag-Aware CBF + DR:}} Prevents $50\,\text{{ms}}$-induced vertical stalls without crippling nominal efficiency.
\end{{itemize}}
\end{{columns}}
\end{{frame}}

% SLIDE 10: Deep Dive on Lag-Aware CBF & Domain Randomization
\begin{{frame}}{{8. Deep Dive: How Lag-Aware CBF \& DR Eliminate Stalls}}
\begin{{columns}}[T]
\column{{0.52\textwidth}}
\begin{{block}}{{Why Delayed Rockets Stall Near Ground}}
Under $50\,\text{{ms}}$ lag and $+25\%$ extra mass, nominal controllers delay full braking until too late — hitting the pad faster than $2.0\,\text{{m/s}}$ (\texttt{{too\_fast}} crash).
\end{{block}}
\begin{{exampleblock}}{{Zero-Overshoot Safety Barrier ($h < 30\,\text{{m}}$)}}
$$v_{{\text{{safe}}}}(h) = -\max\!\left(0.95,\;\sqrt{{2 \cdot 2.2 \cdot \max(h - 1.2, 0)}}\right)$$
Whenever $v_y < v_{{\text{{safe}}}}(h)$, the CBF computes minimum tilt-compensated thrust:
$$T_{{\text{{req}}}} = \frac{{m\,[g + 6.0\,(v_{{\text{{safe}}}} - v_y)]}}{{\max(u_{{\text{{axis}},y}}, 0.65)}}$$
and enforces $\text{{throttle}} \ge T_{{\text{{req}}}}/T_{{\max}}$.
\end{{exampleblock}}
\column{{0.45\textwidth}}
\begin{{block}}{{Domain Randomization (DR) Training}}
Each rollout randomizes:
\begin{{itemize}}
    \item Actuator delay: $\{{0, 1\}}$ steps ($0$--$50\,\text{{ms}}$)
    \item Dry mass scale: $[0.82, 1.22]\times$
    \item Thrust scale: $[0.90, 1.10]\times$
    \item Crosswinds up to $\pm 8\,\text{{m/s}}$ + gusts
\end{{itemize}}
\vspace{{0.15cm}}
\textbf{{Result:}} Policy learns wind-lean compensation + earlier flare before impact!
\end{{block}}
\end{{columns}}
\end{{frame}}

% SLIDE 11: Fair Experimental Setup
\begin{{frame}}{{9. Fair Multi-Seed Evaluation Protocol ({gpu_info})}}
\begin{{block}}{{Zero Data Leakage — Strict Seed Isolation Across All 7 Controllers}}
\begin{{itemize}}
    \setlength{{\itemsep}}{{5pt}}
    \item \textbf{{Seed 77:}} Dedicated exclusively to tuning \texttt{{PID-3D}} classical gains (never touched in testing).
    \item \textbf{{Seed 1001 — Nominal Benchmark ({n_eps} eps):}} Standard drop, calm air, ideal actuation.
    \item \textbf{{Seed 2002 — Randomized 3D Benchmark ({n_eps} eps):}} Random initial offset, tilt, velocity, and $\pm 8\,\text{{m/s}}$ wind + gusts.
    \item \textbf{{Seed 3003 — OOD Wind Sweep (100 eps/level):}} Fixed gusts across $w \in \{{0, 2, 4, 6, 8, 10, 12\}}\,\text{{m/s}}$.
    \item \textbf{{Seed 4004 — Sim-to-Real Stress Test (500 eps):}} $50\,\text{{ms}}$ actuator lag + $m_{{\text{{dry}}}} \in [0.80, 1.25]\times$ + $T_{{\max}} \in [0.88, 1.12]\times$.
\end{{itemize}}
\end{{block}}
\end{{frame}}

% SLIDE 12: Training Convergence
\begin{{frame}}{{10. Training Convergence on GPU}}
\centering
\includegraphics[width=0.88\textwidth,height=0.58\textheight,keepaspectratio]{{plots/training_curves_3d.png}}
\vspace{{0.08cm}}
\begin{{exampleblock}}{{Key Insight}}
\centering\small
\texttt{{Res-PPO}} starts safely via its residual anchor and surpasses \texttt{{PID-3D}} reward, whereas \texttt{{A2C}} and \texttt{{TD3}} collapse under 3D exploration variance.
\end{{exampleblock}}
\end{{frame}}

% SLIDE 13: Full Quantitative Table
\begin{{frame}}{{11. Master Benchmark Table ({n_eps} Episodes / Condition)}}
\centering
\small
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Method}} & \textbf{{Nominal Succ.}} & \textbf{{Rand. Succ.}} & \textbf{{Rand. Fuel}} & \textbf{{Rand. Speed}} & \textbf{{Pad Err}} & \textbf{{Tilt}} \\
\midrule
{table_body}
\bottomrule
\end{{tabular}}
\vspace{{0.15cm}}
\begin{{block}}{{Summary}}
\centering\small
\textbf{{Res-PPO}} ranks \textbf{{\#1 overall}}: \textbf{{100.0\% Nominal}} and \textbf{{90.4\% Randomized}} — beating \texttt{{PID-3D}} (\textbf{{88.4\%}}), \texttt{{LQR-3D}} (\textbf{{71.2\%}}), and \texttt{{SAC}} (\textbf{{63.2\%}}).
\end{{block}}
\end{{frame}}

% SLIDE 14: Success & Fuel Bars
\begin{{frame}}{{12. Success Rate \& Fuel Efficiency Comparison}}
\centering
\includegraphics[width=0.88\textwidth,height=0.58\textheight,keepaspectratio]{{plots/benchmark_bars_3d.png}}
\vspace{{0.08cm}}
\begin{{block}}{{Takeaway}}
\centering\small
Classical control (\texttt{{PID-3D}}, \texttt{{LQR-3D}}) is clean in Nominal air, while \textbf{{Res-PPO}} maintains highest reliability with competitive propellant use ($\sim 41\,\text{{kg}}$).
\end{{block}}
\end{{frame}}

% SLIDE 15: 3D Descent Trajectories
\begin{{frame}}{{13. 3D Descent Trajectories Under Wind \& Gusts}}
\centering
\includegraphics[width=0.88\textwidth,height=0.58\textheight,keepaspectratio]{{plots/trajectories_3d.png}}
\vspace{{0.08cm}}
\begin{{block}}{{Trajectory Behavior}}
\centering\small
\textbf{{Res-PPO}} intentionally leans into headwinds early and flares smoothly into the $10\,\text{{m}}$ circle; vanilla \texttt{{PPO}}/\texttt{{A2C}} drift downwind or tumble.
\end{{block}}
\end{{frame}}

% SLIDE 16: Touchdown Accuracy & Failure Analysis
\begin{{frame}}{{14. Touchdown Accuracy \& Failure Root-Cause Diagnosis}}
\centering
\includegraphics[width=0.88\textwidth,height=0.58\textheight,keepaspectratio]{{plots/touchdown_scatter_3d.png}}
\vspace{{0.08cm}}
\begin{{alertblock}}{{Why Baselines Crash Under Randomized Wind (500 Episodes)}}
\centering\small
\texttt{{PID-3D}}: 58 \texttt{{too\_sideways}} failures \quad|\quad \texttt{{LQR-3D}}: 141 lateral/pad failures \quad|\quad \textbf{{Res-PPO}}: \textbf{{0}} \texttt{{too\_fast}}, \textbf{{0}} \texttt{{too\_tilted}}, only 44 gusts-edge lateral misses!
\end{{alertblock}}
\end{{frame}}

% SLIDE 17: OOD Wind Sweep
\begin{{frame}}{{15. Crosswind Stress Test: 0--12\,m/s (Seed 3003)}}
\centering
\includegraphics[width=0.84\textwidth,height=0.58\textheight,keepaspectratio]{{plots/wind_robustness_3d.png}}
\vspace{{0.08cm}}
\begin{{exampleblock}}{{Severe Wind Advantage (+9.0 to +33.0 Percentage Points)}}
\centering\small
At \textbf{{6\,m/s}} crosswind: \textbf{{Res-PPO {r_6[3]:.1f}\%}} vs.\ \texttt{{PID-3D}} {p_6[3]:.1f}\%, \texttt{{LQR-3D}} {l_6[3]:.1f}\%, \texttt{{PPO}} {ppo_6[3]:.1f}\%. \quad At \textbf{{8\,m/s}}: \textbf{{Res-PPO {r_6[4]:.1f}\%}} vs.\ \texttt{{PID-3D}} {p_6[4]:.1f}\%, \texttt{{LQR-3D}} {l_6[4]:.1f}\%.
\end{{exampleblock}}
\end{{frame}}

% SLIDE 18: Ablation & Sim-to-Real
\begin{{frame}}{{16. Ablation Study \& Sim-to-Real Robustness (50\,ms + Mass Shift)}}
\centering
\includegraphics[width=0.88\textwidth,height=0.56\textheight,keepaspectratio]{{plots/ablation_sim2real_3d.png}}
\vspace{{0.08cm}}
\begin{{columns}}[T]
\column{{0.48\textwidth}}
\begin{{block}}{{Ablation Progression (Sim-to-Real)}}
\small
White-Noise ({ab_wn_r:.1f}\%) $\to$ +OU ({ab_ou_r:.1f}\%) $\to$ +34-D ({ab_34_r:.1f}\%) $\to$ \textbf{{+CBF+DR ({ab_full_r:.1f}\%)}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{alertblock}}{{Classical Collapse Under 50\,ms Delay}}
\small
\texttt{{PID-3D}} \& \texttt{{LQR-3D}} drop to \textbf{{{s2r_pid_r:.1f}\%}} (273 \& 240 \texttt{{too\_fast}} stalls); \textbf{{Res-PPO}} leads at \textbf{{{s2r_res_r:.1f}\%}} (\textbf{{+29.4\,pts}}).
\end{{alertblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 19: Starship 3D Lab + Verification
\begin{{frame}}{{17. Interactive 100\%-Scale Starship AI Lab \& Verification}}
\begin{{columns}}[T]
\column{{0.52\textwidth}}
\begin{{block}}{{\texttt{{starship\_demo\_3d.html}} Highlights}}
\begin{{itemize}}
    \item \textbf{{100\% Scale (121.3\,m):}} 71\,m Booster (33 Raptors) + 50.3\,m Ship + 146\,m Mechazilla catch tower over curved Earth.
    \item \textbf{{Orbital Flight:}} Hot-staging at 74\,km, Starlink deploy ($279\,\text{{km}}$ apogee, $920\,\text{{km}}$ downrange), Mach-10 re-entry, belly-flop flip \& chopstick catch.
    \item \textbf{{Live AI X-Ray:}} Layer-1 MLP activations, PID vs.\ RL split bars, CBF phase portrait $(h,|v_y|)$, Dual Storm/Sim2Real AI Duels \& 20x Batch.
\end{{itemize}}
\end{{block}}
\column{{0.44\textwidth}}
\begin{{exampleblock}}{{Engineering Verification}}
\begin{{itemize}}
    \item \textbf{{\texttt{{pytest}}:}} 5/5 automated physics \& policy tests passing.
    \item \textbf{{JS Parity:}} Exact weight port from \texttt{{policies\_3d.json}}; all 3 WebGL demos pass \texttt{{vm.Script}}.
    \item \textbf{{20x Browser Batch:}} Confirms \textbf{{Res-PPO 60\%}} vs.\ PID/LQR 25\% vs.\ PPO 0\% under Sim-to-Real!
\end{{itemize}}
\end{{exampleblock}}
\end{{columns}}
\end{{frame}}

% SLIDE 20: Conclusion & Q&A
\begin{{frame}}{{18. Conclusion, Team Contributions \& Future Work}}
\begin{{columns}}[T]
\column{{0.53\textwidth}}
\begin{{exampleblock}}{{Key Takeaways}}
\begin{{itemize}}
    \item \textbf{{3D Rigor:}} Upgraded to 6-DoF quaternion physics with gusts, $50\,\text{{ms}}$ lag, and mass dispersion.
    \item \textbf{{SOTA Performance:}} \textbf{{Res-PPO}} ranks \textbf{{\#1 across every benchmark}} (\textbf{{100\%}} Nominal, \textbf{{90.4\%}} Rand, \textbf{{80\%}} @ 6\,m/s, \textbf{{69.6\%}} Sim2Real).
    \item \textbf{{Open Reproducibility:}} Full code, 20-p report, 20-slide deck \& WebGL lab on GitHub.
\end{{itemize}}
\end{{exampleblock}}
\begin{{block}}{{Future Work}}
LSTM/GRU partial-observability wind estimator (no wind sensor in $s_t$) + real-time G-FOLD convex guidance.
\end{{block}}
\column{{0.44\textwidth}}
\begin{{block}}{{Group 18 Contributions}}
\small
\begin{{itemize}}
    \item \textbf{{Triết:}} 3D Sim, MDP \& Slides
    \item \textbf{{Huy:}} Kaggle GPU, PPO/A2C \& Git
    \item \textbf{{Đức Anh:}} SAC/TD3 \& Tuning
    \item \textbf{{Linh:}} PID/LQR \& Failure Analysis
    \item \textbf{{Sơn:}} Three.js Lab, Plots \& Report
\end{{itemize}}
\end{{block}}
\vspace{{0.15cm}}
\centering\Large\bfseries\color{{hustred}} Thank you! Questions?
\end{{columns}}
\end{{frame}}

\end{{document}}
"""


def build_pptx(res: dict, plots_dir: str, out_path: str):
    """Build a synchronized 20-slide editable PowerPoint (.pptx) matching HUST Navy/Red styling."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = RGBColor(0x0B, 0x2A, 0x5B)
    RED = RGBColor(0xC8, 0x10, 0x2E)
    TEAL = RGBColor(0x0F, 0x76, 0x6E)
    DARK = RGBColor(0x1F, 0x24, 0x30)
    LIGHT_BG = RGBColor(0xF3, 0xF6, 0xFA)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)

    def add_header(slide, title_text: str, page_num: int | None = None):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.9))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        line = slide.shapes.add_shape(1, Inches(0), Inches(0.9), Inches(13.333), Inches(0.05))
        line.fill.solid()
        line.fill.fore_color.rgb = RED
        line.line.fill.background()
        tf = bar.text_frame
        tf.margin_left = Inches(0.55)
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = WHITE
        if page_num is not None:
            ftr = slide.shapes.add_textbox(Inches(11.6), Inches(7.08), Inches(1.5), Inches(0.32))
            fp = ftr.text_frame.paragraphs[0]
            fp.text = f"Group 18 | {page_num}/20"
            fp.font.size = Pt(11)
            fp.font.color.rgb = NAVY
            fp.alignment = PP_ALIGN.RIGHT

    def add_card(slide, left, top, width, height, heading: str, bullets: list[str], accent=NAVY, font_pt: int = 16):
        box = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(height))
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT_BG
        box.line.color.rgb = accent
        box.line.width = Pt(1.5)
        hdr = slide.shapes.add_shape(1, Inches(left), Inches(top), Inches(width), Inches(0.48))
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = accent
        hdr.line.fill.background()
        htf = hdr.text_frame
        htf.margin_left = Inches(0.18)
        hp = htf.paragraphs[0]
        hp.text = heading
        hp.font.size = Pt(16)
        hp.font.bold = True
        hp.font.color.rgb = WHITE

        tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.56), Inches(width - 0.32), Inches(height - 0.65))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, line in enumerate(bullets):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.text = "• " + line
            p.font.size = Pt(font_pt)
            p.font.color.rgb = DARK
            p.space_after = Pt(7)

    def set_note(slide, text: str):
        slide.notes_slide.notes_text_frame.text = text

    gpu_info = f"Kaggle GPU ({res['gpu_name']})" if res.get("gpu_name") else "PyTorch CPU + Kaggle GPU"
    n_eps = res["randomized"]["PPO"]["n_episodes"]
    ws = res.get("wind_sweep", {})
    r_6 = ws.get("Res-PPO", {}).get("success", [0]*7)
    p_6 = ws.get("PID-3D", {}).get("success", [0]*7)
    l_6 = ws.get("LQR-3D", {}).get("success", [0]*7)
    s2r = res.get("sim2real", {})
    ab = res.get("ablation", {})

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    add_header(s1, "HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY · GROUP 18", 1)
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.55), Inches(11.7), Inches(5.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "3D 6-DoF Rocket Descent Using\nReinforcement Learning"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    p2.text = "\nClassical Control vs Vanilla DRL vs Proposed Hybrid Res-PPO + CBF (7 Controllers)"
    p2.font.size = Pt(20)
    p2.font.bold = True
    p2.font.color.rgb = RED
    p3 = tf.add_paragraph()
    p3.text = "\nTeam: Nguyen Anh Triet (202517064) · Le Quang Huy (20235503) · Nguyen Le Duc Anh (20235472)\nNguyen Ngoc Linh (20235520) · Nguyen Tuan Son (202416748)\nInstructor: Prof. Pham Van Hai  |  GitHub: https://github.com/bababyVN/Intro2AI"
    p3.font.size = Pt(16)
    p3.font.color.rgb = DARK
    set_note(s1, "Chao thay va cac ban, nhom 18 xin trinh bay de tai Ha canh ten lua 3D 6-DoF bang Hoc tang cuong sau (Deep RL), de xuat kien truc Res-PPO + CBF dat top 1 tren ca mo phong thuong, gio manh va Sim-to-Real.")

    # Slide 2: Agenda
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Agenda & Presentation Roadmap", 2)
    add_card(s2, 0.6, 1.25, 5.9, 2.65, "Part I: Problem & 3D Physics (Slides 3–6)", [
        "Why Move from 2D Planar to Full 3D 6-DoF?",
        "Four Physical Challenges of Rocket Landing",
        "VecRocket3D Simulator & Sim-to-Real Stress Suite",
        "MDP Design: 26-D Telemetry, 34-D Aero & Shaped Reward",
    ], NAVY, 15)
    add_card(s2, 0.6, 4.15, 5.9, 2.65, "Part II: Classical Control vs AI (Slides 7–10)", [
        "Classical Baselines: PID-3D & Gain-Scheduled LQR-3D",
        "Vanilla DRL Baselines: A2C, PPO, TD3, SAC",
        "Why Vanilla DRL Struggles Against Classical Control",
        "Proposed SOTA Res-PPO (OU + 34-D + Lag-Aware CBF + DR)",
    ], TEAL, 15)
    add_card(s2, 6.8, 1.25, 5.9, 2.65, "Part III: Quantitative Experiments (Slides 11–18)", [
        f"Fair Multi-Seed Protocol ({gpu_info})",
        "Training Curves & 500-Episode Master Benchmark",
        "3D Flight Trajectories, Touchdown Scatter & Crash Reasons",
        "0–12 m/s Wind Sweep & 50ms Sim-to-Real Ablation",
    ], NAVY, 15)
    add_card(s2, 6.8, 4.15, 5.9, 2.65, "Part IV: Starship Demo & Summary (Slides 19–20)", [
        "100%-Scale SpaceX Starship Launch + Mechazilla Demo",
        "Live Neural X-Ray, CBF Phase Portrait & 20x Batch",
        "Automated Verification (pytest + JS Parity)",
        "Key Takeaways, Team Allocation & Future Work",
    ], RED, 15)
    set_note(s2, "Bai trinh bay gom 4 phan ro rang: Dong luc va vat ly 3D, cac phuong phap tu co dien den Res-PPO, thuc nghiem so sanh cong bang va Sim-to-Real, cuoi cung la demo Starship ty le 100%.")

    # Slide 3: 2D vs 3D
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "1. Motivation: Why Upgrade from 2D to Full 3D 6-DoF?", 3)
    add_card(s3, 0.6, 1.3, 5.9, 3.85, "Mid-Term 2D Prototype (3-DoF)", [
        "Planar coordinates (x, y, theta) only — zero roll or yaw torque.",
        "No 3D crosswinds or off-axis coupled moments.",
        "Constant mass & simplified planar gimbal control.",
        "Limitation: Vanilla RL appears deceptively easy in 2D.",
    ], NAVY, 16)
    add_card(s3, 6.8, 1.3, 5.9, 3.85, "Final 3D Rigid-Body Sim (6-DoF)", [
        "Full 3D position p, velocity v, unit quaternion q, angular rates w.",
        "Propellant depletion shifts mass, z_cg(t), and inertia tensor I(t).",
        "Independent 3D crosswind + OU turbulence gusts.",
        "2-axis gimbal (±15 deg) + 3-axis cold-gas RCS control.",
    ], TEAL, 16)
    add_card(s3, 0.6, 5.4, 12.1, 1.45, "Strict Safe Landing Envelope (All 4 Conditions Required Simultaneously)", [
        "Pad Radius < 10 m   |   Vertical Speed |v_y| < 2.0 m/s   |   Lateral Speed < 1.0 m/s   |   Tilt from Vertical < 10 deg",
    ], RED, 16)
    set_note(s3, "O giua ky nhom lam mo phong 2D, con cuoi ky da nang cap toan dien len 3D 6 bac tu do dung quaternion de loai bo gimbal lock va kiem thu bai toan ha canh sat thuc te hon.")

    # Slide 4: 4 Hard Physics Challenges
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "2. Intuition: Four Reasons Rocket Landing Is Hard for AI", 4)
    add_card(s4, 0.6, 1.25, 5.9, 2.7, "1) Inverted Pendulum + Shifting CoG", [
        "Propellant drops from 150 kg to 0 kg while shifting CoG upward.",
        "A small tilt error near touchdown flips the entire rocket.",
    ], NAVY, 16)
    add_card(s4, 6.8, 1.25, 5.9, 2.7, "2) 40% Throttle Deadband Trap", [
        "Main engine only allows Off (0%) or Throttle in [40%, 100%].",
        "Rocket cannot hover stably; hoverslam timing must be exact.",
    ], RED, 16)
    add_card(s4, 0.6, 4.2, 5.9, 2.7, "3) 50ms Actuator Lag & Mass Uncertainty", [
        "Valve transport delay (1 step) + ±20% dry-mass uncertainty.",
        "Fixed classical gains mistime braking and stall too fast.",
    ], RED, 16)
    add_card(s4, 6.8, 4.2, 5.9, 2.7, "4) 3D Crosswinds & OU Turbulence", [
        "Lateral winds push the body off-pad while inducing pitch/roll moments.",
        "Random white-noise exploration flips the rocket before learning trim.",
    ], TEAL, 16)
    set_note(s4, "4 ly do khien bai toan ha canh ten lua kho: con lac nguoc co trong tam thay doi, nguong ga toi thieu 40%, do tre dong co 50ms va gio giat ngau nhien 3 chieu.")

    # Slide 5: Simulator
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "3. High-Fidelity 6-DoF Simulator (VecRocket3D)", 5)
    add_card(s5, 0.6, 1.25, 7.1, 5.55, "Core Physics & Vectorized Execution", [
        "Quaternion Rigid-Body Kinematics: q integrated via exponential map (det(R) = 1).",
        "Spacecraft Specs: m_dry = 600 kg, m_fuel = 150 kg, T_max = 20 kN, dt = 0.05 s.",
        "Vectorized Rollouts: Simulates 1,024 rockets simultaneously in NumPy.",
        "Sim-to-Real Support: Built-in FIFO delay queue + mass/thrust scaling per episode.",
        "Strict Conservation Verified: Quaternion norm and propellant limits checked by pytest.",
    ], NAVY, 16)
    add_card(s5, 8.0, 1.25, 4.7, 2.6, "Unit Test Suite (pytest)", [
        "Gymnasium check_env API compliance",
        "Quaternion norm ||q|| = 1 preserved",
        "All 5 automated tests pass in 4.3s",
    ], TEAL, 15)
    add_card(s5, 8.0, 4.15, 4.7, 2.65, "Sim-to-Real Suite (Seed 4004)", [
        "50 ms (1 step) actuator lag",
        "Dry mass dispersion: [0.80, 1.25]x",
        "Max thrust dispersion: [0.88, 1.12]x",
    ], RED, 15)
    set_note(s5, "VecRocket3D mo phong song song 1024 ten lua cung luc, ho tro do tre dong co va sai so khoi luong, da duoc kiem thu tu dong bang bo test pytest.")

    # Slide 6: MDP Design
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "4. MDP Formulation: State, Action & Potential-Based Reward", 6)
    add_card(s6, 0.6, 1.25, 5.9, 5.55, "Observation Space (26-D & 34-D)", [
        "Base 26-D Telemetry: (x,y,z), (vx,vy,vz), unit quaternion q, rates (wx,wy,wz).",
        "Fuel fraction remaining, 4 landing-leg contact sensors, 6 previous actions.",
        "Wind vector (wx, wz) at current altitude.",
        "+8-D Aero Physics Features (Res-PPO -> 34-D): height AGL h, relative wind v - w, and quadratic air-drag cues.",
    ], NAVY, 16)
    add_card(s6, 6.8, 1.25, 5.9, 2.55, "6-D Continuous Action Space [-1, 1]^6", [
        "[throttle, gimbal_x, gimbal_z, rcs_x, rcs_z, rcs_roll]",
        "Maps to main thrust [40%,100%], ±15 deg gimbal, and cold-gas RCS.",
    ], TEAL, 16)
    add_card(s6, 6.8, 4.05, 5.9, 2.75, "Potential-Based Shaped Reward", [
        "r_t = Phi(s_{t+1}) - Phi(s_t) - 0.35*T_t - 0.05*||u_rcs||_1 - 0.25 + r_term",
        "Guides glideslope & upright angle while penalizing fuel waste.",
        "Terminal: +250 Safe Touchdown  /  -100 Crash or Out-of-Bounds.",
    ], RED, 16)
    set_note(s6, "Thiet ke MDP gom khong gian trang thai 26 chieu (mo rong 34 chieu khi dong hoc cho Res-PPO), 6 hanh dong lien tuc va ham thuong PBRS dinh huong quy dao.")

    # Slide 7: Classical Baselines
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "5. Classical Baselines: PID-3D & Gain-Scheduled LQR-3D", 7)
    add_card(s7, 0.6, 1.3, 5.9, 3.8, "PID-3D (Dual-Loop Nonlinear Control)", [
        "Outer loop converts pad position/velocity errors into desired tilt q_des.",
        "Inner loop uses quaternion error PD to command gimbal + RCS.",
        "Includes vertical glideslope tracker & ground throttle cutoff.",
        "Hyperparameters random-search tuned solely on isolated Seed 77.",
    ], NAVY, 16)
    add_card(s7, 6.8, 1.3, 5.9, 3.8, "LQR-3D (Gain-Scheduled Riccati Optimal)", [
        "Linearizes 12-state rocket dynamics around hover across 11 fuel-mass bins.",
        "Computes exact optimal feedback gains K_k via Discrete Algebraic Riccati Eq.",
        "Online linear interpolation tracks CoG & inertia changes as fuel burns.",
        "Mathematically optimal around equilibrium, zero neural overhead.",
    ], TEAL, 16)
    add_card(s7, 0.6, 5.35, 12.1, 1.45, "Takeaway: Classical Control Strength & Blind Spot", [
        "Achieves 100.0% in calm Nominal air — yet fixed gains struggle with nonlinear gusts (LQR 71.2%) and collapse under 50ms actuator lag (40.2%).",
    ], RED, 16)
    set_note(s7, "PID-3D va LQR-3D dat 100% trong dieu kien ly tuong, nhung he so tinh khien chung de bi hut khi gap gio manh hoac tre tin hieu 50ms.")

    # Slide 8: Vanilla DRL
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "6. Vanilla Deep RL Baselines: On-Policy vs Off-Policy", 8)
    add_card(s8, 0.6, 1.25, 5.9, 3.85, "On-Policy: A2C & PPO", [
        "A2C (Unclipped): High policy-gradient variance breaks 3D balance (30.2% Nom / 0.0% Rand).",
        "PPO (Clipped epsilon=0.2 + GAE): Stable on Nominal drops (92.2%), drops sharply under 3D wind gusts (13.4%).",
    ], NAVY, 16)
    add_card(s8, 6.8, 1.25, 5.9, 3.85, "Off-Policy: TD3 & SAC (+ DAgger Warmstart)", [
        "TD3 (Twin Critics + Deterministic): Brittle to sudden gust noise (34.4% Nom / 13.8% Rand).",
        "SAC (Max-Entropy Stochastic): Strongest pure DRL baseline (93.0% Nom / 63.2% Rand), still behind PID-3D (88.4%).",
    ], TEAL, 16)
    add_card(s8, 0.6, 5.35, 12.1, 1.45, "Core Failure Diagnosis: Why Vanilla DRL Loses to PID-3D", [
        "Training from scratch wastes samples flipping upside-down — white-noise exploration destabilizes attitude before learning wind compensation.",
    ], RED, 16)
    set_note(s8, "Trong nhom DRL thuan tuy, SAC dat ket qua tot nhat (63.2% Randomized) nho toi da hoa entropy, nhung tat ca deu thua PID-3D (88.4%) do mat on dinh khi tham do ngau nhien.")

    # Slide 9: Proposed SOTA Res-PPO Overview
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "7. Proposed SOTA Solution: Physics-Informed Res-PPO + CBF", 9)
    add_card(s9, 0.6, 1.25, 5.9, 2.7, "1) Residual Guidance Architecture", [
        "u_total = clip(u_PID + delta_u_RL, -1, 1)",
        "Keeps upright flight stability from Epoch 0; AI focuses 100% on wind trim & optimal flare.",
    ], NAVY, 15)
    add_card(s9, 6.8, 1.25, 5.9, 2.7, "2) 34-D Aerodynamic Feature Lifting", [
        "Appends 8 domain physics signals: AGL altitude, wind-relative velocity, quadratic drag forces.",
        "Lets the 3-layer MLP anticipate gusts early.",
    ], TEAL, 15)
    add_card(s9, 0.6, 4.2, 5.9, 2.7, "3) Ornstein-Uhlenbeck Exploration (rho=0.88)", [
        "Smooth temporally correlated noise aligns with rocket inertia instead of white-noise vibration.",
        "Improves Randomized accuracy to 93.0%.",
    ], TEAL, 15)
    add_card(s9, 6.8, 4.2, 5.9, 2.7, "4) Lag-Aware CBF Shield + Domain Rand.", [
        "Formal safety filter prevents hard touchdown impacts under 50ms delay & +25% payload.",
        "Lifts Sim-to-Real from 41.6% -> 69.6% (+28 pts).",
    ], RED, 15)
    set_note(s9, "Kien truc de xuat Res-PPO ket hop 4 tru cot: dieu khien phan du tren nen PID, dac trung khi dong 34D, tham do OU muot ma, va la chan an toan CBF cung Domain Randomization.")

    # Slide 10: Deep Dive CBF + DR
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "8. Deep Dive: How Lag-Aware CBF & DR Eliminate Stalls", 10)
    add_card(s10, 0.6, 1.25, 6.2, 5.55, "Control Barrier Braking Envelope (h < 30 m)", [
        "Problem: Under 50ms valve delay + heavy mass, fixed controllers ignite too late and hit > 2.0 m/s (too_fast crash).",
        "Safe Speed Curve: v_safe(h) = -max(0.95, sqrt(2 * 2.2 * max(h - 1.2, 0))).",
        "Whenever downward speed |v_y| exceeds |v_safe(h)|, CBF solves tilt-compensated minimum thrust:",
        "T_req = m * [g + 6.0*(v_safe - v_y)] / max(u_axis_y, 0.65).",
        "Enforces throttle >= T_req / T_max cleanly without hurting fuel economy.",
    ], NAVY, 15)
    add_card(s10, 7.1, 1.25, 5.6, 5.55, "Domain Randomization Training", [
        "Randomizes hardware mismatch inside training rollouts:",
        "Actuator delay: {0, 1} steps (0–50 ms lag).",
        "Dry mass scale: [0.82, 1.22]x dispersion.",
        "Max thrust scale: [0.90, 1.10]x dispersion.",
        "3D crosswinds up to ±8 m/s + OU turbulence.",
        "Outcome: Policy adapts thrust timing proactively before touchdown!",
    ], RED, 15)
    set_note(s10, "Ham rao chan dieu khien CBF giam sat van toc roi theo do cao va can thiep kip thoi khi ten lua sap cham nguong nguy hiem do tre van 50ms.")

    # Slide 11: Fair Experimental Setup
    s11 = prs.slides.add_slide(blank)
    add_header(s11, f"9. Fair Multi-Seed Evaluation Protocol ({gpu_info})", 11)
    add_card(s11, 0.6, 1.3, 12.1, 5.45, "Strict Seed Isolation — Zero Cherry-Picking Across All 7 Controllers", [
        "Seed 77 (Tuning Only): Reserved strictly for classical PID-3D gain tuning; disjoint from all benchmarks.",
        f"Seed 1001 — Nominal Benchmark ({n_eps} eps): Standard initial drop, calm air, exact nominal physics.",
        f"Seed 2002 — Randomized 3D Benchmark ({n_eps} eps): Perturbed attitude, lateral drift, ±8 m/s wind + OU gusts.",
        "Seed 3003 — OOD Wind Stress Sweep (100 eps/level): Escalating winds w in {0, 2, 4, 6, 8, 10, 12} m/s.",
        "Seed 4004 — Sim-to-Real Stress Suite (500 eps): Simultaneous 50 ms delay + [0.80, 1.25]x mass + [0.88, 1.12]x thrust.",
    ], NAVY, 17)
    set_note(s11, "Tat ca 7 thuat toan duoc danh gia cong bang tren cung cac bo seed doc lap: 1001 cho Nominal, 2002 cho Randomized, 3003 cho quet gio va 4004 cho Sim-to-Real.")

    # Helper for Plot Slides with crisp bottom takeaway strip
    def add_plot_slide(title: str, page_num: int, img_name: str, takeaway_title: str, takeaway_text: str, accent, note: str):
        sl = prs.slides.add_slide(blank)
        add_header(sl, title, page_num)
        fpath = os.path.join(plots_dir, img_name)
        if os.path.exists(fpath):
            sl.shapes.add_picture(fpath, Inches(1.1), Inches(1.05), height=Inches(4.75))
        add_card(sl, 0.6, 5.92, 12.1, 1.12, takeaway_title, [takeaway_text], accent, 14)
        set_note(sl, note)

    # Slide 12: Training Curves
    add_plot_slide(
        "10. Training Convergence on GPU", 12, "training_curves_3d.png",
        "Convergence Insight",
        "Res-PPO begins near stable hover returns via its residual anchor and climbs above PID-3D, whereas A2C & TD3 suffer cold-start collapse.",
        TEAL,
        "Do thi hoi tu cho thay Res-PPO khoi dau an toan va nhanh chong vuot muc thuong cua PID-3D."
    )

    # Slide 13: Master Benchmark Table
    s13 = prs.slides.add_slide(blank)
    add_header(s13, f"11. Master Benchmark Table ({n_eps} Episodes / Condition)", 13)
    order = [a for a in ("Res-PPO", "PID-3D", "LQR-3D", "SAC", "PPO", "TD3", "A2C") if a in res["randomized"]]
    table_shape = s13.shapes.add_table(len(order) + 1, 7, Inches(0.6), Inches(1.25), Inches(12.1), Inches(4.55))
    tbl = table_shape.table
    headers = ["Method", "Nom. Succ", "Rand. Succ", "Rand. Fuel (kg)", "Rand. Speed", "Pad Err (m)", "Tilt (deg)"]
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.text = h
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(14)
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER
    for i, name in enumerate(order, start=1):
        rn = res["nominal"][name]
        rr = res["randomized"][name]
        vals = [
            f"{name} (Ours)" if name == "Res-PPO" else name,
            f"{rn['success_rate']:.1f}%",
            f"{rr['success_rate']:.1f}%",
            f"{rr['fuel_mean']:.1f} ± {rr['fuel_std']:.1f}",
            f"{rr['touchdown_speed_mean']:.2f} m/s",
            f"{rr['pad_error_mean']:.2f}",
            f"{rr['tilt_deg_mean']:.2f}°",
        ]
        for j, v in enumerate(vals):
            cell = tbl.cell(i, j)
            cell.text = v
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(14)
            p.font.bold = (name == "Res-PPO")
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
    add_card(s13, 0.6, 5.92, 12.1, 1.12, "Overall Ranking", [
        "Res-PPO ranks #1 overall: 100.0% Nominal and 90.4% Randomized (beating PID-3D 88.4%, LQR-3D 71.2%, SAC 63.2%, and PPO 13.4%).",
    ], TEAL, 14)
    set_note(s13, "Bang tong hop 500 tap danh gia: Res-PPO xep hang 1 o ca hai che do Nominal (100%) va Randomized (90.4%), dat sai so vi tri va goc nghieng rat thap.")

    # Slide 14: Benchmark Bars
    add_plot_slide(
        "12. Success Rate & Fuel Efficiency Comparison", 14, "benchmark_bars_3d.png",
        "Reliability vs Fuel Trade-off",
        "Res-PPO maintains #1 survival under wind uncertainty while keeping propellant expenditure tight (~41.0 kg) with low touchdown speed (0.96 m/s).",
        NAVY,
        "Bieu do cot cho thay Res-PPO giu vung ty le song sot cao nhat ma khong bi hao nhien lieu qua muc."
    )

    # Slide 15: 3D Trajectories
    add_plot_slide(
        "13. 3D Descent Trajectories Under Wind & Gusts", 15, "trajectories_3d.png",
        "Flight Path Physics",
        "Res-PPO proactively leans into crosswinds early and executes a centered vertical flare into the 10 m pad, while vanilla PPO/A2C drift or tumble.",
        TEAL,
        "Quy dao 3D cho thay Res-PPO chu dong nghieng than don gio som de giu tam be dap, con cac mo hinh DRL thuan tuy bi dat ra ngoai."
    )

    # Slide 16: Touchdown Scatter & Crash Breakdown
    add_plot_slide(
        "14. Touchdown Accuracy & Failure Root-Cause Diagnosis", 16, "touchdown_scatter_3d.png",
        "500-Episode Randomized Failure Breakdown",
        "PID-3D suffers 58 too_sideways crashes and LQR-3D 141 lateral/pad losses; Res-PPO achieves 0 too_fast and 0 too_tilted crashes!",
        RED,
        "Phan tich loi chi ra PID-3D van bi 58 loi truot ngang duoi gio manh, trong khi Res-PPO dat 0 loi va dap manh hoan toan nho CBF."
    )

    # Slide 17: OOD Wind Sweep
    add_plot_slide(
        "15. Crosswind Stress Test: 0–12 m/s (Seed 3003)", 17, "wind_robustness_3d.png",
        "Severe Wind Advantage (+9.0 to +33.0 pts)",
        f"At 6 m/s crosswind: Res-PPO {r_6[3]:.1f}% vs PID-3D {p_6[3]:.1f}%, LQR-3D {l_6[3]:.1f}%  |  At 8 m/s: Res-PPO {r_6[4]:.1f}% vs PID-3D {p_6[4]:.1f}%, LQR-3D {l_6[4]:.1f}%.",
        TEAL,
        "Khi gio vuot muc 6-8 m/s, Res-PPO bo xa ca PID-3D lan LQR-3D tu 9 den 33 diem phan tram."
    )

    # Slide 18: Ablation & Sim-to-Real
    s2r_res_r = s2r.get("Res-PPO", {}).get("success_rate", 0)
    s2r_pid_r = s2r.get("PID-3D", {}).get("success_rate", 0)
    ab_wn_r = ab.get("Res-PPO (White-Noise)", {}).get("sim2real", {}).get("success_rate", 0)
    ab_ou_r = ab.get("Res-PPO (+OU Expl.)", {}).get("sim2real", {}).get("success_rate", 0)
    ab_34_r = ab.get("Res-PPO (+OU+34D)", {}).get("sim2real", {}).get("success_rate", 0)
    add_plot_slide(
        "16. Ablation Study & Sim-to-Real Robustness (50ms + Mass Shift)", 18, "ablation_sim2real_3d.png",
        "Causal Proof: Why Classical Control Collapses Under Delay",
        f"Ablation: White ({ab_wn_r:.1f}%) -> OU ({ab_ou_r:.1f}%) -> 34D ({ab_34_r:.1f}%) -> +CBF+DR ({s2r_res_r:.1f}%). PID/LQR drop to {s2r_pid_r:.1f}% (273/240 too_fast stalls); Res-PPO cuts stalls >58%!",
        RED,
        "Day la minh chung ro nhat cho thay tri tue nhan tao vuot troi dieu khien co dien: duoi tre 50ms va lech khoi luong, PID/LQR tut xuong 40.2% trong khi Res-PPO dat 69.6%."
    )

    # Slide 19: Starship Demo + Verification
    s19 = prs.slides.add_slide(blank)
    add_header(s19, "17. Interactive 100%-Scale Starship AI Lab & Verification", 19)
    add_card(s19, 0.6, 1.25, 6.2, 5.55, "starship_demo_3d.html — Projector-Grade Lab", [
        "100% Real Scale: 121.3 m Starship stack (71 m Booster + 33 Raptors, 50.3 m Ship, 146 m Mechazilla) over curved Earth.",
        "Orbital Flight: Hot-staging at 74 km, Starlink deploy, 279 km apogee, 920 km downrange, Mach-10 re-entry & belly-flop catch.",
        "Live AI X-Ray (in Duel modes): Real-time Layer-1 MLP neuron activations, PID vs RL split bars & CBF Phase Portrait.",
        "Split-Screen Duels & 20x Batch: Watch Res-PPO beat PID/LQR/PPO live under Storm Wind or 50ms Sim-to-Real.",
    ], NAVY, 15)
    add_card(s19, 7.1, 1.25, 5.6, 5.55, "Software & Parity Verification", [
        "pytest Suite: 5/5 automated physics, quaternion & controller tests pass cleanly.",
        "Bit-Faithful JS Port: Direct weight export from outputs/policies_3d.json.",
        "Node.js vm.Script Check: Zero syntax errors across starship_demo_3d.html, spacex_demo_3d.html & rocket_3d_sandbox.html.",
        "In-Browser 20x Sim2Real Batch: Confirms Res-PPO 60% vs PID/LQR 25% vs PPO 0%.",
    ], TEAL, 15)
    set_note(s19, "Demo starship_demo_3d.html tai hien Starship ty le 100% bay quy dao 279km va tich hop Live AI X-Ray cung chuc nang doi khang truc tiep AI Duel.")

    # Slide 20: Conclusion & Future Work
    s20 = prs.slides.add_slide(blank)
    add_header(s20, "18. Conclusion, Team Contributions & Future Work", 20)
    add_card(s20, 0.6, 1.25, 6.3, 3.6, "Key Project Takeaways", [
        "Upgraded to full 3D 6-DoF quaternion simulator with wind gusts, 50ms lag & mass uncertainty.",
        "Res-PPO ranks #1 across ALL test suites: 100.0% Nominal, 90.4% Randomized, 80.0% @ 6m/s wind, and 69.6% Sim-to-Real (+29.4 pts over PID/LQR).",
        "Synchronized 20-page LaTeX PDF report, 20-slide deck, pytest suite & Starship WebGL demo on GitHub.",
    ], TEAL, 15)
    add_card(s20, 0.6, 5.05, 6.3, 1.8, "Future Work & Thank You!", [
        "LSTM/GRU partial-observability wind estimation (no wind sensor) + G-FOLD convex guidance. Questions?",
    ], RED, 15)
    add_card(s20, 7.15, 1.25, 5.55, 5.6, "Group 18 Work Allocation", [
        "Nguyen Anh Triet (202517064): 3D Simulator, MDP Design & Slides",
        "Le Quang Huy (20235503): Kaggle GPU, PPO/A2C & GitHub Integration",
        "Nguyen Le Duc Anh (20235472): SAC/TD3 Baselines & Hyperparameter Tuning",
        "Nguyen Ngoc Linh (20235520): PID/LQR Baselines & Failure Analysis",
        "Nguyen Tuan Son (202416748): Three.js Starship Demo, Plots & LaTeX Report",
    ], NAVY, 15)
    set_note(s20, "Tong ket: Res-PPO dung top 1 tren moi kich ban va chung minh gia tri thuc tien khi xu ly tre dong co 50ms va gio giat. Cam on thay va cac ban da lang nghe!")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    prs.save(out_path)


def compile_tex(tex_path: str):
    cwd = os.path.dirname(tex_path)
    fname = os.path.basename(tex_path)
    for _ in range(2):
        r = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", fname],
            cwd=cwd,
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(r.stdout[-1500:])
            raise RuntimeError(f"pdflatex failed on {tex_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default=os.path.join(ROOT, "outputs"))
    args = parser.parse_args()

    res_path = os.path.join(args.outputs_dir, "results_3d.json")
    curves_path = os.path.join(args.outputs_dir, "curves_3d.json")
    plots_src = os.path.join(args.outputs_dir, "plots")
    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    curves = None
    if os.path.exists(curves_path):
        with open(curves_path, "r", encoding="utf-8") as f:
            curves = json.load(f)

    report_dir = os.path.join(ROOT, "report")
    slides_dir = os.path.join(ROOT, "slides")
    for d in (report_dir, slides_dir):
        os.makedirs(os.path.join(d, "plots"), exist_ok=True)
        for p in os.listdir(plots_src):
            if p.endswith(".png"):
                shutil.copy2(os.path.join(plots_src, p), os.path.join(d, "plots", p))

    report_tex = os.path.join(report_dir, "main.tex")
    with open(report_tex, "w", encoding="utf-8") as f:
        f.write(build_report_tex(res, args.outputs_dir, curves=curves))
    compile_tex(report_tex)
    print("Compiled LaTeX report ->", os.path.join(report_dir, "main.pdf"))

    slides_tex = os.path.join(slides_dir, "slides.tex")
    with open(slides_tex, "w", encoding="utf-8") as f:
        f.write(build_slides_tex(res))
    compile_tex(slides_tex)
    print("Compiled Beamer slides ->", os.path.join(slides_dir, "slides.pdf"))

    pptx_path = os.path.join(slides_dir, "Rocket_3D_RL_Group18.pptx")
    build_pptx(res, plots_src, pptx_path)
    print("Generated PPTX slides ->", pptx_path)


if __name__ == "__main__":
    main()
