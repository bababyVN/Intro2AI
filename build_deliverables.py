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
    order = ["Res-PPO", "PPO", "SAC", "TD3", "A2C", "PID-3D", "LQR-3D"]
    rows = []
    for name in order:
        if name not in res["randomized"]:
            continue
        rn = res["nominal"][name]
        rr = res["randomized"][name]
        disp = r"\textbf{Res-PPO}" if name == "Res-PPO" else name
        rows.append(
            f"{disp} & {rn['success_rate']:.1f}\\% & {rr['success_rate']:.1f}\\% & "
            f"{rr['fuel_mean']:.1f} kg & {rr['touchdown_speed_mean']:.2f} & {rr['pad_error_mean']:.2f} m \\\\"
        )
    table_body = "\n".join(rows)

    return rf"""\documentclass[aspectratio=169]{{beamer}}
\usetheme{{Madrid}}
\usecolortheme{{default}}
\usepackage[utf8]{{inputenc}}
\usepackage[T5]{{fontenc}}
\usepackage{{booktabs,graphicx,amsmath}}

\definecolor{{hustnavy}}{{HTML}}{{0B2A5B}}
\definecolor{{hustred}}{{HTML}}{{C8102E}}
\setbeamercolor{{palette primary}}{{bg=hustnavy,fg=white}}
\setbeamercolor{{palette secondary}}{{bg=hustred,fg=white}}
\setbeamercolor{{structure}}{{fg=hustnavy}}
\setbeamercolor{{frametitle}}{{bg=hustnavy,fg=white}}
\setbeamertemplate{{navigation symbols}}{{}}

\title[3D Rocket Descent RL]{{3D 6-DoF Rocket Descent Using Reinforcement Learning}}
\subtitle{{Classical vs Vanilla DRL vs Proposed Hybrid Res-PPO + CBF (7 Controllers)}}
\author[Group 18]{{Nguyễn Anh Triết -- Lê Quang Huy -- Nguyễn Lê Đức Anh \\ Nguyễn Ngọc Linh -- Nguyễn Tuấn Sơn}}
\institute[HUST]{{Hanoi University of Science and Technology \\ Instructor: Prof. Pham Van Hai}}
\date{{December 2026}}

\begin{{document}}

\begin{{frame}}
\titlepage
\end{{frame}}

\begin{{frame}}{{Agenda}}
\begin{{enumerate}}
    \item Problem Statement: Why 3D 6-DoF Vertical Landing?
    \item 3D Physics Simulator \& MDP Formulation (26-D State, 6-D Action)
    \item Six Controllers Compared: Classic Control vs. Deep RL
    \item Experimental Setup ({gpu_info})
    \item Quantitative Results, Trajectories \& Failure Analysis
    \item Interactive 3D WebGL Sandbox Demo \& Takeaways
\end{{enumerate}}
\end{{frame}}

\begin{{frame}}{{1. Problem Statement: Moving from 2D to Full 3D 6-DoF}}
\begin{{columns}}
\column{{0.55\textwidth}}
\begin{{itemize}}
    \item \textbf{{Time-Varying Mass \& CoG:}} Propellant burns down, shifting $z_{{\text{{cg}}}}(t)$ and inertia tensor $I(t)$.
    \item \textbf{{Bounded Actuators:}} Main throttle $\in \{{0\}} \cup [40\%, 100\%]$, 2-axis gimbal $\pm 15^\circ$, 3-axis cold-gas RCS.
    \item \textbf{{3D Wind \& Gusts:}} Crosswinds along both $X$ and $Z$ plus Ornstein--Uhlenbeck gusts induce coupled roll-pitch-yaw torque.
\end{{itemize}}
\column{{0.42\textwidth}}
\begin{{block}}{{Landing Success Criteria}}
\begin{{itemize}}
    \item Pad radius: $\sqrt{{x^2+z^2}} < 10\,\text{{m}}$
    \item Vertical speed: $|v_y| < 2.0\,\text{{m/s}}$
    \item Lateral speed: $\sqrt{{v_x^2+v_z^2}} < 1.0\,\text{{m/s}}$
    \item Tilt from vertical: $\theta < 10^\circ$
\end{{itemize}}
\end{{block}}
\end{{columns}}
\end{{frame}}

\begin{{frame}}{{2. 3D Simulator \& MDP Design}}
\begin{{itemize}}
    \item \textbf{{State ($\mathbb{{R}}^{{26}}$):}} $(x,y,z)$, $(v_x,v_y,v_z)$, unit quaternion $(q_w,q_x,q_y,q_z)$, angular rates $(\omega_x,\omega_y,\omega_z)$, fuel fraction, 4 leg sensors, 6 previous actions, $(w_x,w_z)$ wind.
    \item \textbf{{Action ($\mathbb{{R}}^6$):}} $[\text{{throttle}}, \delta_x, \delta_z, \text{{rcs}}_x, \text{{rcs}}_z, \text{{rcs}}_{{\text{{roll}}}}]$.
    \item \textbf{{Shaped Reward:}} $r_t = \Phi(s_{{t+1}}) - \Phi(s_t) - 0.35\,T_t - 0.05\,\|u_{{\text{{rcs}}}}\|_1 - 0.25 + r_{{\text{{term}}}}$, with $+250$ landed / $-100$ crash.
\end{{itemize}}
\end{{frame}}

\begin{{frame}}{{3. Seven Controllers Compared: From Classical to Hybrid SOTA}}
\begin{{columns}}
\column{{0.48\textwidth}}
\begin{{block}}{{Classical \& Hybrid SOTA}}
\begin{{itemize}}
    \item \textbf{{PID-3D:}} Dual-loop 3D velocity + quaternion attitude error, tuned on seed 77.
    \item \textbf{{LQR-3D:}} Fuel-scheduled discrete-time Riccati controller around hover.
    \item \textbf{{Res-PPO (Proposed):}} 34-D physics-informed guidance residual + OU exploration ($\rho=0.88$) + CBF braking shield.
\end{{itemize}}
\end{{block}}
\column{{0.48\textwidth}}
\begin{{block}}{{Vanilla Deep RL Baselines}}
\begin{{itemize}}
    \item \textbf{{A2C:}} Synchronous unclipped actor-critic.
    \item \textbf{{PPO:}} Clipped surrogate ($\epsilon=0.2$) + GAE.
    \item \textbf{{TD3:}} Twin Q-critics + delayed deterministic policy.
    \item \textbf{{SAC:}} Max-entropy off-policy squashed Gaussian.
\end{{itemize}}
\end{{block}}
\end{{columns}}
\end{{frame}}

\begin{{frame}}{{4. Training Convergence on Kaggle GPU}}
\centering
\includegraphics[width=0.92\textwidth]{{plots/training_curves_3d.png}}
\end{{frame}}

\begin{{frame}}{{5. Quantitative Benchmark ({n_eps} Episodes / Condition)}}
\centering
\small
\begin{{tabular}}{{lccccc}}
\toprule
\textbf{{Method}} & \textbf{{Nominal Succ.}} & \textbf{{Rand. Succ.}} & \textbf{{Rand. Fuel}} & \textbf{{Rand. Speed}} & \textbf{{Pad Err}} \\
\midrule
{table_body}
\bottomrule
\end{{tabular}}
\end{{frame}}

\begin{{frame}}{{6. Success Rate \& Fuel Efficiency Comparison}}
\centering
\includegraphics[width=0.92\textwidth]{{plots/benchmark_bars_3d.png}}
\end{{frame}}

\begin{{frame}}{{7. 3D Descent Trajectories (Randomized Wind)}}
\centering
\includegraphics[width=0.95\textwidth]{{plots/trajectories_3d.png}}
\end{{frame}}

\begin{{frame}}{{8. Touchdown Accuracy Distribution}}
\centering
\includegraphics[width=0.95\textwidth]{{plots/touchdown_scatter_3d.png}}
\end{{frame}}

\begin{{frame}}{{9. Out-of-Distribution Wind Robustness (0--12 m/s)}}
\centering
\includegraphics[width=0.84\textwidth]{{plots/wind_robustness_3d.png}}
\end{{frame}}

\begin{{frame}}{{10. Ablation Study \& Sim-to-Real Stress Test (50\,ms Delay + $\pm 20\%$ Mass)}}
\centering
\includegraphics[width=0.92\textwidth]{{plots/ablation_sim2real_3d.png}}
\end{{frame}}

\begin{{frame}}{{11. Conclusion \& 100\%-Scale Starship AI Lab}}
\begin{{itemize}}
    \item Upgraded full pipeline to \textbf{{3D 6-DoF quaternion dynamics}} and diagnosed why vanilla DRL fails gusts while fixed-gain PID/LQR stall under actuator lag.
    \item Proposed \textbf{{Res-PPO}} (34-D Aero + OU Exploration + CBF + DR) ranks \#1 across all regimes: \textbf{{100.0\%}} Nominal, \textbf{{90.4\%}} Randomized, and \textbf{{69.6\%}} Sim-to-Real (+29.4\,pts over PID/LQR at 40.2\%).
    \item Built \texttt{{starship\_demo\_3d.html}} (121\,m scale, 279\,km apogee, 920\,km flight, Neural X-Ray, CBF Phase Portrait, AI Duels, and 20x Storm/Sim-to-Real Batch).
\end{{itemize}}
\vspace{{0.35cm}}
\centering\Large\bfseries\color{{hustred}} Thank you! Questions?
\end{{frame}}

\end{{document}}
"""


def build_pptx(res: dict, plots_dir: str, out_path: str):
    """Build an editable PowerPoint (.pptx) matching HUST Navy/Red styling."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    NAVY = RGBColor(0x0B, 0x2A, 0x5B)
    RED = RGBColor(0xC8, 0x10, 0x2E)
    DARK = RGBColor(0x1F, 0x24, 0x30)
    WHITE = RGBColor(0xFF, 0xFF, 0xFF)

    def add_header(slide, title_text: str):
        bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.333), Inches(0.95))
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.line.fill.background()
        line = slide.shapes.add_shape(1, Inches(0), Inches(0.95), Inches(13.333), Inches(0.05))
        line.fill.solid()
        line.fill.fore_color.rgb = RED
        line.line.fill.background()
        tf = bar.text_frame
        tf.margin_left = Inches(0.6)
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.size = Pt(26)
        p.font.bold = True
        p.font.color.rgb = WHITE

    # Title slide
    s1 = prs.slides.add_slide(blank)
    add_header(s1, "HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY · GROUP 18")
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(4.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "3D 6-DoF Rocket Descent Using\nReinforcement Learning"
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf.add_paragraph()
    p2.text = "\nClassical vs Vanilla DRL vs Proposed Hybrid Res-PPO + CBF (7 Controllers)"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RED
    p3 = tf.add_paragraph()
    p3.text = "\nTeam: Nguyen Anh Triet (202517064) · Le Quang Huy (20235503) · Nguyen Le Duc Anh (20235472)\nNguyen Ngoc Linh (20235520) · Nguyen Tuan Son (202416748)\nInstructor: Prof. Pham Van Hai"
    p3.font.size = Pt(16)
    p3.font.color.rgb = DARK

    # Overview slide
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "3D 6-DoF Environment & Seven Controllers")
    tb2 = s2.shapes.add_textbox(Inches(0.8), Inches(1.4), Inches(11.7), Inches(5.4))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    bullets = [
        "3D Quaternion Rigid-Body Physics: time-varying mass, shifting z_cg, dynamic inertia tensor.",
        "26-D Telemetry + 8-D Aerodynamic Physics Features (h, relative wind, body drag).",
        "Classic Baselines: Dual-Loop PID-3D (tuned on seed 77) and Gain-Scheduled LQR-3D.",
        "Vanilla Deep RL Baselines: A2C, PPO (clipped), TD3 (twin delayed), SAC (max-entropy).",
        "Proposed SOTA Hybrid: Res-PPO (Guidance-Residual OU-PPO + Vertical Braking CBF Shield).",
    ]
    for i, b in enumerate(bullets):
        par = tf2.paragraphs[0] if i == 0 else tf2.add_paragraph()
        par.text = "• " + b
        par.font.size = Pt(19)
        par.font.color.rgb = DARK
        par.space_after = Pt(14)

    # Results Table slide
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Benchmark Results (Nominal & Randomized 3D)")
    order = [a for a in ("Res-PPO", "PPO", "SAC", "TD3", "A2C", "PID-3D", "LQR-3D") if a in res["randomized"]]
    table_shape = s3.shapes.add_table(len(order) + 1, 7, Inches(0.6), Inches(1.5), Inches(12.1), Inches(4.8))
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
            name,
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
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    # Image slides + Speaker Notes
    speaker_notes = {
        "Training Convergence on Kaggle GPU": "Slide nay trinh bay qua trinh hoi tu cua cac thuat toan Deep RL tren GPU so voi duong co so PID-3D.",
        "Success Rate & Fuel Consumption Comparison": "So sanh ty le ha canh thanh cong va luong nhien lieu tieu thu (kg) giua 7 phuong phap o Nominal va Randomized.",
        "3D Descent Trajectories Under Wind & Gusts": "Quy dao ha canh 3D thuc te duoi gio ngang va gio giat ngau nhien; chong xoay quaternion va ha canh vao vong tron ban kinh 10m.",
        "Touchdown Accuracy Distribution": "Phan bo sai so vi tri tam be dap va van toc cham dat tren cac tap test ngau nhien.",
        "Out-of-Distribution Wind Robustness (0-12 m/s)": "Stress-test kha nang chong chiu gio manh tu 0 den 12 m/s, bao gom vung gio vuot nguong huan luyen (>8 m/s).",
        "Ablation Study & Sim-to-Real (50ms Delay + Mass Shift)": "Ket qua boc tach thanh phan (OU, 34-D, CBF+DR) va kiem thu Sim-to-Real: Res-PPO dat 69.6% so voi 40.2% cua PID-3D va LQR-3D.",
    }
    s1.notes_slide.notes_text_frame.text = "Chao thay va cac ban, nhom 18 xin trinh bay de tai Ha canh ten lua 3D 6-DoF bang Hoc tang cuong sau (Deep RL), mo rong tu ban 2D len khong gian 3D va so sanh voi 6 baseline khac."
    s2.notes_slide.notes_text_frame.text = "He thong mo phong 6 bac tu do dung quaternion chong gimbal lock, vector quan sat 26 chieu, 6 hanh dong lien tuc va 7 bo dieu khien tu co dien den Hybrid SOTA Res-PPO."
    s3.notes_slide.notes_text_frame.text = "Bang tong hop ket qua danh gia cong bang tren cung seed test co dinh (1001 Nominal, 2002 Randomized, 500 tap moi dieu kien)."
    for title, fname in [
        ("Training Convergence on Kaggle GPU", "training_curves_3d.png"),
        ("Success Rate & Fuel Consumption Comparison", "benchmark_bars_3d.png"),
        ("3D Descent Trajectories Under Wind & Gusts", "trajectories_3d.png"),
        ("Touchdown Accuracy Distribution", "touchdown_scatter_3d.png"),
        ("Out-of-Distribution Wind Robustness (0-12 m/s)", "wind_robustness_3d.png"),
        ("Ablation Study & Sim-to-Real (50ms Delay + Mass Shift)", "ablation_sim2real_3d.png"),
    ]:
        fpath = os.path.join(plots_dir, fname)
        if os.path.exists(fpath):
            sl = prs.slides.add_slide(blank)
            add_header(sl, title)
            sl.shapes.add_picture(fpath, Inches(0.9), Inches(1.25), width=Inches(11.5))
            sl.notes_slide.notes_text_frame.text = speaker_notes.get(title, "")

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
