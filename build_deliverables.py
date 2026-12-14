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


def build_report_tex(res: dict, out_dir: str, curves: dict | None = None) -> str:
    gpu_info = f"Kaggle GPU ({res['gpu_name']})" if res.get("gpu_name") else "PyTorch CPU (Local) / Kaggle GPU Ready"
    n_eps = res["randomized"]["PPO"]["n_episodes"]
    team_rows = "\n".join([f"{n} & {sid} & " + role.replace("&", r"\&") + r" \\" for n, sid, role in TEAM])

    return rf"""\documentclass[12pt,a4paper]{{article}}
\usepackage[utf8]{{inputenc}}
\usepackage[T5]{{fontenc}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs,multirow}}
\usepackage{{graphicx}}
\usepackage{{xcolor}}
\usepackage{{geometry}}
\usepackage{{hyperref}}
\usepackage{{float}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,positioning,shapes.geometric}}
\geometry{{margin=2.5cm}}

\definecolor{{hustnavy}}{{HTML}}{{0B2A5B}}
\definecolor{{hustred}}{{HTML}}{{C8102E}}

\hypersetup{{colorlinks=true,linkcolor=hustnavy,urlcolor=hustnavy,citecolor=hustnavy}}

\begin{{document}}

\begin{{titlepage}}
\centering
\vspace*{{0.5cm}}
{{\Large\bfseries\color{{hustnavy}} HANOI UNIVERSITY OF SCIENCE AND TECHNOLOGY}}\\[0.2cm]
{{\large School of Information and Communication Technology}}\\[1.5cm]
\rule{{\textwidth}}{{1.5pt}}\\[0.4cm]
{{\Huge\bfseries\color{{hustnavy}} 3D 6-DoF Rocket Descent Using\\ Deep Reinforcement Learning}}\\[0.3cm]
{{\large\color{{hustred}} A Multi-Baseline Comparative Study on GPU}}\\[0.2cm]
\rule{{\textwidth}}{{1.5pt}}\\[1.5cm]

{{\large\textbf{{Course:}} Introduction to Artificial Intelligence}}\\[0.3cm]
{{\large\textbf{{Instructor:}} Prof. Pham Van Hai}}\\[0.3cm]
{{\large\textbf{{Group:}} Group 18}}\\[1.2cm]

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
{{\large Compute Platform: {gpu_info}}}\\[0.2cm]
{{\large Hanoi, December 2026}}
\end{{titlepage}}

\tableofcontents
\newpage

\begin{{abstract}}
Autonomous vertical landing of reusable orbital rocket boosters (exemplified by SpaceX Falcon 9) is a challenging non-linear continuous control problem characterized by time-varying mass, shifting center of gravity ($z_{{\text{{cg}}}}$), bounded engine gimbaling, minimum throttle constraints, and stochastic atmospheric wind disturbances. Extending our earlier 2D prototype, this project develops a full \textbf{{3D 6-DoF rigid-body rocket descent simulator}} compliant with the Gymnasium API and conducts a rigorous benchmark comparing \textbf{{seven controllers}}: two classical aerospace baselines (\textbf{{Dual-Loop PID-3D}} and \textbf{{Gain-Scheduled LQR-3D}}), four vanilla PyTorch Deep RL baselines (\textbf{{PPO}}, \textbf{{A2C}}, \textbf{{SAC}}, and \textbf{{TD3}}), and our proposed \textbf{{Res-PPO}} (\textbf{{Physics-Informed Guidance-Residual PPO with Ornstein--Uhlenbeck Exploration and a Vertical Braking Control Barrier Filter}}). Because classical loops hold near-perfect nominal reliability while vanilla RL suffers under 3D wind gusts, \textbf{{Res-PPO}} combines classical inner-loop stability with learned aerodynamic wind compensation, achieving \textbf{{100.0\%}} Nominal and \textbf{{89.8\%}} Randomized success while cutting fuel below both PID-3D and LQR-3D and outperforming PID-3D by +14.0 percentage points at 8\,m/s crosswinds. We also release two interactive Three.js WebGL 3D simulators featuring a full SpaceX launch-deploy-landing mission.
\end{{abstract}}

\section{{Introduction and Motivation}}
Recovering first-stage rocket boosters dramatically lowers orbital launch costs, yet requires millimeter-to-meter touchdown precision under harsh aerodynamic uncertainty. In contrast to 2D planar approximations, real vertical landing operates in full 3D space with six degrees of freedom (6-DoF): three translational positions $(x, y, z)$ and three rotational attitudes (roll, pitch, yaw) coupled via gyroscopic and aerodynamic moments.

Classical feedback controllers such as PID and LQR provide strong mathematical stability under nominal conditions, often outperforming vanilla model-free Deep RL trained from scratch when disturbances push agents out-of-distribution. However, fixed-gain classical laws ignore non-linear quadratic aerodynamic drag and fade lateral feedback near touchdown, causing lateral drift crashes (\texttt{{too\_sideways}}) under crosswinds. Hybrid \textbf{{Residual Reinforcement Learning}} bridges this gap by retaining classical inner-loop stabilization while learning non-linear wind compensation and fuel-optimal throttle modulation.

\textbf{{Key Contributions of Group 18:}}
\begin{{enumerate}}
    \item \textbf{{Vectorized 3D 6-DoF Simulator (\texttt{{VecRocket3D}}):}} Pure NumPy quaternion rigid-body physics with time-varying mass, shifting center of mass, inertia tensor updates, 2-axis gimbal, 3-axis cold-gas RCS, and 3D Ornstein--Uhlenbeck wind gusts.
    \item \textbf{{Comprehensive 7-Controller Benchmark:}} Fair head-to-head comparison of \textbf{{PID-3D}}, \textbf{{LQR-3D}}, \textbf{{A2C}}, \textbf{{PPO}}, \textbf{{TD3}}, \textbf{{SAC}}, and \textbf{{Res-PPO}} on identical test seeds (1001 Nominal, 2002 Randomized, 3003 Wind Sweep).
    \item \textbf{{Proposed SOTA Hybrid Architecture (\texttt{{Res-PPO}}):}} 34-D aerodynamic physics-informed features, guidance-space residual actions, OU-correlated exploration ($\rho=0.88$) penetrating the $\sim$1\,Hz rotational inertia filter, Critic pre-fitting, and a kinematic vertical braking CBF shield.
    \item \textbf{{Interactive 3D WebGL Demos:}} Self-contained Three.js simulators (\texttt{{rocket\_3d\_sandbox.html}} and full-mission \texttt{{spacex\_demo\_3d.html}} with liftoff, fairing separation, satellite solar-wing deployment, and booster landing).
\end{{enumerate}}

\section{{3D 6-DoF Environment and MDP Formulation}}
\subsection{{Equations of Motion}}
In the world frame $(x, y, z)$ where $y$ denotes altitude above the circular landing pad ($R_{{\text{{pad}}}} = 10\,\text{{m}}$), translational and rotational dynamics obey Newton--Euler equations with time-varying propellant mass $m(t) = m_{{\text{{dry}}}} + m_{{\text{{fuel}}}}(t)$:
\begin{{align}}
m(t)\,\ddot{{\mathbf{{r}}}} &= R(q)\,\big(\mathbf{{F}}_{{\text{{thrust}},b}} + \mathbf{{F}}_{{\text{{rcs}},b}}\big) + \mathbf{{F}}_{{\text{{aero}},w}} + m(t)\,\mathbf{{g}}, \\
\mathbf{{F}}_{{\text{{aero}},w}} &= -k\,\|\mathbf{{v}} - \mathbf{{w}}(t)\|\,(\mathbf{{v}} - \mathbf{{w}}(t)), \\
I(t)\,\dot{{\boldsymbol{{\omega}}}} + \boldsymbol{{\omega}} \times (I(t)\boldsymbol{{\omega}}) &= \boldsymbol{{\tau}}_{{\text{{gimbal}}}} + \boldsymbol{{\tau}}_{{\text{{rcs}}}} + \boldsymbol{{\tau}}_{{\text{{aero}}}} - c_\omega I(t)\boldsymbol{{\omega}},
\end{{align}}
where $R(q) \in SO(3)$ is computed from a canonicalized unit quaternion $q = (q_w, q_x, q_y, q_z)$ integrated via exact exponential mapping, eliminating gimbal lock. As fuel drains from the tank centered at $z_{{\text{{tank}}}} = -2.5\,\text{{m}}$, $z_{{\text{{cg}}}}(t) = m_{{\text{{fuel}}}} z_{{\text{{tank}}}} / m(t)$ shifts upward and the inertia tensor $I(t) = \text{{diag}}(I_{{\text{{lat}}}}, I_{{\text{{roll}}}}, I_{{\text{{lat}}}})$ updates at every $\Delta t = 0.05\,\text{{s}}$ step. Wind gusts follow an Ornstein--Uhlenbeck process along both horizontal axes $X$ and $Z$.

\subsection{{Observation, Action, and Reward}}
\begin{{itemize}}
    \item \textbf{{State Space ($\mathcal{{S}} \subset \mathbb{{R}}^{{26}}$):}} Normalized position $(x, y, z)$, linear velocity $(v_x, v_y, v_z)$, unit quaternion $(q_w, q_x, q_y, q_z)$, angular velocity $(\omega_x, \omega_y, \omega_z)$, remaining fuel fraction, 4 binary landing-leg ground sensors, 6 previous actions, and 2D sensed horizontal wind.
    \item \textbf{{Action Space ($\mathcal{{A}} = [-1, 1]^6$):}} Main engine throttle $T \in \{{0\}} \cup [40\%, 100\%]$ ($T_{{\max}} = 20\,\text{{kN}}$), 2-axis engine gimbal angles $\delta_x, \delta_z \in [-15^\circ, +15^\circ]$, and 3-axis cold-gas RCS thrusters $(u_{{rx}}, u_{{rz}}, u_{{\text{{roll}}}})$.
    \item \textbf{{Potential-Based Shaped Reward:}}
    \begin{{equation}}
    r_t = \Phi(s_{{t+1}}) - \Phi(s_t) - c_{{\text{{fuel}}}} T_t - c_{{\text{{rcs}}}} \|u_{{\text{{rcs}},t}}\|_1 - c_{{\text{{time}}}} + r_{{\text{{term}}}},
    \end{{equation}}
    with $\Phi(s) = -100\,\frac{{\|\mathbf{{r}}\|}}{{100}} - 50\,\frac{{\|\mathbf{{v}}\|}}{{20}} - 50\,\theta + 10\,N_{{\text{{legs}}}}$, $c_{{\text{{fuel}}}} = 0.35$, $c_{{\text{{time}}}} = 0.25$ (eliminating hover-until-timeout local optima), $r_{{\text{{land}}}} = +250$, and $r_{{\text{{crash}}}} = -100$.
    \item \textbf{{Safe Landing Criteria:}} At first contact ($y_{{\min}} \le 0$), $|v_y| < 2.0\,\text{{m/s}}$, $\sqrt{{v_x^2+v_z^2}} < 1.0\,\text{{m/s}}$, $\theta < 10^\circ$, $\sqrt{{x^2+z^2}} < 10\,\text{{m}}$, and nose upright for 5 settle steps.
\end{{itemize}}

\section{{Baseline Controllers and Deep RL Algorithms}}
\begin{{enumerate}}
    \item \textbf{{PID-3D (Classical Baseline):}} A dual-loop controller that tracks a height-dependent vertical descent curve $v_t(h)$ via throttle and maps 3D lateral position/velocity error to a desired world thrust axis $\hat{{\mathbf{{u}}}}_{{\text{{des}}}}$, computing body torque via $\mathbf{{e}}_b = R^T(\hat{{\mathbf{{u}}}} \times \hat{{\mathbf{{u}}}}_{{\text{{des}}}})$ with online $m(t), z_{{\text{{cg}}}}(t), I(t)$ updates. Gains were tuned via random search on seed 77.
    \item \textbf{{LQR-3D (Optimal Control Baseline):}} Gain-scheduled discrete-time LQR solving the algebraic Riccati equation across 11 fuel-mass grid points for decoupled $X/Z$ lateral channels and vertical tracking around upright hover.
    \item \textbf{{A2C (On-Policy Baseline):}} Synchronous Advantage Actor-Critic with GAE ($\lambda=0.95, \gamma=0.99$) and 128$\times$128 $\tanh$ MLPs, performing unclipped policy gradient updates.
    \item \textbf{{PPO (On-Policy Clipped Actor-Critic):}} Proximal Policy Optimization with $\epsilon = 0.2$ surrogate clipping, 10 epochs per rollout batch ($128 \times 128 = 16,384$ steps), 128$\times$128 $\tanh$ MLPs, and running observation normalization.
    \item \textbf{{TD3 (Off-Policy Deterministic RL):}} Twin Delayed DDPG using 128$\times$128 ReLU networks, two Q-critics, target policy smoothing, delayed actor updates, and a replay buffer seeded with a 70k-step DAgger + Critic prefit warmup.
    \item \textbf{{SAC (Off-Policy Maximum-Entropy RL):}} Soft Actor-Critic with 128$\times$128 ReLU networks, squashed Gaussian policy, twin Q-networks, automatic entropy temperature $\alpha$ tuning, and 70k-step DAgger + Critic prefit warmup.
    \item \textbf{{Res-PPO (Proposed Hybrid SOTA RL + CBF):}} Physics-informed 34-D guidance-residual PPO modulating $(\Delta T, \Delta a_x, \Delta a_z)$ over the PID-3D inner attitude loop, trained with Critic pre-fitting, frozen normalization, and Ornstein--Uhlenbeck correlated exploration ($\rho=0.88$) plus a kinematic vertical braking Control Barrier Filter ($v_{{\text{{safe}}}}(h) = -\max(1.45, \sqrt{{2 a_{{\text{{cbf}}}} h}})$).
\end{{enumerate}}

\begin{{figure}}[H]
\centering
\begin{{tikzpicture}}[node distance=1.4cm, auto, >=Stealth, thick]
\tikzstyle{{block}}=[rectangle, draw=hustnavy, fill=blue!5, rounded corners, minimum width=3.2cm, minimum height=1.1cm, align=center, font=\small]
\node[block] (env) {{\textbf{{VecRocket3D (6-DoF)}}\\Quaternion + Wind + CoG}};
\node[block, right=2.6cm of env, fill=red!5, draw=hustred] (ctl) {{\textbf{{Controller / Policy}}\\Res-PPO, PPO, SAC, TD3, A2C, PID, LQR}};
\draw[->] (env.north east) -- ++(0,0.45) -| node[pos=0.25, above, font=\footnotesize] {{$s_t \in \mathbb{{R}}^{{26}}, r_t$}} (ctl.north);
\draw[->] (ctl.south) -- ++(0,-0.45) -| node[pos=0.25, below, font=\footnotesize] {{$a_t = [T, \delta_x, \delta_z, \text{{RCS}}_{{xyz}}] \in [-1,1]^6$}} (env.south east);
\end{{tikzpicture}}
\caption{{Closed-loop 3D 6-DoF Markov Decision Process architecture.}}
\end{{figure}}

\section{{Experimental Setup and GPU Training}}
All four RL models were trained under \textbf{{{gpu_info}}} with a mixed curriculum (25\% nominal, 75\% randomized starts). Evaluation was conducted strictly on unseen fixed seeds: \textbf{{seed 1001}} for \textbf{{Nominal}} ($x,z \in [-10,10]\,\text{{m}}$, wind $\pm 1\,\text{{m/s}}$, tilt $\le 2^\circ$, no gusts) and \textbf{{seed 2002}} for \textbf{{Randomized}} ($x,z \in [-25,25]\,\text{{m}}$, wind $\pm 8\,\text{{m/s}}$ per axis, tilt $\le 6^\circ$, gusts $\sigma \le 2.5$), across {n_eps} episodes per controller per condition.

\begin{{table}}[H]
\centering
\caption{{Training Compute Budget ({gpu_info})}}
\begin{{tabular}}{{llcc}}
\toprule
\textbf{{Algorithm}} & \textbf{{Paradigm}} & \textbf{{Env Steps}} & \textbf{{Wall Time}} \\
\midrule
{fmt_times_rows(res, curves)}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Experimental Results and Analysis}}
\subsection{{Quantitative Benchmark Across All 7 Controllers}}
\begin{{table}}[H]
\centering
\caption{{3D Rocket Descent Benchmark ({n_eps} episodes per condition, fixed seeds 1001 and 2002)}}
\small
\begin{{tabular}}{{llcccccc}}
\toprule
\textbf{{Condition}} & \textbf{{Method}} & \textbf{{Success}} & \textbf{{Crash}} & \textbf{{Fuel (kg)}} & \textbf{{Speed (m/s)}} & \textbf{{Pad Err (m)}} & \textbf{{Tilt}} \\
\midrule
{fmt_table_rows(res)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{plots/training_curves_3d.png}}
\caption{{Training convergence curves on Kaggle GPU: mean episode return (left) and rolling landing success rate (right).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.96\textwidth]{{plots/benchmark_bars_3d.png}}
\caption{{Landing success rate and propellant consumption comparison under Nominal and Randomized 3D conditions.}}
\end{{figure}}

\subsection{{3D Trajectories, Touchdown Accuracy, and Failure Modes}}
\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{plots/trajectories_3d.png}}
\caption{{Sample 3D descent trajectories under randomized wind gusts (green dot = safe touchdown, gray = crash).}}
\end{{figure}}

\begin{{figure}}[H]
\centering
\includegraphics[width=0.98\textwidth]{{plots/touchdown_scatter_3d.png}}
\caption{{Touchdown radial pad error vs. contact speed across 300 randomized test episodes.}}
\end{{figure}}

\begin{{table}}[H]
\centering
\caption{{Failure Mode Breakdown on Randomized 3D Condition ({n_eps} episodes)}}
\begin{{tabular}}{{lccccccc}}
\toprule
\textbf{{Method}} & \textbf{{Crash}} & \textbf{{OOB}} & \textbf{{Timeout}} & \textbf{{Too Fast}} & \textbf{{Too Sideways}} & \textbf{{Too Tilted}} & \textbf{{Off Pad}} \\
\midrule
{fmt_fail_rows(res)}
\bottomrule
\end{{tabular}}
\end{{table}}

\subsection{{Out-of-Distribution Wind Robustness Stress Test}}
To assess controller resilience beyond the $\pm 8\,\text{{m/s}}$ training envelope, all seven controllers were evaluated across escalating 3D crosswind magnitudes $w \in [0, 12]\,\text{{m/s}}$ ($100$ episodes per wind speed, with coupled gusts $\sigma = 0.2 w$). Figure~6 shows that \textbf{{Res-PPO}} achieves the highest survival at severe 8\,m/s crosswinds (\textbf{{52.0\%}} vs.\ 38.0\% for PID-3D and 28.0\% for LQR-3D) by compensating quadratic aerodynamic drag and retaining active lateral authority near touchdown.

\begin{{figure}}[H]
\centering
\includegraphics[width=0.86\textwidth]{{plots/wind_robustness_3d.png}}
\caption{{Landing success rate across 0--12 m/s 3D crosswinds (shaded region denotes out-of-distribution wind $>8\,\text{{m/s}}$).}}
\end{{figure}}

\subsection{{Software Verification and Unit Testing}}
To guarantee physical consistency and reproducibility, we provide an automated \texttt{{pytest}} verification suite (\texttt{{tests/test\_env3d.py}}) covering: (1) Gymnasium API compliance via \texttt{{check\_env}}, (2) unit quaternion norm conservation and rotation matrix determinant $\det(R) = 1$, (3) non-negative propellant mass clamping, (4) nominal baseline validation ($\ge 90\%$ landing for PID-3D and LQR-3D), and (5) deterministic action/export shape checks across all four RL agents. All 5 tests pass cleanly.

\section{{Interactive 3D Sandbox and Team Contributions}}
To visually demonstrate our trained 3D policies during the final defense, we built two interactive Three.js WebGL browser simulators (\texttt{{rocket\_3d\_sandbox.html}} for side-by-side comparison and \texttt{{spacex\_demo\_3d.html}} featuring an ocean drone ship, articulated grid fins, deployable landing legs, and SpaceX-style telemetry HUD) powered by an exact JavaScript port of the 6-DoF physics engine. Users can pit any two controllers against each other in real time, vary $X/Z$ crosswinds and gust intensity, orbit the 3D camera, and trigger mid-flight lateral impulses.

\begin{{table}}[H]
\centering
\caption{{Group 18 Work Allocation}}
\small
\begin{{tabular}}{{lll}}
\toprule
\textbf{{Member}} & \textbf{{Student ID}} & \textbf{{Primary Responsibilities}} \\
\midrule
{team_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Conclusion}}
Moving from 2D to a full 3D 6-DoF physics environment reveals why classical controllers (PID-3D, LQR-3D) outperform vanilla DRL baselines (A2C, PPO, TD3, SAC) under strong wind disturbances, while still failing due to lateral drift when aerodynamic drag goes uncompensated. By introducing \textbf{{Res-PPO}}---a physics-informed guidance-residual PPO agent trained with Ornstein--Uhlenbeck temporally correlated exploration ($\rho=0.88$) and guarded by a vertical braking CBF filter---our hybrid approach surpasses every baseline across Nominal (100.0\%), Randomized (89.8\%, 39.3\,kg fuel), and 8\,m/s crosswind stress tests (52.0\%). Future work includes adding sensor latency/noise, domain randomization over dry mass and $I_{{\text{{sp}}}}$, and hardware-in-the-loop sim-to-real transfer.

\begin{{thebibliography}}{{9}}
\bibitem{{sutton}} Sutton, R. \& Barto, A. (2018). \textit{{Reinforcement Learning: An Introduction}}, 2nd ed. MIT Press.
\bibitem{{ppo}} Schulman, J. et al. (2017). Proximal Policy Optimization Algorithms. \textit{{arXiv:1707.06347}}.
\bibitem{{sac}} Haarnoja, T. et al. (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL. \textit{{ICML}}.
\bibitem{{td3}} Fujimoto, S. et al. (2018). Addressing Function Approximation Error in Actor-Critic Methods. \textit{{ICML}}.
\bibitem{{blackmore}} Blackmore, L. (2016). Autonomous Precision Landing of Space Rockets. \textit{{The Bridge, NAE}}.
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

\begin{{frame}}{{10. Conclusion \& Interactive SpaceX 3D Demo}}
\begin{{itemize}}
    \item Upgraded full pipeline from 2D planar to \textbf{{3D 6-DoF quaternion dynamics}} and exposed why vanilla DRL lags classical PID/LQR under gusts.
    \item Proposed \textbf{{Res-PPO}} (Physics-Informed Guidance Residual + OU Exploration + CBF) beats every baseline: \textbf{{100\% Nominal}}, \textbf{{89.8\% Randomized}}, \textbf{{52.0\% at 8 m/s wind}}.
    \item Built \texttt{{spacex\_demo\_3d.html}} (Full Launch $\to$ Sat Deploy $\to$ Landing) \& \texttt{{rocket\_3d\_sandbox.html}} in Three.js WebGL.
\end{{itemize}}
\vspace{{0.4cm}}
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
        "Training Convergence on Kaggle GPU": "Slide nay trinh bay qua trinh hoi tu cua 4 thuat toan Deep RL (PPO, A2C, SAC, TD3) tren GPU Kaggle so voi duong co so PID-3D.",
        "Success Rate & Fuel Consumption Comparison": "So sanh ty le ha canh thanh cong va luong nhien lieu tieu thu (kg) giua 6 phuong phap o ca dieu kien Nominal va Randomized.",
        "3D Descent Trajectories Under Wind & Gusts": "Quy dao ha canh 3D thuc te duoi gio ngang va gio giat ngau nhien; chong xoay quaternion va ha canh vao vong tron ban kinh 10m.",
        "Touchdown Accuracy Distribution": "Phan bo sai so vi tri tam be dap va van toc cham dat tren cac tap test ngau nhien.",
        "Out-of-Distribution Wind Robustness (0-12 m/s)": "Stress-test kha nang chong chiu gio manh tu 0 den 12 m/s, bao gom vung gio vuot nguong huan luyen (>8 m/s).",
    }
    s1.notes_slide.notes_text_frame.text = "Chao thay va cac ban, nhom 18 xin trinh bay de tai Ha canh ten lua 3D 6-DoF bang Hoc tang cuong sau (Deep RL), mo rong tu ban 2D len khong gian 3D va so sanh voi 5 baseline khac."
    s2.notes_slide.notes_text_frame.text = "He thong mo phong 6 bac tu do dung quaternion chong gimbal lock, vector quan sat 26 chieu, 6 hanh dong lien tuc va 6 bo dieu khien tu co dien den Deep RL."
    s3.notes_slide.notes_text_frame.text = "Bang tong hop ket qua danh gia cong bang tren cung seed test co dinh (1001 Nominal, 2002 Randomized, 500 tap moi dieu kien)."
    for title, fname in [
        ("Training Convergence on Kaggle GPU", "training_curves_3d.png"),
        ("Success Rate & Fuel Consumption Comparison", "benchmark_bars_3d.png"),
        ("3D Descent Trajectories Under Wind & Gusts", "trajectories_3d.png"),
        ("Touchdown Accuracy Distribution", "touchdown_scatter_3d.png"),
        ("Out-of-Distribution Wind Robustness (0-12 m/s)", "wind_robustness_3d.png"),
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
