# 3D 6-DoF Rocket Descent Using Reinforcement Learning

**Group 18 — Introduction to Artificial Intelligence (Hanoi University of Science and Technology - HUST)**  
**Instructor:** Prof. Pham Van Hai

| Member | Student ID |
|---|---|
| Nguyễn Anh Triết | 202517064 |
| Lê Quang Huy | 20235503 |
| Nguyễn Lê Đức Anh | 20235472 |
| Nguyễn Ngọc Linh | 20235520 |
| Nguyễn Tuấn Sơn | 202416748 |

---

## Overview

This repository upgrades our rocket landing project to a **full 3D 6-DoF rigid-body physics environment** (`VecRocket3D` / `RocketLanding3DEnv`) and benchmarks **six controllers** across identical fixed test seeds (**Nominal** seed `1001` and **Randomized 3D Wind & Gusts** seed `2002`):

- **Classical Control Baselines:**
  - `PID-3D`: Dual-loop vertical glideslope + quaternion attitude controller with online mass, center of gravity ($z_{\text{cg}}$), and inertia updates (random-search tuned on seed `77`).
  - `LQR-3D`: Gain-scheduled discrete-time Linear Quadratic Regulator solving the algebraic Riccati equation across 11 propellant-mass bins.
- **Deep Reinforcement Learning (PyTorch GPU):**
  - `PPO`: Proximal Policy Optimization (clipped surrogate $\epsilon = 0.2$, GAE $\lambda = 0.95$).
  - `A2C`: Synchronous Advantage Actor-Critic (unclipped on-policy baseline).
  - `SAC`: Soft Actor-Critic (off-policy maximum-entropy RL with automatic $\alpha$ tuning).
  - `TD3`: Twin Delayed DDPG (off-policy deterministic actor-critic with target smoothing).

## Project Structure

```text
rocket_landing_3d/
├── rocket3d/
│   ├── config.py           # 3D physics, reward, and initial condition ranges
│   ├── env3d.py            # Vectorized 6-DoF quaternion rigid-body sim + Gymnasium wrapper
│   ├── controllers.py      # PID-3D and gain-scheduled LQR-3D baselines
│   ├── agents.py           # PyTorch GPU implementations of PPO, A2C, SAC, TD3
│   └── eval_utils.py       # Fair multi-seed evaluation & matplotlib figure generators
├── train_benchmark.py      # End-to-end GPU training & 6-controller evaluation script
├── push_kaggle.py          # Packages code into a self-contained Kaggle GPU notebook & pushes
├── pull_kaggle.py          # Checks Kaggle status & downloads trained artifacts
├── build_sandbox.py        # Generates interactive Three.js 3D WebGL comparison sandbox
├── build_spacex_demo.py    # Generates SpaceX-style 3D Falcon recovery WebGL demo
├── build_deliverables.py   # Compiles LaTeX report (PDF), Beamer slides (PDF), and PPTX
├── rocket_3d_sandbox.html  # Interactive 3D browser demo (open directly in any browser)
├── spacex_demo_3d.html     # Epic SpaceX-style 3D mission demo (drone ship, legs, fins, HUD)
├── report/main.pdf         # HUST course project LaTeX report
└── slides/                 # Presentation slides (slides.pdf & Rocket_3D_RL_Group18.pptx)
```

## Quick Start

```bash
pip install -r requirements.txt

# Local CPU smoke test
python train_benchmark.py --quick --out-dir outputs_quick

# Full GPU training & benchmark (or run on Kaggle GPU via push_kaggle.py)
python train_benchmark.py --out-dir outputs

# Rebuild interactive 3D sandbox and HUST report/slides from outputs/
python build_sandbox.py --policies outputs/policies_3d.json --out rocket_3d_sandbox.html
python build_deliverables.py --outputs-dir outputs
```
