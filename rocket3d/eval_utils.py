"""Fair evaluation and visualization utilities for 3D Rocket Descent controllers."""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .env3d import VecRocket3D, LANDED, CRASH, OOB, TIMEOUT, quat_to_rotmat
from .config import Rocket3DConfig


def evaluate_controller(
    ctl,
    cfg: Rocket3DConfig,
    mode: str,
    seed: int,
    n_episodes: int = 500,
    n_envs: int = 50,
    record_trajs: int = 8,
    env_kwargs: dict | None = None,
) -> dict:
    """Evaluate a controller deterministically on fixed test episodes."""
    env = VecRocket3D(n_envs=n_envs, cfg=cfg, mode=mode, seed=seed, **(env_kwargs or {}))
    if hasattr(ctl, "reset"):
        ctl.reset()
    obs = env.get_obs()

    results: list[dict] = []
    # Track trajectories for first `record_trajs` envs from step 0 until their first done
    traj_active = np.zeros(n_envs, dtype=bool)
    traj_active[: min(record_trajs, n_envs)] = True
    traj_buf: list[list[list[float]]] = [[] for _ in range(min(record_trajs, n_envs))]
    traj_meta: list[dict] = [{} for _ in range(min(record_trajs, n_envs))]

    while len(results) < n_episodes:
        for i in range(len(traj_buf)):
            if traj_active[i]:
                R = quat_to_rotmat(env.quat[i : i + 1])[0]
                tilt_deg = float(np.rad2deg(np.arccos(np.clip(R[1, 1], -1.0, 1.0))))
                traj_buf[i].append(
                    [
                        float(env.pos[i, 0]),
                        float(env.pos[i, 1]),
                        float(env.pos[i, 2]),
                        tilt_deg,
                        float(env.prev_act[i, 0]),
                    ]
                )

        act = ctl.act(obs)
        obs, _, done, infos = env.step(act)
        if np.any(done) and hasattr(ctl, "reset"):
            ctl.reset(done)

        for info in infos:
            idx = info["env_idx"]
            if idx < len(traj_buf) and traj_active[idx]:
                traj_active[idx] = False
                traj_meta[idx] = {"outcome": info["outcome"], "fuel_used": info["fuel_used"], "pad_error": info["pad_error"]}
            results.append(info)

    results = results[:n_episodes]
    landed = [r for r in results if r["outcome"] == LANDED]
    crashed = [r for r in results if r["outcome"] == CRASH]
    oobs = [r for r in results if r["outcome"] == OOB]
    timeouts = [r for r in results if r["outcome"] == TIMEOUT]

    def safe_mean(vals):
        return float(np.mean(vals)) if vals else 0.0

    def safe_std(vals):
        return float(np.std(vals)) if vals else 0.0

    return {
        "n_episodes": n_episodes,
        "success_rate": len(landed) / n_episodes * 100.0,
        "crash_rate": len(crashed) / n_episodes * 100.0,
        "oob_rate": len(oobs) / n_episodes * 100.0,
        "timeout_rate": len(timeouts) / n_episodes * 100.0,
        "fuel_mean": safe_mean([r["fuel_used"] for r in landed]),
        "fuel_std": safe_std([r["fuel_used"] for r in landed]),
        "touchdown_speed_mean": safe_mean([r["touchdown_speed"] for r in landed]),
        "pad_error_mean": safe_mean([r["pad_error"] for r in landed]),
        "tilt_deg_mean": safe_mean([r["tilt_deg"] for r in landed]),
        "fail_breakdown": {
            "too_fast": sum(1 for r in crashed if r["fast"]),
            "too_sideways": sum(1 for r in crashed if r["side"]),
            "too_tilted": sum(1 for r in crashed if r["tilted"]),
            "off_pad": sum(1 for r in crashed if r["offpad"]),
            "toppled": sum(1 for r in crashed if r["nose_low"]),
        },
        "sample_points": [
            {
                "pad_error": float(r["pad_error"]),
                "speed": float(r["touchdown_speed"]),
                "landed": r["outcome"] == LANDED,
            }
            for r in results[:300]
        ],
        "trajectories": [{"points": traj_buf[i], "meta": traj_meta[i]} for i in range(len(traj_buf))],
    }


COLORS = {
    "Res-PPO": "#0284C7",
    "PPO": "#0B2A5B",
    "SAC": "#059669",
    "TD3": "#D97706",
    "A2C": "#7C3AED",
    "PID-3D": "#C8102E",
    "LQR-3D": "#4B5563",
}


def evaluate_wind_sweep(
    controllers: dict,
    cfg: Rocket3DConfig,
    wind_levels: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0),
    n_episodes: int = 100,
    seed: int = 3003,
) -> dict:
    """Stress-test all controllers across escalating 3D crosswind speeds (including OOD > 8 m/s)."""
    sweep = {name: {"winds": list(wind_levels), "success": [], "fuel": []} for name in controllers}
    for w in wind_levels:
        for name, ctl in controllers.items():
            env = VecRocket3D(n_envs=50, cfg=cfg, mode="randomized", seed=seed + int(w * 10))
            if hasattr(ctl, "reset"):
                ctl.reset()
            # Override wind on initial reset & subsequent resets via fixed crosswind vector
            def _fix_wind(e):
                ang = e.rng.uniform(0, 2 * np.pi, size=e.n_envs)
                e.wind[:, 0] = w * np.cos(ang)
                e.wind[:, 1] = w * np.sin(ang)
                e.gust_sigma[:] = 0.2 * w
            _fix_wind(env)
            obs = env.get_obs()
            res = []
            while len(res) < n_episodes:
                act = ctl.act(obs)
                obs, _, done, infos = env.step(act)
                if np.any(done):
                    if hasattr(ctl, "reset"):
                        ctl.reset(done)
                    _fix_wind(env)
                    obs = env.get_obs()
                res.extend(infos)
            res = res[:n_episodes]
            landed = [r for r in res if r["outcome"] == LANDED]
            sweep[name]["success"].append(len(landed) / n_episodes * 100.0)
            sweep[name]["fuel"].append(float(np.mean([r["fuel_used"] for r in landed])) if landed else 0.0)
    return sweep


def generate_plots(results: dict, curves: dict, out_dir: str, wind_sweep: dict | None = None):
    """Generate HUST-styled comparison plots for report and slides."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    algos = list(results["randomized"].keys())

    # 1. Training curves (episode return & rolling success rate)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    for name, cdata in curves.items():
        steps_m = np.array(cdata["steps"]) / 1e6
        ret = np.array(cdata["return"])
        succ = np.array(cdata["success"])
        col = COLORS.get(name, "#333333")
        axes[0].plot(steps_m, ret, label=name, color=col, linewidth=1.8)
        axes[1].plot(steps_m, succ, label=name, color=col, linewidth=1.8)

    pid_rand = results["randomized"]["PID-3D"]["success_rate"]
    axes[1].axhline(pid_rand, color=COLORS["PID-3D"], linestyle="--", linewidth=1.3, label=f"PID-3D ({pid_rand:.1f}%)")
    axes[0].set_title("3D Training: Mean Episode Return")
    axes[0].set_xlabel("Environment Steps (millions)")
    axes[0].set_ylabel("Episode Return")
    axes[0].legend(frameon=True, fontsize=8)
    axes[1].set_title("3D Training: Rolling Success Rate (%)")
    axes[1].set_xlabel("Environment Steps (millions)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_ylim(-2, 104)
    axes[1].legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curves_3d.png"))
    plt.close(fig)

    # 2. Bar chart: Success rate & Fuel consumption (Nominal vs Randomized)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
    x = np.arange(len(algos))
    w = 0.36
    nom_succ = [results["nominal"][a]["success_rate"] for a in algos]
    rnd_succ = [results["randomized"][a]["success_rate"] for a in algos]
    axes[0].bar(x - w / 2, nom_succ, w, label="Nominal", color="#0B2A5B")
    axes[0].bar(x + w / 2, rnd_succ, w, label="Randomized (Wind+Gusts)", color="#C8102E")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(algos, rotation=15)
    axes[0].set_ylim(0, 112)
    axes[0].set_ylabel("Landing Success Rate (%)")
    axes[0].set_title("3D Landing Success Rate Comparison")
    axes[0].legend()
    for i, (v1, v2) in enumerate(zip(nom_succ, rnd_succ)):
        axes[0].text(i - w / 2, v1 + 1.5, f"{v1:.1f}", ha="center", fontsize=7.5)
        axes[0].text(i + w / 2, v2 + 1.5, f"{v2:.1f}", ha="center", fontsize=7.5)

    nom_fuel = [results["nominal"][a]["fuel_mean"] for a in algos]
    rnd_fuel = [results["randomized"][a]["fuel_mean"] for a in algos]
    axes[1].bar(x - w / 2, nom_fuel, w, label="Nominal", color="#0B2A5B")
    axes[1].bar(x + w / 2, rnd_fuel, w, label="Randomized (Wind+Gusts)", color="#C8102E")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(algos, rotation=15)
    axes[1].set_ylabel("Fuel Used per Landing (kg)")
    axes[1].set_title("Fuel Efficiency Comparison")
    axes[1].legend()
    for i, (v1, v2) in enumerate(zip(nom_fuel, rnd_fuel)):
        if v1 > 0:
            axes[1].text(i - w / 2, v1 + 0.6, f"{v1:.1f}", ha="center", fontsize=7.5)
        if v2 > 0:
            axes[1].text(i + w / 2, v2 + 0.6, f"{v2:.1f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "benchmark_bars_3d.png"))
    plt.close(fig)

    # 3. 3D Trajectory comparison (Top SOTA RL vs Vanilla RL vs PID-3D)
    fig = plt.figure(figsize=(11.5, 4.8), dpi=200)
    show_algos = [a for a in ("Res-PPO", "SAC", "PID-3D") if a in results["randomized"]]
    if "Res-PPO" not in show_algos:
        show_algos = [a for a in ("PPO", "SAC", "PID-3D") if a in results["randomized"]]
    for idx, name in enumerate(show_algos, start=1):
        ax = fig.add_subplot(1, len(show_algos), idx, projection="3d")
        trajs = results["randomized"][name]["trajectories"]
        for t in trajs:
            pts = np.array(t["points"])
            if len(pts) < 2:
                continue
            ok = t["meta"].get("outcome") == LANDED
            ax.plot(pts[:, 0], pts[:, 2], pts[:, 1], color=COLORS.get(name, "#333") if ok else "#9CA3AF", linewidth=1.3, alpha=0.85)
            ax.scatter([pts[-1, 0]], [pts[-1, 2]], [pts[-1, 1]], color="#059669" if ok else "#DC2626", s=18)
        # Draw landing pad circle
        ang = np.linspace(0, 2 * np.pi, 60)
        ax.plot(10 * np.cos(ang), 10 * np.sin(ang), np.zeros_like(ang), color="#111827", linewidth=1.2)
        ax.set_title(f"{name} (Randomized 3D)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Z (m)")
        ax.set_zlabel("Alt Y (m)")
        ax.set_xlim(-30, 30)
        ax.set_ylim(-30, 30)
        ax.set_zlim(0, 185)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "trajectories_3d.png"))
    plt.close(fig)

    # 4. Touchdown accuracy scatter (pad error vs speed) for up to 4 algos
    sc_algos = [a for a in ("Res-PPO", "PPO", "SAC", "PID-3D") if a in results["randomized"]]
    if "Res-PPO" not in sc_algos:
        sc_algos = [a for a in ("PPO", "SAC", "TD3", "PID-3D") if a in results["randomized"]]
    fig, axes = plt.subplots(1, len(sc_algos), figsize=(3.2 * len(sc_algos), 3.6), dpi=200, sharey=True)
    if len(sc_algos) == 1:
        axes = [axes]
    for ax, name in zip(axes, sc_algos):
        pts = results["randomized"][name]["sample_points"]
        lx = [p["pad_error"] for p in pts if p["landed"]]
        ly = [p["speed"] for p in pts if p["landed"]]
        cx = [p["pad_error"] for p in pts if not p["landed"]]
        cy = [p["speed"] for p in pts if not p["landed"]]
        ax.scatter(lx, ly, s=9, alpha=0.55, color=COLORS.get(name, "#0B2A5B"), label="landed")
        if cx:
            ax.scatter(cx, cy, s=11, alpha=0.55, color="#9CA3AF", marker="x", label="crash")
        ax.axvline(10.0, color="#374151", linestyle="--", linewidth=0.9)
        ax.axhline(2.0, color="#374151", linestyle="--", linewidth=0.9)
        ax.set_title(name)
        ax.set_xlabel("Radial Pad Error (m)")
        ax.set_xlim(0, 14)
        ax.set_ylim(0.4, 2.6)
        ax.legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("Touchdown Speed (m/s)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "touchdown_scatter_3d.png"))
    plt.close(fig)

    # 5. Wind robustness stress test curve
    if wind_sweep:
        fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
        for name, sdata in wind_sweep.items():
            ls = "--" if name in ("PID-3D", "LQR-3D") else "-"
            ax.plot(sdata["winds"], sdata["success"], marker="o", linestyle=ls, linewidth=2.0, color=COLORS.get(name, "#333"), label=name)
        ax.axvspan(8.0, max(next(iter(wind_sweep.values()))["winds"]), color="#fee2e2", alpha=0.4, label="OOD Wind (>8 m/s)")
        ax.set_title("3D Wind Robustness Stress Test (0 to 12 m/s Crosswinds)")
        ax.set_xlabel("Crosswind Speed Magnitude (m/s)")
        ax.set_ylabel("Landing Success Rate (%)")
        ax.set_ylim(-3, 105)
        ax.legend(ncol=2, fontsize=8.5, frameon=True)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "wind_robustness_3d.png"))
        plt.close(fig)

    # 6. Ablation Study & Sim-to-Real Robustness (50ms Delay + Mass/Thrust Uncertainty)
    ablation = results.get("ablation")
    sim2real = results.get("sim2real")
    if ablation and sim2real:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=200)
        ab_names = list(ablation.keys())
        ab_rand = [ablation[k]["randomized"]["success_rate"] for k in ab_names]
        ab_s2r = [ablation[k]["sim2real"]["success_rate"] for k in ab_names]
        xa = np.arange(len(ab_names))
        axes[0].bar(xa - 0.18, ab_rand, 0.35, label="Randomized (±8 m/s)", color="#0B2A5B")
        axes[0].bar(xa + 0.18, ab_s2r, 0.35, label="Sim2Real (50ms Lag + ±20% Mass)", color="#0284C7")
        axes[0].set_xticks(xa)
        axes[0].set_xticklabels(ab_names, rotation=12, fontsize=8.5)
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel("Landing Success Rate (%)")
        axes[0].set_title("Res-PPO Ablation Study: Component Contribution")
        axes[0].legend(fontsize=8)
        for i, (v1, v2) in enumerate(zip(ab_rand, ab_s2r)):
            axes[0].text(i - 0.18, v1 + 1.5, f"{v1:.1f}", ha="center", fontsize=7.5)
            axes[0].text(i + 0.18, v2 + 1.5, f"{v2:.1f}", ha="center", fontsize=7.5)

        s_names = list(sim2real.keys())
        s_vals = [sim2real[k]["success_rate"] for k in s_names]
        s_cols = [COLORS.get(k, "#4B5563") for k in s_names]
        xs = np.arange(len(s_names))
        axes[1].bar(xs, s_vals, 0.55, color=s_cols)
        axes[1].set_xticks(xs)
        axes[1].set_xticklabels(s_names, rotation=12, fontsize=9)
        axes[1].set_ylim(0, 112)
        axes[1].set_ylabel("Landing Success Rate (%)")
        axes[1].set_title("Sim-to-Real Stress Test (50ms Delay + ±20% Mass + Gusts)")
        for i, v in enumerate(s_vals):
            axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "ablation_sim2real_3d.png"))
        plt.close(fig)
