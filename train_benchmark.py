"""Train PPO, A2C, SAC, TD3 on GPU and benchmark against PID-3D and LQR-3D."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import deque

import numpy as np
import torch

from rocket3d.config import Rocket3DConfig, RANDOMIZED_RANGE, NOMINAL_RANGE
from rocket3d.env3d import VecRocket3D, LANDED
from rocket3d.controllers import PID3DController, LQR3DController, DEFAULT_PID_PARAMS
from rocket3d.agents import PPOAgent, A2CAgent, SACAgent, TD3Agent
from rocket3d.eval_utils import evaluate_controller, generate_plots


def tune_pid_3d(cfg: Rocket3DConfig, n_trials: int = 30, n_eps: int = 100, seed: int = 77) -> dict:
    """Quick random-search tuning on seed 77 (never on test seeds 1001/2002)."""
    rng = np.random.default_rng(seed)
    best_params = dict(DEFAULT_PID_PARAMS)
    best_score = -1e9
    for t in range(n_trials):
        if t == 0:
            cand = dict(DEFAULT_PID_PARAMS)
        else:
            cand = {
                "a_dec": float(rng.uniform(1.3, 2.3)),
                "v_floor": float(rng.uniform(1.1, 1.7)),
                "kp_v": float(rng.uniform(8.0, 18.0)),
                "ki_v": float(rng.uniform(0.1, 0.8)),
                "kx": float(rng.uniform(0.18, 0.45)),
                "kvx": float(rng.uniform(0.45, 1.15)),
                "theta_max": float(rng.uniform(0.45, 0.75)),
                "kp_th": float(rng.uniform(10.0, 20.0)),
                "kd_th": float(rng.uniform(5.5, 11.0)),
                "kd_roll": float(rng.uniform(2.5, 6.0)),
                "h_fade": float(rng.uniform(1.5, 3.5)),
                "off_thr": float(rng.uniform(0.2, 0.38)),
            }
        ctl = PID3DController(cfg, cand, n_envs=50)
        res = evaluate_controller(ctl, cfg, mode="randomized", seed=seed + 10, n_episodes=n_eps, n_envs=50, record_trajs=0)
        score = res["success_rate"] - 0.1 * res["pad_error_mean"] - 0.05 * res["fuel_mean"]
        if score > best_score:
            best_score = score
            best_params = cand
    return best_params


def train_on_policy(agent_cls, cfg: Rocket3DConfig, device: torch.device, total_steps: int, n_envs: int, rollout_steps: int, seed: int):
    env = VecRocket3D(n_envs=n_envs, cfg=cfg, mode="mixed", nominal_prob=0.25, seed=seed)
    agent = agent_cls(cfg.obs_dim, cfg.act_dim, device)

    obs = env.get_obs()
    ep_rets = np.zeros(n_envs, dtype=np.float64)
    hist_ret = deque(maxlen=400)
    hist_succ = deque(maxlen=400)
    curve = {"steps": [], "return": [], "success": []}

    obs_buf = torch.zeros((rollout_steps, n_envs, cfg.obs_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((rollout_steps, n_envs, cfg.act_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)

    steps_per_iter = n_envs * rollout_steps
    n_iters = max(1, total_steps // steps_per_iter)
    log_every = max(1, n_iters // 40)
    t0 = time.time()
    best_score = -1e9
    best_snap = None

    for it in range(1, n_iters + 1):
        for t in range(rollout_steps):
            x, a, logp, val = agent.sample_step(obs)
            obs_buf[t] = x
            act_buf[t] = a
            logp_buf[t] = logp
            val_buf[t] = val

            next_obs, rew, done, infos = env.step(a.cpu().numpy())
            ep_rets += rew
            rew_buf[t] = torch.as_tensor(rew * agent.reward_scale, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done.astype(np.float32), dtype=torch.float32, device=device)

            for info in infos:
                idx = info["env_idx"]
                hist_ret.append(float(ep_rets[idx]))
                hist_succ.append(100.0 if info["outcome"] == LANDED else 0.0)
                ep_rets[idx] = 0.0
            obs = next_obs

        stats = agent.update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, obs, it / n_iters)
        cur_steps = it * steps_per_iter
        if it % log_every == 0 or it == n_iters:
            mr = float(np.mean(hist_ret)) if hist_ret else 0.0
            ms = float(np.mean(hist_succ)) if hist_succ else 0.0
            curve["steps"].append(cur_steps)
            curve["return"].append(mr)
            curve["success"].append(ms)
            if len(hist_succ) >= 100:
                sc = ms * 10.0 + mr
                if sc > best_score:
                    best_score = sc
                    best_snap = agent.get_snapshot()
            print(f"[{agent.name}] step={cur_steps:>9,d}/{total_steps:,d} ret={mr:7.1f} succ={ms:5.1f}% pg={stats['pg_loss']:.4f} t={time.time()-t0:.1f}s")

    if best_snap is not None:
        agent.load_snapshot(best_snap)
    return agent, curve, time.time() - t0


def train_off_policy(agent_cls, cfg: Rocket3DConfig, device: torch.device, total_steps: int, n_envs: int, grad_steps_per_iter: int, seed: int):
    env = VecRocket3D(n_envs=n_envs, cfg=cfg, mode="mixed", nominal_prob=0.25, seed=seed)
    agent = agent_cls(cfg.obs_dim, cfg.act_dim, device)

    obs = env.get_obs()
    ep_rets = np.zeros(n_envs, dtype=np.float64)
    hist_ret = deque(maxlen=400)
    hist_succ = deque(maxlen=400)
    curve = {"steps": [], "return": [], "success": []}

    warmup_steps = min(20_000, max(1_000, total_steps // 20))
    n_iters = max(1, total_steps // n_envs)
    log_every = max(1, n_iters // 40)
    t0 = time.time()
    best_score = -1e9
    best_snap = None

    for it in range(1, n_iters + 1):
        cur_steps = it * n_envs
        agent.obs_rms.update(obs)
        if cur_steps < warmup_steps:
            act = np.random.uniform(-1.0, 1.0, size=(n_envs, cfg.act_dim)).astype(np.float32)
        else:
            act = agent.act(obs, deterministic=False)

        next_obs, rew, done, infos = env.step(act)
        ep_rets += rew

        # Note: env.step auto-resets done envs inside `next_obs`, so treat done transitions cleanly
        agent.buffer.add_batch(
            obs.astype(np.float32),
            act.astype(np.float32),
            (rew * agent.reward_scale).astype(np.float32),
            next_obs.astype(np.float32),
            done.astype(np.float32),
        )

        for info in infos:
            idx = info["env_idx"]
            hist_ret.append(float(ep_rets[idx]))
            hist_succ.append(100.0 if info["outcome"] == LANDED else 0.0)
            ep_rets[idx] = 0.0

        obs = next_obs

        if cur_steps >= warmup_steps:
            for _ in range(grad_steps_per_iter):
                agent.update_step()

        if it % log_every == 0 or it == n_iters:
            mr = float(np.mean(hist_ret)) if hist_ret else 0.0
            ms = float(np.mean(hist_succ)) if hist_succ else 0.0
            curve["steps"].append(cur_steps)
            curve["return"].append(mr)
            curve["success"].append(ms)
            if len(hist_succ) >= 100:
                sc = ms * 10.0 + mr
                if sc > best_score:
                    best_score = sc
                    best_snap = agent.get_snapshot()
            print(f"[{agent.name}] step={cur_steps:>9,d}/{total_steps:,d} ret={mr:7.1f} succ={ms:5.1f}% buf={agent.buffer.size:,d} t={time.time()-t0:.1f}s")

    if best_snap is not None:
        agent.load_snapshot(best_snap)
    return agent, curve, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke test on CPU")
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = Rocket3DConfig()

    if args.quick:
        ppo_steps, a2c_steps, off_steps = 65_536, 49_152, 8_192
        pid_trials, eval_eps = 3, 40
    else:
        ppo_steps, a2c_steps, off_steps = 16_384_000, 10_485_760, 2_560_000
        pid_trials, eval_eps = 35, 500

    print("Tuning PID-3D on seed 77...")
    pid_params = tune_pid_3d(cfg, n_trials=pid_trials, n_eps=40 if args.quick else 100, seed=77)
    print("Best PID-3D params:", pid_params)

    curves = {}
    train_times = {}
    agents = {}

    ppo_agent, curves["PPO"], train_times["PPO"] = train_on_policy(PPOAgent, cfg, device, ppo_steps, n_envs=128, rollout_steps=128, seed=101)
    agents["PPO"] = ppo_agent

    a2c_agent, curves["A2C"], train_times["A2C"] = train_on_policy(A2CAgent, cfg, device, a2c_steps, n_envs=128, rollout_steps=16, seed=102)
    agents["A2C"] = a2c_agent

    sac_agent, curves["SAC"], train_times["SAC"] = train_off_policy(SACAgent, cfg, device, off_steps, n_envs=64, grad_steps_per_iter=2, seed=103)
    agents["SAC"] = sac_agent

    td3_agent, curves["TD3"], train_times["TD3"] = train_off_policy(TD3Agent, cfg, device, off_steps, n_envs=64, grad_steps_per_iter=2, seed=104)
    agents["TD3"] = td3_agent

    controllers = {
        "PPO": ppo_agent,
        "SAC": sac_agent,
        "TD3": td3_agent,
        "A2C": a2c_agent,
        "PID-3D": PID3DController(cfg, pid_params, n_envs=50),
        "LQR-3D": LQR3DController(cfg),
    }

    results = {"nominal": {}, "randomized": {}, "train_times_sec": train_times, "device": str(device)}
    if device.type == "cuda":
        results["gpu_name"] = torch.cuda.get_device_name(0)

    for mode, seed in (("nominal", 1001), ("randomized", 2002)):
        print(f"\n=== Evaluating {mode.upper()} ({eval_eps} episodes, seed={seed}) ===")
        for name, ctl in controllers.items():
            res = evaluate_controller(ctl, cfg, mode=mode, seed=seed, n_episodes=eval_eps, n_envs=50, record_trajs=8)
            results[mode][name] = res
            print(
                f"{name:8s} | succ={res['success_rate']:5.1f}% crash={res['crash_rate']:5.1f}% "
                f"fuel={res['fuel_mean']:5.1f}+-{res['fuel_std']:4.1f}kg spd={res['touchdown_speed_mean']:4.2f}m/s "
                f"err={res['pad_error_mean']:4.2f}m tilt={res['tilt_deg_mean']:4.2f}deg"
            )

    with open(os.path.join(args.out_dir, "results_3d.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)

    with open(os.path.join(args.out_dir, "curves_3d.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f)

    cfg_dict = cfg.to_dict()
    cfg_dict["nominal"] = {k: list(v) for k, v in NOMINAL_RANGE.items()}
    cfg_dict["randomized"] = {k: list(v) for k, v in RANDOMIZED_RANGE.items()}
    policies_export = {
        "cfg": cfg_dict,
        "pid": pid_params,
        "rl": {name: ag.export_policy() for name, ag in agents.items()},
    }
    with open(os.path.join(args.out_dir, "policies_3d.json"), "w", encoding="utf-8") as f:
        json.dump(policies_export, f)

    generate_plots(results, curves, os.path.join(args.out_dir, "plots"))
    print("Saved results, policies, and plots to", args.out_dir)


if __name__ == "__main__":
    main()
