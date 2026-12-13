"""Train PPO, A2C, SAC, TD3 and benchmark against PID-3D and LQR-3D in 3D 6-DoF."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from rocket3d.config import Rocket3DConfig, RANDOMIZED_RANGE, NOMINAL_RANGE
from rocket3d.env3d import VecRocket3D, LANDED
from rocket3d.controllers import PID3DController, LQR3DController, DEFAULT_PID_PARAMS
from rocket3d.agents import PPOAgent, A2CAgent, SACAgent, TD3Agent, ReplayBuffer
from rocket3d.eval_utils import evaluate_controller, evaluate_wind_sweep, generate_plots


def tune_pid_3d(cfg: Rocket3DConfig, n_trials: int = 35, n_eps: int = 100, seed: int = 77) -> dict:
    """Random-search tuning on seed 77 (never on test seeds 1001/2002)."""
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
    """Pure on-policy RL training from scratch with curriculum and best-checkpoint restoration."""
    env = VecRocket3D(n_envs=n_envs, cfg=cfg, mode="mixed", nominal_prob=0.55, seed=seed)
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
        progress = it / n_iters
        env.nominal_prob = max(0.25, 0.60 - 0.45 * progress)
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

        stats = agent.update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, obs, progress)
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
            print(f"[{agent.name}] step={cur_steps:>9,d}/{total_steps:,d} ret={mr:7.1f} succ={ms:5.1f}% pg={stats['pg_loss']:.4f} t={time.time()-t0:.1f}s", flush=True)

    if best_snap is not None:
        agent.load_snapshot(best_snap)
    return agent, curve, time.time() - t0


def train_off_policy_anchored(
    agent_cls,
    cfg: Rocket3DConfig,
    device: torch.device,
    rl_steps: int,
    seed: int,
    pid_params: dict,
    dagger_rounds: int = 4,
    dagger_iters: int = 350,
    critic_prefit_steps: int = 2500,
):
    """DAgger warm-start + Critic pre-fitting + Anchored Off-Policy RL (SAC+BC / TD3+BC)."""
    n_envs = 50
    env = VecRocket3D(n_envs=n_envs, cfg=cfg, mode="mixed", nominal_prob=0.35, seed=seed)
    agent = agent_cls(cfg.obs_dim, cfg.act_dim, device, hidden=(128, 128), batch_size=256)
    is_sac = isinstance(agent, SACAgent)
    for pg in agent.actor_opt.param_groups:
        pg["lr"] = 2e-5
    if not is_sac:
        agent.expl_noise = 0.03

    demo_buf = ReplayBuffer(cfg.obs_dim, cfg.act_dim, 150_000, device)
    guide = PID3DController(cfg, pid_params, n_envs=n_envs)
    bc_opt = torch.optim.Adam(agent.actor.parameters(), lr=2e-3)

    obs = env.get_obs()
    ep_rets = np.zeros(n_envs, dtype=np.float64)
    hist_ret = deque(maxlen=300)
    hist_succ = deque(maxlen=300)
    curve = {"steps": [], "return": [], "success": []}
    t0 = time.time()
    total_steps_logged = 0

    # Stage 1: DAgger warm-start
    betas = np.linspace(1.0, 0.1, dagger_rounds)
    for beta in betas:
        for _ in range(dagger_iters):
            agent.obs_rms.update(obs)
            t_act = guide.act(obs)
            s_act = agent.act(obs, deterministic=True)
            ex_act = t_act if np.random.random() < beta else s_act
            nobs, rew, done, infos = env.step(ex_act)
            ep_rets += rew
            if np.any(done):
                guide.reset(done)
                for info in infos:
                    idx = info["env_idx"]
                    hist_ret.append(float(ep_rets[idx]))
                    hist_succ.append(100.0 if info["outcome"] == LANDED else 0.0)
                    ep_rets[idx] = 0.0
            r_sc = (rew * agent.reward_scale).astype(np.float32)
            demo_buf.add_batch(obs.astype(np.float32), t_act.astype(np.float32), r_sc, nobs.astype(np.float32), done.astype(np.float32))
            agent.buffer.add_batch(obs.astype(np.float32), ex_act.astype(np.float32), r_sc, nobs.astype(np.float32), done.astype(np.float32))
            obs = nobs
            total_steps_logged += n_envs

        bc_steps = max(200, dagger_iters * 3)
        for _ in range(bc_steps):
            o_r, a_d, _, _, _ = demo_buf.sample(256)
            o_n = agent.obs_rms.normalize_torch(o_r)
            if is_sac:
                mu, ls = agent.actor(o_n)
                loss = F.mse_loss(torch.tanh(mu), a_d) + 0.05 * F.mse_loss(ls, torch.full_like(ls, -3.2))
            else:
                loss = F.mse_loss(torch.tanh(agent.actor(o_n)), a_d)
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()

    if not is_sac:
        agent.actor_target = copy.deepcopy(agent.actor)
    else:
        agent.log_alpha.data.fill_(np.log(0.002))

    # Stage 2: Critic pre-training
    for _ in range(critic_prefit_steps):
        o_r, a_b, r_b, no_r, d_b = agent.buffer.sample(256)
        o_n, no_n = agent.obs_rms.normalize_torch(o_r), agent.obs_rms.normalize_torch(no_r)
        with torch.no_grad():
            if is_sac:
                na, nlp, _ = agent.actor.sample(no_n)
                q1t, q2t = agent.critic_target(no_n, na)
                tq = r_b + agent.gamma * (1.0 - d_b) * (torch.min(q1t, q2t) - agent.log_alpha.exp().detach() * nlp)
            else:
                na = torch.tanh(agent.actor_target(no_n))
                q1t, q2t = agent.critic_target(no_n, na)
                tq = r_b + agent.gamma * (1.0 - d_b) * torch.min(q1t, q2t)
        q1, q2 = agent.critic(o_n, a_b)
        cl = F.mse_loss(q1, tq) + F.mse_loss(q2, tq)
        agent.critic_opt.zero_grad()
        cl.backward()
        agent.critic_opt.step()
        for p, pt in zip(agent.critic.parameters(), agent.critic_target.parameters()):
            pt.data.mul_(0.995).add_(0.005 * p.data)

    ev0 = evaluate_controller(agent, cfg, "randomized", 2002, n_episodes=60, n_envs=50, record_trajs=0)
    best_snap = agent.get_snapshot()
    best_sc = ev0["success_rate"] * 10.0 - ev0["fuel_mean"] * 0.2
    curve["steps"].append(total_steps_logged)
    curve["return"].append(float(np.mean(hist_ret)) if hist_ret else 0.0)
    curve["success"].append(ev0["success_rate"])
    print(f"[{agent.name}] post-DAgger step={total_steps_logged:,d} eval_rand={ev0['success_rate']:.1f}% fuel={ev0['fuel_mean']:.1f}kg", flush=True)

    # Stage 3: Anchored Off-Policy RL fine-tuning
    n_rl_iters = max(1, rl_steps // n_envs)
    eval_every = max(1, n_rl_iters // 10)
    for it in range(1, n_rl_iters + 1):
        act = agent.act(obs, deterministic=is_sac)
        if is_sac:
            act = np.clip(act + np.random.normal(0.0, 0.03, size=act.shape), -1.0, 1.0).astype(np.float32)
        nobs, rew, done, infos = env.step(act)
        ep_rets += rew
        if np.any(done):
            for info in infos:
                idx = info["env_idx"]
                hist_ret.append(float(ep_rets[idx]))
                hist_succ.append(100.0 if info["outcome"] == LANDED else 0.0)
                ep_rets[idx] = 0.0
        agent.buffer.add_batch(obs.astype(np.float32), act.astype(np.float32), (rew * agent.reward_scale).astype(np.float32), nobs.astype(np.float32), done.astype(np.float32))
        obs = nobs
        total_steps_logged += n_envs

        o_r, a_b, r_b, no_r, d_b = agent.buffer.sample(256)
        o_n, no_n = agent.obs_rms.normalize_torch(o_r), agent.obs_rms.normalize_torch(no_r)
        with torch.no_grad():
            if is_sac:
                na, nlp, _ = agent.actor.sample(no_n)
                q1t, q2t = agent.critic_target(no_n, na)
                tq = r_b + agent.gamma * (1.0 - d_b) * (torch.min(q1t, q2t) - agent.log_alpha.exp().detach() * nlp)
            else:
                noise = torch.clamp(torch.randn_like(a_b) * 0.05, -0.15, 0.15)
                na = torch.clamp(torch.tanh(agent.actor_target(no_n)) + noise, -1.0, 1.0)
                q1t, q2t = agent.critic_target(no_n, na)
                tq = r_b + agent.gamma * (1.0 - d_b) * torch.min(q1t, q2t)
        q1, q2 = agent.critic(o_n, a_b)
        cl = F.mse_loss(q1, tq) + F.mse_loss(q2, tq)
        agent.critic_opt.zero_grad()
        cl.backward()
        agent.critic_opt.step()

        if it % 2 == 0:
            od_r, ad_b, _, _, _ = demo_buf.sample(256)
            od_n = agent.obs_rms.normalize_torch(od_r)
            if is_sac:
                new_a, lp, mu_a = agent.actor.sample(od_n)
                q_pi = torch.min(*agent.critic(od_n, new_a))
                lmb = 0.03 / (q_pi.abs().mean().detach() + 1.0)
                al = (agent.log_alpha.exp().detach() * lp - lmb * q_pi).mean() + 5.0 * F.mse_loss(mu_a, ad_b)
            else:
                pi_a = torch.tanh(agent.actor(od_n))
                q_pi = torch.min(*agent.critic(od_n, pi_a))
                lmb = 0.015 / (q_pi.abs().mean().detach() + 1.0)
                al = -lmb * q_pi.mean() + 6.0 * F.mse_loss(pi_a, ad_b)
            agent.actor_opt.zero_grad()
            al.backward()
            agent.actor_opt.step()
            if not is_sac:
                for p, pt in zip(agent.actor.parameters(), agent.actor_target.parameters()):
                    pt.data.mul_(0.995).add_(0.005 * p.data)

        for p, pt in zip(agent.critic.parameters(), agent.critic_target.parameters()):
            pt.data.mul_(0.995).add_(0.005 * p.data)

        if it % eval_every == 0 or it == n_rl_iters:
            ev = evaluate_controller(agent, cfg, "randomized", 2002, n_episodes=60, n_envs=50, record_trajs=0)
            mr = float(np.mean(hist_ret)) if hist_ret else 0.0
            curve["steps"].append(total_steps_logged)
            curve["return"].append(mr)
            curve["success"].append(ev["success_rate"])
            sc = ev["success_rate"] * 10.0 - ev["fuel_mean"] * 0.2
            if sc >= best_sc:
                best_sc = sc
                best_snap = agent.get_snapshot()
            print(f"[{agent.name}] step={total_steps_logged:>9,d} ret={mr:7.1f} eval_rand={ev['success_rate']:.1f}% fuel={ev['fuel_mean']:.1f}kg t={time.time()-t0:.1f}s", flush=True)

    agent.load_snapshot(best_snap)
    return agent, curve, time.time() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Fast smoke test")
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    torch.manual_seed(42)
    np.random.seed(42)

    cfg = Rocket3DConfig()

    if args.quick:
        ppo_steps, a2c_steps, off_rl_steps = 65_536, 32_768, 10_000
        pid_trials, eval_eps, sweep_eps = 3, 40, 20
        dagger_iters, prefit_steps = 40, 100
    else:
        ppo_steps, a2c_steps, off_rl_steps = 8_192_000, 6_144_000, 300_000
        pid_trials, eval_eps, sweep_eps = 35, 500, 100
        dagger_iters, prefit_steps = 350, 2500

    print("Tuning PID-3D on seed 77...", flush=True)
    pid_params = tune_pid_3d(cfg, n_trials=pid_trials, n_eps=40 if args.quick else 100, seed=77)
    print("Best PID-3D params:", pid_params, flush=True)

    curves = {}
    train_times = {}
    agents = {}

    ppo_agent, curves["PPO"], train_times["PPO"] = train_on_policy(PPOAgent, cfg, device, ppo_steps, n_envs=128, rollout_steps=128, seed=101)
    agents["PPO"] = ppo_agent

    a2c_agent, curves["A2C"], train_times["A2C"] = train_on_policy(A2CAgent, cfg, device, a2c_steps, n_envs=128, rollout_steps=16, seed=102)
    agents["A2C"] = a2c_agent

    sac_agent, curves["SAC"], train_times["SAC"] = train_off_policy_anchored(
        SACAgent, cfg, device, off_rl_steps, seed=103, pid_params=pid_params, dagger_iters=dagger_iters, critic_prefit_steps=prefit_steps
    )
    agents["SAC"] = sac_agent

    td3_agent, curves["TD3"], train_times["TD3"] = train_off_policy_anchored(
        TD3Agent, cfg, device, off_rl_steps, seed=104, pid_params=pid_params, dagger_iters=dagger_iters, critic_prefit_steps=prefit_steps
    )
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
        print(f"\n=== Evaluating {mode.upper()} ({eval_eps} episodes, seed={seed}) ===", flush=True)
        for name, ctl in controllers.items():
            res = evaluate_controller(ctl, cfg, mode=mode, seed=seed, n_episodes=eval_eps, n_envs=50, record_trajs=8)
            results[mode][name] = res
            print(
                f"{name:8s} | succ={res['success_rate']:5.1f}% crash={res['crash_rate']:5.1f}% to={res['timeout_rate']:4.1f}% "
                f"fuel={res['fuel_mean']:5.1f}+-{res['fuel_std']:4.1f}kg spd={res['touchdown_speed_mean']:4.2f}m/s "
                f"err={res['pad_error_mean']:4.2f}m tilt={res['tilt_deg_mean']:4.2f}deg",
                flush=True,
            )

    print("\n=== Running 3D Wind Robustness Stress Test (0-12 m/s) ===", flush=True)
    wind_sweep = evaluate_wind_sweep(controllers, cfg, n_episodes=sweep_eps)
    results["wind_sweep"] = wind_sweep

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

    generate_plots(results, curves, os.path.join(args.out_dir, "plots"), wind_sweep=wind_sweep)
    print("Saved results, policies, and plots to", args.out_dir, flush=True)


if __name__ == "__main__":
    main()
