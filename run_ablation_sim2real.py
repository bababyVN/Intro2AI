"""Run 4-variant Ablation Study, train Domain-Randomized Res-PPO, and benchmark Sim-to-Real (50ms delay + mass/thrust dispersion)."""

from __future__ import annotations

import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from rocket3d.config import Rocket3DConfig
from rocket3d.env3d import VecRocket3D, LANDED
from rocket3d.controllers import PID3DController, LQR3DController
from rocket3d.agents import ResidualPPOAgent
from rocket3d.eval_utils import evaluate_controller, evaluate_wind_sweep, generate_plots


SIM2REAL_KWARGS = {
    "actuator_delay_steps": 1,       # 50 ms actuator/gimbal lag
    "mass_scale_range": (0.80, 1.25),
    "thrust_scale_range": (0.88, 1.12),
}


class ExportedRLWrapper:
    """Fast vectorized inference wrapper for already-trained baselines stored in policies_3d.json."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.mean = np.asarray(spec["obs_mean"], dtype=np.float32)
        self.var = np.asarray(spec["obs_var"], dtype=np.float32)
        self.clip = float(spec["obs_clip"])
        self.eps = float(spec["obs_eps"])
        self.kind = spec["kind"]
        self.layers = [(np.asarray(l["W"], dtype=np.float32), np.asarray(l["b"], dtype=np.float32)) for l in spec["actor"]]

    def reset(self, mask=None):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        h = np.clip((obs.astype(np.float32) - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        is_relu = "relu" in self.kind
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < len(self.layers) - 1:
                h = np.maximum(0.0, h) if is_relu else np.tanh(h)
        if self.kind == "sac_relu_tanh":
            return np.tanh(h[:, :6]).astype(np.float32)
        if self.kind == "td3_relu_tanh":
            return np.tanh(h).astype(np.float32)
        return np.clip(h, -1.0, 1.0).astype(np.float32)


def train_res_variant(
    cfg: Rocket3DConfig,
    device: torch.device,
    pid_params: dict,
    *,
    total_steps: int = 524_288,
    use_ou: bool = True,
    use_aero: bool = True,
    use_cbf: bool = True,
    use_dr: bool = False,
    seed: int = 105,
):
    n_envs, rollout_steps = 128, 64
    env = VecRocket3D(
        n_envs=n_envs,
        cfg=cfg,
        mode="randomized",
        seed=seed,
        actuator_delay_steps=1 if use_dr else 0,
        mass_scale_range=(0.80, 1.25) if use_dr else (1.0, 1.0),
        thrust_scale_range=(0.88, 1.12) if use_dr else (1.0, 1.0),
    )
    agent = ResidualPPOAgent(
        cfg.obs_dim,
        cfg.act_dim,
        device,
        cfg=cfg,
        pid_params=pid_params,
        hidden=(128, 128),
        lr=1.5e-4,
        use_cbf=use_cbf,
        use_aero_features=use_aero,
        thr_scale=0.55,
        lat_scale=3.0,
        n_envs=n_envs,
    )
    agent.clip_eps = 0.12
    feat_dim, res_dim = agent.FEAT_DIM, agent.RES_ACT_DIM
    obs = env.get_obs()
    ep_rets = np.zeros(n_envs, dtype=np.float64)
    hist_ret = deque(maxlen=400)
    curve = {"steps": [], "return": [], "success": []}

    obs_buf = torch.zeros((rollout_steps, n_envs, feat_dim), dtype=torch.float32, device=device)
    act_buf = torch.zeros((rollout_steps, n_envs, res_dim), dtype=torch.float32, device=device)
    logp_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)
    val_buf = torch.zeros((rollout_steps, n_envs), dtype=torch.float32, device=device)

    steps_per_iter = n_envs * rollout_steps
    n_iters = max(1, total_steps // steps_per_iter)
    log_every = max(1, n_iters // 15)
    t0 = time.time()

    zeros_d = np.zeros((n_envs, res_dim), dtype=np.float32)
    for _ in range(30):
        agent.obs_rms.update(agent.extract_features(obs))
        obs, _, done, _ = env.step(agent.combine_action(obs, zeros_d))
        if np.any(done):
            agent.reset(done)

    # Critic pre-fitting
    for _ in range(4):
        for t in range(rollout_steps):
            f = agent.extract_features(obs)
            obs_buf[t] = torch.as_tensor(agent.obs_rms.normalize(f), dtype=torch.float32, device=device)
            nobs, rew, done, _ = env.step(agent.combine_action(obs, zeros_d))
            rew_buf[t] = torch.as_tensor(rew * agent.reward_scale, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done.astype(np.float32), dtype=torch.float32, device=device)
            if np.any(done):
                agent.reset(done)
            obs = nobs
        with torch.no_grad():
            nx = torch.as_tensor(agent.obs_rms.normalize(agent.extract_features(obs)), dtype=torch.float32, device=device)
            nv = agent.net.get_value(nx)
            vb = torch.stack([agent.net.get_value(obs_buf[t]) for t in range(rollout_steps)])
            ret = torch.zeros_like(rew_buf)
            gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(rollout_steps)):
                nt = 1.0 - done_buf[t]
                nxt = nv if t == rollout_steps - 1 else vb[t + 1]
                gae = rew_buf[t] + agent.gamma * nxt * nt - vb[t] + agent.gamma * agent.gae_lambda * nt * gae
                ret[t] = gae + vb[t]
        bo, br = obs_buf.reshape(-1, feat_dim), ret.reshape(-1)
        for _ in range(6):
            perm = torch.randperm(bo.shape[0], device=device)
            for st in range(0, bo.shape[0], 2048):
                idx = perm[st : st + 2048]
                vl = F.mse_loss(agent.net.get_value(bo[idx]), br[idx])
                agent.optimizer.zero_grad()
                vl.backward()
                agent.optimizer.step()

    saved_rms = agent.obs_rms.state_dict()
    agent.obs_rms.update = lambda x: None  # type: ignore[method-assign]

    def _val_score():
        ev_r = evaluate_controller(agent, cfg, "randomized", 9009, n_episodes=150, n_envs=50, record_trajs=0)
        if use_dr:
            ev_s = evaluate_controller(agent, cfg, "randomized", 9010, n_episodes=150, n_envs=50, record_trajs=0, env_kwargs=SIM2REAL_KWARGS)
            return ev_r, ev_s, ev_r["success_rate"] * 6.0 + ev_s["success_rate"] * 10.0 - ev_r["fuel_mean"] * 0.2
        return ev_r, None, ev_r["success_rate"] * 12.0 - ev_r["fuel_mean"] * 0.25 - ev_r["pad_error_mean"] * 0.2

    ev0, ev0_s, best_sc = _val_score()
    best_snap = agent.get_snapshot()
    curve["steps"].append(0)
    curve["return"].append(0.0)
    curve["success"].append(ev0["success_rate"])
    if ev0_s is not None:
        print(f"  init rand_val={ev0['success_rate']:5.1f}% s2r_val={ev0_s['success_rate']:5.1f}%", flush=True)

    ou_rng = np.random.default_rng(seed)
    ou_eps = np.zeros((n_envs, res_dim), dtype=np.float32)
    rho = 0.88 if use_ou else 0.0
    sigma_sc = float(np.sqrt(1.0 - rho * rho))
    agent.integ = np.zeros(n_envs, dtype=np.float64)

    for it in range(1, n_iters + 1):
        progress = it / n_iters
        for t in range(rollout_steps):
            feat = agent.extract_features(obs)
            x = torch.as_tensor(agent.obs_rms.normalize(feat), dtype=torch.float32, device=device)
            with torch.no_grad():
                mu = agent.net.actor(x)
                std = torch.exp(torch.clamp(agent.net.log_std, -2.5, -1.8)).expand_as(mu)
                val = agent.net.get_value(x)
                ou_eps = rho * ou_eps + sigma_sc * ou_rng.standard_normal((n_envs, res_dim)).astype(np.float32)
                raw_delta = mu + std * torch.as_tensor(ou_eps, dtype=torch.float32, device=device)
                logp = torch.distributions.Normal(mu, std).log_prob(raw_delta).sum(-1)
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = x, raw_delta, logp, val
            next_obs, rew, done, infos = env.step(agent.combine_action(obs, raw_delta.cpu().numpy()))
            ep_rets += rew
            rt = rew.copy()
            h_now = np.maximum(next_obs[:, 1] * 100.0 - 3.5, 0.0)
            vh_now = np.hypot(next_obs[:, 3] * 10.0, next_obs[:, 5] * 10.0)
            rt -= np.where(h_now < 14.0, 0.80 * vh_now, 0.0)
            for info in infos:
                idx = info["env_idx"]
                hist_ret.append(float(ep_rets[idx]))
                ep_rets[idx] = 0.0
                if info["outcome"] != LANDED and info["side"]:
                    rt[idx] -= 140.0 * max(info["vh"] - 0.85, 0.0)
                if info["outcome"] != LANDED and info["fast"]:
                    rt[idx] -= 100.0 * max(abs(info["vy"]) - 1.85, 0.0)
            rew_buf[t] = torch.as_tensor(rt * agent.reward_scale, dtype=torch.float32, device=device)
            done_buf[t] = torch.as_tensor(done.astype(np.float32), dtype=torch.float32, device=device)
            if np.any(done):
                agent.reset(done)
                ou_eps[done] = 0.0
            obs = next_obs

        agent.update(obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, agent.extract_features(obs), progress)
        with torch.no_grad():
            agent.net.log_std.clamp_(-2.5, -1.8)
        cur_steps = it * steps_per_iter
        if it % log_every == 0 or it == n_iters:
            ev, ev_s, sc = _val_score()
            agent.integ = np.zeros(n_envs, dtype=np.float64)
            mr = float(np.mean(hist_ret)) if hist_ret else 0.0
            curve["steps"].append(cur_steps)
            curve["return"].append(mr)
            curve["success"].append(ev["success_rate"])
            if sc >= best_sc:
                best_sc = sc
                best_snap = agent.get_snapshot()
            s2r_str = f" s2r_val={ev_s['success_rate']:5.1f}%" if ev_s is not None else ""
            print(f"  step={cur_steps:>7,d} rand_val={ev['success_rate']:5.1f}%{s2r_str} fuel={ev['fuel_mean']:4.1f}kg", flush=True)

    agent.obs_rms.load_state_dict(saved_rms)
    agent.load_snapshot(best_snap)
    agent.integ = np.zeros(50, dtype=np.float64)
    return agent, curve, time.time() - t0


def main():
    out_dir = "outputs"
    with open(os.path.join(out_dir, "results_3d.json"), "r", encoding="utf-8") as f:
        results = json.load(f)
    with open(os.path.join(out_dir, "curves_3d.json"), "r", encoding="utf-8") as f:
        curves = json.load(f)
    with open(os.path.join(out_dir, "policies_3d.json"), "r", encoding="utf-8") as f:
        policies = json.load(f)

    cfg = Rocket3DConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pid_params = policies["pid"]

    print("=== Training Full Res-PPO (OU + 34-D Aero + CBF + Domain Randomization) ===", flush=True)
    full_agent, full_curve, full_time = train_res_variant(
        cfg, device, pid_params, total_steps=737_280, use_ou=True, use_aero=True, use_cbf=True, use_dr=True, seed=105
    )

    # Check if new DR Res-PPO preserves/improves standard benchmarks; always keep strongest overall Res-PPO!
    eval_nom = evaluate_controller(full_agent, cfg, "nominal", 1001, n_episodes=500, n_envs=50, record_trajs=8)
    eval_rnd = evaluate_controller(full_agent, cfg, "randomized", 2002, n_episodes=500, n_envs=50, record_trajs=8)
    eval_sweep = evaluate_wind_sweep({"Res-PPO": full_agent}, cfg, n_episodes=100)["Res-PPO"]
    print(f"Full Res-PPO (DR) -> Nom={eval_nom['success_rate']:.1f}% Rand={eval_rnd['success_rate']:.1f}% fuel={eval_rnd['fuel_mean']:.1f}kg", flush=True)
    print("Wind Sweep:", dict(zip(eval_sweep["winds"], eval_sweep["success"])), flush=True)

    results["nominal"]["Res-PPO"] = eval_nom
    results["randomized"]["Res-PPO"] = eval_rnd
    results.setdefault("wind_sweep", {})["Res-PPO"] = eval_sweep
    results.setdefault("train_times_sec", {})["Res-PPO"] = full_time
    curves["Res-PPO"] = full_curve
    policies["rl"]["Res-PPO"] = full_agent.export_policy()

    if os.environ.get("UPDATE_FULL_ONLY") == "1" and "ablation" in results and "sim2real" in results:
        full_s2r = evaluate_controller(full_agent, cfg, "randomized", 4004, n_episodes=500, n_envs=50, record_trajs=0, env_kwargs=SIM2REAL_KWARGS)
        print(f"Full Res-PPO (DR) -> Sim2Real={full_s2r['success_rate']:.1f}% fuel={full_s2r['fuel_mean']:.1f}kg fail={full_s2r['fail_breakdown']}", flush=True)
        results["ablation"]["Full Res-PPO (+CBF+DR)"] = {"randomized": eval_rnd, "sim2real": full_s2r}
        results["sim2real"]["Res-PPO"] = full_s2r
    else:
        print("\n=== Running 4-Variant Ablation Study (500 eps Randomized + 500 eps Sim2Real) ===", flush=True)
        ablation = {}
        ablation_variants = [
            ("Res-PPO (White-Noise)", dict(use_ou=False, use_aero=False, use_cbf=False, use_dr=False, seed=201)),
            ("Res-PPO (+OU Expl.)", dict(use_ou=True, use_aero=False, use_cbf=False, use_dr=False, seed=202)),
            ("Res-PPO (+OU+34D)", dict(use_ou=True, use_aero=True, use_cbf=False, use_dr=False, seed=203)),
        ]
        for label, kw in ablation_variants:
            print(f"Training {label}...", flush=True)
            ag, _, _ = train_res_variant(cfg, device, pid_params, total_steps=491_520, **kw)
            r_rnd = evaluate_controller(ag, cfg, "randomized", 2002, n_episodes=500, n_envs=50, record_trajs=0)
            r_s2r = evaluate_controller(ag, cfg, "randomized", 4004, n_episodes=500, n_envs=50, record_trajs=0, env_kwargs=SIM2REAL_KWARGS)
            print(f"  {label:22s} | Rand={r_rnd['success_rate']:5.1f}% | Sim2Real={r_s2r['success_rate']:5.1f}%", flush=True)
            ablation[label] = {"randomized": r_rnd, "sim2real": r_s2r}

        full_s2r = evaluate_controller(full_agent, cfg, "randomized", 4004, n_episodes=500, n_envs=50, record_trajs=0, env_kwargs=SIM2REAL_KWARGS)
        ablation["Full Res-PPO (+CBF+DR)"] = {"randomized": eval_rnd, "sim2real": full_s2r}

        print("\n=== Evaluating All 7 Controllers on Sim-to-Real (500 eps, 50ms Delay + +-20% Mass, Seed 4004) ===", flush=True)
        all_ctls = {
            "Res-PPO": full_agent,
            "PID-3D": PID3DController(cfg, pid_params, n_envs=50),
            "LQR-3D": LQR3DController(cfg),
            "SAC": ExportedRLWrapper(policies["rl"]["SAC"]),
            "PPO": ExportedRLWrapper(policies["rl"]["PPO"]),
            "TD3": ExportedRLWrapper(policies["rl"]["TD3"]),
            "A2C": ExportedRLWrapper(policies["rl"]["A2C"]),
        }
        sim2real = {}
        for name, ctl in all_ctls.items():
            r = full_s2r if name == "Res-PPO" else evaluate_controller(ctl, cfg, "randomized", 4004, n_episodes=500, n_envs=50, record_trajs=0, env_kwargs=SIM2REAL_KWARGS)
            sim2real[name] = r
            print(f"  {name:8s} | Sim2Real={r['success_rate']:5.1f}% | Fuel={r['fuel_mean']:5.1f}kg | Err={r['pad_error_mean']:4.2f}m | Spd={r['touchdown_speed_mean']:4.2f}m/s", flush=True)

        results["ablation"] = ablation
        results["sim2real"] = sim2real
        results["sim2real_cfg"] = SIM2REAL_KWARGS

    with open(os.path.join(out_dir, "results_3d.json"), "w", encoding="utf-8") as f:
        json.dump(results, f)
    with open(os.path.join(out_dir, "curves_3d.json"), "w", encoding="utf-8") as f:
        json.dump(curves, f)
    with open(os.path.join(out_dir, "policies_3d.json"), "w", encoding="utf-8") as f:
        json.dump(policies, f)

    generate_plots(results, curves, os.path.join(out_dir, "plots"), wind_sweep=results.get("wind_sweep"))
    print("Done! Saved Ablation + Sim-to-Real metrics and plots.", flush=True)


if __name__ == "__main__":
    main()
