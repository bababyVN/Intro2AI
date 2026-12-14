"""Unit tests for 3D 6-DoF Rocket Descent environment, controllers, and RL agents."""

import numpy as np
import torch
from gymnasium.utils.env_checker import check_env

from rocket3d.config import Rocket3DConfig
from rocket3d.env3d import VecRocket3D, RocketLanding3DEnv, LANDED, quat_to_rotmat
from rocket3d.controllers import PID3DController, LQR3DController
from rocket3d.agents import PPOAgent, A2CAgent, SACAgent, TD3Agent, ResidualPPOAgent


def test_gymnasium_api_compliance():
    env = RocketLanding3DEnv(mode="nominal", seed=123)
    check_env(env, skip_render_check=True)


def test_quaternion_orthonormality_and_cog_shift():
    cfg = Rocket3DConfig()
    env = VecRocket3D(n_envs=8, cfg=cfg, mode="randomized", seed=7)
    for _ in range(30):
        act = np.random.uniform(-1.0, 1.0, size=(8, cfg.act_dim))
        env.step(act)
        norms = np.linalg.norm(env.quat, axis=-1)
        assert np.allclose(norms, 1.0, atol=1e-5)
        R = quat_to_rotmat(env.quat)
        det = np.linalg.det(R)
        assert np.allclose(det, 1.0, atol=1e-5)
        assert np.all(env.fuel >= 0.0) and np.all(env.fuel <= cfg.fuel_mass)


def test_pid3d_lands_nominal():
    cfg = Rocket3DConfig()
    env = VecRocket3D(n_envs=10, cfg=cfg, mode="nominal", seed=1001)
    ctl = PID3DController(cfg, n_envs=10)
    obs = env.get_obs()
    outcomes = []
    while len(outcomes) < 10:
        obs, _, done, infos = env.step(ctl.act(obs))
        if np.any(done):
            ctl.reset(done)
        outcomes.extend(i["outcome"] for i in infos)
    assert sum(o == LANDED for o in outcomes[:10]) >= 9


def test_lqr3d_lands_nominal():
    cfg = Rocket3DConfig()
    env = VecRocket3D(n_envs=10, cfg=cfg, mode="nominal", seed=1001)
    ctl = LQR3DController(cfg)
    obs = env.get_obs()
    outcomes = []
    while len(outcomes) < 10:
        obs, _, done, infos = env.step(ctl.act(obs))
        outcomes.extend(i["outcome"] for i in infos)
    assert sum(o == LANDED for o in outcomes[:10]) >= 9


def test_rl_agents_shapes_and_export():
    cfg = Rocket3DConfig()
    dev = torch.device("cpu")
    obs = np.zeros((4, cfg.obs_dim), dtype=np.float32)
    for cls in (PPOAgent, A2CAgent, SACAgent, TD3Agent, ResidualPPOAgent):
        ag = cls(cfg.obs_dim, cfg.act_dim, dev)
        act = ag.act(obs, deterministic=True)
        assert act.shape == (4, cfg.act_dim)
        exp = ag.export_policy()
        expected_obs = ag.FEAT_DIM if hasattr(ag, "FEAT_DIM") else cfg.obs_dim
        assert "actor" in exp and len(exp["obs_mean"]) == expected_obs
