"""Deep RL agents for 3D Rocket Descent (PPO, A2C, SAC, TD3) with PyTorch GPU support."""

from __future__ import annotations

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Rocket3DConfig
from .controllers import DEFAULT_PID_PARAMS
from .env3d import quat_to_rotmat


class RunningMeanStd:
    """Welford running mean/variance normalizer (also serializable for JS export)."""

    def __init__(self, shape: int, clip: float = 10.0, eps: float = 1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4
        self.clip = clip
        self.eps = eps
        self._cache_dev = None
        self._mean_t = None
        self._inv_std_t = None

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = M2 / tot_count
        self.count = tot_count
        self._cache_dev = None

    def normalize(self, x: np.ndarray) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + self.eps)
        return np.clip(norm, -self.clip, self.clip).astype(np.float32)

    def normalize_torch(self, x: torch.Tensor) -> torch.Tensor:
        if self._cache_dev != x.device:
            self._mean_t = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            self._inv_std_t = torch.rsqrt(torch.as_tensor(self.var + self.eps, dtype=x.dtype, device=x.device))
            self._cache_dev = x.device
        return torch.clamp((x - self._mean_t) * self._inv_std_t, -self.clip, self.clip)

    def state_dict(self) -> dict:
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}

    def load_state_dict(self, d: dict):
        self.mean = d["mean"].copy()
        self.var = d["var"].copy()
        self.count = float(d["count"])
        self._cache_dev = None


def build_mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, act_fn=nn.Tanh) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        lin = nn.Linear(prev, h)
        nn.init.orthogonal_(lin.weight, gain=np.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        layers.append(act_fn())
        prev = h
    out = nn.Linear(prev, out_dim)
    nn.init.orthogonal_(out.weight, gain=0.01)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


def export_sequential_weights(seq: nn.Sequential) -> list[dict]:
    """Export Linear layers of an nn.Sequential to JSON-friendly list of {W, b}."""
    exported = []
    for mod in seq:
        if isinstance(mod, nn.Linear):
            exported.append(
                {
                    "W": mod.weight.detach().cpu().numpy().tolist(),
                    "b": mod.bias.detach().cpu().numpy().tolist(),
                }
            )
    return exported


class ActorCriticNet(nn.Module):
    """Shared-style decoupled Actor-Critic MLP for PPO and A2C."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (128, 128), init_log_std: float = 0.0):
        super().__init__()
        self.actor = build_mlp(obs_dim, hidden, act_dim, act_fn=nn.Tanh)
        self.critic = build_mlp(obs_dim, hidden, 1, act_fn=nn.Tanh)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.actor(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, -0.2)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, self.get_value(obs)

    @torch.no_grad()
    def act_deterministic(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs)


class OnPolicyAgent:
    """Base class for PPO and A2C sharing rollout GAE, normalization, and evaluation."""

    def __init__(
        self,
        name: str,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        hidden: tuple[int, ...] = (128, 128),
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        vf_coef: float = 0.5,
        ent_coef: float = 0.003,
        max_grad_norm: float = 0.5,
        reward_scale: float = 0.02,
        clip_eps: float = 0.2,
        epochs: int = 10,
        minibatch_size: int = 2048,
        use_clip: bool = True,
    ):
        self.name = name
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.reward_scale = reward_scale
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.minibatch_size = minibatch_size
        self.use_clip = use_clip

        self.net = ActorCriticNet(obs_dim, act_dim, hidden).to(device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, eps=1e-5)
        self.base_lr = lr
        self.obs_rms = RunningMeanStd(obs_dim)

    def reset(self, mask=None):
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        x = torch.as_tensor(self.obs_rms.normalize(obs), dtype=torch.float32, device=self.device)
        if deterministic:
            a = self.net.act_deterministic(x)
        else:
            a, _, _, _ = self.net.get_action_and_value(x)
        out = a.cpu().numpy()
        return out[0] if single else out

    @torch.no_grad()
    def sample_step(self, obs: np.ndarray):
        self.obs_rms.update(obs)
        x = torch.as_tensor(self.obs_rms.normalize(obs), dtype=torch.float32, device=self.device)
        a, logp, _, val = self.net.get_action_and_value(x)
        return x, a, logp, val

    def update(
        self,
        obs_buf: torch.Tensor,
        act_buf: torch.Tensor,
        logp_buf: torch.Tensor,
        rew_buf: torch.Tensor,
        done_buf: torch.Tensor,
        val_buf: torch.Tensor,
        next_obs: np.ndarray,
        progress: float,
    ) -> dict:
        # Linear LR decay down to 10%
        lr_now = self.base_lr * (1.0 - 0.9 * progress)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr_now

        T, N = rew_buf.shape
        with torch.no_grad():
            nx = torch.as_tensor(self.obs_rms.normalize(next_obs), dtype=torch.float32, device=self.device)
            next_val = self.net.get_value(nx)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(N, device=self.device)
            for t in reversed(range(T)):
                next_nonterminal = 1.0 - done_buf[t]
                nv = next_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + self.gamma * nv * next_nonterminal - val_buf[t]
                last_gae = delta + self.gamma * self.gae_lambda * next_nonterminal * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

        b_obs = obs_buf.reshape(-1, obs_buf.shape[-1])
        b_act = act_buf.reshape(-1, act_buf.shape[-1])
        b_logp = logp_buf.reshape(-1)
        b_adv = adv_buf.reshape(-1)
        b_ret = ret_buf.reshape(-1)

        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        batch_size = b_obs.shape[0]
        inds = np.arange(batch_size)
        pg_losses, v_losses, ent_vals = [], [], []

        n_epochs = self.epochs if self.use_clip else 1
        for _ in range(n_epochs):
            np.random.shuffle(inds)
            for start in range(0, batch_size, self.minibatch_size):
                mb = inds[start : start + self.minibatch_size]
                _, new_logp, ent, new_val = self.net.get_action_and_value(b_obs[mb], b_act[mb])
                log_ratio = new_logp - b_logp[mb]
                ratio = torch.exp(log_ratio)
                mb_adv = b_adv[mb]

                if self.use_clip:
                    loss1 = -mb_adv * ratio
                    loss2 = -mb_adv * torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
                    pg_loss = torch.max(loss1, loss2).mean()
                else:
                    pg_loss = (-mb_adv * new_logp).mean()

                v_loss = 0.5 * F.mse_loss(new_val, b_ret[mb])
                ent_loss = ent.mean()
                ent_c = self.ent_coef * (1.0 - 0.9 * progress)
                loss = pg_loss + self.vf_coef * v_loss - ent_c * ent_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                v_losses.append(float(v_loss.item()))
                ent_vals.append(float(ent_loss.item()))

        return {
            "pg_loss": float(np.mean(pg_losses)),
            "v_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(ent_vals)),
        }

    def export_policy(self) -> dict:
        return {
            "kind": "linear_tanh_mlp",
            "obs_mean": self.obs_rms.mean.tolist(),
            "obs_var": self.obs_rms.var.tolist(),
            "obs_clip": self.obs_rms.clip,
            "obs_eps": self.obs_rms.eps,
            "actor": export_sequential_weights(self.net.actor),
        }

    def get_snapshot(self) -> dict:
        return {"net": copy.deepcopy(self.net.state_dict()), "obs_rms": self.obs_rms.state_dict()}

    def load_snapshot(self, snap: dict):
        self.net.load_state_dict(snap["net"])
        self.obs_rms.load_state_dict(snap["obs_rms"])


class PPOAgent(OnPolicyAgent):
    def __init__(self, obs_dim: int, act_dim: int, device: torch.device, **kwargs):
        super().__init__(name="PPO", obs_dim=obs_dim, act_dim=act_dim, device=device, use_clip=True, **kwargs)


class A2CAgent(OnPolicyAgent):
    def __init__(self, obs_dim: int, act_dim: int, device: torch.device, **kwargs):
        super().__init__(
            name="A2C",
            obs_dim=obs_dim,
            act_dim=act_dim,
            device=device,
            use_clip=False,
            epochs=1,
            lr=kwargs.pop("lr", 5e-4),
            **kwargs,
        )


class ReplayBuffer:
    """Fast GPU-friendly circular replay buffer storing raw observations."""

    def __init__(self, obs_dim: int, act_dim: int, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray, next_obs: np.ndarray, done: np.ndarray):
        n = obs.shape[0]
        idx = (np.arange(n) + self.ptr) % self.capacity
        self.obs[idx] = obs
        self.act[idx] = act
        self.rew[idx] = rew
        self.next_obs[idx] = next_obs
        self.done[idx] = done
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=self.device),
            torch.as_tensor(self.act[idx], device=self.device),
            torch.as_tensor(self.rew[idx], device=self.device),
            torch.as_tensor(self.next_obs[idx], device=self.device),
            torch.as_tensor(self.done[idx], device=self.device),
        )


class TwinQNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (128, 128)):
        super().__init__()
        self.q1 = build_mlp(obs_dim + act_dim, hidden, 1, act_fn=nn.ReLU)
        self.q2 = build_mlp(obs_dim + act_dim, hidden, 1, act_fn=nn.ReLU)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    """SAC actor outputting squashed tanh Gaussian actions."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (128, 128)):
        super().__init__()
        self.trunk = build_mlp(obs_dim, hidden, act_dim * 2, act_fn=nn.ReLU)

    def forward(self, obs: torch.Tensor):
        out = self.trunk(obs)
        mu, log_std = torch.chunk(out, 2, dim=-1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        return mu, log_std

    def sample(self, obs: torch.Tensor):
        mu, log_std = self.forward(obs)
        std = torch.exp(log_std)
        normal = torch.distributions.Normal(mu, std)
        z = normal.rsample()
        act = torch.tanh(z)
        log_prob = normal.log_prob(z) - torch.log(1.0 - act.pow(2) + 1e-6)
        return act, log_prob.sum(-1), torch.tanh(mu)


class SACAgent:
    """Soft Actor-Critic (SAC) with automatic temperature tuning."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        hidden: tuple[int, ...] = (128, 128),
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        reward_scale: float = 0.10,
        init_alpha: float = 0.05,
        buffer_capacity: int = 500_000,
        batch_size: int = 256,
    ):
        self.name = "SAC"
        self.device = device
        self.gamma = gamma
        self.tau = tau
        self.reward_scale = reward_scale
        self.batch_size = batch_size

        self.actor = SquashedGaussianActor(obs_dim, act_dim, hidden).to(device)
        self.critic = TwinQNet(obs_dim, act_dim, hidden).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(act_dim)
        self.log_alpha = torch.tensor([np.log(init_alpha)], dtype=torch.float32, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self.buffer = ReplayBuffer(obs_dim, act_dim, buffer_capacity, device)
        self.obs_rms = RunningMeanStd(obs_dim)

    def reset(self, mask=None):
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        x = torch.as_tensor(self.obs_rms.normalize(obs), dtype=torch.float32, device=self.device)
        if deterministic:
            mu, _ = self.actor(x)
            a = torch.tanh(mu)
        else:
            a, _, _ = self.actor.sample(x)
        out = a.cpu().numpy()
        return out[0] if single else out

    def update_step(self) -> dict:
        if self.buffer.size < self.batch_size:
            return {}
        obs_raw, act, rew, next_obs_raw, done = self.buffer.sample(self.batch_size)
        obs = self.obs_rms.normalize_torch(obs_raw)
        next_obs = self.obs_rms.normalize_torch(next_obs_raw)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_act, next_logp, _ = self.actor.sample(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            q_t = torch.min(q1_t, q2_t) - alpha * next_logp
            target_q = rew + self.gamma * (1.0 - done) * q_t

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        new_act, logp, _ = self.actor.sample(obs)
        q1_pi, q2_pi = self.critic(obs, new_act)
        q_pi = torch.min(q1_pi, q2_pi)
        actor_loss = (alpha * logp - q_pi).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {"critic_loss": float(critic_loss.item()), "actor_loss": float(actor_loss.item()), "alpha": float(alpha.item())}

    def export_policy(self) -> dict:
        # Export ReLU layers; JS takes first half of last layer (mean) then tanh
        return {
            "kind": "sac_relu_tanh",
            "obs_mean": self.obs_rms.mean.tolist(),
            "obs_var": self.obs_rms.var.tolist(),
            "obs_clip": self.obs_rms.clip,
            "obs_eps": self.obs_rms.eps,
            "actor": export_sequential_weights(self.actor.trunk),
        }

    def get_snapshot(self) -> dict:
        return {"actor": copy.deepcopy(self.actor.state_dict()), "obs_rms": self.obs_rms.state_dict()}

    def load_snapshot(self, snap: dict):
        self.actor.load_state_dict(snap["actor"])
        self.obs_rms.load_state_dict(snap["obs_rms"])


class TD3Agent:
    """Twin Delayed DDPG (TD3) with target policy smoothing."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        hidden: tuple[int, ...] = (128, 128),
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_delay: int = 2,
        expl_noise: float = 0.12,
        reward_scale: float = 0.10,
        buffer_capacity: int = 500_000,
        batch_size: int = 256,
    ):
        self.name = "TD3"
        self.device = device
        self.act_dim = act_dim
        self.gamma = gamma
        self.tau = tau
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_delay = policy_delay
        self.expl_noise = expl_noise
        self.reward_scale = reward_scale
        self.batch_size = batch_size
        self.total_it = 0

        self.actor = build_mlp(obs_dim, hidden, act_dim, act_fn=nn.ReLU).to(device)
        self.actor_target = copy.deepcopy(self.actor).to(device)
        self.critic = TwinQNet(obs_dim, act_dim, hidden).to(device)
        self.critic_target = copy.deepcopy(self.critic).to(device)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.buffer = ReplayBuffer(obs_dim, act_dim, buffer_capacity, device)
        self.obs_rms = RunningMeanStd(obs_dim)

    def reset(self, mask=None):
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        x = torch.as_tensor(self.obs_rms.normalize(obs), dtype=torch.float32, device=self.device)
        a = torch.tanh(self.actor(x)).cpu().numpy()
        if not deterministic:
            a = np.clip(a + np.random.normal(0.0, self.expl_noise, size=a.shape), -1.0, 1.0)
        return a[0] if single else a

    def update_step(self) -> dict:
        if self.buffer.size < self.batch_size:
            return {}
        self.total_it += 1
        obs_raw, act, rew, next_obs_raw, done = self.buffer.sample(self.batch_size)
        obs = self.obs_rms.normalize_torch(obs_raw)
        next_obs = self.obs_rms.normalize_torch(next_obs_raw)

        with torch.no_grad():
            noise = torch.clamp(torch.randn_like(act) * self.policy_noise, -self.noise_clip, self.noise_clip)
            next_act = torch.clamp(torch.tanh(self.actor_target(next_obs)) + noise, -1.0, 1.0)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            target_q = rew + self.gamma * (1.0 - done) * torch.min(q1_t, q2_t)

        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        actor_loss_val = 0.0
        if self.total_it % self.policy_delay == 0:
            pi_act = torch.tanh(self.actor(obs))
            actor_loss = -self.critic.q1(torch.cat([obs, pi_act], dim=-1)).mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
            actor_loss_val = float(actor_loss.item())

            with torch.no_grad():
                for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)
                for p, pt in zip(self.actor.parameters(), self.actor_target.parameters()):
                    pt.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

        return {"critic_loss": float(critic_loss.item()), "actor_loss": actor_loss_val}

    def export_policy(self) -> dict:
        return {
            "kind": "td3_relu_tanh",
            "obs_mean": self.obs_rms.mean.tolist(),
            "obs_var": self.obs_rms.var.tolist(),
            "obs_clip": self.obs_rms.clip,
            "obs_eps": self.obs_rms.eps,
            "actor": export_sequential_weights(self.actor),
        }

    def get_snapshot(self) -> dict:
        return {"actor": copy.deepcopy(self.actor.state_dict()), "obs_rms": self.obs_rms.state_dict()}

    def load_snapshot(self, snap: dict):
        self.actor.load_state_dict(snap["actor"])
        self.obs_rms.load_state_dict(snap["obs_rms"])


def compute_physics_features(obs: np.ndarray, cfg: Rocket3DConfig) -> np.ndarray:
    """Augment 26-D telemetry with 8 deterministic aerodynamic/kinematic features -> 34-D."""
    R = quat_to_rotmat(obs[:, 6:10].astype(np.float64))
    u_y = R[:, 1, 1]
    y = obs[:, 1] * 100.0
    vx = obs[:, 3] * 10.0
    vy = obs[:, 4] * 20.0
    vz = obs[:, 5] * 10.0
    fuel = obs[:, 13].astype(np.float64) * cfg.fuel_mass
    mass = cfg.dry_mass + fuel
    zcg = fuel * cfg.tank_center / mass
    h = np.maximum(y - (cfg.height / 2.0 + zcg) * np.maximum(u_y, 0.0), 0.0)

    wx = obs[:, 24] * 8.0
    wz = obs[:, 25] * 8.0
    vrx, vrz = vx - wx, vz - wz
    vmag = np.sqrt(vrx ** 2 + vy ** 2 + vrz ** 2)
    dx = -cfg.drag_k * vmag * vrx / 500.0
    dz = -cfg.drag_k * vmag * vrz / 500.0
    d_body = np.einsum("nji,nj->ni", R, np.stack([dx, np.zeros_like(dx), dz], axis=-1))
    extra = np.stack(
        [h / 100.0, vrx / 15.0, vrz / 15.0, dx, dz, d_body[:, 0], d_body[:, 2], (h < 15.0).astype(np.float32)],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([obs, extra], axis=-1)


class ResidualPPOAgent(OnPolicyAgent):
    """SOTA Safe Physics-Informed Guidance-Residual PPO + Vertical Braking CBF Filter."""

    RES_ACT_DIM = 3  # [delta_thr_cmd, delta_ax_des, delta_az_des]
    FEAT_DIM = 34

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        cfg: Rocket3DConfig | None = None,
        pid_params: dict | None = None,
        hidden: tuple[int, ...] = (128, 128),
        lr: float = 1.2e-4,
        use_cbf: bool = True,
        use_aero_features: bool = True,
        thr_scale: float = 0.55,
        lat_scale: float = 3.0,
        n_envs: int = 128,
    ):
        super().__init__(
            "Res-PPO",
            self.FEAT_DIM,
            self.RES_ACT_DIM,
            device,
            hidden=hidden,
            lr=lr,
            ent_coef=0.0001,
            clip_eps=0.10,
            epochs=4,
            minibatch_size=2048,
            use_clip=True,
        )
        self.raw_obs_dim = obs_dim
        self.raw_act_dim = act_dim
        self.cfg = cfg or Rocket3DConfig()
        self.pid_params = dict(DEFAULT_PID_PARAMS if pid_params is None else pid_params)
        self.use_cbf = use_cbf
        self.use_aero_features = use_aero_features
        self.thr_scale = float(thr_scale)
        self.lat_scale = float(lat_scale)
        self.integ = np.zeros(n_envs, dtype=np.float64)

        last_lin = [m for m in self.net.actor if isinstance(m, nn.Linear)][-1]
        nn.init.orthogonal_(last_lin.weight, gain=1e-3)
        nn.init.zeros_(last_lin.bias)
        with torch.no_grad():
            self.net.log_std.fill_(-2.0)

    def reset(self, mask=None):
        if mask is None:
            self.integ[:] = 0.0
        else:
            if np.shape(mask)[0] != self.integ.shape[0]:
                self.integ = np.zeros(np.shape(mask)[0], dtype=np.float64)
            else:
                self.integ[mask] = 0.0

    def extract_features(self, obs: np.ndarray) -> np.ndarray:
        feat = compute_physics_features(obs, self.cfg)
        if not self.use_aero_features:
            feat = feat.copy()
            feat[:, 26:] = 0.0
        return feat

    def combine_action(self, obs: np.ndarray, raw_delta: np.ndarray) -> np.ndarray:
        """Map 3-D RL guidance residual [d_thr, d_ax, d_az] + PID guidance + CBF -> 6-D actuators."""
        c = self.cfg
        p = self.pid_params
        hh = c.height / 2.0
        gm = np.deg2rad(c.gimbal_max_deg)
        n = obs.shape[0]
        if self.integ.shape[0] != n:
            self.integ = np.zeros(n, dtype=np.float64)

        x = obs[:, 0] * 50.0
        y = obs[:, 1] * 100.0
        z = obs[:, 2] * 50.0
        vx = obs[:, 3] * 10.0
        vy = obs[:, 4] * 20.0
        vz = obs[:, 5] * 10.0
        quat = obs[:, 6:10].astype(np.float64)
        omega = obs[:, 10:13].astype(np.float64)
        fuel = obs[:, 13].astype(np.float64) * c.fuel_mass

        R = quat_to_rotmat(quat)
        u_cur = R[:, :, 1]
        mass = c.dry_mass + fuel
        zcg = fuel * c.tank_center / mass
        h = np.maximum(y - (hh + zcg) * np.maximum(u_cur[:, 1], 0.0), 0.0)

        vt = -np.maximum(np.sqrt(2.0 * p["a_dec"] * np.maximum(h - 1.0, 0.0)), p["v_floor"])
        ev = vt - vy
        self.integ = np.clip(self.integ + ev * c.dt, -3.0, 3.0) * 0.995
        a_des = p["kp_v"] * ev + p["ki_v"] * self.integ
        T_cmd = mass * (c.g + a_des) / np.maximum(u_cur[:, 1], 0.7)

        d = np.clip(raw_delta, -1.0, 1.0)
        thr_cmd = T_cmd / c.max_thrust + self.thr_scale * d[:, 0]

        if self.use_cbf:
            v_safe = -np.maximum(0.95, np.sqrt(2.0 * 2.2 * np.maximum(h - 1.2, 0.0)))
            viol = (h < 30.0) & (vy < v_safe)
            if np.any(viol):
                T_req = mass * (c.g + 6.0 * (v_safe - vy)) / np.maximum(u_cur[:, 1], 0.65)
                thr_min = np.clip(T_req / c.max_thrust, c.min_throttle, 1.0)
                thr_cmd = np.where(viol, np.maximum(thr_cmd, thr_min), thr_cmd)

        on = thr_cmd > p["off_thr"]
        thr = np.clip(thr_cmd, c.min_throttle, 1.0)
        a0 = np.where(
            on,
            c.off_threshold + (thr - c.min_throttle) / (1.0 - c.min_throttle) * (1.0 - c.off_threshold),
            -1.0,
        )
        T = np.where(on, thr * c.max_thrust, 0.0)

        fade = np.clip((h - 3.0) / max(p["h_fade"], 1e-3), 0.0, 1.0)
        ax_des = (-p["kx"] * x - p["kvx"] * vx) * fade + self.lat_scale * d[:, 1]
        az_des = (-p["kx"] * z - p["kvx"] * vz) * fade + self.lat_scale * d[:, 2]
        ah = np.hypot(ax_des, az_des)
        theta_lim = np.where(h < 6.0, np.deg2rad(9.0), p["theta_max"])
        ah_max = c.g * np.tan(theta_lim)
        scale = np.where(ah > ah_max, ah_max / np.maximum(ah, 1e-8), 1.0)
        ax_des *= scale
        az_des *= scale

        u_des = np.stack([ax_des, np.full(n, c.g), az_des], axis=-1)
        u_des /= np.maximum(np.linalg.norm(u_des, axis=-1, keepdims=True), 1e-8)

        e_world = np.cross(u_cur, u_des)
        e_body = np.einsum("nji,nj->ni", R, e_world)
        i_lat = (
            c.dry_mass * c.height ** 2 / 12.0
            + c.dry_mass * zcg ** 2
            + fuel * c.tank_len ** 2 / 12.0
            + fuel * (c.tank_center - zcg) ** 2
        )
        i_roll = 0.5 * mass * c.body_radius ** 2

        tau_x = i_lat * (p["kp_th"] * e_body[:, 0] - p["kd_th"] * omega[:, 0])
        tau_z = i_lat * (p["kp_th"] * e_body[:, 2] - p["kd_th"] * omega[:, 2])
        tau_y = -i_roll * p["kd_roll"] * omega[:, 1]

        l_eng = hh + zcg
        l_rcs = hh - zcg
        sin_gm = np.sin(gm)
        s_x = np.clip(tau_z / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        s_z = np.clip(-tau_x / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        a1 = np.where(on, np.arcsin(s_x) / gm, 0.0)
        a2 = np.where(on, np.arcsin(s_z) / gm, 0.0)

        tau_x_res = tau_x - np.where(on, -l_eng * T * np.sin(a2 * gm), 0.0)
        tau_z_res = tau_z - np.where(on, +l_eng * T * np.sin(a1 * gm), 0.0)
        a3 = np.clip(-tau_z_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a4 = np.clip(tau_x_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a5 = np.clip(tau_y / (c.rcs_roll_arm * c.rcs_force), -1.0, 1.0)
        return np.stack([a0, a1, a2, a3, a4, a5], axis=-1).astype(np.float32)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        single = obs.ndim == 1
        obs_b = obs[None, :] if single else obs
        feat = self.extract_features(obs_b)
        x = torch.as_tensor(self.obs_rms.normalize(feat), dtype=torch.float32, device=self.device)
        if deterministic:
            raw_delta = self.net.act_deterministic(x).cpu().numpy()
        else:
            a, _, _, _ = self.net.get_action_and_value(x)
            raw_delta = a.cpu().numpy()
        comb = self.combine_action(obs_b, raw_delta)
        return comb[0] if single else comb

    def export_policy(self) -> dict:
        return {
            "kind": "res_ppo_pid_cbf",
            "base": "PID-3D",
            "use_cbf": bool(self.use_cbf),
            "thr_scale": self.thr_scale,
            "lat_scale": self.lat_scale,
            "pid_params": dict(self.pid_params),
            "obs_mean": self.obs_rms.mean.tolist(),
            "obs_var": self.obs_rms.var.tolist(),
            "obs_clip": self.obs_rms.clip,
            "obs_eps": self.obs_rms.eps,
            "actor": export_sequential_weights(self.net.actor),
        }
