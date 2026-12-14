"""Vectorized 3D 6-DoF Rocket Descent simulator and Gymnasium wrapper."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import Rocket3DConfig, NOMINAL_RANGE, RANDOMIZED_RANGE

RUNNING, LANDED, CRASH, OOB, TIMEOUT = 0, 1, 2, 3, 4


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert batch of unit quaternions (N, 4) [w, x, y, z] to rotation matrices (N, 3, 3)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.empty((q.shape[0], 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product for batches of quaternions (N, 4)."""
    w1, x1, y1, z1 = q1[:, 0], q1[:, 1], q1[:, 2], q1[:, 3]
    w2, x2, y2, z2 = q2[:, 0], q2[:, 1], q2[:, 2], q2[:, 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def quat_step(q: np.ndarray, omega_body: np.ndarray, dt: float) -> np.ndarray:
    """Exact exponential-map integration of body angular velocity omega_body (N, 3)."""
    angle = np.linalg.norm(omega_body, axis=-1, keepdims=True) * dt
    half = 0.5 * angle
    # Taylor fallback for tiny angles
    small = angle < 1e-8
    scale = np.where(small, 0.5 * dt, np.sin(half) / np.maximum(angle, 1e-12) * dt)
    dq = np.concatenate([np.cos(half), omega_body * scale], axis=-1)
    qn = quat_mul(q, dq)
    qn /= np.maximum(np.linalg.norm(qn, axis=-1, keepdims=True), 1e-12)
    # Canonicalize sign (w >= 0)
    sign = np.where(qn[:, :1] < 0.0, -1.0, 1.0)
    return qn * sign


def axis_angle_to_quat(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Convert unit axis (N, 3) and angle (N,) to unit quaternions (N, 4)."""
    half = 0.5 * angle[:, None]
    q = np.concatenate([np.cos(half), axis * np.sin(half)], axis=-1)
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    sign = np.where(q[:, :1] < 0.0, -1.0, 1.0)
    return q * sign


class VecRocket3D:
    """Fast vectorized 3D 6-DoF rocket landing environment."""

    def __init__(
        self,
        n_envs: int = 1,
        cfg: Rocket3DConfig | None = None,
        mode: str = "mixed",
        nominal_prob: float = 0.25,
        seed: int = 0,
        actuator_delay_steps: int = 0,
        mass_scale_range: tuple[float, float] = (1.0, 1.0),
        thrust_scale_range: tuple[float, float] = (1.0, 1.0),
    ):
        self.n_envs = n_envs
        self.cfg = cfg or Rocket3DConfig()
        self.mode = mode  # "nominal", "randomized", or "mixed"
        self.nominal_prob = nominal_prob
        self.rng = np.random.default_rng(seed)
        self.actuator_delay_steps = int(max(0, actuator_delay_steps))
        self.mass_scale_range = mass_scale_range
        self.thrust_scale_range = thrust_scale_range

        self.hh = self.cfg.height / 2.0
        self.gm = np.deg2rad(self.cfg.gimbal_max_deg)

        # State buffers
        self.pos = np.zeros((n_envs, 3), dtype=np.float64)
        self.vel = np.zeros((n_envs, 3), dtype=np.float64)
        self.quat = np.zeros((n_envs, 4), dtype=np.float64)
        self.omega = np.zeros((n_envs, 3), dtype=np.float64)
        self.fuel = np.zeros(n_envs, dtype=np.float64)
        self.fuel_used = np.zeros(n_envs, dtype=np.float64)
        self.dry_mass_eff = np.full(n_envs, self.cfg.dry_mass, dtype=np.float64)
        self.max_thrust_eff = np.full(n_envs, self.cfg.max_thrust, dtype=np.float64)
        self.act_queue = np.zeros((n_envs, self.actuator_delay_steps + 1, 6), dtype=np.float64)
        self.wind = np.zeros((n_envs, 2), dtype=np.float64)  # (wx, wz)
        self.gust = np.zeros((n_envs, 2), dtype=np.float64)
        self.gust_sigma = np.zeros(n_envs, dtype=np.float64)
        self.prev_act = np.zeros((n_envs, 6), dtype=np.float64)
        self.t = np.zeros(n_envs, dtype=np.int32)
        self.settle = np.zeros(n_envs, dtype=np.int32)
        self.phi_prev = np.zeros(n_envs, dtype=np.float64)
        self.td_speed = np.zeros(n_envs, dtype=np.float64)
        self.td_vy = np.zeros(n_envs, dtype=np.float64)
        self.td_vh = np.zeros(n_envs, dtype=np.float64)
        self.td_xerr = np.zeros(n_envs, dtype=np.float64)
        self.td_tilt_deg = np.zeros(n_envs, dtype=np.float64)

        self.reset()

    def _zcg(self, fuel: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        dm = self.dry_mass_eff if idx is None else self.dry_mass_eff[idx]
        return fuel * self.cfg.tank_center / (dm + fuel)

    def _inertia(self, fuel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        dm = self.dry_mass_eff
        z = self._zcg(fuel)
        i_lat = (
            dm * c.height ** 2 / 12.0
            + dm * z ** 2
            + fuel * c.tank_len ** 2 / 12.0
            + fuel * (c.tank_center - z) ** 2
        )
        i_roll = 0.5 * (dm + fuel) * c.body_radius ** 2
        return i_lat, i_roll

    def _leg_and_nose_y(self, R: np.ndarray, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return leg heights (K, 4) and nose height (K,) in world Y."""
        fuel = self.fuel if idx is None else self.fuel[idx]
        pos_y = self.pos[:, 1] if idx is None else self.pos[idx, 1]
        z = self._zcg(fuel, idx)
        y_geo = pos_y - R[:, 1, 1] * z
        L = self.cfg.leg_span
        hh = self.hh
        leg_y = np.stack(
            [
                y_geo + R[:, 1, 0] * L - R[:, 1, 1] * hh,
                y_geo - R[:, 1, 0] * L - R[:, 1, 1] * hh,
                y_geo + R[:, 1, 2] * L - R[:, 1, 1] * hh,
                y_geo - R[:, 1, 2] * L - R[:, 1, 1] * hh,
            ],
            axis=-1,
        )
        nose_y = y_geo + R[:, 1, 1] * hh
        return leg_y, nose_y

    def _potential(self, R: np.ndarray, leg_y: np.ndarray) -> np.ndarray:
        c = self.cfg
        dist = np.linalg.norm(self.pos, axis=-1) / c.d_scale
        speed = np.linalg.norm(self.vel, axis=-1) / c.v_scale
        tilt = np.arccos(np.clip(R[:, 1, 1], -1.0, 1.0))
        n_legs = (leg_y < c.leg_sense_height).sum(axis=-1).astype(np.float64)
        return -c.w_d * dist - c.w_v * speed - c.w_theta * tilt + c.w_leg * n_legs

    def reset(self, mask: np.ndarray | None = None) -> np.ndarray:
        if mask is None:
            mask = np.ones(self.n_envs, dtype=bool)
        idx = np.flatnonzero(mask)
        k = idx.size
        if k == 0:
            return self.get_obs()

        if self.mode == "nominal":
            is_nom = np.ones(k, dtype=bool)
        elif self.mode == "randomized":
            is_nom = np.zeros(k, dtype=bool)
        else:
            is_nom = self.rng.random(k) < self.nominal_prob

        def sample_field(name: str, shape_tail: tuple = ()) -> np.ndarray:
            lo_n, hi_n = NOMINAL_RANGE[name]
            lo_r, hi_r = RANDOMIZED_RANGE[name]
            v_n = self.rng.uniform(lo_n, hi_n, size=(k,) + shape_tail)
            v_r = self.rng.uniform(lo_r, hi_r, size=(k,) + shape_tail)
            sel = is_nom if not shape_tail else is_nom[:, None]
            return np.where(sel, v_n, v_r)

        x = sample_field("xz")
        z = sample_field("xz")
        y = sample_field("y")
        self.pos[idx] = np.stack([x, y, z], axis=-1)

        vx = sample_field("vh")
        vz = sample_field("vh")
        vy = sample_field("vy")
        self.vel[idx] = np.stack([vx, vy, vz], axis=-1)

        # Random tilt direction in XZ plane + small random roll
        tilt_deg = sample_field("theta_deg")
        tilt_rad = np.deg2rad(tilt_deg)
        az = self.rng.uniform(0.0, 2.0 * np.pi, size=k)
        tilt_axis = np.stack([np.cos(az), np.zeros(k), np.sin(az)], axis=-1)
        q_tilt = axis_angle_to_quat(tilt_axis, tilt_rad)
        roll_rad = np.deg2rad(np.where(is_nom, self.rng.uniform(-2.0, 2.0, size=k), self.rng.uniform(-8.0, 8.0, size=k)))
        q_roll = axis_angle_to_quat(np.tile([0.0, 1.0, 0.0], (k, 1)), roll_rad)
        self.quat[idx] = quat_mul(q_tilt, q_roll)
        sign = np.where(self.quat[idx, :1] < 0.0, -1.0, 1.0)
        self.quat[idx] *= sign

        self.omega[idx] = sample_field("omega", (3,))
        self.fuel[idx] = self.cfg.fuel_mass
        self.fuel_used[idx] = 0.0
        self.wind[idx] = sample_field("wind", (2,))
        self.gust[idx] = 0.0
        self.gust_sigma[idx] = sample_field("gust_sigma")
        self.prev_act[idx] = 0.0
        self.act_queue[idx] = 0.0
        if self.mass_scale_range != (1.0, 1.0):
            ms = self.rng.uniform(self.mass_scale_range[0], self.mass_scale_range[1], size=k)
            self.dry_mass_eff[idx] = self.cfg.dry_mass * np.where(is_nom, 1.0, ms)
        else:
            self.dry_mass_eff[idx] = self.cfg.dry_mass
        if self.thrust_scale_range != (1.0, 1.0):
            ts = self.rng.uniform(self.thrust_scale_range[0], self.thrust_scale_range[1], size=k)
            self.max_thrust_eff[idx] = self.cfg.max_thrust * np.where(is_nom, 1.0, ts)
        else:
            self.max_thrust_eff[idx] = self.cfg.max_thrust
        self.t[idx] = 0
        self.settle[idx] = 0

        R = quat_to_rotmat(self.quat[idx])
        leg_y, _ = self._leg_and_nose_y(R, idx)
        # Temporarily compute potential on slice
        c = self.cfg
        dist = np.linalg.norm(self.pos[idx], axis=-1) / c.d_scale
        speed = np.linalg.norm(self.vel[idx], axis=-1) / c.v_scale
        tilt = np.arccos(np.clip(R[:, 1, 1], -1.0, 1.0))
        n_legs = (leg_y < c.leg_sense_height).sum(axis=-1).astype(np.float64)
        self.phi_prev[idx] = -c.w_d * dist - c.w_v * speed - c.w_theta * tilt + c.w_leg * n_legs
        self.td_speed[idx] = 0.0
        self.td_vy[idx] = 0.0
        self.td_vh[idx] = 0.0
        self.td_xerr[idx] = 0.0
        self.td_tilt_deg[idx] = 0.0
        return self.get_obs()

    def get_obs(self) -> np.ndarray:
        c = self.cfg
        R = quat_to_rotmat(self.quat)
        leg_y, _ = self._leg_and_nose_y(R)
        leg_flags = (leg_y < c.leg_sense_height).astype(np.float32)
        wind_tot = (self.wind + self.gust) / 8.0
        obs = np.concatenate(
            [
                np.stack([self.pos[:, 0] / 50.0, self.pos[:, 1] / 100.0, self.pos[:, 2] / 50.0], axis=-1),
                np.stack([self.vel[:, 0] / 10.0, self.vel[:, 1] / 20.0, self.vel[:, 2] / 10.0], axis=-1),
                self.quat,
                self.omega,
                (self.fuel / c.fuel_mass)[:, None],
                leg_flags,
                self.prev_act,
                wind_tot,
            ],
            axis=-1,
        )
        return obs.astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        c = self.cfg
        dt = c.dt
        act_cmd = np.clip(actions.astype(np.float64), -1.0, 1.0)
        if self.actuator_delay_steps > 0:
            act = self.act_queue[:, 0, :].copy()
            self.act_queue[:, :-1, :] = self.act_queue[:, 1:, :]
            self.act_queue[:, -1, :] = act_cmd
        else:
            act = act_cmd
        frozen = self.settle > 0
        active = ~frozen

        has_fuel = self.fuel > 0.0
        on = (act[:, 0] >= c.off_threshold) & has_fuel
        thr = np.where(
            on,
            c.min_throttle + (1.0 - c.min_throttle) * (act[:, 0] - c.off_threshold) / (1.0 - c.off_threshold),
            0.0,
        )
        gx = act[:, 1] * self.gm
        gz = act[:, 2] * self.gm
        rcs_x = act[:, 3] * has_fuel
        rcs_z = act[:, 4] * has_fuel
        rcs_r = act[:, 5] * has_fuel

        mass = self.dry_mass_eff + self.fuel
        zcg_old = self._zcg(self.fuel)
        T = thr * self.max_thrust_eff
        Frx = rcs_x * c.rcs_force
        Frz = rcs_z * c.rcs_force
        Frr = rcs_r * c.rcs_force

        # Thrust direction in body frame (unit vector)
        sx, cx = np.sin(gx), np.cos(gx)
        sz, cz = np.sin(gz), np.cos(gz)
        F_th_b = np.stack([T * sx * cz, T * cx * cz, T * sz], axis=-1)
        F_rcs_b = np.stack([Frx, np.zeros_like(Frx), Frz], axis=-1)
        F_body = F_th_b + F_rcs_b

        # Rotation matrix body -> world
        R = quat_to_rotmat(self.quat)
        F_world = np.einsum("nij,nj->ni", R, F_body)

        # Wind OU gusts
        z_noise = self.rng.standard_normal((self.n_envs, 2))
        self.gust += (-self.gust / c.gust_tau) * dt + self.gust_sigma[:, None] * np.sqrt(2.0 * dt / c.gust_tau) * z_noise
        w_tot = self.wind + self.gust

        v_rel = np.stack([self.vel[:, 0] - w_tot[:, 0], self.vel[:, 1], self.vel[:, 2] - w_tot[:, 1]], axis=-1)
        rel_speed = np.linalg.norm(v_rel, axis=-1, keepdims=True)
        F_aero_w = -c.drag_k * rel_speed * v_rel
        F_world += F_aero_w

        acc = F_world / mass[:, None]
        acc[:, 1] -= c.g

        # Body torques: r x F for r=(0, ry, 0) gives (+ry*Fz, 0, -ry*Fx)
        F_aero_b = np.einsum("nji,nj->ni", R, F_aero_w)
        r_eng = -(self.hh + zcg_old)
        r_rcs = self.hh - zcg_old
        r_cp = c.z_cp - zcg_old

        tau_x = r_eng * F_th_b[:, 2] + r_rcs * Frz + r_cp * F_aero_b[:, 2]
        tau_y = c.rcs_roll_arm * Frr
        tau_z = -r_eng * F_th_b[:, 0] - r_rcs * Frx - r_cp * F_aero_b[:, 0]
        tau = np.stack([tau_x, tau_y, tau_z], axis=-1)

        i_lat, i_roll = self._inertia(self.fuel)
        I_vec = np.stack([i_lat, i_roll, i_lat], axis=-1)
        I_omega = I_vec * self.omega
        gyro = np.cross(self.omega, I_omega)
        alpha = (tau - gyro) / I_vec - c.ang_damp * self.omega

        # Propellant burn
        rcs_l1 = np.abs(rcs_x) + np.abs(rcs_z) + np.abs(rcs_r)
        burn = T / (c.isp * c.g) + rcs_l1 * c.rcs_force / (c.rcs_isp * c.g)
        dfuel = np.minimum(burn * dt, self.fuel)

        # Integrate active environments
        act_f = active.astype(np.float64)[:, None]
        self.vel += acc * dt * act_f
        self.pos += self.vel * dt * act_f
        self.omega += alpha * dt * act_f
        q_next = quat_step(self.quat, self.omega, dt)
        self.quat = np.where(active[:, None], q_next, self.quat)
        self.fuel -= dfuel * active
        self.fuel_used += dfuel * active

        # CoG shift compensation so geometric body stays continuous
        dz = self._zcg(self.fuel) - zcg_old
        R_new = quat_to_rotmat(self.quat)
        self.pos -= dz[:, None] * R_new[:, :, 1] * act_f

        # Store applied normalized previous action
        self.prev_act = np.stack([thr, act[:, 1], act[:, 2], rcs_x, rcs_z, rcs_r], axis=-1)
        self.t += 1

        # Contact & termination
        leg_y, nose_y = self._leg_and_nose_y(R_new)
        ymin = np.minimum(leg_y.min(axis=-1), nose_y)
        contact = active & (ymin <= 0.0)

        vh = np.hypot(self.vel[:, 0], self.vel[:, 2])
        tilt = np.arccos(np.clip(R_new[:, 1, 1], -1.0, 1.0))
        xerr = np.hypot(self.pos[:, 0], self.pos[:, 2])

        fast = ~(np.abs(self.vel[:, 1]) < c.land_vy)
        side = ~(vh < c.land_vh)
        tilted = ~(tilt < np.deg2rad(c.land_theta_deg))
        offpad = ~(xerr < c.pad_radius)
        nose_low = ~(nose_y > 0.5 * self.hh)
        safe_ok = ~fast & ~side & ~tilted & ~offpad & ~nose_low

        crash = contact & ~safe_ok
        safe = contact & safe_ok

        # Record true touchdown telemetry at initial contact before snapping
        speed_now = np.linalg.norm(self.vel, axis=-1)
        tilt_deg_now = np.rad2deg(tilt)
        self.td_speed = np.where(contact, speed_now, self.td_speed)
        self.td_vy = np.where(contact, self.vel[:, 1], self.td_vy)
        self.td_vh = np.where(contact, vh, self.td_vh)
        self.td_xerr = np.where(contact, xerr, self.td_xerr)
        self.td_tilt_deg = np.where(contact, tilt_deg_now, self.td_tilt_deg)

        # Snap safely landed rockets for settle steps
        self.pos[:, 1] = np.where(safe, self.pos[:, 1] - ymin, self.pos[:, 1])
        self.vel = np.where(safe[:, None], 0.0, self.vel)
        self.omega = np.where(safe[:, None], 0.0, self.omega)

        self.settle = np.where(safe, 1, np.where(frozen, self.settle + 1, self.settle))
        landed = frozen & (self.settle >= c.settle_steps)

        oob = (
            (~crash)
            & (~landed)
            & (
                (np.abs(self.pos[:, 0]) > c.oob_xy)
                | (np.abs(self.pos[:, 2]) > c.oob_xy)
                | (self.pos[:, 1] > c.oob_y)
            )
        )
        timeout = (~crash) & (~landed) & (~oob) & (self.t >= c.max_steps)

        outcome = np.full(self.n_envs, RUNNING, dtype=np.int32)
        outcome = np.where(crash, CRASH, outcome)
        outcome = np.where(landed, LANDED, outcome)
        outcome = np.where(oob, OOB, outcome)
        outcome = np.where(timeout, TIMEOUT, outcome)

        # Shaped reward (small time penalty prevents hover-until-timeout local optimum)
        phi_new = self._potential(R_new, leg_y)
        rew = (phi_new - self.phi_prev) - c.c_fuel * thr - c.c_rcs * rcs_l1 - c.c_time * active
        rew = np.where(landed, rew + c.r_land, rew)
        rew = np.where(crash | oob, rew + c.r_crash, rew)
        self.phi_prev = phi_new

        done = outcome != RUNNING

        infos = []
        if np.any(done):
            for i in np.flatnonzero(done):
                has_td = outcome[i] in (LANDED, CRASH)
                infos.append(
                    {
                        "env_idx": int(i),
                        "outcome": int(outcome[i]),
                        "fuel_used": float(self.fuel_used[i]),
                        "touchdown_speed": float(self.td_speed[i] if has_td else np.linalg.norm(self.vel[i])),
                        "vy": float(self.td_vy[i] if has_td else self.vel[i, 1]),
                        "vh": float(self.td_vh[i] if has_td else vh[i]),
                        "pad_error": float(self.td_xerr[i] if has_td else xerr[i]),
                        "tilt_deg": float(self.td_tilt_deg[i] if has_td else np.rad2deg(tilt[i])),
                        "fast": bool(fast[i]),
                        "side": bool(side[i]),
                        "tilted": bool(tilted[i]),
                        "offpad": bool(offpad[i]),
                        "nose_low": bool(nose_low[i]),
                        "steps": int(self.t[i]),
                    }
                )
            self.reset(done)

        return self.get_obs(), rew.astype(np.float32), done, infos


class RocketLanding3DEnv(gym.Env):
    """Single-instance Gymnasium wrapper around VecRocket3D."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: Rocket3DConfig | None = None, mode: str = "mixed", seed: int = 0):
        super().__init__()
        self.vec = VecRocket3D(n_envs=1, cfg=cfg, mode=mode, seed=seed)
        c = self.vec.cfg
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(c.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(c.act_dim,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.vec.rng = np.random.default_rng(seed)
        obs = self.vec.reset()
        return obs[0], {}

    def step(self, action: np.ndarray):
        obs, rew, done, infos = self.vec.step(np.asarray(action)[None, :])
        info = infos[0] if infos else {}
        terminated = bool(done[0] and info.get("outcome", RUNNING) != TIMEOUT)
        truncated = bool(done[0] and info.get("outcome", RUNNING) == TIMEOUT)
        return obs[0], float(rew[0]), terminated, truncated, info
