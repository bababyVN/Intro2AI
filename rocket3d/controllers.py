"""Classic control baselines for 3D 6-DoF Rocket Descent: PID-3D and Gain-Scheduled LQR-3D."""

from __future__ import annotations

import numpy as np
from .config import Rocket3DConfig
from .env3d import quat_to_rotmat


DEFAULT_PID_PARAMS = {
    "a_dec": 1.77,
    "v_floor": 1.50,
    "kp_v": 12.73,
    "ki_v": 0.40,
    "kx": 0.22,
    "kvx": 0.59,
    "theta_max": 0.61,
    "kp_th": 13.31,
    "kd_th": 7.77,
    "kd_roll": 4.0,
    "h_fade": 2.12,
    "off_thr": 0.30,
}


class PID3DController:
    """Vectorized Dual-Loop 3D PID Controller with online mass/CoG/inertia computation."""

    def __init__(self, cfg: Rocket3DConfig | None = None, params: dict | None = None, n_envs: int = 1):
        self.name = "PID-3D"
        self.cfg = cfg or Rocket3DConfig()
        self.p = dict(DEFAULT_PID_PARAMS if params is None else params)
        self.n_envs = n_envs
        self.integ = np.zeros(n_envs, dtype=np.float64)

    def reset(self, mask: np.ndarray | None = None):
        if mask is None:
            self.integ[:] = 0.0
        else:
            self.integ[mask] = 0.0

    def act(self, obs: np.ndarray) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        n = obs.shape[0]
        if n != self.integ.shape[0]:
            self.integ = np.zeros(n, dtype=np.float64)

        c = self.cfg
        p = self.p
        hh = c.height / 2.0
        gm = np.deg2rad(c.gimbal_max_deg)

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
        u_cur = R[:, :, 1]  # current body-up axis in world frame

        mass = c.dry_mass + fuel
        zcg = fuel * c.tank_center / mass
        h = np.maximum(y - (hh + zcg) * np.maximum(u_cur[:, 1], 0.0), 0.0)

        # Loop 1: Vertical descent velocity -> throttle
        vt = -np.maximum(np.sqrt(2.0 * p["a_dec"] * np.maximum(h - 1.0, 0.0)), p["v_floor"])
        ev = vt - vy
        self.integ = np.clip(self.integ + ev * c.dt, -3.0, 3.0) * 0.995
        a_des = p["kp_v"] * ev + p["ki_v"] * self.integ
        T_cmd = mass * (c.g + a_des) / np.maximum(u_cur[:, 1], 0.7)
        thr_cmd = T_cmd / c.max_thrust
        on = thr_cmd > p["off_thr"]
        thr = np.clip(thr_cmd, c.min_throttle, 1.0)
        a0 = np.where(
            on,
            c.off_threshold + (thr - c.min_throttle) / (1.0 - c.min_throttle) * (1.0 - c.off_threshold),
            -1.0,
        )
        T = np.where(on, thr * c.max_thrust, 0.0)

        # Loop 2: 3D lateral guidance -> desired up vector -> body torque -> gimbal + RCS
        fade = np.clip((h - 3.0) / max(p["h_fade"], 1e-3), 0.0, 1.0)
        ax_des = (-p["kx"] * x - p["kvx"] * vx) * fade
        az_des = (-p["kx"] * z - p["kvx"] * vz) * fade
        ah = np.hypot(ax_des, az_des)
        ah_max = c.g * np.tan(p["theta_max"])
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

        # Gimbal allocation: tau_x = -l_eng * F_z, tau_z = +l_eng * F_x
        s_x = np.clip(tau_z / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        s_z = np.clip(-tau_x / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        a1 = np.where(on, np.arcsin(s_x) / gm, 0.0)
        a2 = np.where(on, np.arcsin(s_z) / gm, 0.0)

        # Residual torque -> RCS
        tau_x_gim = np.where(on, -l_eng * T * np.sin(a2 * gm), 0.0)
        tau_z_gim = np.where(on, +l_eng * T * np.sin(a1 * gm), 0.0)
        tau_x_res = tau_x - tau_x_gim
        tau_z_res = tau_z - tau_z_gim

        a3 = np.clip(-tau_z_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a4 = np.clip(tau_x_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a5 = np.clip(tau_y / (c.rcs_roll_arm * c.rcs_force), -1.0, 1.0)

        act = np.stack([a0, a1, a2, a3, a4, a5], axis=-1).astype(np.float32)
        return act[0] if single else act


def _solve_dare_iterative(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, n_iter: int = 80) -> np.ndarray:
    """Pure NumPy iterative discrete algebraic Riccati solver -> feedback gain K."""
    P = Q.copy()
    for _ in range(n_iter):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(P_next - P)) < 1e-7:
            P = P_next
            break
        P = P_next
    BtP = B.T @ P
    return np.linalg.solve(R + BtP @ B, BtP @ A)


class LQR3DController:
    """Gain-Scheduled 3D LQR Controller linearized around upright hover."""

    def __init__(self, cfg: Rocket3DConfig | None = None):
        self.name = "LQR-3D"
        self.cfg = cfg or Rocket3DConfig()
        self._build_gain_table()

    def _build_gain_table(self):
        c = self.cfg
        dt = c.dt
        hh = c.height / 2.0
        self.fuel_grid = np.linspace(0.0, c.fuel_mass, 11)
        self.K_lat_table = []
        self.K_vert_table = []

        # Lateral subsystem state: [pos_err, vel, tilt_angle, omega] -> torque_cmd
        Q_lat = np.diag([25.0, 45.0, 20.0, 6.0])
        R_lat = np.array([[0.00015]])

        # Vertical subsystem state: [alt_err, vy_err] -> delta_thrust_accel
        Q_v = np.diag([0.5, 16.0])
        R_v = np.array([[0.05]])

        for fuel in self.fuel_grid:
            mass = c.dry_mass + fuel
            zcg = fuel * c.tank_center / mass
            i_lat = (
                c.dry_mass * c.height ** 2 / 12.0
                + c.dry_mass * zcg ** 2
                + fuel * c.tank_len ** 2 / 12.0
                + fuel * (c.tank_center - zcg) ** 2
            )
            # Linearized lateral dynamics around hover (T = m*g):
            # p_dot = v, v_dot = g * tilt, tilt_dot = omega, omega_dot = u_tau / I_lat - ang_damp * omega
            A_c = np.array(
                [
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, c.g, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, -c.ang_damp],
                ]
            )
            B_c = np.array([[0.0], [0.0], [0.0], [1.0 / i_lat]])
            A_d = np.eye(4) + dt * A_c
            B_d = dt * B_c
            self.K_lat_table.append(_solve_dare_iterative(A_d, B_d, Q_lat, R_lat)[0])

            A_v = np.array([[1.0, dt], [0.0, 1.0]])
            B_v = np.array([[0.5 * dt * dt], [dt]])
            self.K_vert_table.append(_solve_dare_iterative(A_v, B_v, Q_v, R_v)[0])

        self.K_lat_table = np.array(self.K_lat_table)
        self.K_vert_table = np.array(self.K_vert_table)

    def reset(self, mask: np.ndarray | None = None):
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        single = obs.ndim == 1
        if single:
            obs = obs[None, :]
        n = obs.shape[0]
        c = self.cfg
        hh = c.height / 2.0
        gm = np.deg2rad(c.gimbal_max_deg)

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

        # Interpolate gain index from fuel
        idx = np.clip(np.round(fuel / c.fuel_mass * 10.0).astype(int), 0, 10)
        K_lat = self.K_lat_table[idx]
        K_v = self.K_vert_table[idx]

        # Vertical reference glideslope + LQR tracking
        vt = -np.maximum(np.sqrt(2.0 * 1.75 * np.maximum(h - 1.0, 0.0)), 1.45)
        a_des = -K_v[:, 0] * 0.0 - K_v[:, 1] * (vy - vt)
        T_cmd = mass * (c.g + a_des) / np.maximum(u_cur[:, 1], 0.7)
        thr_cmd = T_cmd / c.max_thrust
        on = thr_cmd > 0.30
        thr = np.clip(thr_cmd, c.min_throttle, 1.0)
        a0 = np.where(
            on,
            c.off_threshold + (thr - c.min_throttle) / (1.0 - c.min_throttle) * (1.0 - c.off_threshold),
            -1.0,
        )
        T = np.where(on, thr * c.max_thrust, 0.0)

        # Attitude angles in world/body frame for decoupled X and Z LQR channels:
        # u_cur_x ~ tilt toward +X corresponds to -theta_z; u_cur_z ~ tilt toward +Z corresponds to +theta_x
        tilt_x_dir = np.arcsin(np.clip(u_cur[:, 0], -1.0, 1.0))  # nose leaned +X -> negative omega_z needed to upright
        tilt_z_dir = np.arcsin(np.clip(u_cur[:, 2], -1.0, 1.0))  # nose leaned +Z -> positive omega_x needed to upright

        # Convert world omega to approximate world tilt rates (small angle) or transform body omega
        omega_w = np.einsum("nij,nj->ni", R, omega)

        fade = np.clip((h - 2.5) / 2.5, 0.0, 1.0)
        # For X channel: state = [x*fade, vx*fade, -tilt_x_dir, omega_w_z] -> torque_z_world
        # Wait: let's check sign!
        # Let th_z = -tilt_x_dir (so th_z > 0 leans -X, accelerating -X; wait: +tilt_x_dir accelerates +X!)
        # In A_c: v_dot = +g * th. So th_X = +tilt_x_dir! And d/dt(tilt_x_dir) = -omega_z!
        # So state_X = [x*fade, vx*fade, tilt_x_dir, -omega_w[:, 2]], and u_X = -K @ state_X is desired -tau_z!
        # Hence tau_z_world = +K @ state_X!
        s_x = np.stack([x * fade, vx * fade, tilt_x_dir, -omega_w[:, 2]], axis=-1)
        tau_z_w = np.sum(K_lat * s_x, axis=-1)

        # For Z channel: v_z_dot = +g * tilt_z_dir, d/dt(tilt_z_dir) = +omega_x!
        # So state_Z = [z*fade, vz*fade, tilt_z_dir, omega_w[:, 0]], and u_Z = -K @ state_Z is desired +tau_x!
        s_z = np.stack([z * fade, vz * fade, tilt_z_dir, omega_w[:, 0]], axis=-1)
        tau_x_w = -np.sum(K_lat * s_z, axis=-1)

        tau_w = np.stack([tau_x_w, np.zeros(n), tau_z_w], axis=-1)
        tau_b = np.einsum("nji,nj->ni", R, tau_w)
        i_roll = 0.5 * mass * c.body_radius ** 2
        tau_b[:, 1] = -i_roll * 4.0 * omega[:, 1]

        l_eng = hh + zcg
        l_rcs = hh - zcg
        sin_gm = np.sin(gm)

        gx_s = np.clip(tau_b[:, 2] / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        gz_s = np.clip(-tau_b[:, 0] / (l_eng * np.maximum(T, 1.0)), -sin_gm, sin_gm)
        a1 = np.where(on, np.arcsin(gx_s) / gm, 0.0)
        a2 = np.where(on, np.arcsin(gz_s) / gm, 0.0)

        tau_x_res = tau_b[:, 0] - np.where(on, -l_eng * T * np.sin(a2 * gm), 0.0)
        tau_z_res = tau_b[:, 2] - np.where(on, +l_eng * T * np.sin(a1 * gm), 0.0)

        a3 = np.clip(-tau_z_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a4 = np.clip(tau_x_res / (l_rcs * c.rcs_force), -1.0, 1.0)
        a5 = np.clip(tau_b[:, 1] / (c.rcs_roll_arm * c.rcs_force), -1.0, 1.0)

        act = np.stack([a0, a1, a2, a3, a4, a5], axis=-1).astype(np.float32)
        return act[0] if single else act
