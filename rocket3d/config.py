"""Configuration for the 3D 6-DoF Rocket Descent environment."""

from dataclasses import dataclass, asdict


@dataclass
class Rocket3DConfig:
    # Simulation timing & gravity
    dt: float = 0.05
    g: float = 9.81
    max_steps: int = 600

    # Vehicle geometry & mass properties (Falcon-9-inspired scaled booster)
    dry_mass: float = 600.0
    fuel_mass: float = 150.0
    height: float = 10.0
    body_radius: float = 0.7
    leg_span: float = 2.0
    tank_len: float = 5.0
    tank_center: float = -2.5
    z_cp: float = 1.5

    # Propulsion & actuators
    max_thrust: float = 20000.0
    min_throttle: float = 0.40
    off_threshold: float = -0.50
    isp: float = 230.0
    gimbal_max_deg: float = 15.0
    rcs_force: float = 300.0
    rcs_roll_arm: float = 0.7
    rcs_isp: float = 60.0

    # Aerodynamics & disturbance
    drag_k: float = 6.0
    ang_damp: float = 0.30
    gust_tau: float = 1.0

    # Pad & landing criteria
    pad_radius: float = 10.0
    land_vy: float = 2.0
    land_vh: float = 1.0
    land_theta_deg: float = 10.0
    settle_steps: int = 5
    leg_sense_height: float = 0.30
    oob_xy: float = 200.0
    oob_y: float = 350.0

    # Reward shaping weights (3D extension of v2)
    w_d: float = 100.0
    w_v: float = 50.0
    w_theta: float = 50.0
    w_leg: float = 10.0
    c_fuel: float = 0.30
    c_rcs: float = 0.05
    c_time: float = 0.20
    r_land: float = 200.0
    r_crash: float = -100.0
    d_scale: float = 100.0
    v_scale: float = 20.0

    # Observation & action dims
    obs_dim: int = 26
    act_dim: int = 6

    def to_dict(self) -> dict:
        return asdict(self)


NOMINAL_RANGE = {
    "y": (110.0, 160.0),
    "xz": (-10.0, 10.0),
    "vh": (-1.0, 1.0),
    "vy": (-14.0, -8.0),
    "theta_deg": (0.0, 2.0),
    "omega": (-0.01, 0.01),
    "wind": (-1.0, 1.0),
    "gust_sigma": (0.0, 0.0),
}

RANDOMIZED_RANGE = {
    "y": (100.0, 180.0),
    "xz": (-25.0, 25.0),
    "vh": (-4.0, 4.0),
    "vy": (-18.0, -6.0),
    "theta_deg": (0.0, 6.0),
    "omega": (-0.06, 0.06),
    "wind": (-8.0, 8.0),
    "gust_sigma": (0.0, 2.5),
}
