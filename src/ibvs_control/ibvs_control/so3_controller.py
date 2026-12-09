"""SO(3) interception with conic or planar-sector LOS regulation."""

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class OuterLoopConfig:
    """Tuning and vehicle parameters used by the 50 Hz outer loop.

    position_gain contains the positive ENU x/y/z position gains. The paper
    uses (1.0, 1.0, 1.0); the diagonal position weighting retains cancellation
    with the componentwise position feedback in the velocity error equation.
    velocity_gain contains the positive ENU x/y/z velocity error gains.
    v_c is the positive constant closing-speed component in m/s.
    planar_sector selects P's longitudinal barrier and lateral centering.
    k_b is sin(longitudinal half-angle) for PS-LOS, or 1-cos(cone angle)
    for the H baseline.
    c_omega is P's shared LOS/attitude gain. thrust_from_norm explicitly
    selects P's force-norm thrust; projection remains the platform default.
    """

    k1: float
    velocity_gain: tuple[float, float, float]
    k_b: float
    mass_kg: float
    thrust_max_n: float
    gravity_m_s2: float = 9.80665
    position_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    v_c: float = 0.5
    planar_sector: bool = False
    c_omega: float = 1.0
    thrust_from_norm: bool = False

    def validate(self) -> None:
        """Reject nonphysical gains and limits."""
        positive = (
            self.k1, self.k_b, self.mass_kg, self.v_c, self.c_omega,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in positive):
            raise ValueError(
                'k1, k_b, mass_kg, v_c, and c_omega must be positive'
            )
        position_gain = _vector3(self.position_gain, 'position_gain')
        if np.any(position_gain <= 0.0):
            raise ValueError('position_gain components must be positive')
        velocity_gain = _vector3(self.velocity_gain, 'velocity_gain')
        if np.any(velocity_gain <= 0.0):
            raise ValueError('velocity_gain components must be positive')
        if not 0.0 < self.k_b < 2.0:
            raise ValueError('k_b must be within (0, 2)')
        if self.planar_sector and self.k_b >= 1.0:
            raise ValueError('PS-LOS k_b must be within (0, 1)')
        if not math.isfinite(self.thrust_max_n) or self.thrust_max_n <= 0.0:
            raise ValueError('thrust_max_n must be finite and positive')
        if not math.isfinite(self.gravity_m_s2) or self.gravity_m_s2 <= 0.0:
            raise ValueError('gravity_m_s2 must be finite and positive')


@dataclass(frozen=True)
class OuterLoopResult:
    """Outer-loop outputs; z1 is signed longitudinal error for PS-LOS."""

    z1: float
    z2_e: np.ndarray
    acceleration_d_e: np.ndarray
    thrust_direction_d_e: np.ndarray
    attitude_d_b_to_e: np.ndarray
    omega1_b: np.ndarray
    thrust_n: float
    thrust_saturated: bool


@dataclass(frozen=True)
class InnerLoopResult:
    """Current-attitude H/P body rates and physically bounded thrust."""

    omega2_b: np.ndarray
    omega_d_b: np.ndarray
    thrust_n: float
    thrust_saturated: bool
    rate_saturated: bool


def compute_drag_force_e(
    velocity_e: Sequence[float],
    attitude_b_to_e: Sequence[Sequence[float]],
    drag_coefficients_b: Sequence[float],
) -> np.ndarray:
    """Evaluate the paper's linear body-frame aerodynamic drag model.

    The paper defines ``f_drag = -R_b^e D (R_b^e)^T v^e`` with
    ``D = diag(d_x, d_y, d_z)``.  The coefficients therefore have units of
    kg/s and must be nonnegative.  The returned force is expressed in ENU.
    """
    velocity = _vector3(velocity_e, 'velocity_e')
    rotation = _rotation3(attitude_b_to_e, 'attitude_b_to_e')
    coefficients = np.asarray(drag_coefficients_b, dtype=float)
    if (
        coefficients.shape != (3,)
        or not np.all(np.isfinite(coefficients))
        or np.any(coefficients < 0.0)
    ):
        raise ValueError(
            'drag_coefficients_b must contain three finite nonnegative values'
        )
    velocity_b = rotation.T @ velocity
    return -rotation @ (coefficients * velocity_b)


def compute_outer_loop(
    p_r_e: Sequence[float],
    v_r_e: Sequence[float],
    los_e: Sequence[float],
    designed_los_e: Sequence[float],
    attitude_b_to_e: Sequence[Sequence[float]],
    config: OuterLoopConfig,
    *,
    target_acceleration_e: Sequence[float] = (0.0, 0.0, 0.0),
    drag_force_e: Sequence[float] = (0.0, 0.0, 0.0),
    camera_position_b_m: Sequence[float] = (0.0, 0.0, 0.0),
    camera_to_body_rotation: Sequence[Sequence[float]] = (
        (0.0, 0.0, 1.0),
        (-1.0, 0.0, 0.0),
        (0.0, -1.0, 0.0),
    ),
) -> OuterLoopResult:
    """Evaluate interception with H's cone or P's camera-aligned PS-LOS."""
    config.validate()
    p_r = _vector3(p_r_e, 'p_r_e')
    v_r = _vector3(v_r_e, 'v_r_e')
    n_t = _unit3(los_e, 'los_e')
    n_td = _unit3(designed_los_e, 'designed_los_e')
    rotation = _rotation3(attitude_b_to_e, 'attitude_b_to_e')
    a_target = _vector3(target_acceleration_e, 'target_acceleration_e')
    drag = _vector3(drag_force_e, 'drag_force_e')
    camera_position = _vector3(camera_position_b_m, 'camera_position_b_m')

    distance_m = float(np.linalg.norm(p_r))
    if distance_m <= 1e-6:
        raise ValueError('relative distance is too small for the controller')
    camera_offset_e = rotation @ camera_position
    camera_distance_m = float(np.linalg.norm(-p_r - camera_offset_e))
    if camera_distance_m <= 1e-6:
        raise ValueError('camera distance is too small for the controller')
    if config.planar_sector:
        camera_to_body = _rotation3(
            camera_to_body_rotation, 'camera_to_body_rotation',
        )
        camera_to_earth = rotation @ camera_to_body
        longitudinal_axis = camera_to_earth[:, 1]
        lateral_axis = camera_to_earth[:, 0]
        # Keep the sign: differentiating a squared absolute error restores it.
        z1 = float(longitudinal_axis @ n_t)
        lateral_error = float(lateral_axis @ n_t)
    else:
        # Unit-vector roundoff must not invalidate an aligned H baseline.
        z1 = 1.0 - float(np.clip(n_td @ n_t, -1.0, 1.0))
    denominator = config.k_b**2 - z1**2
    if denominator <= 1e-9:
        raise ValueError('LOS error is outside the barrier domain')
    barrier_gain = z1 / denominator
    if config.planar_sector:
        visual_gradient = (
            barrier_gain * longitudinal_axis + lateral_error * lateral_axis
        )
    else:
        visual_gradient = -barrier_gain * n_td

    # The reference uses geometric LOS; image LOS remains in the IBVS terms.
    radial_direction = -p_r / distance_m
    velocity_d = (config.k1 * distance_m + config.v_c) * radial_direction
    transverse_velocity = v_r - radial_direction * (radial_direction @ v_r)
    velocity_d_dot = (
        -config.k1 * v_r
        - (config.v_c / distance_m) * transverse_velocity
    )
    z2 = v_r - velocity_d
    projection = np.eye(3) - np.outer(n_t, n_t)
    visual_direction = projection @ visual_gradient
    visual_weight = 1.0 if config.planar_sector else config.mass_kg
    acceleration_d = (
        velocity_d_dot
        - np.asarray(config.velocity_gain) * z2
        - np.asarray(config.position_gain) * p_r
        + visual_weight / camera_distance_m * visual_direction
        + a_target
    )
    gravity = np.array((0.0, 0.0, -config.gravity_m_s2))
    desired_force = config.mass_kg * (acceleration_d - gravity) - drag
    n_fd = _unit3(desired_force, 'desired force')

    n_f = rotation[:, 2]
    attitude_d = rotation_between(n_f, n_fd) @ rotation
    raw_thrust_n = float(
        np.linalg.norm(desired_force) if config.planar_sector and config.thrust_from_norm
        else n_f @ desired_force
    )
    thrust_n = min(max(raw_thrust_n, 0.0), config.thrust_max_n)
    # Exact camera-LOS rotation gradient, including the fixed lever arm.
    los_rotation_gradient = (
        np.cross(n_t, visual_gradient)
        + np.cross(camera_offset_e, visual_direction) / camera_distance_m
    )
    reference_depth_m = camera_distance_m + float(camera_offset_e @ n_t)
    if reference_depth_m == 0.0:
        raise ValueError('camera reference drift correction is singular')
    # Cancel image drift caused by the body-origin radial velocity reference.
    reference_rate_e = (
        (config.k1 + config.v_c / distance_m)
        * np.cross(camera_offset_e, n_t) / reference_depth_m
    )
    los_rate_gain = config.c_omega if config.planar_sector else 1.0
    omega1_b = rotation.T @ (
        los_rate_gain * los_rotation_gradient + reference_rate_e
    )
    return OuterLoopResult(
        z1=z1,
        z2_e=z2,
        acceleration_d_e=acceleration_d,
        thrust_direction_d_e=n_fd,
        attitude_d_b_to_e=attitude_d,
        omega1_b=omega1_b,
        thrust_n=thrust_n,
        thrust_saturated=not math.isclose(thrust_n, raw_thrust_n),
    )


def compute_inner_loop(
    outer: OuterLoopResult,
    attitude_b_to_e: Sequence[Sequence[float]],
    config: OuterLoopConfig,
    omega_max_rad_s: float,
    *,
    drag_force_e: Sequence[float] = (0.0, 0.0, 0.0),
) -> InnerLoopResult:
    """
    Evaluate the 200 Hz H or P attitude loop at the current attitude.

    The 50 Hz outer-loop values ``a_d``, ``R_d`` and ``omega_1`` are held
    between updates. P uses -c_omega*z_omega with the half-vex error;
    H retains its original rate law. Both use the same physical saturation.
    """
    config.validate()
    rotation = _rotation3(attitude_b_to_e, 'attitude_b_to_e')
    drag = _vector3(drag_force_e, 'drag_force_e')
    omega2_b = attitude_rate_feedback(
        outer.attitude_d_b_to_e,
        rotation,
    )
    if config.planar_sector:
        omega2_b *= 0.5 * config.c_omega
    raw_rate_b = outer.omega1_b + omega2_b
    omega_d_b = combine_and_saturate_rates(
        outer.omega1_b,
        omega2_b,
        omega_max_rad_s,
    )

    gravity = np.array((0.0, 0.0, -config.gravity_m_s2))
    desired_force = (
        config.mass_kg * (outer.acceleration_d_e - gravity) - drag
    )
    raw_thrust_n = float(
        np.linalg.norm(desired_force) if config.planar_sector and config.thrust_from_norm
        else rotation[:, 2] @ desired_force
    )
    thrust_n = min(max(raw_thrust_n, 0.0), config.thrust_max_n)
    return InnerLoopResult(
        omega2_b=omega2_b,
        omega_d_b=omega_d_b,
        thrust_n=thrust_n,
        thrust_saturated=not math.isclose(thrust_n, raw_thrust_n),
        rate_saturated=bool(
            np.linalg.norm(raw_rate_b) > omega_max_rad_s
        ),
    )


def image_los_in_earth(
    image_xy: Sequence[float],
    attitude_b_to_e: Sequence[Sequence[float]],
    camera_to_body_rotation: Sequence[Sequence[float]],
) -> np.ndarray:
    """Calculate ``n_t`` from normalized image coordinates using Eq. (4)."""
    image = np.asarray(image_xy, dtype=float)
    if image.shape != (2,) or not np.all(np.isfinite(image)):
        raise ValueError('image_xy must contain two finite values')
    rotation = _rotation3(attitude_b_to_e, 'attitude_b_to_e')
    camera_to_body = _rotation3(
        camera_to_body_rotation,
        'camera_to_body_rotation',
    )
    los_c = _unit3((image[0], image[1], 1.0), 'image LOS')
    return rotation @ camera_to_body @ los_c


def attitude_rate_feedback(
    attitude_d_b_to_e: Sequence[Sequence[float]],
    attitude_b_to_e: Sequence[Sequence[float]],
) -> np.ndarray:
    """Return paper equation (26), the body-frame attitude feedback rate."""
    desired = _rotation3(attitude_d_b_to_e, 'attitude_d_b_to_e')
    actual = _rotation3(attitude_b_to_e, 'attitude_b_to_e')
    error_skew = desired.T @ actual - actual.T @ desired
    return -vex(error_skew)


def combine_and_saturate_rates(
    omega1_b: Sequence[float],
    omega2_b: Sequence[float],
    omega_max_rad_s: float,
) -> np.ndarray:
    """Apply norm-preserving rate saturation from equations (28)-(29)."""
    if not math.isfinite(omega_max_rad_s) or omega_max_rad_s <= 0.0:
        raise ValueError('omega_max_rad_s must be finite and positive')
    combined = _vector3(omega1_b, 'omega1_b') + _vector3(
        omega2_b,
        'omega2_b',
    )
    norm = float(np.linalg.norm(combined))
    if norm <= omega_max_rad_s:
        return combined
    return combined * (omega_max_rad_s / norm)


def rotation_between(
    current_direction: Sequence[float],
    desired_direction: Sequence[float],
) -> np.ndarray:
    """Map one unit direction to another with the shortest SO(3) rotation."""
    current = _unit3(current_direction, 'current_direction')
    desired = _unit3(desired_direction, 'desired_direction')
    cosine = float(np.clip(current @ desired, -1.0, 1.0))
    cross = np.cross(current, desired)
    sine = float(np.linalg.norm(cross))
    if sine <= 1e-9:
        if cosine > 0.0:
            return np.eye(3)
        axis_seed = np.zeros(3)
        axis_seed[int(np.argmin(np.abs(current)))] = 1.0
        axis = _unit3(np.cross(current, axis_seed), 'antiparallel axis')
        return rodrigues(axis, math.pi)
    return rodrigues(cross / sine, math.atan2(sine, cosine))


def rodrigues(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    """Convert a unit rotation axis and angle to an SO(3) matrix."""
    unit_axis = _unit3(axis, 'axis')
    if not math.isfinite(angle_rad):
        raise ValueError('angle_rad must be finite')
    axis_skew = skew(unit_axis)
    return (
        np.eye(3)
        + axis_skew * math.sin(angle_rad)
        + axis_skew @ axis_skew * (1.0 - math.cos(angle_rad))
    )


def skew(vector: Sequence[float]) -> np.ndarray:
    """Return the cross-product matrix of a three-vector."""
    x, y, z = _vector3(vector, 'vector')
    return np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))


def vex(matrix: Sequence[Sequence[float]]) -> np.ndarray:
    """Return the vector associated with a skew-symmetric matrix."""
    value = np.asarray(matrix, dtype=float)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError('matrix must be a finite 3x3 matrix')
    if not np.allclose(value + value.T, 0.0, atol=1e-7):
        raise ValueError('matrix must be skew-symmetric')
    return np.array((value[2, 1], value[0, 2], value[1, 0]))


def _vector3(values: Sequence[float], name: str) -> np.ndarray:
    value = np.asarray(values, dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must be a finite three-vector')
    return value


def _unit3(values: Sequence[float], name: str) -> np.ndarray:
    value = _vector3(values, name)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-12:
        raise ValueError(f'{name} must be nonzero')
    return value / norm


def _rotation3(values: Sequence[Sequence[float]], name: str) -> np.ndarray:
    value = np.asarray(values, dtype=float)
    if value.shape != (3, 3) or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must be a finite 3x3 matrix')
    if not np.allclose(value.T @ value, np.eye(3), atol=1e-7):
        raise ValueError(f'{name} must be orthonormal')
    if not math.isclose(float(np.linalg.det(value)), 1.0, abs_tol=1e-7):
        raise ValueError(f'{name} must have determinant +1')
    return value
