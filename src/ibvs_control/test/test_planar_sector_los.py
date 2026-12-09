"""Check PS-LOS signs, camera axes and both potential gradients."""

from dataclasses import replace
import math

import numpy as np
import pytest

from ibvs_control.offline_interception import (
    default_controller_config,
    simulate_interception,
)
from ibvs_control.so3_controller import (
    OuterLoopConfig,
    compute_inner_loop,
    compute_outer_loop,
    rodrigues,
)


CAMERA_TO_BODY = np.array(
    ((0., 0., 1.), (-1., 0., 0.), (0., -1., 0.)),
)
CONFIG = OuterLoopConfig(
    k1=0.1, velocity_gain=(0.8, 1.0, 1.6),
    k_b=math.sin(math.radians(52.4)), mass_kg=2.3, thrust_max_n=40.0,
    position_gain=(0.3, 0.3, 0.6), v_c=0.5, planar_sector=True,
)


def potential(position, rotation, camera_to_body=CAMERA_TO_BODY):
    """Evaluate the paper's scalar energy from geometric camera coordinates."""
    ray = camera_to_body.T @ rotation.T @ -position
    ray /= np.linalg.norm(ray)
    return (
        0.5 * math.log(CONFIG.k_b**2 / (CONFIG.k_b**2 - ray[1]**2))
        + 0.5 * ray[0]**2
    )


@pytest.mark.parametrize('axis', (0, 1))
@pytest.mark.parametrize('sign', (-1., 1.))
def test_signed_los_feedback_descends_the_potential_on_both_sides(axis, sign):
    ray = np.array((0., 0., 1.))
    ray[axis] = sign * 0.4
    ray /= np.linalg.norm(ray)
    position = -12.0 * (CAMERA_TO_BODY @ ray)
    outer = compute_outer_loop(
        position, (0., 0., 0.), -position, (1., 0., 0.),
        np.eye(3), CONFIG, camera_to_body_rotation=CAMERA_TO_BODY,
    )
    assert outer.z1 == pytest.approx(ray[1])
    rate = outer.omega1_b
    step = 1e-6
    values = [potential(
        position, rodrigues(rate, h * np.linalg.norm(rate)),
    ) for h in (-step, step)]
    assert (values[1] - values[0]) / (2.0 * step) == pytest.approx(
        -rate @ rate, abs=1e-9,
    )


@pytest.mark.parametrize('longitudinal', (-0.7, 0.7))
def test_both_visual_commands_match_geometric_energy_derivative(longitudinal):
    rotation = rodrigues((0.2, -0.3, 0.4), 0.35)
    camera_to_body = rodrigues((1., 0., 0.), 0.15) @ CAMERA_TO_BODY
    ray = np.array((0.12, longitudinal, 1.0))
    ray /= np.linalg.norm(ray)
    position = -12.0 * rotation @ camera_to_body @ ray
    velocity = np.array((0.3, -0.4, 0.2))
    rate = np.array((0.5, -0.2, 0.3))
    outer = compute_outer_loop(
        position, velocity, -position, rotation[:, 0], rotation, CONFIG,
        camera_to_body_rotation=camera_to_body,
    )
    distance = np.linalg.norm(position)
    radial = -position / distance
    reference_dot = (
        -CONFIG.k1 * velocity
        - CONFIG.v_c / distance * (velocity - radial * (radial @ velocity))
    )
    visual_acceleration = (
        outer.acceleration_d_e - reference_dot
        + np.asarray(CONFIG.velocity_gain) * outer.z2_e
        + np.asarray(CONFIG.position_gain) * position
    )
    expected_derivative = (
        -visual_acceleration @ velocity
        - outer.omega1_b @ rate
    )
    step = 1e-6
    values = [potential(
        position + h * velocity,
        rotation @ rodrigues(rate, h * np.linalg.norm(rate)),
        camera_to_body,
    ) for h in (-step, step)]
    assert (values[1] - values[0]) / (2.0 * step) == pytest.approx(
        expected_derivative, abs=1e-9,
    )
    assert velocity - outer.z2_e == pytest.approx(
        (CONFIG.k1 * distance + CONFIG.v_c) * radial,
    )


@pytest.mark.parametrize('angle_deg', (-50.0, 50.0))
def test_longitudinal_motion_uses_sector_instead_of_old_cone(angle_deg):
    angle = math.radians(angle_deg)
    ray = np.array((0., math.sin(angle), math.cos(angle)))
    los = CAMERA_TO_BODY @ ray
    args = (-12.0 * los, (0., 0., 0.), los, (1., 0., 0.), np.eye(3))
    outer = compute_outer_loop(*args, CONFIG)
    assert outer.z1 == pytest.approx(math.sin(angle))
    assert np.isfinite(outer.acceleration_d_e).all()
    old_cone = replace(
        CONFIG, planar_sector=False, k_b=1.0 - math.cos(math.radians(30.0)),
    )
    with pytest.raises(ValueError, match='barrier'):
        compute_outer_loop(*args, old_cone)


@pytest.mark.parametrize('sign', (-1., 1.))
def test_longitudinal_boundary_is_rejected_without_clamping(sign):
    ray = np.array((0., sign * CONFIG.k_b, math.sqrt(1.0 - CONFIG.k_b**2)))
    los = CAMERA_TO_BODY @ ray
    with pytest.raises(ValueError, match='barrier'):
        compute_outer_loop(
            -12.0 * los, (0., 0., 0.), los, (1., 0., 0.), np.eye(3), CONFIG,
        )


def test_sector_is_independent_of_the_old_designed_los():
    position = np.array((-12., -1., -2.))
    args = (position, (0.2, -0.1, 0.3), -position)
    centred = compute_outer_loop(*args, (1., 0., 0.), np.eye(3), CONFIG)
    tilted = compute_outer_loop(*args, (0.8, 0., 0.6), np.eye(3), CONFIG)
    assert tilted.acceleration_d_e == pytest.approx(centred.acceleration_d_e)
    assert tilted.omega1_b == pytest.approx(centred.omega1_b)


@pytest.mark.parametrize('boundary', (1.0, 1.1))
def test_sector_boundary_requires_a_sine_below_one(boundary):
    with pytest.raises(ValueError, match='PS-LOS'):
        replace(CONFIG, k_b=boundary).validate()


def test_planar_sector_closes_the_existing_static_offline_case():
    controller = replace(
        default_controller_config(), planar_sector=True, k_b=CONFIG.k_b,
    )
    result = simulate_interception(controller)
    assert result.hit
    assert result.safe
    assert result.reason == 'hit'


def test_p_uses_the_shared_angular_gain_and_force_magnitude():
    position = np.array((-12., -1., -2.))
    args = (position, (0.2, -0.1, 0.3), -position, (1., 0., 0.), np.eye(3))
    baseline = compute_outer_loop(*args, CONFIG)
    config = replace(CONFIG, c_omega=1.7, thrust_from_norm=True)
    outer = compute_outer_loop(*args, config)
    inner = compute_inner_loop(outer, np.eye(3), config, 10.0)
    assert outer.omega1_b == pytest.approx(1.7 * baseline.omega1_b)
    baseline_inner = compute_inner_loop(baseline, np.eye(3), CONFIG, 10.0)
    assert inner.omega2_b == pytest.approx(1.7 * baseline_inner.omega2_b)
    desired_force = config.mass_kg * (
        outer.acceleration_d_e + np.array((0., 0., config.gravity_m_s2))
    )
    assert inner.thrust_n == pytest.approx(min(
        np.linalg.norm(desired_force), config.thrust_max_n,
    ))
    assert outer.thrust_n == pytest.approx(inner.thrust_n)
    error_skew = outer.attitude_d_b_to_e.T - outer.attitude_d_b_to_e
    error = 0.5 * error_skew[[2, 0, 1], [1, 2, 0]]
    assert inner.omega2_b == pytest.approx(-config.c_omega * error)


@pytest.mark.parametrize('rate_limit', (0.05, 3.0))
@pytest.mark.parametrize('norm_thrust', (False, True))
def test_p_full_energy_derivative_retains_execution_residuals(rate_limit, norm_thrust):
    config = replace(CONFIG, c_omega=1.7, thrust_from_norm=norm_thrust)
    position = np.array((-3.0, -0.4, -0.2))
    velocity = np.array((0.8, -0.3, 0.2))
    rotation = rodrigues((0., 1., 0.), 0.2)
    drag = np.array((-0.1, 0.05, 0.0))
    outer = compute_outer_loop(
        position, velocity, -position, rotation[:, 0], rotation, config,
        drag_force_e=drag,
    )
    inner = compute_inner_loop(outer, rotation, config, rate_limit,
                               drag_force_e=drag)
    acceleration = (
        np.array((0., 0., -config.gravity_m_s2))
        + inner.thrust_n / config.mass_kg * rotation[:, 2] + drag / config.mass_kg
    )
    rate_error = np.array((0.01, -0.02, 0.03))
    rate = inner.omega_d_b + rate_error
    desired_rate = np.array((0.02, -0.04, 0.01))
    desired_rate_b = rotation.T @ outer.attitude_d_b_to_e @ desired_rate
    attitude_error = -inner.omega2_b / config.c_omega
    w = (outer.omega1_b + inner.omega2_b) / config.c_omega
    expected = (
        -(config.k1 + config.v_c / np.linalg.norm(position))
        * position @ (np.asarray(config.position_gain) * position)
        - outer.z2_e @ (np.asarray(config.velocity_gain) * outer.z2_e)
        - w @ inner.omega_d_b
        + outer.z2_e @ (acceleration - outer.acceleration_d_e)
        - w @ rate_error - attitude_error @ desired_rate_b
    )

    def candidate(p, v, r, rd):
        z2 = v + (config.k1 + config.v_c / np.linalg.norm(p)) * p
        return (
            potential(p, r)
            + 0.5 * p @ (np.asarray(config.position_gain) * p)
            + 0.5 * z2 @ z2 + 0.5 * np.trace(np.eye(3) - rd.T @ r)
        )

    step = 1e-6
    values = [candidate(
        position + h * velocity, velocity + h * acceleration,
        rotation @ rodrigues(rate, h * np.linalg.norm(rate)),
        outer.attitude_d_b_to_e
        @ rodrigues(desired_rate, h * np.linalg.norm(desired_rate)),
    ) for h in (-step, step)]
    assert (values[1] - values[0]) / (2.0 * step) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize('gain', (0., -1., math.inf, math.nan))
def test_p_angular_gain_must_be_finite_and_positive(gain):
    with pytest.raises(ValueError, match='c_omega'):
        replace(CONFIG, c_omega=gain).validate()
