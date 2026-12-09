"""End-to-end P guidance through the exact-rotation delayed observer."""

import math

import pytest

from ibvs_control.observer_closed_loop import simulate_observer_closed_loop
from ibvs_control.offline_interception import (
    OfflineSimulationConfig,
    default_controller_config,
)


def test_no_delay_observer_controller_closes_static_target_loop() -> None:
    simulation = OfflineSimulationConfig()
    assert default_controller_config().planar_sector
    camera_hz = 30.0
    result = simulate_observer_closed_loop(
        default_controller_config(), simulation, camera_hz=camera_hz,
    )
    assert result.hit
    assert result.safe
    assert result.reason == 'hit'
    assert result.maximum_speed_m_s < 2.0
    assert result.maximum_tilt_deg < 20.0
    assert result.maximum_image_radius < math.tan(math.radians(39.0))
    assert result.prediction_count == round(
        result.elapsed_s * simulation.inner_loop_hz
    )
    assert result.correction_count == math.floor(result.elapsed_s * camera_hz)
    assert result.maximum_velocity_error_m_s < 0.25
    assert result.target_distance_m == 0.0


def test_no_delay_observer_controller_closes_moving_target_loop() -> None:
    """Target velocity exists only in the plant, never in the control path."""
    result = simulate_observer_closed_loop(
        default_controller_config(),
        target_velocity_e=(0.0, 0.15, 0.0),
    )
    assert result.hit
    assert result.safe
    assert result.reason == 'hit'
    assert result.target_distance_m == pytest.approx(0.15 * result.elapsed_s)
    assert result.maximum_image_radius < math.tan(math.radians(39.0))
    assert result.maximum_velocity_error_m_s < 0.35


def test_delayed_observer_closes_maneuvering_target_loop_with_external_force():
    """Target maneuvers and vehicle disturbances remain inside the plant."""
    delay_s = 0.07
    camera_hz = 30.0
    result = simulate_observer_closed_loop(
        default_controller_config(), camera_hz=camera_hz,
        target_velocity_e=(0., 0.15, 0.), image_delay_s=delay_s,
        target_acceleration_e=lambda time_s: (
            0., 0.03 * math.cos(0.4 * time_s), 0.02 * math.sin(0.3 * time_s),
        ),
        external_acceleration_e=(0.02, -0.03, 0.01),
    )
    assert result.hit, result
    assert result.safe, result
    assert result.reason == 'hit'
    assert result.maximum_horizontal_image_coordinate < math.tan(math.radians(60.0))
    assert result.maximum_vertical_image_coordinate < 0.75 * math.tan(math.radians(60.0))
    assert result.correction_count == math.floor(
        (result.elapsed_s - delay_s) * camera_hz + 1e-9,
    )
    assert result.target_distance_m > 0.0
