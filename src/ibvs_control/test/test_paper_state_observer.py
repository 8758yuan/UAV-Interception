"""Verification of the paper-aligned delayed 18-state observer."""

import math

import numpy as np
import pytest

from ibvs_control.paper_state_observer import (
    ACCEL_BIAS_SLICE,
    GYRO_BIAS_SLICE,
    IMAGE_SLICE,
    P_R_SLICE,
    Q_SLICE,
    STATE_DIM,
    V_R_SLICE,
    InterceptionState18,
    NonpositiveDepthError,
    ObserverConfig,
    ObserverNoise,
    PaperStateObserver,
    _delta_quaternion_matrix,
    _quaternion_bias_jacobian,
    _quaternion_to_rotation,
    _rotation_derivatives,
)
from ibvs_control.so3_controller import rodrigues


GRAVITY = 9.80665


def _initialized_observer(
    image_xy=(0.0, 0.0),
    depth_m=12.0,
) -> PaperStateObserver:
    observer = PaperStateObserver()
    observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0),
        image_xy,
        depth_m,
    )
    return observer


def _project_state(observer, state):
    rotation = _quaternion_to_rotation(state[Q_SLICE])
    point = observer._r_c_to_b.T @ (
        -rotation.T @ state[P_R_SLICE] - observer._camera_position_b
    )
    return point[:2] / point[2]


def _numerical_jacobian(function, state, epsilon=1e-6):
    return np.column_stack([
        (function(state + delta) - function(state - delta)) / (2 * epsilon)
        for delta in epsilon * np.eye(len(state))
    ])


def _assert_geometric_state(observer):
    snapshot = observer.snapshot()
    x = snapshot.state.as_vector()
    assert x[IMAGE_SLICE] == pytest.approx(_project_state(observer, x), abs=1e-12)
    H = _numerical_jacobian(lambda state: _project_state(observer, state), x)
    assert snapshot.covariance[IMAGE_SLICE] == pytest.approx(
        H @ snapshot.covariance, abs=1e-9,
    )
    assert x[Q_SLICE] @ snapshot.covariance[Q_SLICE] == pytest.approx(
        np.zeros(STATE_DIM), abs=1e-12,
    )
    assert np.linalg.eigvalsh(snapshot.covariance)[0] >= -1e-10


def test_state_layout_is_exactly_the_paper_18_vector() -> None:
    state = InterceptionState18(
        q=(1.0, 0.0, 0.0, 0.0),
        p_r_e=(-12.0, 1.0, 2.0),
        v_r_e=(0.1, 0.2, 0.3),
        image_xy=(0.01, -0.02),
        b_gyr_b=(0.001, 0.002, 0.003),
        b_acc_b=(0.01, 0.02, 0.03),
    )
    vector = state.as_vector()
    assert vector.shape == (STATE_DIM,)
    assert vector[Q_SLICE] == pytest.approx(state.q)
    assert vector[P_R_SLICE] == pytest.approx(state.p_r_e)
    assert vector[V_R_SLICE] == pytest.approx(state.v_r_e)
    assert vector[IMAGE_SLICE] == pytest.approx(state.image_xy)
    assert vector[GYRO_BIAS_SLICE] == pytest.approx(state.b_gyr_b)
    assert vector[ACCEL_BIAS_SLICE] == pytest.approx(state.b_acc_b)
    assert InterceptionState18.from_vector(vector) == state


def test_image_and_depth_prior_initialize_relative_position() -> None:
    observer = _initialized_observer(image_xy=(0.1, -0.05), depth_m=10.0)
    state = observer.snapshot().state
    # Optical [right, down, forward] maps to FLU [-left, -up, forward].
    assert state.p_r_e == pytest.approx((-10.0, 1.0, -0.5))
    assert state.image_xy == pytest.approx((0.1, -0.05))
    assert np.linalg.norm(state.q) == pytest.approx(1.0)


def test_initial_covariance_derives_image_from_relative_state() -> None:
    observer = PaperStateObserver()
    factor = np.eye(6)
    factor[1, 0] = 0.2
    factor[3, 0] = 0.15
    relative_covariance = factor @ factor.T
    initial = observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0), (0.1, -0.05), 10.0,
        relative_covariance=relative_covariance,
    )
    assert initial.covariance[4:10, 4:10] == pytest.approx(relative_covariance)
    _assert_geometric_state(observer)
    assert np.linalg.norm(initial.covariance[IMAGE_SLICE, P_R_SLICE]) > 0.0
    before = np.asarray(initial.state.p_r_e)
    after = observer.correct_image((0.12, -0.04))
    assert np.linalg.norm(np.asarray(after.state.p_r_e) - before) > 0.0
    _assert_geometric_state(observer)


@pytest.mark.parametrize(('relative_covariance', 'message'), (
    (np.eye(5), 'relative_covariance'),
    (np.eye(6) + np.diag((0.1, 0.0, 0.0, 0.0, 0.0), k=1),
     'relative_covariance'),
    (np.diag((1.0, 1.0, 1.0, 1.0, 1.0, -1.0)), 'positive semidefinite'),
    (np.full((6, 6), math.nan), 'relative_covariance'),
))
def test_invalid_initial_covariance_does_not_replace_state(
    relative_covariance, message,
) -> None:
    observer = _initialized_observer()
    before = observer.snapshot()
    with pytest.raises(ValueError, match=message):
        observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0), (0.0, 0.0), 15.0,
            relative_covariance=relative_covariance,
        )
    assert observer.snapshot().state == before.state
    assert observer.P == pytest.approx(before.covariance)


def test_stationary_imu_prediction_preserves_mean_and_is_finite() -> None:
    observer = _initialized_observer()
    initial = observer.snapshot()
    result = observer.predict((0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.01)
    assert result.state.q == pytest.approx(initial.state.q)
    assert result.state.p_r_e == pytest.approx(initial.state.p_r_e)
    assert result.state.v_r_e == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert result.state.image_xy == pytest.approx((0.0, 0.0))
    assert result.prediction_count == 1
    assert np.all(np.isfinite(result.covariance))
    assert np.linalg.eigvalsh(result.covariance)[0] >= -1e-12


@pytest.mark.parametrize('omega', ((0., 0., 0.), (0.1, -0.2, 0.3), (8., -12., 6.)))
def test_quaternion_recurrence_matches_paper_p_exact_increment(omega) -> None:
    observer = _initialized_observer()
    omega = np.asarray(omega)
    dt_s = 0.05
    angle = np.linalg.norm(omega) * dt_s
    expected = np.r_[math.cos(angle / 2.0),
                     0.5 * dt_s * np.sinc(angle / (2.0 * math.pi)) * omega]
    result = observer.predict(omega, (0.0, 0.0, GRAVITY), dt_s)
    assert result.state.q == pytest.approx(expected, abs=1e-14)
    assert np.linalg.norm(result.state.q) == pytest.approx(1.0)


@pytest.mark.parametrize('omega', (
    (0., 0., 0.), (1e-10, -2e-10, 3e-10), (8., -12., 6.),
))
def test_exact_quaternion_bias_jacobian_matches_finite_difference(omega):
    q = np.array((0.8, 0.2, -0.3, 0.4))
    q /= np.linalg.norm(q)
    omega = np.asarray(omega)
    step = 1e-5
    numerical = np.column_stack([
        (_delta_quaternion_matrix(omega - step * axis, 0.05) @ q
         - _delta_quaternion_matrix(omega + step * axis, 0.05) @ q)
        / (2.0 * step)
        for axis in np.eye(3)
    ])
    assert _quaternion_bias_jacobian(q, omega, 0.05) == pytest.approx(
        numerical, abs=1e-10,
    )


def test_exact_quaternion_increment_is_consistent_under_substeps():
    omega = np.array((2.0, -3.0, 1.0))
    whole = _delta_quaternion_matrix(omega, 0.05)
    split = np.linalg.matrix_power(_delta_quaternion_matrix(omega, 0.005), 10)
    assert split == pytest.approx(whole, abs=1e-14)


def test_velocity_quaternion_block_matches_equation_49() -> None:
    q = np.array((0.8, 0.2, -0.3, 0.4), dtype=float)
    q /= np.linalg.norm(q)
    acceleration_b = np.array((0.3, -0.8, 1.2))
    derivatives = _rotation_derivatives(q)
    analytic = np.column_stack(
        [derivative @ acceleration_b for derivative in derivatives]
    )
    numerical = np.zeros((3, 4))
    epsilon = 1e-7
    for index in range(4):
        delta = np.zeros(4)
        delta[index] = epsilon
        numerical[:, index] = (
            _quaternion_to_rotation(q + delta) @ acceleration_b
            - _quaternion_to_rotation(q - delta) @ acceleration_b
        ) / (2.0 * epsilon)
    assert analytic == pytest.approx(numerical, abs=1e-8)


def test_image_is_derived_even_if_initialized_image_disagrees() -> None:
    observer = _initialized_observer((0.1, -0.05))
    state = observer.snapshot().state
    from dataclasses import replace
    observer.initialize(replace(state, image_xy=(1.2, -0.7)))
    assert observer.snapshot().state.p_r_e == state.p_r_e
    assert observer.snapshot().state.image_xy == pytest.approx((0.1, -0.05))
    _assert_geometric_state(observer)


@pytest.mark.parametrize('depth', (0.5, 9.0))
@pytest.mark.parametrize('offset', ((0.0, 0.0, 0.0), (0.12, -0.03, 0.2)))
def test_image_position_and_attitude_blocks_include_depth_derivatives(depth, offset):
    observer = PaperStateObserver(ObserverConfig(camera_position_b_m=offset))
    observer.initialize_from_image(
        (0.98, 0.02, 0.1, -0.02),
        (0.13, -0.07),
        depth,
        initial_v_r_e=(0.8, -0.5, 0.2),
    )
    state = observer.snapshot().state.as_vector()
    gyro = np.array((0.03, -0.02, 0.01))
    accel = np.array((0.0, 0.0, GRAVITY))
    dt_s = 0.01
    _, F, _ = observer._appendix_prediction(state, gyro, accel, dt_s)
    epsilon = 1e-6
    for column in range(P_R_SLICE.stop):
        delta = np.zeros(STATE_DIM)
        delta[column] = epsilon
        plus = observer._appendix_prediction(state + delta, gyro, accel, dt_s)[0]
        minus = observer._appendix_prediction(state - delta, gyro, accel, dt_s)[0]
        numerical = (plus[IMAGE_SLICE] - minus[IMAGE_SLICE]) / (2.0 * epsilon)
        assert F[IMAGE_SLICE, column] == pytest.approx(numerical, abs=1e-9)
    assert np.linalg.norm(F[IMAGE_SLICE, P_R_SLICE]) > 0.0


@pytest.mark.parametrize('capture_offset_ns, boundary', (
    (12_000_000, 1), (38_000_000, 4), (60_000_000, 6),
))
def test_capture_time_selects_imu_boundary_beyond_nominal_d(capture_offset_ns, boundary):
    """Match an independently timed update without splitting IMU noise."""
    config = ObserverConfig(dkf_delay_steps=1, camera_position_b_m=(0.14, 0.0, 0.0))
    delayed, reference = (PaperStateObserver(config) for _ in range(2))
    for observer in (delayed, reference):
        observer.initialize_from_image((1.0, 0.0, 0.0, 0.0), (0.01, -0.02), 12.0)
    samples = [
        ((0.02 * i, -0.01, 0.03), (0.1 * i, -0.1, GRAVITY), 0.01)
        for i in range(6)
    ]
    origin = 1_790_000_000_000_000_000
    measurement = (0.03, -0.01)
    for i, sample in enumerate(samples):
        if i == boundary:
            reference.correct_image(measurement)
        reference.predict(*sample)
        delayed.predict(*sample, timestamp_ns=origin + i * 10_000_000)
        if i % 2 == 1:
            delayed.complete_dkf_cycle()
    if boundary == len(samples):
        reference.correct_image(measurement)
    actual = delayed.correct_delayed_image(
        measurement, capture_timestamp_ns=origin + capture_offset_ns,
    )
    assert actual.state.as_vector() == pytest.approx(reference.x, abs=1e-12)
    assert actual.covariance == pytest.approx(reference.P, abs=1e-12)
    assert actual.prediction_count == 6
    assert actual.correction_count == 1


def test_capture_updates_preserve_replayed_history_and_failed_update(monkeypatch):
    """A later capture uses the first correction; a failed replay stays atomic."""
    from copy import deepcopy

    config = ObserverConfig(dkf_delay_steps=1)
    delayed, reference = (PaperStateObserver(config) for _ in range(2))
    for observer in (delayed, reference):
        observer.initialize_from_image((1.0, 0.0, 0.0, 0.0), (0.0, 0.0), 12.0)
    sample = ((0.02, -0.01, 0.03), (0.1, -0.1, GRAVITY), 0.01)
    for i in range(6):
        if i in (1, 3):
            reference.correct_image((0.01 * i, -0.005))
        reference.predict(*sample)
        delayed.predict(*sample, timestamp_ns=1_000_000_000 + i * 10_000_000)
        delayed.complete_dkf_cycle()
    delayed.correct_delayed_image((0.01, -0.005), capture_timestamp_ns=1_010_000_000)
    before = deepcopy(delayed)
    with monkeypatch.context() as fault:
        def fail(*args):
            raise ValueError('replay failed')
        fault.setattr(delayed, '_predict_arrays', fail)
        with pytest.raises(ValueError, match='replay failed'):
            delayed.correct_delayed_image(
                (0.03, -0.005), capture_timestamp_ns=1_030_000_000,
            )
    assert delayed.x == pytest.approx(before.x)
    assert delayed.P == pytest.approx(before.P)
    assert delayed.history_span_ns == before.history_span_ns
    assert delayed.correction_count == before.correction_count
    delayed.correct_delayed_image((0.03, -0.005), capture_timestamp_ns=1_030_000_000)
    assert delayed.x == pytest.approx(reference.x, abs=1e-12)
    assert delayed.P == pytest.approx(reference.P, abs=1e-12)

    before = delayed.snapshot()
    delayed.discard_history_before(1_050_000_000)
    assert delayed.history_span_ns == (1_050_000_000, 1_060_000_000)
    assert delayed.x == pytest.approx(before.state.as_vector())
    assert delayed.P == pytest.approx(before.covariance)
    with pytest.raises(RuntimeError, match='outside the available'):
        delayed.correct_delayed_image(
            (0.0, 0.0), capture_timestamp_ns=1_040_000_000,
        )


def test_current_image_update_reduces_image_uncertainty() -> None:
    observer = _initialized_observer()
    observer.predict((0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.01)
    before = observer.snapshot()
    after = observer.correct_image((0.04, -0.03))
    assert after.state.image_xy[0] > before.state.image_xy[0]
    assert after.state.image_xy[1] < before.state.image_xy[1]
    assert after.correction_count == 1
    assert after.innovation_norm == pytest.approx(0.05)
    assert np.trace(after.covariance[IMAGE_SLICE, IMAGE_SLICE]) < np.trace(
        before.covariance[IMAGE_SLICE, IMAGE_SLICE]
    )


@pytest.mark.parametrize('camera_offset', ((0.0, 0.0, 0.0), (0.12, 0.0, 0.2)))
def test_delayed_update_replays_imu_substeps(camera_offset) -> None:
    """D counts DKF periods, independent of IMU substeps in each period."""
    config = ObserverConfig(
        dkf_delay_steps=2, camera_position_b_m=camera_offset
    )
    delayed = PaperStateObserver(config=config)
    reference = PaperStateObserver(config=config)
    for observer in (delayed, reference):
        observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0),
            12.0,
        )

    imu_samples = [
        ((0.01, -0.02, 0.03), (0.1, -0.1, GRAVITY), 0.005),
        ((0.02, -0.01, 0.02), (0.0, 0.1, GRAVITY), 0.005),
        ((0.03, 0.00, 0.01), (-0.1, 0.0, GRAVITY), 0.005),
        ((0.02, 0.01, 0.00), (0.0, -0.1, GRAVITY), 0.005),
    ]
    measurement = (0.01, -0.008)
    reference.correct_image(measurement)
    for index, (gyro, accel, dt_s) in enumerate(imu_samples):
        reference.predict(gyro, accel, dt_s)
        delayed.predict(gyro, accel, dt_s)
        # Deliberately make the two DKF periods contain one and three IMU
        # substeps: readiness must depend on two periods, not four samples.
        if index in (0, 3):
            delayed.complete_dkf_cycle()

    assert delayed.delay_history_ready
    result = delayed.correct_delayed_image(measurement)
    expected = reference.snapshot()
    assert result.state.as_vector() == pytest.approx(
        expected.state.as_vector(), abs=1e-12
    )
    assert result.covariance == pytest.approx(
        expected.covariance, abs=1e-12
    )
    assert result.prediction_count == len(imu_samples)
    assert result.correction_count == 1


def test_delayed_replay_preserves_correlated_initial_covariance() -> None:
    config = ObserverConfig(dkf_delay_steps=1)
    delayed = PaperStateObserver(config=config)
    reference = PaperStateObserver(config=config)
    relative_covariance = np.diag((1.0, 1.2, 1.4, 0.2, 0.3, 0.4))
    relative_covariance[0, 3] = relative_covariance[3, 0] = 0.05
    for observer in (delayed, reference):
        observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0),
            (0.01, -0.02),
            12.0,
            relative_covariance=relative_covariance,
        )
    measurement = (0.025, -0.01)
    reference.correct_image(measurement)
    for sample in (
        ((0.01, -0.02, 0.0), (0.0, 0.0, GRAVITY), 0.005),
        ((0.02, -0.01, 0.01), (0.1, 0.0, GRAVITY), 0.005),
    ):
        reference.predict(*sample)
        delayed.predict(*sample)
    delayed.complete_dkf_cycle()
    replayed = delayed.correct_delayed_image(measurement)
    expected = reference.snapshot()
    assert replayed.state.as_vector() == pytest.approx(
        expected.state.as_vector(), abs=1e-12
    )
    assert replayed.covariance == pytest.approx(
        expected.covariance, abs=1e-12
    )


def test_delayed_update_waits_for_complete_dkf_history() -> None:
    observer = PaperStateObserver(
        config=ObserverConfig(dkf_delay_steps=4)
    )
    observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0),
        12.0,
    )
    for _ in range(3):
        for _ in range(4):
            observer.predict(
                (0.0, 0.0, 0.0),
                (0.0, 0.0, GRAVITY),
                0.005,
            )
        observer.complete_dkf_cycle()
    before = observer.snapshot()
    assert not observer.delay_history_ready
    with pytest.raises(RuntimeError, match='3/4 DKF cycles'):
        observer.correct_delayed_image((0.01, 0.0))
    after = observer.snapshot()
    assert after.state == before.state
    assert after.covariance == pytest.approx(before.covariance)


def test_consecutive_delayed_updates_preserve_overlapping_history() -> None:
    """A replayed correction must update checkpoints used by the next frame."""
    config = ObserverConfig(dkf_delay_steps=2)
    delayed = PaperStateObserver(config=config)
    expected = PaperStateObserver(config=config)
    for observer in (delayed, expected):
        observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 0.0),
            12.0,
        )
    imu_samples = [
        ((0.01, 0.00, 0.02), (0.0, 0.0, GRAVITY), 0.005),
        ((0.02, 0.00, 0.01), (0.1, 0.0, GRAVITY), 0.005),
        ((0.01, 0.01, 0.00), (0.0, 0.1, GRAVITY), 0.005),
        ((0.00, 0.02, 0.01), (0.0, 0.0, GRAVITY), 0.005),
        ((0.01, 0.01, 0.02), (-0.1, 0.0, GRAVITY), 0.005),
        ((0.02, 0.00, 0.01), (0.0, -0.1, GRAVITY), 0.005),
    ]
    first_measurement = (0.01, -0.008)
    second_measurement = (0.015, -0.006)

    expected.correct_image(first_measurement)
    for sample in imu_samples[:2]:
        expected.predict(*sample)
    expected.correct_image(second_measurement)
    for sample in imu_samples[2:]:
        expected.predict(*sample)

    for cycle in range(2):
        for sample in imu_samples[cycle * 2:(cycle + 1) * 2]:
            delayed.predict(*sample)
        delayed.complete_dkf_cycle()
    delayed.correct_delayed_image(first_measurement)
    for sample in imu_samples[4:]:
        delayed.predict(*sample)
    delayed.complete_dkf_cycle()
    result = delayed.correct_delayed_image(second_measurement)

    assert result.state.as_vector() == pytest.approx(
        expected.snapshot().state.as_vector(), abs=1e-12
    )
    assert result.covariance == pytest.approx(
        expected.snapshot().covariance, abs=1e-12
    )


def test_image_measurement_is_applied_without_extra_innovation_gate() -> None:
    observer = PaperStateObserver()
    observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0),
        12.0,
    )
    before = observer.snapshot()
    after = observer.correct_image((0.04, 0.0))
    assert after.correction_count == 1
    assert after.state.image_xy[0] > before.state.image_xy[0]
    assert after.innovation_norm == pytest.approx(0.04)


def test_geometric_update_maps_covariance_with_its_mean() -> None:
    observer = _initialized_observer()
    before = observer.snapshot()
    x = before.state.as_vector()
    H = _numerical_jacobian(lambda state: _project_state(observer, state), x)
    measurement = np.array((0.04, -0.03))
    innovation = measurement - _project_state(observer, x)
    S = H @ before.covariance @ H.T + observer._R
    gain = np.linalg.solve(S.T, (before.covariance @ H.T).T).T
    raw = x + gain @ innovation

    def canonical(state):
        result = state.copy()
        result[Q_SLICE] /= np.linalg.norm(result[Q_SLICE])
        result[IMAGE_SLICE] = _project_state(observer, result)
        return result

    M = _numerical_jacobian(canonical, raw)
    expected = M @ ((np.eye(STATE_DIM) - gain @ H) @ before.covariance) @ M.T
    after = observer.correct_image(measurement)
    assert after.covariance == pytest.approx(expected, abs=1e-9)
    assert after.state.as_vector() == pytest.approx(canonical(raw), abs=1e-9)
    assert after.innovation_norm == pytest.approx(np.linalg.norm(innovation))
    _assert_geometric_state(observer)


def test_image_innovation_updates_observable_imu_bias_states() -> None:
    """Appendix cross-covariances allow both bias estimates to be corrected."""
    observer = _initialized_observer()
    for _ in range(10):
        observer.predict(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, GRAVITY),
            0.01,
        )
    before = observer.snapshot().state
    after = observer.correct_image((0.04, -0.03)).state
    assert np.linalg.norm(after.b_gyr_b) > np.linalg.norm(before.b_gyr_b)
    assert np.linalg.norm(after.b_acc_b) > np.linalg.norm(before.b_acc_b)


def test_long_stationary_run_stays_normalized_continuous_and_finite() -> None:
    observer = _initialized_observer(image_xy=(0.02, -0.01))
    previous_q = np.asarray(observer.snapshot().state.q)
    for step in range(1000):
        snapshot = observer.predict(
            (0.001, -0.002, 0.0015),
            (0.0, 0.0, GRAVITY),
            0.005,
        )
        if step % 7 == 0:
            snapshot = observer.correct_image((0.02, -0.01))
        q = np.asarray(snapshot.state.q)
        assert np.linalg.norm(q) == pytest.approx(1.0, abs=1e-12)
        assert float(np.dot(q, previous_q)) > 0.999
        assert np.all(np.isfinite(snapshot.state.as_vector()))
        assert np.all(np.isfinite(snapshot.covariance))
        previous_q = q
    assert snapshot.prediction_count == 1000
    assert snapshot.correction_count == math.ceil(1000 / 7)
    assert snapshot.state.image_xy == pytest.approx((0.02, -0.01), abs=0.01)
    assert np.linalg.norm(snapshot.state.v_r_e) < 1.0
    assert np.linalg.eigvalsh(snapshot.covariance)[0] >= -1e-10


def test_invalid_prediction_does_not_mutate_state() -> None:
    observer = _initialized_observer()
    before = observer.snapshot()
    with pytest.raises(ValueError, match='dt_s'):
        observer.predict((0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.1)
    after = observer.snapshot()
    assert after.state == before.state
    assert after.covariance == pytest.approx(before.covariance)


@pytest.mark.parametrize('depth_m', (0.249, 0.1, 1e-6))
def test_positive_depth_below_old_limit_still_predicts(depth_m) -> None:
    observer = _initialized_observer(image_xy=(0.1, -0.05), depth_m=depth_m)
    snapshot = observer.predict(
        (0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.005,
    )
    assert snapshot.prediction_count == 1
    assert snapshot.state.p_r_e == pytest.approx(
        (-depth_m, 0.1 * depth_m, -0.05 * depth_m)
    )
    assert snapshot.state.image_xy == pytest.approx((0.1, -0.05))
    assert np.all(np.isfinite(snapshot.covariance))


@pytest.mark.parametrize('depth_m', (0.0, -0.1))
def test_nonpositive_initial_depth_does_not_replace_state(depth_m) -> None:
    observer = _initialized_observer()
    before = observer.snapshot()
    with pytest.raises(ValueError, match='depth'):
        observer.initialize(InterceptionState18(
            q=(1.0, 0.0, 0.0, 0.0), p_r_e=(-depth_m, 0.0, 0.0),
            v_r_e=(0.0, 0.0, 0.0), image_xy=(0.0, 0.0),
            b_gyr_b=(0.0, 0.0, 0.0), b_acc_b=(0.0, 0.0, 0.0),
        ))
    assert observer.snapshot().state == before.state
    assert observer.P == pytest.approx(before.covariance)


def test_prediction_crossing_camera_plane_does_not_mutate_state() -> None:
    observer = PaperStateObserver()
    observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0), (0.0, 0.0), 0.1,
        initial_v_r_e=(30.0, 0.0, 0.0),
    )
    before = observer.snapshot()
    with pytest.raises(ValueError, match='depth'):
        observer.predict((0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.005)
    assert observer.snapshot().state == before.state
    assert observer.P == pytest.approx(before.covariance)
    assert observer.prediction_count == 0


def test_reset_discards_state_and_counters() -> None:
    observer = _initialized_observer()
    observer.predict((0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.01)
    observer.reset()
    assert not observer.initialized
    assert observer.prediction_count == 0
    assert observer.correction_count == 0


def test_dkf_delay_configuration_requires_integer_period_counts() -> None:
    with pytest.raises(ValueError, match='dkf_delay_steps'):
        ObserverConfig(dkf_delay_steps=-1).validate()


@pytest.mark.parametrize('depth', (0.15, 0.5, 12.0))
def test_offset_camera_initialization_and_image_motion_match_projection(depth):
    """Near-field prediction follows the actual moving optical centre."""
    offset = np.array((0.12, 0.0, 0.2))
    observer = PaperStateObserver(
        ObserverConfig(camera_position_b_m=tuple(offset))
    )
    initial = observer.initialize_from_image(
        (0.98, 0.02, 0.1, -0.02), (0.13, -0.07), depth,
        initial_v_r_e=(0.8, -0.5, 0.2),
    ).state
    R = _quaternion_to_rotation(np.asarray(initial.q))
    C = observer._r_c_to_b
    p = np.asarray(initial.p_r_e)
    velocity = np.asarray(initial.v_r_e)
    omega = np.array((0.3, -0.2, 0.1))

    def project(time_s):
        rotation = R @ rodrigues(omega / np.linalg.norm(omega),
                                 np.linalg.norm(omega) * time_s)
        point = C.T @ (-rotation.T @ (p + velocity * time_s) - offset)
        return point[:2] / point[2]

    assert project(0.0) == pytest.approx(initial.image_xy)
    assert (C.T @ (-R.T @ p - offset))[2] == pytest.approx(depth)
    dt_s = 1e-7
    force_b = R.T @ np.array((0.0, 0.0, GRAVITY))
    predicted = observer.predict(omega, force_b, dt_s)
    image_rate = (
        np.asarray(predicted.state.image_xy) - initial.image_xy
    ) / dt_s
    epsilon = 1e-7
    assert image_rate == pytest.approx(
        (project(epsilon) - project(-epsilon)) / (2.0 * epsilon), abs=1e-5
    )


@pytest.mark.parametrize('offset', ((0.0, 0.0, 0.0), (0.12, -0.03, 0.2)))
def test_camera_image_remaining_jacobians_include_lever_arm(offset):
    observer = PaperStateObserver(ObserverConfig(camera_position_b_m=offset))
    observer.initialize_from_image(
        (0.98, 0.02, 0.1, -0.02), (0.13, -0.07), 0.5,
        initial_v_r_e=(0.8, -0.5, 0.2),
    )
    state = observer.snapshot().state.as_vector()
    gyro = np.array((0.3, -0.2, 0.1))
    accel = np.array((0.0, 0.0, GRAVITY))
    _, F, G = observer._appendix_prediction(state, gyro, accel, 0.005)
    epsilon = 1e-7
    # Position/attitude, including the depth chain rule, are checked above.
    for column in range(V_R_SLICE.start, STATE_DIM):
        delta = np.zeros(STATE_DIM)
        delta[column] = epsilon
        plus, _, _ = observer._appendix_prediction(
            state + delta, gyro, accel, 0.005
        )
        minus, _, _ = observer._appendix_prediction(
            state - delta, gyro, accel, 0.005
        )
        assert F[IMAGE_SLICE, column] == pytest.approx(
            (plus[IMAGE_SLICE] - minus[IMAGE_SLICE]) / (2.0 * epsilon),
            abs=1e-9,
        )
    assert G[IMAGE_SLICE, :3] == pytest.approx(F[IMAGE_SLICE, GYRO_BIAS_SLICE])


@pytest.mark.parametrize('offset', ((0.0, 0.0), (0.12, math.nan, 0.2)))
def test_camera_offset_requires_finite_three_vector(offset):
    with pytest.raises(ValueError, match='camera_position_b_m'):
        PaperStateObserver(ObserverConfig(camera_position_b_m=offset))


@pytest.mark.parametrize('depth', (0.2, 12.0))
def test_complete_prediction_and_noise_jacobians_match_finite_differences(depth):
    observer = PaperStateObserver(ObserverConfig(
        camera_position_b_m=(0.14, -0.03, 0.1),
    ))
    observer.initialize_from_image(
        (0.98, 0.02, 0.1, -0.02), (0.13, -0.07), depth,
        initial_v_r_e=(0.8, -0.5, 0.2),
    )
    state = observer.x.copy()
    gyro = np.array((0.3, -0.2, 0.1))
    accel = np.array((0.5, -0.1, GRAVITY))
    _, F, G = observer._appendix_prediction(state, gyro, accel, 0.005)
    numerical_F = _numerical_jacobian(
        lambda x: observer._appendix_prediction(x, gyro, accel, 0.005)[0], state,
    )
    numerical_G = _numerical_jacobian(
        lambda noise: observer._appendix_prediction(
            state, gyro - noise[:3], accel - noise[3:], 0.005,
        )[0], np.zeros(6),
    )
    assert F == pytest.approx(numerical_F, abs=1e-8)
    assert G == pytest.approx(numerical_G, abs=1e-8)


@pytest.mark.parametrize('dt', (0.004, 0.02, 0.05))
def test_target_maneuver_noise_has_integrated_relative_and_image_covariance(dt):
    density = 0.8
    observer = PaperStateObserver(
        ObserverConfig(camera_position_b_m=(0.14, -0.03, 0.1)),
        ObserverNoise(target_accel_noise_density_m2_s3=density),
    )
    observer.initialize_from_image(
        (0.98, 0.02, 0.1, -0.02), (0.13, -0.07), 0.5,
    )
    noise = observer._maneuver_covariance(observer.x, dt)
    assert noise[P_R_SLICE, P_R_SLICE] == pytest.approx(
        density * dt**3 / 3 * np.eye(3), abs=1e-15,
    )
    assert noise[P_R_SLICE, V_R_SLICE] == pytest.approx(
        density * dt**2 / 2 * np.eye(3), abs=1e-15,
    )
    assert noise[V_R_SLICE, V_R_SLICE] == pytest.approx(
        density * dt * np.eye(3), abs=1e-15,
    )
    H = _numerical_jacobian(lambda x: _project_state(observer, x), observer.x)
    assert noise[IMAGE_SLICE] == pytest.approx(H @ noise, abs=1e-10)
    assert np.linalg.norm(noise[IMAGE_SLICE, V_R_SLICE]) > 0.0
    assert noise == pytest.approx(noise.T, abs=1e-15)
    assert np.linalg.eigvalsh(noise)[0] >= -1e-12


def test_maneuver_covariance_is_independent_of_imu_step_partition():
    results = []
    for steps in (1, 5):
        covariances = []
        for density in (0.0, 0.8):
            observer = PaperStateObserver(noise=ObserverNoise(
                target_accel_noise_density_m2_s3=density,
            ))
            observer.initialize_from_image(
                (1.0, 0.0, 0.0, 0.0), (0.1, -0.05), 12.0,
            )
            for _ in range(steps):
                observer.predict(
                    (0.0, 0.0, 0.0), (0.0, 0.0, GRAVITY), 0.02 / steps,
                )
            _assert_geometric_state(observer)
            covariances.append(observer.P)
        results.append(covariances[1] - covariances[0])
    assert results[0] == pytest.approx(results[1], abs=1e-12)


@pytest.mark.parametrize('density', (-0.1, math.nan, math.inf))
def test_maneuver_noise_requires_finite_nonnegative_density(density):
    with pytest.raises(ValueError, match='target_accel_noise_density'):
        PaperStateObserver(noise=ObserverNoise(
            target_accel_noise_density_m2_s3=density,
        ))


def test_position_recovery_maps_covariance_and_preserves_other_states():
    observer = PaperStateObserver(ObserverConfig(
        camera_position_b_m=(0.14, -0.03, 0.05),
    ))
    observer.initialize_from_image(
        (0.97, 0.04, -0.12, 0.06), (0.1, -0.05), 0.02,
        (1.2, 0.3, -0.1), (0.01, -0.02, 0.03), (0.02, 0.01, -0.03),
    )
    # Include pose/velocity correlations to check their recovery mapping.
    factor = np.eye(STATE_DIM) * 0.01
    factor[V_R_SLICE, Q_SLICE] = 0.003
    _, geometry = observer._geometric_state(observer.x)
    observer.P = geometry @ factor @ factor.T @ geometry.T
    before = observer.snapshot()
    measurement = np.array((0.12, -0.04, 2.0))

    def recover_mean(state, measured):
        recovered = state.copy()
        ray = np.array((measured[0], measured[1], 1.0))
        recovered[P_R_SLICE] = -_quaternion_to_rotation(state[Q_SLICE]) @ (
            observer._camera_position_b
            + observer._r_c_to_b @ (measured[2] * ray)
        )
        recovered[Q_SLICE] /= np.linalg.norm(recovered[Q_SLICE])
        recovered[IMAGE_SLICE] = _project_state(observer, recovered)
        return recovered

    J = _numerical_jacobian(
        lambda state: recover_mean(state, measurement),
        before.state.as_vector(),
    )
    B = _numerical_jacobian(
        lambda measured: recover_mean(before.state.as_vector(), measured),
        measurement,
    )
    uncertainty = np.diag(
        [observer.noise.image_noise_std ** 2] * 2
        + [observer.noise.initial_position_std_m ** 2]
    )
    after = observer.correct_delayed_image(
        measurement[:2], recovery_depth_m=measurement[2],
    )
    assert after.state.as_vector() == pytest.approx(
        recover_mean(before.state.as_vector(), measurement), abs=1e-12,
    )
    assert after.covariance == pytest.approx(
        J @ before.covariance @ J.T + B @ uncertainty @ B.T, abs=1e-10,
    )
    preserved = np.r_[0:4, 7:10, 12:18]
    assert after.state.as_vector()[preserved] == pytest.approx(
        before.state.as_vector()[preserved], abs=1e-15,
    )
    assert after.covariance[np.ix_(preserved, preserved)] == pytest.approx(
        before.covariance[np.ix_(preserved, preserved)], abs=1e-15,
    )
    _assert_geometric_state(observer)


def test_delayed_position_recovery_replays_and_rolls_back_failed_replay():
    observers = [PaperStateObserver(ObserverConfig(
        camera_position_b_m=(0.14, 0.0, 0.0),
    )) for _ in range(2)]
    for observer in observers:
        observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0), (0.1, -0.05), 1.0,
            (2.0, 0.3, 0.0),
        )
    delayed, reference = observers
    sample = ((0.01, -0.02, 0.03), (0.1, 0.0, GRAVITY), 0.005)
    capture_ns = 1_010_000_000
    for index in range(4):
        if index == 2:
            reference.correct_delayed_image(
                (0.11, -0.04), recovery_depth_m=2.0,
            )
        reference.predict(*sample)
        delayed.predict(*sample, timestamp_ns=1_000_000_000 + index * 5_000_000)
    delayed.complete_dkf_cycle()
    before = delayed.snapshot()
    with pytest.raises(NonpositiveDepthError):
        delayed.correct_delayed_image(
            (0.11, -0.04), capture_timestamp_ns=capture_ns,
            recovery_depth_m=0.001,
        )
    assert delayed.snapshot().state == before.state
    assert delayed.P == pytest.approx(before.covariance)
    assert delayed.correction_count == before.correction_count

    delayed.correct_delayed_image(
        (0.11, -0.04), capture_timestamp_ns=capture_ns,
        recovery_depth_m=2.0,
    )
    assert delayed.snapshot().state.as_vector() == pytest.approx(reference.x)
    assert delayed.P == pytest.approx(reference.P)
    assert delayed.prediction_count == 4
    assert delayed.correction_count == 1
    _assert_geometric_state(delayed)
