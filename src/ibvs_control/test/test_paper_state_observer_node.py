"""ROS-message integration test for the paper state observer node."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
from px4_msgs.msg import SensorCombined, TimesyncStatus, VehicleAttitude
import pytest
import rclpy
from rclpy.time import Time
from std_msgs.msg import Bool, Empty

from interception_interfaces.msg import VisionFeature
from ibvs_control.paper_state_observer_node import PaperStateObserverNode


def test_node_waits_for_interception_reset_then_updates_online(
    monkeypatch,
) -> None:
    """Skip invalid images while predicting, then resume delayed updates."""
    rclpy.init()
    node = None
    try:
        node = PaperStateObserverNode()
        published = []
        monkeypatch.setattr(node.publisher, 'publish', published.append)
        assert node.observer.config.camera_position_b_m == (0.14, 0.0, 0.0)
        assert node.observer.noise.target_accel_noise_density_m2_s3 == (
            node.get_parameter('target_accel_noise_density_m2_s3').value
        )
        node.require_range_bootstrap = False
        attitude = VehicleAttitude()
        attitude.q = [1.0, 0.0, 0.0, 0.0]
        node._attitude_callback(attitude)

        feature = VisionFeature()
        feature.capture_stamp.sec = 1
        feature.valid = True
        feature.x_norm = 0.02
        feature.y_norm = -0.01
        node._feature_callback(feature)
        assert node.image_update_count == 1
        assert not node.observer.initialized
        assert not node.initialization_armed

        node._reset_callback(Empty())
        node._feature_callback(feature)
        assert node.image_update_count == 2
        assert node.observer.initialized
        assert node.observer.prediction_count == 0

        epoch_us = 1_790_000_000_000_000
        sync = TimesyncStatus()
        sync.source_protocol = TimesyncStatus.SOURCE_PROTOCOL_DDS
        sync.estimated_offset = -epoch_us
        node._timesync_callback(sync)
        timestamp_us = epoch_us + 1_000_000
        for cycle in range(4):
            sample_count = 5 if cycle == 0 else 4
            for _ in range(sample_count):
                imu = SensorCombined()
                imu.timestamp = timestamp_us
                imu.gyro_rad = [0.0, 0.0, 0.0]
                # Stationary PX4 FRD specific force becomes +g in ROS FLU.
                imu.accelerometer_m_s2 = [0.0, 0.0, -9.80665]
                node._imu_callback(imu)
                timestamp_us += 5_000
            if cycle == 3:
                feature.x_norm = 0.021
                feature.capture_stamp.nanosec = 15_000_000
                node._feature_callback(feature)
            node._dkf_callback()

        assert node.image_update_count == 3
        snapshot = node.observer.snapshot()
        assert snapshot.prediction_count == 16
        assert snapshot.correction_count == 1
        assert np.linalg.norm(snapshot.state.q) == 1.0
        assert np.all(np.isfinite(snapshot.state.as_vector()))
        assert np.all(np.isfinite(snapshot.covariance))
        assert len(published[-1].covariance) == 324
        state = snapshot.state.as_vector()
        projected, H = node.observer._project_image(state)
        np.testing.assert_allclose(published[-1].image_xy, projected)
        np.testing.assert_allclose(
            snapshot.covariance[10:12], H @ snapshot.covariance, atol=1e-12,
        )

        reference = deepcopy(node.observer)
        invalid = VisionFeature()
        invalid.valid = False
        invalid.reason = 'target_class_not_detected'
        invalid.capture_stamp.sec = 1
        invalid.capture_stamp.nanosec = 50_000_000
        invalid.x_norm = float('nan')
        invalid.y_norm = float('nan')
        feature.capture_stamp.nanosec = 75_000_000

        for frame, correction_count in ((invalid, 1), (feature, 2)):
            for _ in range(4):
                imu = SensorCombined()
                imu.timestamp = timestamp_us
                imu.gyro_rad = [0.0, 0.0, 0.1]
                imu.accelerometer_m_s2 = [0.0, 0.0, -9.80665]
                node._imu_callback(imu)
                timestamp_us += 5_000
                reference.predict(
                    np.asarray(imu.gyro_rad, dtype=float) * (1, -1, -1),
                    np.asarray(imu.accelerometer_m_s2, dtype=float)
                    * (1, -1, -1),
                    0.005,
                    timestamp_ns=(int(imu.timestamp) - 5000) * 1000,
                )
            reference.complete_dkf_cycle()
            if frame.valid:
                reference.correct_delayed_image(
                    (frame.x_norm, frame.y_norm),
                    capture_timestamp_ns=(
                        (epoch_us + 1_000_000) * 1000
                        + frame.capture_stamp.nanosec
                    ),
                )
            else:
                reference.discard_history_before(
                    (epoch_us + 1_000_000) * 1000
                    + frame.capture_stamp.nanosec
                )
            node._feature_callback(frame)
            node._dkf_callback()

            snapshot = node.observer.snapshot()
            assert published[-1].valid
            assert published[-1].initialized
            assert snapshot.correction_count == correction_count
            assert snapshot.prediction_count == reference.prediction_count
            np.testing.assert_allclose(
                snapshot.state.as_vector(),
                reference.snapshot().state.as_vector(),
            )
            np.testing.assert_allclose(snapshot.covariance, reference.P)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_capture_update_waits_for_dds_mapping_and_matching_imu(monkeypatch):
    rclpy.init()
    node = PaperStateObserverNode()
    try:
        messages = []
        monkeypatch.setattr(node.publisher, 'publish', messages.append)
        node.require_range_bootstrap = False
        node._attitude_callback(VehicleAttitude(q=[1.0, 0.0, 0.0, 0.0]))
        node._reset_callback(Empty())
        frame = VisionFeature()
        frame.valid = True
        frame.capture_stamp.sec = 1
        node._feature_callback(frame)
        for timestamp in (1_000_000, 1_005_000, 1_010_000):
            imu = SensorCombined()
            imu.timestamp = timestamp
            imu.accelerometer_m_s2 = [0.0, 0.0, -9.80665]
            node._imu_callback(imu)
        frame.capture_stamp.nanosec = 15_000_000
        node._feature_callback(frame)
        node._dkf_callback()
        assert messages[-1].reason == 'waiting_for_imu_clock_mapping'
        assert messages[-1].valid
        assert node.pending_feature is frame

        sync = TimesyncStatus()
        sync.source_protocol = TimesyncStatus.SOURCE_PROTOCOL_MAVLINK
        node._timesync_callback(sync)
        assert node.timesync_offset_us is None
        sync.source_protocol = TimesyncStatus.SOURCE_PROTOCOL_DDS
        node._timesync_callback(sync)
        node._dkf_callback()
        assert messages[-1].reason == 'waiting_for_capture_imu'
        assert messages[-1].valid
        assert node.observer.correction_count == 0
        imu.timestamp = 1_015_000
        node._imu_callback(imu)
        node._dkf_callback()
        assert messages[-1].reason == 'image_corrected_capture_time'
        assert node.observer.correction_count == 1
        assert node.observer.prediction_count == 3
    finally:
        node.destroy_node()
        rclpy.shutdown()


@pytest.fixture
def depth_recovery_node(monkeypatch):
    rclpy.init()
    node = PaperStateObserverNode()
    try:
        clock = SimpleNamespace(now=lambda: Time(nanoseconds=1_020_000_000))
        monkeypatch.setattr(node, 'get_clock', lambda: clock)
        messages = []
        monkeypatch.setattr(node.publisher, 'publish', messages.append)
        node.observer.initialize_from_image(
            (1.0, 0.0, 0.0, 0.0), (0.1, -0.05), 0.026,
            (2.0, 0.3, 0.0),
        )
        node.timesync_offset_us = 0
        node.last_imu_timestamp_us = 1_000_000
        feature = VisionFeature()
        feature.valid = True
        feature.capture_stamp.sec = 1
        feature.x_norm = 0.1
        feature.y_norm = -0.05
        feature.width_norm = 0.35 / 2.0
        node._feature_callback(feature)
        for timestamp in (1_005_000, 1_010_000, 1_015_000, 1_020_000):
            sample = SensorCombined()
            sample.timestamp = timestamp
            sample.accelerometer_m_s2 = [0.0, 0.0, -9.80665]
            node._imu_callback(sample)
        yield node, feature, messages
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_zero_depth_recovers_before_publishing_and_retries_failed_imu(
    depth_recovery_node,
):
    node, feature, messages = depth_recovery_node
    reference = deepcopy(node.observer)
    reference._recover_current_position((feature.x_norm, feature.y_norm), 2.0)
    for timestamp, gyro, accel in node.pending_imu_samples:
        reference.predict(gyro, accel, 0.005)
    node._dkf_callback()

    assert len(messages) == 1
    assert messages[-1].valid
    assert messages[-1].reason == 'position_recovered_from_size'
    assert node.observer.x == pytest.approx(reference.x)
    assert node.observer.P == pytest.approx(reference.P)
    assert node.observer.prediction_count == 4
    assert node.observer.correction_count == 1
    assert node.last_imu_timestamp_us == 1_020_000
    assert node.pending_imu_samples == []
    assert node.pending_feature is None
    assert node.observer.history_span_ns == (1_000_000_000, 1_020_000_000)

    # A subsequent delayed image must consume the repaired history.
    reference = deepcopy(node.observer)
    feature.capture_stamp.nanosec = 10_000_000
    feature.x_norm += 0.001
    feature.width_norm = 0.35 / 100.0
    reference.correct_delayed_image(
        (feature.x_norm, feature.y_norm), capture_timestamp_ns=1_010_000_000,
    )
    node._feature_callback(feature)
    node._dkf_callback()
    assert messages[-1].reason == 'image_corrected_capture_time'
    assert node.observer.x == pytest.approx(reference.x)
    assert node.observer.P == pytest.approx(reference.P)


def test_positive_depth_never_uses_size_recovery(depth_recovery_node):
    node, feature, messages = depth_recovery_node
    node.observer.initialize_from_image(
        (1.0, 0.0, 0.0, 0.0), (0.1, -0.05), 2.0, (2.0, 0.3, 0.0),
    )
    feature.width_norm = 0.35 / 100.0
    reference = deepcopy(node.observer)
    reference.correct_image((feature.x_norm, feature.y_norm))
    for timestamp, gyro, accel in node.pending_imu_samples:
        reference.predict(gyro, accel, 0.005)
    node._dkf_callback()
    assert messages[-1].valid
    assert messages[-1].reason == 'image_corrected_capture_time'
    assert node.observer.x == pytest.approx(reference.x)
    assert node.observer.P == pytest.approx(reference.P)


@pytest.mark.parametrize('condition', (
    'contact', 'lost', 'missing', 'zero_width', 'nan_width', 'no_history',
    'no_clock',
))
def test_depth_recovery_requires_visible_target_and_no_contact(
    depth_recovery_node, condition,
):
    node, feature, messages = depth_recovery_node
    if condition == 'contact':
        node._contact_callback(Bool(data=True))
        node._contact_callback(Bool(data=False))
    elif condition == 'lost':
        feature.valid = False
    elif condition == 'missing':
        node.latest_feature = None
    elif condition == 'zero_width':
        feature.width_norm = 0.0
    elif condition == 'nan_width':
        feature.width_norm = float('nan')
    elif condition == 'no_history':
        feature.capture_stamp.sec = 0
        feature.capture_stamp.nanosec = 100_000_000
    elif condition == 'no_clock':
        node.timesync_offset_us = None
    node._dkf_callback()
    assert not messages[-1].valid
    assert node.observer.correction_count == 0
    assert node.observer.prediction_count == 2
    assert node.last_imu_timestamp_us == 1_010_000
    assert node.pending_imu_samples[0][0] == 1_015_000


def test_other_observer_errors_do_not_trigger_depth_recovery(
    depth_recovery_node, monkeypatch,
):
    node, feature, messages = depth_recovery_node

    def fail():
        raise ValueError('nonfinite IMU input')

    monkeypatch.setattr(node, '_predict_pending_imu', fail)
    node._dkf_callback()
    assert not messages[-1].valid
    assert messages[-1].reason == 'nonfinite IMU input'
    assert node.observer.correction_count == 0
