"""ROS 2 wrapper for the paper's delayed 18-state observer."""

import math
from typing import Optional

from interception_interfaces.msg import (
    ObserverBootstrap,
    ObserverEvaluation,
    ObserverState,
    VisionFeature,
)
import numpy as np
from px4_msgs.msg import SensorCombined, TimesyncStatus, VehicleAttitude
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import Bool, Empty

from ibvs_control.frames import (
    frd_to_flu,
    px4_quaternion_to_enu_flu_rotation,
    rotation_to_quaternion_wxyz,
)
from ibvs_control.paper_state_observer import (
    InterceptionState18,
    NonpositiveDepthError,
    ObserverConfig,
    ObserverNoise,
    ObserverSnapshot,
    PaperStateObserver,
)


class PaperStateObserverNode(Node):
    """Fuse onboard IMU and delayed image measurements without target truth."""

    def __init__(self) -> None:
        super().__init__('paper_state_observer')
        self._declare_parameters()
        self.initial_depth_m = self._positive('initial_camera_depth_m')
        self.initial_v_r_e = self._vector_parameter('initial_v_r_e', 3)
        self.initial_b_gyr_b = self._vector_parameter('initial_b_gyr_b', 3)
        self.initial_b_acc_b = self._vector_parameter('initial_b_acc_b', 3)
        config = ObserverConfig(
            gravity_e=tuple(self._vector_parameter('gravity_e', 3)),
            camera_to_body_rotation=tuple(
                self._vector_parameter('camera_to_body_rotation', 9)
            ),
            camera_position_b_m=tuple(
                self._vector_parameter('camera_position_b_m', 3)
            ),
            maximum_dt_s=self._positive('maximum_dt_s'),
            dkf_delay_steps=self._nonnegative_integer(
                'dkf_delay_steps'
            ),
        )
        noise = ObserverNoise(
            initial_q_std=self._positive('initial_q_std'),
            initial_position_std_m=self._positive(
                'initial_position_std_m'
            ),
            initial_velocity_std_m_s=self._positive(
                'initial_velocity_std_m_s'
            ),
            initial_gyro_bias_std_rad_s=self._positive(
                'initial_gyro_bias_std_rad_s'
            ),
            initial_accel_bias_std_m_s2=self._positive(
                'initial_accel_bias_std_m_s2'
            ),
            gyro_noise_std_rad_s=self._positive('gyro_noise_std_rad_s'),
            accel_noise_std_m_s2=self._positive(
                'accel_noise_std_m_s2'
            ),
            image_noise_std=self._positive('image_noise_std'),
            target_accel_noise_density_m2_s3=float(self.get_parameter(
                'target_accel_noise_density_m2_s3'
            ).value),
        )
        self.observer = PaperStateObserver(config, noise)
        self.require_interception_reset = bool(
            self.get_parameter('require_interception_reset').value
        )
        self.require_range_bootstrap = bool(
            self.get_parameter('require_range_bootstrap').value
        )
        self.bootstrap_max_age_s = self._positive('bootstrap_max_age_s')
        self.recovery_target_diameter_m = self._positive(
            'recovery_target_diameter_m'
        )
        self.contact_confirmed = False
        # Paper x(0) belongs to the beginning of interception, after takeoff
        # and a safe visual lock.  Do not let pre-flight/search imagery create
        # an estimate that is already stale when rate control starts.
        self.initialization_armed = not self.require_interception_reset
        self.initial_q_b_to_e: Optional[tuple] = None
        self.pending_bootstrap: Optional[ObserverBootstrap] = None
        self.reset_requested_ns: Optional[int] = None
        # IMU runs faster than the 50 Hz DKF.  Each timer cycle groups all
        # queued IMU propagation substeps into one paper discrete-time block.
        self.pending_imu_samples: list[
            tuple[int, np.ndarray, np.ndarray]
        ] = []
        self.pending_feature: Optional[VisionFeature] = None
        self.latest_feature: Optional[VisionFeature] = None
        self.last_imu_timestamp_us: Optional[int] = None
        self.last_queued_imu_timestamp_us: Optional[int] = None
        self.timesync_offset_us: Optional[int] = None
        self.image_update_count = 0
        self.last_error = ''

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.publisher = self.create_publisher(
            ObserverState,
            str(self.get_parameter('state_topic').value),
            10,
        )
        self.evaluation_publisher = self.create_publisher(
            ObserverEvaluation, '/interception/observer/evaluation', 10
        )
        self.create_subscription(
            SensorCombined,
            str(self.get_parameter('imu_topic').value),
            self._imu_callback,
            sensor_qos,
        )
        self.create_subscription(
            TimesyncStatus,
            '/fmu/out/timesync_status',
            self._timesync_callback,
            sensor_qos,
        )
        self.create_subscription(
            VehicleAttitude,
            str(self.get_parameter('attitude_topic').value),
            self._attitude_callback,
            sensor_qos,
        )
        self.create_subscription(
            VisionFeature,
            str(self.get_parameter('feature_topic').value),
            self._feature_callback,
            sensor_qos,
        )
        self.create_subscription(
            Empty,
            str(self.get_parameter('reset_topic').value),
            self._reset_callback,
            10,
        )
        self.create_subscription(
            ObserverBootstrap,
            str(self.get_parameter('bootstrap_topic').value),
            self._bootstrap_callback,
            10,
        )
        self.create_subscription(
            Bool,
            str(self.get_parameter('target_contact_topic').value),
            self._contact_callback,
            10,
        )
        dkf_update_rate_hz = self._positive('dkf_update_rate_hz')
        self.create_timer(1.0 / dkf_update_rate_hz, self._dkf_callback)
        self.get_logger().info(
            f'Paper 18-state DKF ready: {dkf_update_rate_hz:.0f} Hz, '
            'capture-time aligned IMU replay'
        )

    def _declare_parameters(self) -> None:
        self.declare_parameter('imu_topic', '/fmu/out/sensor_combined')
        self.declare_parameter('attitude_topic', '/fmu/out/vehicle_attitude')
        self.declare_parameter(
            'feature_topic',
            '/interception/vision/raw_feature',
        )
        self.declare_parameter(
            'state_topic',
            '/interception/observer/state',
        )
        self.declare_parameter(
            'reset_topic',
            '/interception/observer/reset',
        )
        self.declare_parameter('require_interception_reset', True)
        self.declare_parameter('require_range_bootstrap', True)
        self.declare_parameter(
            'bootstrap_topic', '/interception/observer/bootstrap'
        )
        self.declare_parameter('bootstrap_max_age_s', 0.5)
        self.declare_parameter('recovery_target_diameter_m', 0.35)
        self.declare_parameter(
            'target_contact_topic', '/interception/target/green_confirmed'
        )
        # The 12 m depth prior matches the nominal experiment geometry. It is
        # deliberately a parameter, not a target-world-state subscription.
        self.declare_parameter('initial_camera_depth_m', 12.0)
        self.declare_parameter('initial_v_r_e', [0.0, 0.0, 0.0])
        self.declare_parameter('initial_b_gyr_b', [0.0, 0.0, 0.0])
        self.declare_parameter('initial_b_acc_b', [0.0, 0.0, 0.0])
        self.declare_parameter('gravity_e', [0.0, 0.0, -9.80665])
        self.declare_parameter(
            'camera_to_body_rotation',
            [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, -1.0, 0.0],
        )
        self.declare_parameter('maximum_dt_s', 0.05)
        self.declare_parameter('camera_position_b_m', [0.14, 0.0, 0.0])
        # D remains available to untimestamped mathematical callers; online
        # updates use capture_stamp and the actual IMU history instead.
        self.declare_parameter('dkf_delay_steps', 4)
        self.declare_parameter('dkf_update_rate_hz', 50.0)
        self.declare_parameter('initial_q_std', 0.005)
        self.declare_parameter('initial_position_std_m', 0.5)
        self.declare_parameter('initial_velocity_std_m_s', 0.2)
        self.declare_parameter('initial_gyro_bias_std_rad_s', 0.005)
        self.declare_parameter('initial_accel_bias_std_m_s2', 0.05)
        self.declare_parameter('gyro_noise_std_rad_s', 0.015)
        self.declare_parameter('accel_noise_std_m_s2', 0.15)
        self.declare_parameter('image_noise_std', 0.015)
        self.declare_parameter('target_accel_noise_density_m2_s3', 8.0 / 9.0)

    def _attitude_callback(self, message: VehicleAttitude) -> None:
        try:
            rotation = px4_quaternion_to_enu_flu_rotation(message.q)
            self.initial_q_b_to_e = rotation_to_quaternion_wxyz(rotation)
        except ValueError as error:
            self._log_error_once(str(error))

    def _timesync_callback(self, message: TimesyncStatus) -> None:
        """PX4 DDS timestamp + estimated_offset equals simulation time."""
        if message.source_protocol == TimesyncStatus.SOURCE_PROTOCOL_DDS:
            self.timesync_offset_us = int(message.estimated_offset)

    def _reset_callback(self, _message: Empty) -> None:
        """Reset at the visually authorized start, not during takeoff."""
        self.observer.reset()
        self.initialization_armed = True
        self.reset_requested_ns = self.get_clock().now().nanoseconds
        self.pending_imu_samples.clear()
        self.pending_feature = None
        self.latest_feature = None
        self.contact_confirmed = False
        self.last_imu_timestamp_us = None
        self.last_queued_imu_timestamp_us = None
        self.last_error = ''
        self.get_logger().info(
            'Observer reset requested; waiting for the next valid image'
        )

    def _bootstrap_callback(self, message: ObserverBootstrap) -> None:
        """Keep a fresh, geometrically estimated state for the next reset."""
        if self.observer.initialized:
            return
        try:
            stamp_ns = _stamp_ns(message.stamp)
            age_s = (
                self.get_clock().now().nanoseconds - stamp_ns
            ) * 1e-9
            relative = np.asarray(
                (message.p_r.x, message.p_r.y, message.p_r.z,
                 message.v_r.x, message.v_r.y, message.v_r.z),
                dtype=float,
            )
            covariance = np.asarray(
                message.relative_covariance, dtype=float
            ).reshape((6, 6))
            if (
                stamp_ns <= 0
                or not -0.05 <= age_s <= self.bootstrap_max_age_s
                or not np.all(np.isfinite(relative))
                or not np.all(np.isfinite(covariance))
                or not np.allclose(covariance, covariance.T, atol=1e-8)
                or np.linalg.eigvalsh(covariance)[0] < -1e-8
                or not math.isfinite(message.range_m)
                or message.range_m <= 0.0
                or not math.isfinite(message.range_std_m)
                or message.range_std_m <= 0.0
            ):
                raise ValueError('invalid or stale range bootstrap')
            self.pending_bootstrap = message
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            self._log_error_once(str(error))

    def _feature_callback(self, message: VisionFeature) -> None:
        self.image_update_count += 1
        self.latest_feature = message
        image_xy = (float(message.x_norm), float(message.y_norm))
        try:
            if not self.observer.initialized:
                if not self.initialization_armed:
                    reason = 'waiting_for_interception_reset'
                    self._log_error_once(reason)
                    self._publish_uninitialized(reason)
                    return
                if self.initial_q_b_to_e is None:
                    reason = 'waiting_for_initial_vehicle_attitude'
                    self._log_error_once(reason)
                    self._publish_uninitialized(reason)
                    return
                if not message.valid:
                    self._publish_uninitialized(
                        message.reason or 'image_invalid'
                    )
                    return
                bootstrap = self.pending_bootstrap
                if self.require_range_bootstrap:
                    if bootstrap is None:
                        self._publish_uninitialized(
                            'waiting_for_range_bootstrap'
                        )
                        return
                    capture_ns = _stamp_ns(message.capture_stamp)
                    stamp_ns = _stamp_ns(bootstrap.stamp)
                    age_s = (
                        self.get_clock().now().nanoseconds - stamp_ns
                    ) * 1e-9
                    if (
                        capture_ns <= 0
                        or (self.reset_requested_ns is not None
                            and capture_ns < self.reset_requested_ns)
                        or not 0.0 <= age_s <= self.bootstrap_max_age_s
                        or abs(capture_ns - stamp_ns) * 1e-9
                        > self.bootstrap_max_age_s
                    ):
                        self._publish_uninitialized(
                            'waiting_for_fresh_bootstrap_image'
                        )
                        return
                    dt_s = (capture_ns - stamp_ns) * 1e-9
                    position = np.asarray(
                        (bootstrap.p_r.x, bootstrap.p_r.y,
                         bootstrap.p_r.z), dtype=float
                    )
                    velocity = np.asarray(
                        (bootstrap.v_r.x, bootstrap.v_r.y,
                         bootstrap.v_r.z), dtype=float
                    )
                    state = InterceptionState18(
                        q=tuple(self.initial_q_b_to_e),
                        p_r_e=tuple(position + velocity * dt_s),
                        v_r_e=tuple(velocity),
                        image_xy=tuple(image_xy),
                        b_gyr_b=tuple(self.initial_b_gyr_b),
                        b_acc_b=tuple(self.initial_b_acc_b),
                    )
                    transition = np.eye(6)
                    transition[:3, 3:] = np.eye(3) * dt_s
                    relative_covariance = np.asarray(
                        bootstrap.relative_covariance, dtype=float
                    ).reshape((6, 6))
                    snapshot = self.observer.initialize(
                        state,
                        relative_covariance=(
                            transition @ relative_covariance @ transition.T
                        ),
                    )
                    self.pending_bootstrap = None
                    initialization_reason = 'range_bootstrap_initialized'
                else:
                    snapshot = self.observer.initialize_from_image(
                        self.initial_q_b_to_e,
                        image_xy,
                        self.initial_depth_m,
                        self.initial_v_r_e,
                        self.initial_b_gyr_b,
                        self.initial_b_acc_b,
                    )
                    initialization_reason = 'initialized'
                self.last_imu_timestamp_us = None
                source = (
                    'known-size range bootstrap'
                    if self.require_range_bootstrap
                    else f'{self.initial_depth_m:.2f} m depth prior'
                )
                self.get_logger().info(
                    '18-state observer initialized from attitude, image, and '
                    + source
                )
                self._publish(snapshot, initialization_reason)
                return
            # The 50 Hz DKF timer consumes at most one newest 30 Hz image.
            self.pending_feature = message
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            reason = str(error)
            self._log_error_once(reason)
            if self.observer.initialized:
                self._publish(
                    self.observer.snapshot(),
                    reason,
                    valid=False,
                )
            else:
                self._publish_uninitialized(reason)

    def _dkf_callback(self) -> None:
        """Predict, correct at capture time, and replay to the present."""
        if not self.observer.initialized:
            return
        try:
            self._predict_pending_imu()
            self.observer.complete_dkf_cycle()
            feature = self.pending_feature
            self.pending_feature = None
            if feature is None:
                self._publish(self.observer.snapshot(), 'imu_predicted')
                return
            if not feature.valid:
                if self.timesync_offset_us is not None:
                    self.observer.discard_history_before(
                        _stamp_ns(feature.capture_stamp)
                        - self.timesync_offset_us * 1000
                    )
                # Skip this image; the completed IMU prediction remains valid.
                self._publish(
                    self.observer.snapshot(),
                    feature.reason or 'image_invalid',
                )
                return
            if self.timesync_offset_us is None:
                self.pending_feature = feature
                self._publish(
                    self.observer.snapshot(),
                    'waiting_for_imu_clock_mapping',
                )
                return
            capture_ns = (
                _stamp_ns(feature.capture_stamp)
                - self.timesync_offset_us * 1000
            )
            span = self.observer.history_span_ns
            if span is None or capture_ns > span[1]:
                self.pending_feature = feature
                self._publish(
                    self.observer.snapshot(), 'waiting_for_capture_imu'
                )
                return
            if capture_ns < span[0]:
                self._publish(
                    self.observer.snapshot(), 'capture_history_unavailable'
                )
                return
            image_xy = (float(feature.x_norm), float(feature.y_norm))
            snapshot = self.observer.correct_delayed_image(
                image_xy, capture_timestamp_ns=capture_ns,
            )
            self._publish(snapshot, 'image_corrected_capture_time')
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            if isinstance(error, NonpositiveDepthError):
                try:
                    snapshot = self._recover_position()
                    if snapshot is not None:
                        self._publish(snapshot, 'position_recovered_from_size')
                        return
                except (
                    RuntimeError, ValueError, np.linalg.LinAlgError,
                ) as recovery_error:
                    error = recovery_error
            reason = str(error)
            self._log_error_once(reason)
            self._publish(
                self.observer.snapshot(),
                reason,
                valid=False,
            )

    def _contact_callback(self, message: Bool) -> None:
        if message.data:
            self.contact_confirmed = True

    def _recover_position(self) -> Optional[ObserverSnapshot]:
        """Recover position after depth crosses zero, before impact."""
        feature = self.latest_feature
        if self.contact_confirmed or feature is None or not feature.valid:
            return None
        if self.timesync_offset_us is None:
            return None
        width = float(feature.width_norm)
        if not math.isfinite(width) or width <= 0.0:
            return None
        capture_ns = (
            _stamp_ns(feature.capture_stamp) - self.timesync_offset_us * 1000
        )
        # Include successful substeps preceding the failed IMU sample.
        self.observer.complete_dkf_cycle()
        self.observer.correct_delayed_image(
            (feature.x_norm, feature.y_norm),
            capture_timestamp_ns=capture_ns,
            recovery_depth_m=self.recovery_target_diameter_m / width,
        )
        self.pending_feature = None
        self._predict_pending_imu()
        self.observer.complete_dkf_cycle()
        return self.observer.snapshot()

    def _imu_callback(self, message: SensorCombined) -> None:
        if not self.observer.initialized:
            return
        timestamp_us = int(message.timestamp)
        if (
            self.last_queued_imu_timestamp_us is not None
            and timestamp_us <= self.last_queued_imu_timestamp_us
        ):
            return
        try:
            gyro_b = frd_to_flu(message.gyro_rad)
            accel_b = frd_to_flu(message.accelerometer_m_s2)
            self.pending_imu_samples.append(
                (timestamp_us, gyro_b, accel_b)
            )
            self.last_queued_imu_timestamp_us = timestamp_us
        except (TypeError, ValueError, np.linalg.LinAlgError) as error:
            self._log_error_once(str(error))

    def _predict_pending_imu(self) -> None:
        """Integrate all IMU samples accumulated in this DKF period."""
        while self.pending_imu_samples:
            timestamp_us, gyro_b, accel_b = self.pending_imu_samples[0]
            if self.last_imu_timestamp_us is None:
                self.last_imu_timestamp_us = timestamp_us
                self.pending_imu_samples.pop(0)
                continue
            dt_s = (timestamp_us - self.last_imu_timestamp_us) * 1e-6
            interval_start_ns = self.last_imu_timestamp_us * 1000
            if dt_s <= 0.0:
                raise ValueError(
                    f'dt_s must be positive, got {dt_s}'
                )
            maximum_dt_s = self.observer.config.maximum_dt_s
            # Keep the observer's Jacobian step bounded, but do not discard a
            # valid IMU interval just because ROS scheduling delivered it late.
            remaining_s = dt_s
            while remaining_s > maximum_dt_s:
                self.observer.predict(
                    gyro_b,
                    accel_b,
                    maximum_dt_s,
                    timestamp_ns=interval_start_ns,
                )
                interval_start_ns += int(round(maximum_dt_s * 1e9))
                self.last_imu_timestamp_us = interval_start_ns // 1000
                remaining_s -= maximum_dt_s
            if remaining_s > 0.0:
                self.observer.predict(
                    gyro_b, accel_b, remaining_s,
                    timestamp_ns=interval_start_ns,
                )
            self.last_imu_timestamp_us = timestamp_us
            self.pending_imu_samples.pop(0)

    def _publish(
        self,
        snapshot: ObserverSnapshot,
        reason: str,
        *,
        valid: bool = True,
    ) -> None:
        state = snapshot.state
        message = ObserverState()
        message.stamp = self.get_clock().now().to_msg()
        message.q = state.q
        _assign_vector(message.p_r, state.p_r_e)
        _assign_vector(message.v_r, state.v_r_e)
        message.image_xy = state.image_xy
        _assign_vector(message.b_gyr, state.b_gyr_b)
        _assign_vector(message.b_acc, state.b_acc_b)
        message.covariance = tuple(snapshot.covariance.reshape(-1))
        message.prediction_count = snapshot.prediction_count
        message.correction_count = snapshot.correction_count
        message.innovation_norm = snapshot.innovation_norm
        message.initialized = True
        message.valid = valid
        message.reason = reason
        self.publisher.publish(message)
        if self.evaluation_publisher.get_subscription_count():
            evaluation = ObserverEvaluation()
            evaluation.state = message
            evaluation.imu_timestamp_us = self.last_imu_timestamp_us or 0
            self.evaluation_publisher.publish(evaluation)
        if valid:
            self.last_error = ''

    def _publish_uninitialized(self, reason: str) -> None:
        """Publish an invalid status before first initialization."""
        message = ObserverState()
        message.stamp = self.get_clock().now().to_msg()
        message.initialized = False
        message.valid = False
        message.reason = reason
        self.publisher.publish(message)
        if self.evaluation_publisher.get_subscription_count():
            evaluation = ObserverEvaluation()
            evaluation.state = message
            evaluation.imu_timestamp_us = self.last_imu_timestamp_us or 0
            self.evaluation_publisher.publish(evaluation)

    def _log_error_once(self, reason: str) -> None:
        if reason != self.last_error:
            self.get_logger().warning(reason)
            self.last_error = reason

    def _positive(self, name: str) -> float:
        value = float(self.get_parameter(name).value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{name} must be finite and positive')
        return value

    def _vector_parameter(self, name: str, length: int) -> np.ndarray:
        values = np.asarray(self.get_parameter(name).value, dtype=float)
        if values.shape != (length,) or not np.all(np.isfinite(values)):
            raise ValueError(f'{name} must contain {length} finite values')
        return values

    def _nonnegative_integer(self, name: str) -> int:
        value = self.get_parameter(name).value
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
        return value


def _assign_vector(message, values) -> None:
    message.x, message.y, message.z = (float(value) for value in values)


def _stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def main(args=None) -> None:
    """Run the paper state observer until ROS shutdown."""
    rclpy.init(args=args)
    node = PaperStateObserverNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
