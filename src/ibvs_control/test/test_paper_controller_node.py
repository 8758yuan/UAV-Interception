"""ROS-message integration for observer-to-paper-controller data flow."""

from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from rclpy.serialization import deserialize_message, serialize_message

from interception_interfaces.msg import (
    ControlDebug,
    ObserverState,
    VisionFeature,
)
from px4_msgs.msg import VehicleOdometry
from std_msgs.msg import Bool
from ibvs_control import vision_interception_coordinator
from ibvs_control.interception_state_machine import InterceptionPhase
from ibvs_control.so3_controller import compute_outer_loop
from ibvs_control.vision_interception_coordinator import (
    VisionInterceptionCoordinator,
)


def test_observer_state_and_onboard_attitude_drive_paper_controller(
    monkeypatch,
) -> None:
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        state = ObserverState()
        state.initialized = True
        state.valid = True
        state.q = [1.0, 0.0, 0.0, 0.0]
        state.p_r.x = -12.0
        state.p_r.y = 0.0
        state.p_r.z = -1.0
        state.v_r.x = 0.0
        state.v_r.y = 0.0
        state.v_r.z = 0.0
        state.image_xy = [0.0, -1.0 / 12.0]
        node._observer_callback(state)
        odometry = VehicleOdometry()
        odometry.q = [1.0, 0.0, 0.0, 0.0]
        node._odometry_callback(odometry)
        now_ns = node.get_clock().now().nanoseconds
        node._update_control(now_ns)

        assert node.visual_result is not None
        assert node.inner_result is not None
        assert node.px4_command is not None
        assert node.control_reason == 'ok_paper_observer_control'
        assert np.all(np.isfinite(node.inner_result.omega_d_b))
        assert (
            0.0
            < node.inner_result.thrust_n
            <= node.paper_config.thrust_max_n
        )

        baseline = node.visual_result
        node._update_control(now_ns + 5_000_000)
        assert node.visual_result is baseline
        node._update_control(now_ns + 20_000_000)
        assert node.visual_result is not baseline
        assert node.visual_result.acceleration_d_e == pytest.approx(
            baseline.acceleration_d_e
        )

        messages = []
        monkeypatch.setattr(
            node, 'debug_pub', SimpleNamespace(publish=messages.append)
        )
        node._publish_debug()
        debug = deserialize_message(
            serialize_message(messages[-1]), ControlDebug
        )
        assert debug.valid
        assert debug.acceleration_d.x == pytest.approx(
            node.visual_result.acceleration_d_e[0]
        )
        assert debug.thrust_n == pytest.approx(node.inner_result.thrust_n)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_static_baseline_uses_camera_centre_designed_los() -> None:
    """The static target is commanded along the camera optical axis."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.designed_los_b == pytest.approx((1.0, 0.0, 0.0))
        assert node.designed_image_xy == pytest.approx((0.0, 0.0))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_online_controller_selects_ps_los_and_maps_longitudinal_angle():
    rclpy.init(args=['--ros-args', '-p', 'safe_los_angle_deg:=45.0',
                     '-p', 'paper_c_omega:=1.7',
                     '-p', 'paper_thrust_from_norm:=true'])
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.paper_config.planar_sector
        assert node.k_b == pytest.approx(np.sin(np.pi / 4.0))
        assert node.paper_config.c_omega == pytest.approx(1.7)
        assert node.paper_config.thrust_from_norm
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


@pytest.mark.parametrize('failing_stage', (
    'compute_outer_loop', 'compute_inner_loop', 'adapt_rate_thrust_command',
))
def test_control_failure_discards_previous_command_and_can_recompute(
    monkeypatch, failing_stage,
) -> None:
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        state = ObserverState()
        state.initialized = True
        state.valid = True
        state.p_r.x = -12.0
        state.image_xy = [0.0, 0.0]
        node._observer_callback(state)
        odometry = VehicleOdometry()
        odometry.q = [1.0, 0.0, 0.0, 0.0]
        node._odometry_callback(odometry)
        now_ns = node.get_clock().now().nanoseconds
        node._update_control(now_ns)
        assert node.px4_command is not None

        def fail(*args, **kwargs):
            raise ValueError('invalid_control_input')

        with monkeypatch.context() as fault:
            fault.setattr(vision_interception_coordinator, failing_stage, fail)
            node._update_control(now_ns + 20_000_000)
        assert node.visual_result is None
        assert node.inner_result is None
        assert node.px4_command is None
        assert node.command_computed_ns is None
        assert 'invalid_control_input' in node.control_reason
        published = []
        monkeypatch.setattr(node, '_publish_px4_command', published.append)
        node._publish_interception_setpoint()
        assert not published

        # A failure must also invalidate the outer cache, even within 20 ms.
        node._update_control(now_ns + 25_000_000)
        assert node.visual_result is not None
        assert node.inner_result is not None
        assert node.px4_command is not None
        assert node.command_computed_ns == now_ns + 25_000_000
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_default_outer_loop_does_not_clip_paper_acceleration() -> None:
    """Equation (19) must reach the force calculation without scaling."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        result = compute_outer_loop(
            p_r_e=(-7.0, 0.0, 0.0),
            v_r_e=(2.2, 0.0, 0.0),
            los_e=(1.0, 0.0, 0.0),
            designed_los_e=(1.0, 0.0, 0.0),
            attitude_b_to_e=np.eye(3),
            config=node.paper_config,
        )
        z2_x = 2.2 - (node.paper_config.k1 * 7.0 + node.paper_config.v_c)
        expected_x = (
            -node.paper_config.k1 * 2.2
            - node.paper_config.velocity_gain[0] * z2_x
            - node.paper_config.position_gain[0] * -7.0
        )
        assert result.acceleration_d_e == pytest.approx(
            (expected_x, 0.0, 0.0)
        )
        assert np.linalg.norm(result.acceleration_d_e) > 0.5
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ros_closing_speed_parameter_reaches_outer_loop() -> None:
    rclpy.init(args=['--ros-args', '-p', 'v_c:=1.75'])
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.paper_config.v_c == pytest.approx(1.75)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ros_position_gain_vector_reaches_outer_loop() -> None:
    rclpy.init(args=['--ros-args', '-p', 'position_gain:=[0.2,0.3,0.8]'])
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.paper_config.position_gain == pytest.approx((0.2, 0.3, 0.8))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_ros_velocity_gain_vector_reaches_outer_loop() -> None:
    rclpy.init(args=['--ros-args', '-p', 'velocity_gain:=[0.6,0.9,2.7]'])
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.paper_config.velocity_gain == pytest.approx((0.6, 0.9, 2.7))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_node_defaults_use_global_axis_gains() -> None:
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        assert node.paper_config.velocity_gain == pytest.approx((0.8, 0.8, 3.0))
        assert node.paper_config.position_gain == pytest.approx((0.05, 0.05, 1.0))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_nonpaper_p0_paths_are_absent() -> None:
    """Removed P0 branches cannot be re-enabled through node attributes."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        removed = (
            'static_target_mode',
            'enable_acceleration_limits',
            'enable_force_tilt_limit',
            'enable_tilt_recovery',
            'minimum_interception_thrust_n',
            'rate_filter_time_constant_s',
            'thrust_filter_time_constant_s',
        )
        assert all(not hasattr(node, name) for name in removed)
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_observer_cannot_command_without_onboard_attitude() -> None:
    """Algorithm 1 requires a measured current R_b^e for attitude feedback."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        state = ObserverState()
        state.initialized = True
        state.valid = True
        state.q = [1.0, 0.0, 0.0, 0.0]
        state.p_r.x = -12.0
        state.image_xy = [0.0, 0.0]
        node._observer_callback(state)
        node._update_control(node.get_clock().now().nanoseconds)

        assert node.visual_result is None
        assert node.inner_result is None
        assert node.px4_command is None
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_px4_odometry_cannot_replace_observer_target_state() -> None:
    """Own attitude is required but cannot replace observer p_r and v_r."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        feature = VisionFeature()
        feature.valid = True
        feature.x_norm = 0.0
        feature.y_norm = 0.0
        feature.area_px = 0.01 * node.image_area_px
        odometry = VehicleOdometry()
        odometry.q = [1.0, 0.0, 0.0, 0.0]
        odometry.velocity = [0.0, 0.0, 0.0]
        odometry.angular_velocity = [0.0, 0.0, 0.0]
        node._feature_callback(feature)
        node._odometry_callback(odometry)
        node._update_control(node.get_clock().now().nanoseconds)

        assert node.visual_result is None
        assert node.inner_result is None
        assert node.px4_command is None

        state = ObserverState()
        state.initialized = True
        state.valid = True
        state.q = [1.0, 0.0, 0.0, 0.0]
        state.p_r.x = -12.0
        state.p_r.y = 0.0
        state.p_r.z = -1.0
        state.v_r.x = -0.5
        state.image_xy = [0.0, -1.0 / 12.0]
        node._observer_callback(state)
        node._update_control(node.get_clock().now().nanoseconds)

        assert node.visual_result is not None
        assert node.inner_result is not None
        assert node.px4_command is not None
        assert node.control_reason == 'ok_paper_observer_control'
        assert np.all(np.isfinite(node.inner_result.omega_d_b))
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def test_only_verified_contact_commits_the_impact_transition() -> None:
    """Image loss or area cannot replace Gazebo contact plus green feedback."""
    rclpy.init()
    node = None
    try:
        node = VisionInterceptionCoordinator()
        node.gate.phase = InterceptionPhase.ACTIVE
        node._update_visual_terminal(1.0)
        assert not node.visual_interception_complete
        assert node.terminal_started_s is None

        confirmation = Bool()
        confirmation.data = True
        node._contact_callback(confirmation)
        node._update_visual_terminal(1.1)
        assert node.visual_interception_complete
        assert node.terminal_started_s == 1.1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


@pytest.mark.parametrize('offset', ((0.14, 0.0, 0.0), (0.12, -0.03, 0.2)))
def test_angular_rate_changes_do_not_add_acceleration_feedback(monkeypatch, offset):
    """The outer loop consumes the observer's body-origin relative state."""
    rclpy.init(args=['--ros-args', '-p', f'camera_position_b_m:={list(offset)}'])
    node = None
    try:
        node = VisionInterceptionCoordinator()
        state = ObserverState()
        state.initialized = state.valid = True
        state.p_r.x, state.p_r.y, state.p_r.z = (-12.0, 0.3, -1.0)
        state.v_r.x, state.v_r.y, state.v_r.z = (3.0, 0.1, 0.2)
        state.image_xy = [0.03, -0.08]
        node._observer_callback(state)
        captured = []

        def capture(*args, **kwargs):
            captured.append((args, kwargs))
            return compute_outer_loop(*args, **kwargs)

        monkeypatch.setattr(
            vision_interception_coordinator, 'compute_outer_loop', capture
        )
        now_ns = node.get_clock().now().nanoseconds
        accelerations = []
        for index, rates in enumerate(((0.0, 0.0, 0.0), (1.2, -0.8, 0.6))):
            odometry = VehicleOdometry()
            odometry.timestamp_sample = 1_000_000 + index * 20_000
            odometry.q = [1.0, 0.0, 0.0, 0.0]
            odometry.angular_velocity = list(rates)
            node._odometry_callback(odometry)
            node._update_control(now_ns + index * 20_000_000)
            args, kwargs = captured[-1]
            assert args[0] == pytest.approx((-12.0, 0.3, -1.0))
            assert args[1] == pytest.approx((3.0, 0.1, 0.2))
            assert 'target_acceleration_e' not in kwargs
            assert kwargs['camera_position_b_m'] == pytest.approx(
                offset
            )
            assert kwargs['camera_to_body_rotation'] == pytest.approx(
                node.camera_to_body_rotation
            )
            assert node.px4_command is not None, node.control_reason
            accelerations.append(node.visual_result.acceleration_d_e)
        assert len(captured) == 2
        assert accelerations[1] == pytest.approx(accelerations[0])
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
