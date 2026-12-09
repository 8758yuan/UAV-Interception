"""18-state DKF with geometric image measurements and target maneuver noise."""

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Sequence, Tuple

import numpy as np


STATE_DIM = 18
PROCESS_NOISE_DIM = 6
MEASUREMENT_DIM = 2

Q_SLICE = slice(0, 4)
P_R_SLICE = slice(4, 7)
V_R_SLICE = slice(7, 10)
IMAGE_SLICE = slice(10, 12)
GYRO_BIAS_SLICE = slice(12, 15)
ACCEL_BIAS_SLICE = slice(15, 18)


class NonpositiveDepthError(ValueError):
    """The estimated target has reached or crossed the camera plane."""


@dataclass(frozen=True)
class InterceptionState18:
    """Named representation of x=[q,p_r,v_r,p_bar_i,b_gyr,b_acc]."""

    q: Tuple[float, float, float, float]
    p_r_e: Tuple[float, float, float]
    v_r_e: Tuple[float, float, float]
    image_xy: Tuple[float, float]
    b_gyr_b: Tuple[float, float, float]
    b_acc_b: Tuple[float, float, float]

    def as_vector(self) -> np.ndarray:
        """Return the paper-ordered 18-element state vector."""
        vector = np.asarray(
            self.q
            + self.p_r_e
            + self.v_r_e
            + self.image_xy
            + self.b_gyr_b
            + self.b_acc_b,
            dtype=float,
        )
        if vector.shape != (STATE_DIM,) or not np.all(np.isfinite(vector)):
            raise ValueError('observer state must contain 18 finite values')
        return vector

    @classmethod
    def from_vector(cls, vector: Sequence[float]) -> 'InterceptionState18':
        """Build a named state from the paper-ordered vector."""
        values = np.asarray(vector, dtype=float)
        if values.shape != (STATE_DIM,) or not np.all(np.isfinite(values)):
            raise ValueError(
                'observer state vector must be finite and length 18'
            )
        return cls(
            q=tuple(float(value) for value in values[Q_SLICE]),
            p_r_e=tuple(float(value) for value in values[P_R_SLICE]),
            v_r_e=tuple(float(value) for value in values[V_R_SLICE]),
            image_xy=tuple(float(value) for value in values[IMAGE_SLICE]),
            b_gyr_b=tuple(float(value) for value in values[GYRO_BIAS_SLICE]),
            b_acc_b=tuple(float(value) for value in values[ACCEL_BIAS_SLICE]),
        )


@dataclass(frozen=True)
class ObserverNoise:
    """Initial uncertainty and white-noise standard deviations."""

    initial_q_std: float = 0.005
    initial_position_std_m: float = 0.5
    initial_velocity_std_m_s: float = 0.2
    initial_gyro_bias_std_rad_s: float = 0.005
    initial_accel_bias_std_m_s2: float = 0.05
    gyro_noise_std_rad_s: float = 0.015
    accel_noise_std_m_s2: float = 0.15
    image_noise_std: float = 0.015
    # Isotropic continuous acceleration-noise density, in m^2/s^3.
    target_accel_noise_density_m2_s3: float = 8.0 / 9.0

    def validate(self) -> None:
        """Reject nonfinite or nonpositive uncertainty definitions."""
        uncertainties = vars(self).copy()
        density = uncertainties.pop('target_accel_noise_density_m2_s3')
        if not math.isfinite(density) or density < 0.0:
            raise ValueError(
                'target_accel_noise_density_m2_s3 must be finite '
                'and nonnegative'
            )
        for name, value in uncertainties.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f'{name} must be finite and positive')


@dataclass(frozen=True)
class ObserverConfig:
    """Frame geometry and numerical limits for the paper observer."""

    gravity_e: Tuple[float, float, float] = (0.0, 0.0, -9.80665)
    camera_to_body_rotation: Tuple[float, ...] = (
        0.0, 0.0, 1.0,
        -1.0, 0.0, 0.0,
        0.0, -1.0, 0.0,
    )
    maximum_dt_s: float = 0.05
    dkf_delay_steps: int = 0
    camera_position_b_m: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def validate(self) -> None:
        """Validate frames and finite numerical limits."""
        gravity = np.asarray(self.gravity_e, dtype=float)
        rotation = np.asarray(self.camera_to_body_rotation, dtype=float)
        if gravity.shape != (3,) or not np.all(np.isfinite(gravity)):
            raise ValueError('gravity_e must be a finite three-vector')
        _finite_vector(self.camera_position_b_m, 3, 'camera_position_b_m')
        if rotation.shape != (9,) or not np.all(np.isfinite(rotation)):
            raise ValueError('camera_to_body_rotation must contain 9 values')
        rotation = rotation.reshape((3, 3))
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9):
            raise ValueError('camera_to_body_rotation must be orthonormal')
        if not math.isclose(float(np.linalg.det(rotation)), 1.0, abs_tol=1e-9):
            raise ValueError(
                'camera_to_body_rotation must have determinant +1'
            )
        if not math.isfinite(self.maximum_dt_s) or self.maximum_dt_s <= 0.0:
            raise ValueError('maximum_dt_s must be finite and positive')
        value = self.dkf_delay_steps
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError('dkf_delay_steps must be a nonnegative integer')


@dataclass(frozen=True)
class ObserverSnapshot:
    """Immutable observer output and diagnostics."""

    state: InterceptionState18
    covariance: np.ndarray
    prediction_count: int
    correction_count: int
    innovation_norm: float


@dataclass
class _PredictionRecord:
    """One saved IMU transition used to replay a delayed correction."""

    prior_x: np.ndarray
    prior_covariance: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray
    dt_s: float
    timestamp_ns: int | None = None


@dataclass
class _DkfCycleRecord:
    """State checkpoint and IMU substeps belonging to one DKF period."""

    prior_x: np.ndarray
    prior_covariance: np.ndarray
    predictions: list[_PredictionRecord]


class PaperStateObserver:
    """Delayed IMU/image EKF with the paper's 18-element state interface."""

    def __init__(
        self,
        config: ObserverConfig = ObserverConfig(),
        noise: ObserverNoise = ObserverNoise(),
    ) -> None:
        config.validate()
        noise.validate()
        self.config = config
        self.noise = noise
        self.x: np.ndarray | None = None
        self.P: np.ndarray | None = None
        self.prediction_count = 0
        self.correction_count = 0
        self.innovation_norm = 0.0
        self.last_F = np.eye(STATE_DIM)
        self.last_G = np.zeros((STATE_DIM, PROCESS_NOISE_DIM))
        self._dkf_history: list[_DkfCycleRecord] = []
        self._pending_predictions: list[_PredictionRecord] = []
        self._pending_prior_x: np.ndarray | None = None
        self._pending_prior_covariance: np.ndarray | None = None
        self._timestamp_ns: int | None = None
        self._gravity = np.asarray(config.gravity_e, dtype=float)
        self._r_c_to_b = np.asarray(
            config.camera_to_body_rotation,
            dtype=float,
        ).reshape((3, 3))
        self._camera_position_b = np.asarray(config.camera_position_b_m)
        self._Q = np.diag(
            [noise.gyro_noise_std_rad_s ** 2] * 3
            + [noise.accel_noise_std_m_s2 ** 2] * 3
        )
        self._R = np.eye(MEASUREMENT_DIM) * noise.image_noise_std ** 2

    @property
    def initialized(self) -> bool:
        """Return whether an initial state and covariance are available."""
        return self.x is not None and self.P is not None

    def reset(self) -> None:
        """Discard the estimate so the next image establishes a new x(0)."""
        self.x = None
        self.P = None
        self.prediction_count = 0
        self.correction_count = 0
        self.innovation_norm = 0.0
        self.last_F = np.eye(STATE_DIM)
        self.last_G = np.zeros((STATE_DIM, PROCESS_NOISE_DIM))
        self._clear_delay_history()

    def initialize(
        self,
        state: InterceptionState18,
        *,
        relative_covariance: Sequence[Sequence[float]] | None = None,
    ) -> ObserverSnapshot:
        """Initialize x and P, optionally using a measured relative-state prior.

        The relative covariance follows [p_r_e(3), v_r_e(3)] order.
        Image coordinates and their covariance are derived from q and p_r.
        """
        vector = state.as_vector()
        std = self.noise
        standard_deviations = np.array(
            [std.initial_q_std] * 4
            + [std.initial_position_std_m] * 3
            + [std.initial_velocity_std_m_s] * 3
            + [0.0] * 2
            + [std.initial_gyro_bias_std_rad_s] * 3
            + [std.initial_accel_bias_std_m_s2] * 3,
            dtype=float,
        )
        covariance = np.diag(standard_deviations ** 2)
        if relative_covariance is not None:
            relative = np.asarray(relative_covariance, dtype=float)
            if relative.shape != (6, 6) or not np.all(np.isfinite(relative)):
                raise ValueError(
                    'relative_covariance must be a finite 6x6 matrix'
                )
            if not np.allclose(relative, relative.T, rtol=1e-10, atol=1e-12):
                raise ValueError('relative_covariance must be symmetric')
            relative_slice = slice(P_R_SLICE.start, V_R_SLICE.stop)
            covariance[relative_slice, relative_slice] = (
                relative + relative.T
            ) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[0] < -1e-10 * max(1.0, eigenvalues[-1]):
            raise ValueError(
                'initial covariance must be positive semidefinite'
            )
        if eigenvalues[0] < 0.0:
            covariance = (
                eigenvectors * np.maximum(eigenvalues, 0.0)
            ) @ eigenvectors.T
            covariance = (covariance + covariance.T) * 0.5
        vector, transform = self._geometric_state(vector)
        self.x = vector
        self.P = transform @ covariance @ transform.T
        self.prediction_count = 0
        self.correction_count = 0
        self.innovation_norm = 0.0
        self.last_F = np.eye(STATE_DIM)
        self.last_G = np.zeros((STATE_DIM, PROCESS_NOISE_DIM))
        self._clear_delay_history()
        return self.snapshot()

    def initialize_from_image(
        self,
        q_b_to_e: Sequence[float],
        image_xy: Sequence[float],
        camera_depth_m: float,
        initial_v_r_e: Sequence[float] = (0.0, 0.0, 0.0),
        initial_b_gyr_b: Sequence[float] = (0.0, 0.0, 0.0),
        initial_b_acc_b: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        relative_covariance: Sequence[Sequence[float]] | None = None,
    ) -> ObserverSnapshot:
        """Initialize p_r from image LOS and an engineering depth prior."""
        q = _normalize_quaternion(_finite_vector(q_b_to_e, 4, 'q_b_to_e'))
        image = _finite_vector(image_xy, 2, 'image_xy')
        if not math.isfinite(camera_depth_m) or camera_depth_m <= 0.0:
            raise ValueError('camera_depth_m must be finite and positive')
        target_c = np.array(
            (image[0] * camera_depth_m, image[1] * camera_depth_m,
             camera_depth_m),
            dtype=float,
        )
        r_b_to_e = _quaternion_to_rotation(q)
        # p_r = p_interceptor - p_target, hence the leading minus sign.
        p_r_e = -r_b_to_e @ (
            self._camera_position_b + self._r_c_to_b @ target_c
        )
        state = InterceptionState18(
            q=tuple(q),
            p_r_e=tuple(float(value) for value in p_r_e),
            v_r_e=tuple(_finite_vector(initial_v_r_e, 3, 'initial_v_r_e')),
            image_xy=tuple(image),
            b_gyr_b=tuple(
                _finite_vector(initial_b_gyr_b, 3, 'initial_b_gyr_b')
            ),
            b_acc_b=tuple(
                _finite_vector(initial_b_acc_b, 3, 'initial_b_acc_b')
            ),
        )
        return self.initialize(
            state,
            relative_covariance=relative_covariance,
        )

    def predict(
        self,
        gyro_rad_s_b: Sequence[float],
        accel_m_s2_b: Sequence[float],
        dt_s: float,
        *,
        timestamp_ns: int | None = None,
    ) -> ObserverSnapshot:
        """Predict; timestamp_ns, when supplied, marks the interval's start."""
        x, covariance = self._require_state()
        gyro = _finite_vector(gyro_rad_s_b, 3, 'gyro_rad_s_b')
        accel = _finite_vector(accel_m_s2_b, 3, 'accel_m_s2_b')
        if (
            not math.isfinite(dt_s)
            or dt_s <= 0.0
            or dt_s > self.config.maximum_dt_s
        ):
            raise ValueError(
                f'dt_s must be within (0, {self.config.maximum_dt_s}]'
            )

        if timestamp_ns is not None and (
            not isinstance(timestamp_ns, int) or timestamp_ns < 0
        ):
            raise ValueError('timestamp_ns must be a nonnegative integer')
        predicted, predicted_covariance, F, G = self._predict_arrays(
            x, covariance, gyro, accel, dt_s,
        )
        if self.config.dkf_delay_steps > 0 or timestamp_ns is not None:
            if self._pending_prior_x is None:
                self._pending_prior_x = x.copy()
                self._pending_prior_covariance = covariance.copy()
            self._pending_predictions.append(
                _PredictionRecord(
                    prior_x=x.copy(),
                    prior_covariance=covariance.copy(),
                    gyro=gyro.copy(),
                    accel=accel.copy(),
                    dt_s=dt_s,
                    timestamp_ns=timestamp_ns,
                )
            )
        self.x = predicted
        self.P = predicted_covariance
        self.last_F = F
        self.last_G = G
        if timestamp_ns is not None:
            self._timestamp_ns = timestamp_ns + int(round(dt_s * 1e9))
        self.prediction_count += 1
        return self.snapshot()

    def correct_image(self, image_xy: Sequence[float]) -> ObserverSnapshot:
        """Apply the current-image D=0 form of paper equations (32)-(36)."""
        return self._correct_current_image(image_xy)

    @property
    def delay_history_ready(self) -> bool:
        """Return whether all D saved DKF periods are available."""
        delay_steps = self.config.dkf_delay_steps
        return delay_steps == 0 or len(self._dkf_history) >= delay_steps

    def complete_dkf_cycle(self) -> None:
        """Save one 50 Hz DKF checkpoint containing its IMU substeps."""
        delay_steps = self.config.dkf_delay_steps
        if delay_steps == 0 and self._timestamp_ns is None:
            return
        x, covariance = self._require_state()
        prior_x = self._pending_prior_x
        prior_covariance = self._pending_prior_covariance
        if prior_x is None or prior_covariance is None:
            prior_x = x.copy()
            prior_covariance = covariance.copy()
        self._dkf_history.append(
            _DkfCycleRecord(
                prior_x=prior_x,
                prior_covariance=prior_covariance,
                predictions=self._pending_predictions,
            )
        )
        excess = len(self._dkf_history) - delay_steps
        if excess > 0 and self._timestamp_ns is None:
            del self._dkf_history[:excess]
        self._pending_predictions = []
        self._pending_prior_x = None
        self._pending_prior_covariance = None

    def correct_delayed_image(
        self,
        image_xy: Sequence[float],
        *,
        capture_timestamp_ns: int | None = None,
        recovery_depth_m: float | None = None,
    ) -> ObserverSnapshot:
        """Correct at capture time; optionally replace a failed depth prior."""
        delay_steps = self.config.dkf_delay_steps
        if delay_steps == 0 and capture_timestamp_ns is None:
            if recovery_depth_m is not None:
                return self._recover_current_position(
                    image_xy, recovery_depth_m,
                )
            return self._correct_current_image(image_xy)
        if self._pending_predictions:
            raise RuntimeError(
                'complete_dkf_cycle must be called before delayed correction'
            )
        if (capture_timestamp_ns is None
                and len(self._dkf_history) < delay_steps):
            raise RuntimeError(
                'delayed image history is not ready: '
                f'{len(self._dkf_history)}/{delay_steps} DKF cycles'
            )

        current_x, current_covariance = self._require_state()
        saved_x = current_x.copy()
        saved_covariance = current_covariance.copy()
        saved_history = self._dkf_history
        history = (
            self._dkf_history if capture_timestamp_ns is None
            else self._history_at(capture_timestamp_ns)
        )
        saved_correction_count = self.correction_count
        saved_innovation_norm = self.innovation_norm
        saved_last_F = self.last_F.copy()
        saved_last_G = self.last_G.copy()

        try:
            self._dkf_history = deepcopy(history)
            if self._dkf_history:
                oldest = self._dkf_history[0]
                self.x = oldest.prior_x.copy()
                self.P = oldest.prior_covariance.copy()
            if recovery_depth_m is None:
                self._correct_current_image(image_xy)
            else:
                self._recover_current_position(image_xy, recovery_depth_m)

            replay_x, replay_covariance = self._require_state()
            for cycle in self._dkf_history:
                cycle.prior_x = replay_x.copy()
                cycle.prior_covariance = replay_covariance.copy()
                for record in cycle.predictions:
                    record.prior_x = replay_x.copy()
                    record.prior_covariance = replay_covariance.copy()
                    (
                        replay_x,
                        replay_covariance,
                        self.last_F,
                        self.last_G,
                    ) = self._predict_arrays(
                        replay_x,
                        replay_covariance,
                        record.gyro,
                        record.accel,
                        record.dt_s,
                    )
            self.x = replay_x
            self.P = replay_covariance
            return self.snapshot()
        except Exception:
            # A failed replay must be atomic: retain the live current estimate
            # and the exact checkpoints needed by the next delayed frame.
            self.x = saved_x
            self.P = saved_covariance
            self._dkf_history = saved_history
            self.correction_count = saved_correction_count
            self.innovation_norm = saved_innovation_norm
            self.last_F = saved_last_F
            self.last_G = saved_last_G
            raise

    @property
    def history_span_ns(self) -> tuple[int, int] | None:
        """Return the timestamped history's available IMU boundaries."""
        if self._timestamp_ns is None:
            return None
        for cycle in self._dkf_history:
            if cycle.predictions:
                return cycle.predictions[0].timestamp_ns, self._timestamp_ns
        return self._timestamp_ns, self._timestamp_ns

    def _history_at(self, timestamp_ns: int) -> list[_DkfCycleRecord]:
        """Select whole IMU intervals; never split one sample's noise."""
        span = self.history_span_ns
        if span is None or not span[0] <= timestamp_ns <= span[1]:
            raise RuntimeError(
                'capture time is outside the available IMU history'
            )
        records = [
            record for cycle in self._dkf_history
            for record in cycle.predictions
        ]
        boundaries = [record.timestamp_ns for record in records] + [span[1]]
        index = min(
            range(len(boundaries)),
            key=lambda i: abs(boundaries[i] - timestamp_ns),
        )
        if index == len(records):
            return []
        first = records[index]
        return [_DkfCycleRecord(
            prior_x=first.prior_x,
            prior_covariance=first.prior_covariance,
            predictions=records[index:],
        )]

    def discard_history_before(self, timestamp_ns: int) -> None:
        """Release history passed by an image, including undetected frames."""
        span = self.history_span_ns
        if span is not None and timestamp_ns >= span[0]:
            self._dkf_history = self._history_at(min(timestamp_ns, span[1]))

    def _clear_delay_history(self) -> None:
        """Clear completed DKF blocks and an in-progress block."""
        self._dkf_history.clear()
        self._pending_predictions.clear()
        self._pending_prior_x = None
        self._pending_prior_covariance = None
        self._timestamp_ns = None

    def _correct_current_image(
        self,
        image_xy: Sequence[float],
    ) -> ObserverSnapshot:
        """Correct q/p_r using the projection, then rederive the image."""
        x, covariance = self._require_state()
        measurement = _finite_vector(image_xy, 2, 'image_xy')
        image, H = self._project_image(x)
        innovation = measurement - image
        innovation_covariance = H @ covariance @ H.T + self._R
        # Solve the right-sided system without forming an explicit inverse:
        # K = P H^T S^{-1}, exactly as in paper equation (36).
        gain = np.linalg.solve(
            innovation_covariance.T,
            (covariance @ H.T).T,
        ).T
        corrected = x + gain @ innovation
        # Keep the covariance update exactly as written in paper equation
        # (35).  The Joseph form and covariance regularization are not part of
        # the paper's DKF algorithm.
        corrected_covariance = (np.eye(STATE_DIM) - gain @ H) @ covariance
        corrected, transform = self._geometric_state(
            corrected, reference=x[Q_SLICE],
        )
        self.x = corrected
        self.P = transform @ corrected_covariance @ transform.T
        self.innovation_norm = float(np.linalg.norm(innovation))
        self.correction_count += 1
        return self.snapshot()

    def _recover_current_position(
        self, image_xy: Sequence[float], depth_m: float,
    ) -> ObserverSnapshot:
        """Replace only position, mapping its new geometric uncertainty too."""
        x, covariance = self._require_state()
        image = _finite_vector(image_xy, 2, 'image_xy')
        if not math.isfinite(depth_m) or depth_m <= 0.0:
            raise ValueError('recovery depth must be finite and positive')
        ray = np.array((image[0], image[1], 1.0))
        offset_b = self._camera_position_b + self._r_c_to_b @ (depth_m * ray)
        rotation = _quaternion_to_rotation(x[Q_SLICE])
        recovered = x.copy()
        recovered[P_R_SLICE] = -rotation @ offset_b

        transform = np.eye(STATE_DIM)
        transform[P_R_SLICE, :] = 0.0
        transform[P_R_SLICE, Q_SLICE] = np.column_stack([
            -derivative @ offset_b
            for derivative in _rotation_derivatives(x[Q_SLICE])
        ])
        recovered_covariance = transform @ covariance @ transform.T
        measurement_jacobian = -rotation @ self._r_c_to_b @ np.array((
            (depth_m, 0.0, image[0]),
            (0.0, depth_m, image[1]),
            (0.0, 0.0, 1.0),
        ))
        # Reuse the existing image noise and position-prior depth uncertainty.
        measurement_covariance = np.diag(
            [self.noise.image_noise_std ** 2] * 2
            + [self.noise.initial_position_std_m ** 2]
        )
        recovered_covariance[P_R_SLICE, P_R_SLICE] += (
            measurement_jacobian @ measurement_covariance
            @ measurement_jacobian.T
        )
        recovered, geometry = self._geometric_state(recovered)
        self.x = recovered
        self.P = geometry @ recovered_covariance @ geometry.T
        self.innovation_norm = float(np.linalg.norm(image - x[IMAGE_SLICE]))
        self.correction_count += 1
        return self.snapshot()

    def _predict_arrays(
        self,
        x: np.ndarray,
        covariance: np.ndarray,
        gyro: np.ndarray,
        accel: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict arrays without changing counters or recording history."""
        predicted, F, G = self._appendix_prediction(x, gyro, accel, dt_s)
        predicted_covariance = F @ covariance @ F.T + G @ self._Q @ G.T
        predicted_covariance += self._maneuver_covariance(predicted, dt_s)
        return predicted, predicted_covariance, F, G

    def _project_image(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return h(q,p_r) and its Jacobian in the 18-state storage layout."""
        q = x[Q_SLICE]
        p_r = x[P_R_SLICE]
        rotation = _quaternion_to_rotation(q)
        target_c = self._r_c_to_b.T @ (
            -rotation.T @ p_r - self._camera_position_b
        )
        depth_m = float(target_c[2])
        if not math.isfinite(depth_m) or depth_m <= 0.0:
            error = (
                NonpositiveDepthError if math.isfinite(depth_m) else ValueError
            )
            raise error('estimated target depth is invalid or behind camera')
        image = target_c[:2] / depth_m
        projection = np.array(
            ((1.0, 0.0, -image[0]), (0.0, 1.0, -image[1]))
        ) / depth_m
        H = np.zeros((MEASUREMENT_DIM, STATE_DIM))
        H[:, Q_SLICE] = projection @ np.column_stack([
            -self._r_c_to_b.T @ derivative.T @ p_r
            for derivative in _rotation_derivatives(q)
        ])
        H[:, P_R_SLICE] = -projection @ self._r_c_to_b.T @ rotation.T
        return image, H

    def _geometric_state(
        self,
        x: np.ndarray,
        reference: Sequence[float] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalize q and derive image_xy with the same map's Jacobian."""
        result = x.copy()
        q = _normalize_quaternion(x[Q_SLICE], reference=reference)
        result[Q_SLICE] = q
        transform = np.eye(STATE_DIM)
        sign = 1.0 if float(q @ x[Q_SLICE]) >= 0.0 else -1.0
        transform[Q_SLICE, Q_SLICE] = (
            sign * (np.eye(4) - np.outer(q, q))
            / np.linalg.norm(x[Q_SLICE])
        )
        image, H = self._project_image(result)
        result[IMAGE_SLICE] = image
        transform[IMAGE_SLICE, :] = H @ transform
        return result, transform

    def _maneuver_covariance(self, x: np.ndarray, dt_s: float) -> np.ndarray:
        """Integrate independent ENU maneuver noise over one IMU step."""
        density = self.noise.target_accel_noise_density_m2_s3
        identity = np.eye(3)
        relative_noise = density * np.block([
            [identity * dt_s**3 / 3.0, identity * dt_s**2 / 2.0],
            [identity * dt_s**2 / 2.0, identity * dt_s],
        ])
        injection = np.zeros((STATE_DIM, 6))
        injection[4:10, :] = np.eye(6)
        _, H = self._project_image(x)
        injection[IMAGE_SLICE, :3] = H[:, P_R_SLICE]
        return injection @ relative_noise @ injection.T

    def snapshot(self) -> ObserverSnapshot:
        """Return defensive copies of the current state and covariance."""
        x, covariance = self._require_state()
        return ObserverSnapshot(
            state=InterceptionState18.from_vector(x),
            covariance=covariance.copy(),
            prediction_count=self.prediction_count,
            correction_count=self.correction_count,
            innovation_norm=self.innovation_norm,
        )

    def _require_state(self) -> tuple[np.ndarray, np.ndarray]:
        if self.x is None or self.P is None:
            raise RuntimeError('observer is not initialized')
        return self.x, self.P

    def _appendix_prediction(
        self,
        x: np.ndarray,
        gyro: np.ndarray,
        accel: np.ndarray,
        dt_s: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Propagate q/p_r/v_r, then derive the image and all Jacobian rows."""
        q = x[Q_SLICE]
        p_r = x[P_R_SLICE]
        v_r = x[V_R_SLICE]
        b_gyr = x[GYRO_BIAS_SLICE]
        b_acc = x[ACCEL_BIAS_SLICE]
        omega_b = gyro - b_gyr
        specific_force_b = accel - b_acc
        r_b_to_e = _quaternion_to_rotation(q)
        delta_matrix = _delta_quaternion_matrix(omega_b, dt_s)
        acceleration_e = r_b_to_e @ specific_force_b + self._gravity
        v_r_new = v_r + acceleration_e * dt_s
        p_r_new = p_r + 0.5 * (v_r + v_r_new) * dt_s

        predicted = x.copy()
        predicted[Q_SLICE] = delta_matrix @ q
        predicted[P_R_SLICE] = p_r_new
        predicted[V_R_SLICE] = v_r_new

        F = np.eye(STATE_DIM)
        G = np.zeros((STATE_DIM, PROCESS_NOISE_DIM))
        F[Q_SLICE, Q_SLICE] = delta_matrix
        f_q_b_gyr = _quaternion_bias_jacobian(q, omega_b, dt_s)
        F[Q_SLICE, GYRO_BIAS_SLICE] = f_q_b_gyr
        G[Q_SLICE, 0:3] = f_q_b_gyr
        F[P_R_SLICE, V_R_SLICE] = np.eye(3) * dt_s

        rotation_derivatives = _rotation_derivatives(q)
        f_v_q = np.column_stack(
            [derivative @ specific_force_b
             for derivative in rotation_derivatives]
        ) * dt_s
        F[V_R_SLICE, Q_SLICE] = f_v_q
        f_v_b_acc = -r_b_to_e * dt_s
        F[V_R_SLICE, ACCEL_BIAS_SLICE] = f_v_b_acc
        G[V_R_SLICE, 3:6] = f_v_b_acc

        # Position uses the same trapezoidal acceleration as its mean.
        F[P_R_SLICE, Q_SLICE] = 0.5 * dt_s * f_v_q
        F[P_R_SLICE, ACCEL_BIAS_SLICE] = 0.5 * dt_s * f_v_b_acc
        G[P_R_SLICE, 3:6] = 0.5 * dt_s * f_v_b_acc
        predicted, transform = self._geometric_state(predicted, reference=q)
        return predicted, transform @ F, transform @ G


def _delta_quaternion_matrix(
    omega_b: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Right-multiply q by P equation (28)'s exact body-rate increment."""
    half_angle = 0.5 * float(np.linalg.norm(omega_b)) * dt_s
    scalar = math.cos(half_angle)
    x, y, z = 0.5 * dt_s * np.sinc(half_angle / math.pi) * omega_b
    return np.array(
        (
            (scalar, -x, -y, -z),
            (x, scalar, z, -y),
            (y, -z, scalar, x),
            (z, y, -x, scalar),
        ),
        dtype=float,
    )


def _quaternion_bias_jacobian(
    q: np.ndarray,
    omega_b: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Differentiate q times the exact increment with respect to gyro bias."""
    half_step = 0.5 * dt_s
    vector = half_step * omega_b
    half_angle = float(np.linalg.norm(vector))
    sinc = float(np.sinc(half_angle / math.pi))
    # The value at zero is the analytic limit, not a motion threshold.
    curvature = (
        -1.0 / 3.0 if half_angle == 0.0
        else (math.cos(half_angle) - sinc) / half_angle**2
    )
    increment_jacobian = half_step * np.vstack((
        -sinc * vector,
        sinc * np.eye(3) + curvature * np.outer(vector, vector),
    ))
    q0, q1, q2, q3 = q
    left_product = np.array((
        (q0, -q1, -q2, -q3),
        (q1, q0, -q3, q2),
        (q2, q3, q0, -q1),
        (q3, -q2, q1, q0),
    ))
    return -left_product @ increment_jacobian


def _quaternion_to_rotation(q: np.ndarray) -> np.ndarray:
    """Return R_b^e in the full quadratic form used by Appendix C."""
    q0, q1, q2, q3 = q
    return np.array(
        (
            (
                q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3,
                2.0 * (q1 * q2 - q0 * q3),
                2.0 * (q1 * q3 + q0 * q2),
            ),
            (
                2.0 * (q1 * q2 + q0 * q3),
                q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3,
                2.0 * (q2 * q3 - q0 * q1),
            ),
            (
                2.0 * (q1 * q3 - q0 * q2),
                2.0 * (q2 * q3 + q0 * q1),
                q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3,
            ),
        ),
        dtype=float,
    )


def _rotation_derivatives(q: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return d(R_b^e)/dq, equivalent to Appendix C M1-M5 blocks."""
    q0, q1, q2, q3 = q
    return (
        2.0 * np.array(
            ((q0, -q3, q2), (q3, q0, -q1), (-q2, q1, q0))
        ),
        2.0 * np.array(
            ((q1, q2, q3), (q2, -q1, -q0), (q3, q0, -q1))
        ),
        2.0 * np.array(
            ((-q2, q1, q0), (q1, q2, q3), (-q0, q3, -q2))
        ),
        2.0 * np.array(
            ((-q3, -q0, q1), (q0, -q3, q2), (q1, q2, q3))
        ),
    )


def _normalize_quaternion(
    quaternion: Sequence[float],
    reference: Sequence[float] | None = None,
) -> np.ndarray:
    values = np.asarray(quaternion, dtype=float)
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ValueError('quaternion must contain four finite values')
    norm = float(np.linalg.norm(values))
    if norm <= 1e-12:
        raise ValueError('quaternion norm must be nonzero')
    normalized = values / norm
    if reference is not None and float(np.dot(normalized, reference)) < 0.0:
        normalized = -normalized
    return normalized


def _finite_vector(
    values: Sequence[float],
    length: int,
    name: str,
) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (length,) or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must contain {length} finite values')
    return result
