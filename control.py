from __future__ import annotations
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Optional
import time


@dataclass(frozen=True)
class Motion:
    forward: float = 0.0  # positive forward
    strafe: float = 0.0   # positive RIGHT
    yaw: float = 0.0      # positive CLOCKWISE / turn right

    def magnitude(self):
        return max(abs(self.forward), abs(self.strafe), abs(self.yaw))


class PIDController:
    def __init__(self, settings):
        self.kp = settings["kp"]
        self.ki = settings["ki"]
        self.kd = settings["kd"]
        self.i_limit = settings["i_limit"]
        self.out_limit = settings["out_limit"]
        self.integration_enabled = True
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.previous_error = None
        self.previous_time = None
        self.filtered_derivative = 0.0
        self.last_output = 0.0
        self.terms = {'p': 0.0, 'i': 0.0, 'd': 0.0, 'output': 0.0,
                      'integrating': False}

    def reset_derivative(self, error=None, now=None):
        """Discard a derivative transient without winding up the integral.

        Navigation can call this after stopping, losing a target, or waiting
        through a motor reversal. Supplying neither value makes the next
        measurement the new derivative origin.
        """
        if (error is None) != (now is None):
            raise ValueError('Supply both error and timestamp, or neither')
        if error is not None and not all(isfinite(v) for v in (error, now)):
            raise ValueError('PID error and timestamp must be finite')
        self.previous_error, self.previous_time = error, now
        self.filtered_derivative = 0.0
        if error is not None:
            self._output(error, False)

    def set_integration_enabled(self, enabled):
        """Actuator feedback can freeze I while motion is blocked or limited."""
        self.integration_enabled = bool(enabled)

    def _output(self, error, integrating):
        p = self.kp * error
        i = self.ki * self.integral
        d = self.kd * self.filtered_derivative
        self.last_output = max(-self.out_limit, min(self.out_limit, p + i + d))
        self.terms = {'p': p, 'i': i, 'd': d, 'output': self.last_output,
                      'integrating': bool(integrating)}
        return self.last_output

    def update(self, error: float, now: Optional[float] = None, *, integrate=None) -> float:
        """Update from a fresh measurement; ``integrate=False`` freezes I.

        Reusing the same timestamp returns the prior output without treating
        repeated control-loop reads of one camera frame as new measurements.
        """
        now = time.monotonic() if now is None else now
        integrate = self.integration_enabled if integrate is None else bool(integrate)
        if not all(isfinite(v) for v in (error, now)):
            self.reset()
            raise ValueError('PID error and timestamp must be finite')
        if self.previous_time is None:
            self.previous_time = now
            self.previous_error = error
            return self._output(error, False)
        dt = now - self.previous_time
        if dt == 0:
            return self.last_output
        if dt < 0 or dt > 0.4:
            self.reset()
            return self.update(error, now, integrate=integrate)

        derivative = (error - self.previous_error) / dt
        self.filtered_derivative = 0.65 * self.filtered_derivative + 0.35 * derivative
        candidate_i = max(-self.i_limit, min(self.i_limit, self.integral + error * dt))
        candidate = self.kp * error + self.ki * candidate_i + self.kd * self.filtered_derivative
        # Do not build up integral when pushing farther into output saturation.
        integrating = integrate and (abs(candidate) < self.out_limit or error * candidate < 0)
        if integrating:
            self.integral = candidate_i
        self.previous_time, self.previous_error = now, error
        return self._output(error, integrating)


class OpticalMotion:
    """Optional *visual* movement evidence, not odometry or actual speed.

    Tracks non-target features between consecutive sampled frames. Dynamic
    scenes, blank floors and rotation can invalidate the estimate. A reading
    of None means 'unknown' and MUST NOT be treated as 'not moving'.
    """
    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_gray = None
        self.prev_time = None

    def update(self, frame, timestamp, exclude_boxes=()):
        import cv2
        import numpy as np
        if frame is None:
            return None
        if self.prev_time is not None and timestamp <= self.prev_time:
            return None
        if self.prev_time is not None and timestamp - self.prev_time < self.cfg["sample_interval_s"]:
            return None
        gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        height, width = frame.shape[:2]
        for x, y, w, h in exclude_boxes:
            sx = 160 / width
            sy = 120 / height
            x0 = max(0, int((x - 10) * sx))
            y0 = max(0, int((y - 10) * sy))
            x1 = min(160, int((x + w + 10) * sx))
            y1 = min(120, int((y + h + 10) * sy))
            mask[y0:y1, x0:x1] = 0
        result = None
        if self.prev_gray is not None and self.prev_time is not None:
            dt = timestamp - self.prev_time
            if 0 < dt < 0.6:
                pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=100,
                                               qualityLevel=0.035, minDistance=6, mask=mask)
                if pts is not None and len(pts) >= self.cfg["min_features"]:
                    new, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None)
                    if new is not None and status is not None:
                        valid = status.reshape(-1).astype(bool)
                        if int(valid.sum()) >= self.cfg["min_features"]:
                            offsets = new[valid].reshape(-1, 2) - pts[valid].reshape(-1, 2)
                            # Robust to a small number of independent moving objects.
                            dx, dy = np.median(offsets, axis=0)
                            result = float(hypot(float(dx), float(dy)))
        self.prev_gray = gray
        self.prev_time = timestamp
        return result


class AdaptiveMinimum:
    """Bounded floor adjustment only after *trusted* no-motion samples.

    This intentionally cannot tune individual wheels without wheel feedback.
    Pure single-axis commands can tune separate axis-dependent boosts.
    """
    AXES = ("forward", "backward", "strafe_left", "strafe_right", "yaw_cw", "yaw_ccw")

    def __init__(self, cfg):
        self.cfg = cfg
        self.boosts = {name: 0.0 for name in self.AXES}
        self.no_motion_since = None
        self.tracked_axis = None

    @staticmethod
    def pure_axis(command: Motion):
        vals = [abs(command.forward), abs(command.strafe), abs(command.yaw)]
        if sum(v > 0.035 for v in vals) != 1:
            return None
        if command.forward > 0.035: return "forward"
        if command.forward < -0.035: return "backward"
        if command.strafe > 0.035: return "strafe_right"
        if command.strafe < -0.035: return "strafe_left"
        if command.yaw > 0.035: return "yaw_cw"
        if command.yaw < -0.035: return "yaw_ccw"
        return None

    def observe(self, command: Motion, flow_readings, safe_to_learn: bool, now=None):
        now = time.monotonic() if now is None else now
        axis = self.pure_axis(command)
        if not safe_to_learn or axis is None or command.magnitude() < self.cfg["minimum_command"]:
            self.no_motion_since = None
            self.tracked_axis = None
            return None
        readings = [r for r in flow_readings if r is not None]
        # At least one view with adequate background features is required.
        if not readings:
            self.no_motion_since = None
            self.tracked_axis = None
            return None
        if max(readings) >= self.cfg["min_motion_px"]:
            self.no_motion_since = None
            self.tracked_axis = None
            return None
        if axis != self.tracked_axis:
            self.tracked_axis = axis
            self.no_motion_since = now
            return None
        if self.no_motion_since is not None and now - self.no_motion_since >= self.cfg["no_motion_period_s"]:
            previous = self.boosts[axis]
            self.boosts[axis] = min(self.cfg["max_boost"], previous + self.cfg["boost_step"])
            self.no_motion_since = now
            if self.boosts[axis] > previous:
                return (axis, self.boosts[axis])
        return None

    def for_motion(self, motion: Motion) -> float:
        axis = self.pure_axis(motion)
        return self.boosts[axis] if axis is not None else 0.0
