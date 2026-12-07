from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Mapping, Optional

from control import Motion


@dataclass(frozen=True)
class ProgressReport:
    status: str = "idle"
    stalled: bool = False
    axis: Optional[str] = None
    still_for_s: float = 0.0
    samples: int = 0
    cameras: tuple[str, ...] = ()
    flow_px: tuple[tuple[str, float], ...] = ()
    reason: str = "No powered movement"

    def as_dict(self):
        """Return small JSON/log-friendly diagnostics; never retain images."""
        return {"status": self.status, "stalled": self.stalled,
                "axis": self.axis, "still_for_s": round(self.still_for_s, 3),
                "samples": self.samples, "cameras": list(self.cameras),
                "flow_px": {name: round(value, 3) for name, value in self.flow_px},
                "reason": self.reason}


@dataclass
class _View:
    gray: object
    mask: object
    timestamp: float


class MotionProgress:
    """Observe supported background flow; emit bounded reassessment events."""

    DEFAULTS = dict(enabled=True, sample_interval_s=.12,
                    no_motion_period_s=1.5, cooldown_s=1.0,
                    minimum_command=.45, frame_max_age_s=.4, max_width=160,
                    min_features=18, min_cells=4, min_samples=6,
                    min_motion_px=.35, max_pair_gap_s=.45,
                    max_exposure_change=20., exclude_bottom_fraction=.10)

    def __init__(self, cfg=None):
        self.cfg = dict(self.DEFAULTS, **(cfg or {}))
        for name in ("sample_interval_s", "no_motion_period_s", "minimum_command",
                     "frame_max_age_s", "min_motion_px", "max_pair_gap_s",
                     "max_exposure_change"):
            value = self.cfg[name]
            if not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise ValueError(f"Motion progress {name} must be finite and positive")
        for name, lower, upper in (("max_width", 80, 320), ("min_features", 6, 100),
                                    ("min_cells", 2, 12), ("min_samples", 2, 100)):
            value = self.cfg[name]
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"Motion progress {name} must be an integer in [{lower}, {upper}]")
        for name, lower, upper in (("cooldown_s", 0, 30),
                                    ("exclude_bottom_fraction", 0, .5)):
            value = self.cfg[name]
            if not isinstance(value, (int, float)) or not isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Motion progress {name} must be in [{lower}, {upper}]")
        self.reset()

    def reset(self):
        """Forget visual history on disable, a vision outage, or mode reset."""
        self._views = {}
        self._axis = None
        self._command_since = None
        self._still_since = None
        self._last_evidence = None
        self.last_still_pair = None
        self._samples = 0
        self._last_now = None
        self._cooldown_until = float("-inf")
        self.report = ProgressReport()

    def _clear_still(self):
        self._still_since = None
        self._samples = 0

    def _signature(self, applied):
        values = (applied.forward, applied.strafe, applied.yaw)
        if not all(isfinite(value) for value in values):
            return None, "Invalid effective output"
        ordered = sorted(range(3), key=lambda i: abs(values[i]), reverse=True)
        i = ordered[0]
        amount = abs(values[i])
        if amount < self.cfg["minimum_command"]:
            return None, "Effective output below monitoring threshold"
        if abs(values[ordered[1]]) > amount * .25 and not self.cfg.get("mixed_commands", True):
            return None, "Combined movement has no stable dominant axis"
        name = (("forward", "backward"), ("strafe_right", "strafe_left"),
                ("yaw_cw", "yaw_ccw"))[i][values[i] < 0]
        return name, ""

    def _measure(self, name, frame, stamp, boxes, now):
        """Return (flow, pair_start, pair_end), or None without inventing data."""
        import cv2
        import numpy as np

        if (stamp is None or not isinstance(stamp, (int, float)) or
                not isfinite(stamp) or not 0 <= now - stamp <= self.cfg["frame_max_age_s"]):
            self._views.pop(name, None)
            return None
        previous = self._views.get(name)
        if previous is not None:
            dt = stamp - previous.timestamp
            # Repeated delivery and out-of-order packets are not new evidence.
            if dt <= 0 or dt < self.cfg["sample_interval_s"]:
                return None
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim not in (2, 3) or min(frame.shape[:2]) < 32 or
                (frame.ndim == 3 and frame.shape[2] not in (3, 4))):
            self._views.pop(name, None)
            return None

        height, width = frame.shape[:2]
        scale = min(1., self.cfg["max_width"] / width)
        small = cv2.resize(frame, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1 else frame
        gray = (small if small.ndim == 2 else cv2.cvtColor(
            small, cv2.COLOR_BGR2GRAY if small.shape[2] == 3 else cv2.COLOR_BGRA2GRAY))
        h, w = gray.shape
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        border = max(3, round(w * .025))
        mask[:border] = mask[-border:] = 0
        mask[:, :border] = mask[:, -border:] = 0
        bottom = round(h * (1 - self.cfg["exclude_bottom_fraction"]))
        mask[bottom:] = 0
        sx, sy = w / width, h / height
        for box in boxes:
            if len(box) != 4 or not all(isfinite(v) for v in box):
                continue
            x, y, bw, bh = box
            if bw <= 0 or bh <= 0:
                continue
            x0, y0 = max(0, int((x - 10) * sx)), max(0, int((y - 10) * sy))
            x1, y1 = min(w, int((x + bw + 10) * sx) + 1), min(h, int((y + bh + 10) * sy) + 1)
            mask[y0:y1, x0:x1] = 0
        # Copy: runtime frame buffers can be reused by a camera producer.
        self._views[name] = _View(gray.copy(), mask, stamp)
        if (previous is None or previous.gray.shape != gray.shape or
                stamp - previous.timestamp > self.cfg["max_pair_gap_s"] or
                previous.timestamp < self._command_since):
            return None

        pair_mask = cv2.bitwise_and(previous.mask, mask)
        if cv2.countNonZero(pair_mask) < w * h * .15:
            return None
        # Exposure settling is not trustworthy movement or no-movement data.
        if abs(cv2.mean(gray, pair_mask)[0] - cv2.mean(previous.gray, pair_mask)[0]) > self.cfg["max_exposure_change"]:
            return None
        points = cv2.goodFeaturesToTrack(previous.gray, maxCorners=100,
                                         qualityLevel=.025, minDistance=5, mask=pair_mask)
        minimum = self.cfg["min_features"]
        if points is None or len(points) < minimum:
            return None
        try:
            current, status, _ = cv2.calcOpticalFlowPyrLK(
                previous.gray, gray, points, None, winSize=(15, 15), maxLevel=2)
            if current is None or status is None:
                return None
            backwards, reverse_status, _ = cv2.calcOpticalFlowPyrLK(
                gray, previous.gray, current, None, winSize=(15, 15), maxLevel=2)
        except cv2.error:
            return None
        if backwards is None or reverse_status is None:
            return None
        original = points.reshape(-1, 2)
        found = current.reshape(-1, 2)
        reverse = backwards.reshape(-1, 2)
        valid = (status.reshape(-1).astype(bool) & reverse_status.reshape(-1).astype(bool) &
                 np.isfinite(found).all(axis=1) & np.isfinite(reverse).all(axis=1) &
                 (np.linalg.norm(original - reverse, axis=1) <= 1.0) &
                 (found[:, 0] >= border) & (found[:, 0] < w - border) &
                 (found[:, 1] >= border) & (found[:, 1] < bottom))
        if int(valid.sum()) < minimum:
            return None
        original, found = original[valid], found[valid]
        # Reject corners that moved into a currently excluded target.
        visible = mask[found[:, 1].astype(int), found[:, 0].astype(int)] != 0
        original, found = original[visible], found[visible]
        if len(original) < minimum:
            return None
        cells = {(min(3, int(x * 4 / w)), min(2, int(y * 3 / h))) for x, y in original}
        if (len(cells) < self.cfg["min_cells"] or
                np.ptp(original[:, 0]) < .35 * w or np.ptp(original[:, 1]) < .25 * h):
            return None
        # Median LENGTH, not length of median vector: forward motion produces
        # radial expansion whose left/right vectors can otherwise cancel out.
        movement = float(np.median(np.linalg.norm(found - original, axis=1)))
        return movement, previous.timestamp, stamp

    def observe(self, applied: Motion, views: Mapping, now: float) -> ProgressReport:
        """Inspect new view samples after output, returning a small report.

        The caller must pair each frame with its capture timestamp and boxes
        from that same frame. Only timestamps advancing while the same effective
        movement is powered can contribute to the sustained still-scene timer.
        """
        self.last_still_pair = None
        if not isinstance(now, (int, float)) or not isfinite(now):
            self.reset()
            self.report = ProgressReport(status="unknown", reason="Invalid observation time")
            return self.report
        if self._last_now is not None and now < self._last_now:
            self.reset()
        self._last_now = now
        axis, reason = self._signature(applied)
        if not self.cfg["enabled"] or axis is None:
            self.reset()
            self._last_now = now
            self.report = ProgressReport(reason=reason if self.cfg["enabled"] else "Monitoring disabled")
            return self.report
        if axis != self._axis:
            self._views.clear()
            self._clear_still()
            self._last_evidence = None
            self._axis, self._command_since = axis, now

        readings = {}
        for name, (frame, stamp, boxes) in views.items():
            measurement = self._measure(name, frame, stamp, boxes or (), now)
            if measurement is not None:
                readings[name] = measurement
        if not readings:
            reference = self._last_evidence if self._last_evidence is not None else self._command_since
            stale = now - reference > self.cfg["max_pair_gap_s"]
            if stale:
                self._clear_still()
            self.report = ProgressReport(
                status="unknown" if stale else "warming", axis=axis,
                still_for_s=self.report.still_for_s if not stale and self._still_since is not None else 0.,
                samples=self._samples,
                reason="Waiting for supported fresh background samples")
            return self.report

        latest = max(v[2] for v in readings.values())
        flows = tuple(sorted((name, v[0]) for name, v in readings.items()))
        if self._last_evidence is not None and latest - self._last_evidence > self.cfg["max_pair_gap_s"]:
            self._clear_still()
        self._last_evidence = latest
        if any(v[0] >= self.cfg["min_motion_px"] for v in readings.values()):
            self._clear_still()
            self.report = ProgressReport(status="moving", axis=axis,
                cameras=tuple(sorted(readings)), flow_px=flows, reason="Background movement observed")
            return self.report
        self.last_still_pair = max(((v[1],v[2]) for v in readings.values()), key=lambda p:p[1]-p[0])
        if self._still_since is None:
            self._still_since = min(v[1] for v in readings.values())
        self._samples += 1
        duration = max(0., latest - self._still_since)
        # Very low PWM produces small inter-frame displacements. Give it a
        # longer evidence interval rather than declaring a false immediate stall.
        low_speed_factor = 1.5 if applied.magnitude() < .25 else 1.0
        stalled = (duration >= low_speed_factor*self.cfg["no_motion_period_s"] and
                   self._samples >= self.cfg["min_samples"] and now >= self._cooldown_until)
        self.report = ProgressReport(status="stalled" if stalled else "still", stalled=stalled,
            axis=axis, still_for_s=duration, samples=self._samples,
            cameras=tuple(sorted(readings)), flow_px=flows,
            reason="Powered movement without background progress" if stalled else "Collecting still-scene evidence")
        if stalled:
            self._cooldown_until = now + self.cfg["cooldown_s"]
            self._clear_still()
        return self.report


class OrbitMotionProgress:
    """Accumulate supported *strafe-only* still-frame pairs over orbit phases.

    Yaw and zero-output intervals break image pairs but do not count as
    sideways motion or erase evidence of a failed sideways drive. An actual
    translated background clears the accumulator. Gaps and side changes
    discard evidence. This is a hint, not an encoder or a safety permission.
    """
    def __init__(self, observer):
        self.observer = observer
        self.reset()

    def reset(self):
        self.active = False
        self.side = None
        self.still_s = 0.
        self.samples = 0
        self.last_pair = None
        self.last_power = None
        self.cooldown_until = float('-inf')
        self.observer.reset()

    def observe(self, effective, views, now, side):
        if not self.active or self.side != side or (self.last_power is not None and now-self.last_power > 3.):
            self.reset()
            self.active = True
            self.side = side
        # Only pure sideways motion in the committed direction counts.
        if (effective.strafe*side < self.observer.cfg['minimum_command'] or
                abs(effective.forward) > 1e-6 or abs(effective.yaw) > 1e-6):
            self.observer.reset()
            self.last_pair = None
            return ProgressReport(status='orbit_pause', axis='strafe_right' if side>0 else 'strafe_left',
                still_for_s=self.still_s, samples=self.samples,
                reason='Orbit turn/neutral: preserving sideways-only evidence')
        self.last_power = now
        report = self.observer.observe(effective, views, now)
        if report.status in ('moving', 'unknown'):
            # Unsupported imagery breaks still-scene evidence. Preserve it
            # over intentional turn/neutral phases above, not camera gaps.
            self.still_s = 0.
            self.samples = 0
            self.last_pair = None
        elif report.status in ('still','stalled'):
            # The underlying observer exposes only supported distinct pairs.
            # Use the pair duration, never elapsed wall time between phases.
            pair = self.observer.last_still_pair
            if pair is not None and (self.last_pair is None or pair[1]>self.last_pair):
                self.still_s += pair[1]-max(pair[0],self.last_pair if self.last_pair is not None else pair[0])
                self.samples += 1
                self.last_pair = pair[1]
        stalled = (self.still_s >= self.observer.cfg['no_motion_period_s'] and
                   self.samples >= self.observer.cfg['min_samples'] and now>=self.cooldown_until)
        result = ProgressReport(status='stalled' if stalled else report.status,
            stalled=stalled,axis=report.axis,still_for_s=self.still_s,samples=self.samples,
            cameras=report.cameras,flow_px=report.flow_px,
            reason='Repeated powered strafe without sideways progress' if stalled else report.reason)
        if stalled:
            self.still_s = 0.
            self.samples = 0
            self.cooldown_until = now+self.observer.cfg['cooldown_s']
        return result
