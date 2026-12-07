from __future__ import annotations
from dataclasses import dataclass
from threading import Event, Lock, Thread
import logging
import math
import time

from vision import Observation

LOG = logging.getLogger('soccer_robot.vision_runtime')


@dataclass(frozen=True)
class VisionResult:
    frame: object = None
    stamp: float | None = None
    observation: object = None
    produced_at: float | None = None
    processing_s: float = 0.0
    error: str | None = None
    sequence: int = 0


class VisionWorker:
    def __init__(self, name, stream, processor, *, include_landmarks=True,
                 max_frame_age_s=.40, threaded=True, poll_s=.002, max_hz=None):
        self.name, self.stream, self.processor = name, stream, processor
        self.include_landmarks = include_landmarks
        self.max_age = max_frame_age_s
        self.threaded = threaded
        self.poll_s = max(.001, float(poll_s))
        self.min_interval = 1.0 / float(max_hz) if max_hz is not None and float(max_hz) > 0 else 0.
        self._desired_scale = None
        self._policy_wake = Event()
        self._last_started = None
        self._stop = Event()
        self._lock = Lock()
        self._thread = None
        self._result = VisionResult(observation=Observation())
        self._last_input_stamp = None
        self._count = 0
        self._last_finished = None
        self._fps = 0.0
        self._last_error = None

    def set_policy(self, *, max_hz=None, object_scale=None):
        """Main thread requests policy; only worker changes its processor."""
        interval = 1./max_hz if max_hz is not None and max_hz > 0 else 0.
        with self._lock:
            changed = interval != self.min_interval or object_scale != self._desired_scale
            self.min_interval = interval
            self._desired_scale = object_scale
        if changed:
            self._policy_wake.set()

    def start(self):
        if self.threaded:
            self._thread = Thread(target=self._run, name=f'Vision-{self.name}', daemon=True)
            self._thread.start()
        return self

    def _error(self, message):
        if message != self._last_error:
            LOG.warning('%s vision unavailable: %s', self.name, message)
        self._last_error = message
        with self._lock:
            self._result = VisionResult(observation=Observation(),
                                        produced_at=time.monotonic(), error=message,
                                        sequence=self._count)

    def process_latest(self):
        """One non-queued processing attempt. Also the deterministic test path."""
        try:
            frame, stamp, error = self.stream.latest()
            if error:
                self._error(str(error))
                return False
            if frame is None or stamp is None:
                return False
            now = time.monotonic()
            if not math.isfinite(stamp) or stamp > now:
                self._error('invalid/future frame timestamp')
                return False
            if self._last_input_stamp is not None and stamp <= self._last_input_stamp:
                return False
            self._last_input_stamp = stamp
            if now - stamp > self.max_age:
                self._error('captured frame already stale')
                return False
            started = now
            self._last_started = started
            with self._lock:
                scale = self._desired_scale
            if scale is not None and scale != self.processor.runtime_scale:
                self.processor.set_runtime_scale(scale)
            observation = self.processor.process(frame, timestamp=stamp,
                                                 include_landmarks=self.include_landmarks)
            finished = time.monotonic()
            # Preserve the capture timestamp even if computation ran too long.
            # Consumers compare age again immediately before commanding motors.
            observation.frame_timestamp = stamp
            # Describe the ACTUAL frame, not the main thread's requested policy.
            resolution = observation.diagnostics.get('object_resolution')
            observation.diagnostics['native_objects'] = bool(
                resolution == [observation.width, observation.height])
            self._count += 1
            if self._last_finished is not None and finished > self._last_finished:
                fps = 1.0 / (finished - self._last_finished)
                self._fps = fps if not self._fps else .9 * self._fps + .1 * fps
            self._last_finished = finished
            self._last_error = None
            result = VisionResult(frame, stamp, observation, finished,
                                  max(0.0, finished-started), None, self._count)
            with self._lock:
                self._result = result
            return True
        except Exception as exc:
            self._error(f'{type(exc).__name__}: {exc}')
            return False

    def _run(self):
        while not self._stop.is_set():
            now = time.monotonic()
            delay = (self.min_interval - (now-self._last_started)
                     if self._last_started is not None else 0.)
            if delay > 0:
                self._policy_wake.wait(delay)
                self._policy_wake.clear()
            elif not self.process_latest():
                self._stop.wait(self.poll_s)

    def latest(self):
        if not self.threaded and (self._last_started is None or
                time.monotonic()-self._last_started >= self.min_interval):
            self.process_latest()
        with self._lock:
            return self._result

    def metrics(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            result = self._result
        age = (now-result.stamp if result.stamp is not None and result.stamp <= now
               else None)
        delivery = (result.produced_at-result.stamp
                    if result.produced_at is not None and result.stamp is not None else None)
        capture = self.stream.metrics() if callable(getattr(self.stream, 'metrics', None)) else {}
        if not isinstance(capture, dict):
            capture = {}
        return {**capture, 'vision_fps': round(self._fps, 1),
                'processing_ms': round(result.processing_s*1000, 1),
                'frame_age_ms': round(age*1000, 1) if age is not None else None,
                'capture_to_result_ms': round(delivery*1000, 1) if delivery is not None else None,
                'processed_frames': self._count, 'error': result.error,
                'target_vision_hz': round(1./self.min_interval, 1) if self.min_interval else None,
                'requested_object_scale': self._desired_scale if self._desired_scale is not None else getattr(self.processor,'runtime_scale',None),
                'stages_ms': (result.observation.diagnostics.get('stages_ms', {}) if result.observation else {}),
                'object_resolution': (result.observation.diagnostics.get('object_resolution') if result.observation else None)}

    def close(self):
        self._stop.set()
        self._policy_wake.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            if self._thread.is_alive():
                LOG.warning('%s vision worker did not finish before cleanup timeout', self.name)
            self._thread = None


# State-dependent workload policy. Camera acquisition is never paused, and
# landmark processing remains native on every processed frame. No old goal
# or ball detections are relabeled as current when changing policy.
class AdaptiveVisionPolicy:
    def __init__(self, runtime, base_scale, *, armed_kicker=False, metric_hats=False,
                 front_fps=20., rear_fps=20., max_age=.4):
        self.enabled = runtime.get('adaptive_processing', True)
        self.base = base_scale
        self.armed = armed_kicker
        self.metric_hats = metric_hats
        self.idle = runtime.get('rear_max_vision_hz', 10.)
        self.active = runtime.get('rear_active_vision_hz', 20.)
        # Keep both streams sufficiently frequent for the existing freshness
        # gate. A low cap is an operator preference, not a guaranteed rate.
        self.max_age = max_age
        self.front_fps, self.rear_fps = front_fps, rear_fps
        self.native_hold = runtime.get('native_hold_s', .60)
        if not isinstance(self.native_hold, (int,float)) or not math.isfinite(self.native_hold) or self.native_hold < 0:
            self.native_hold = .60
        self.native_until = 0.

    def choose(self, state, front, rear, now, *, motion=None, near_range=None,
               kicker_active=False, penalty=False, front_goal=False):
        def fresh_obs(obs):
            stamp = getattr(obs, 'frame_timestamp', None)
            return stamp is not None and 0 <= now-stamp <= self.max_age
        ball = getattr(front, 'ball', None) if fresh_obs(front) else None
        rball = getattr(rear, 'ball', None) if fresh_obs(rear) else None
        state = state or ''
        precision = (state in ('REL_ALIGN', 'FINAL_ALIGN', 'FACE_GOAL', 'READY_NO_KICK',
                               'WAIT_KICK', 'SHOT_DENIED', 'CONTACT_SEAT', 'CLOSE_BALL_HOLD',
                               'REL_ORBIT_SCORE_CHECK') or state.startswith('PUSH_'))
        near = bool(ball and (getattr(ball, 'close_visible', False) or ball.radius_px >= 45. or
                            (near_range is not None and 0 < near_range <= 35.)))
        # Use native before a shot/seat, for small tracked balls, and for
        # calibrated hat-clearance geometry. A short hold prevents thrashing.
        front_goal = bool(front_goal and fresh_obs(front))
        goal_evidence = front_goal or bool(fresh_obs(rear) and getattr(rear,'goals', ()))
        need_native = self.armed and not penalty and (precision or (near and goal_evidence) or kicker_active)
        if need_native:
            self.native_until = now + self.native_hold
        native_pair = self.metric_hats or (self.armed and (need_native or now < self.native_until))
        front_scale = 1. if native_pair or (ball and ball.radius_px < 20.) else self.base
        rear_scale = 1. if native_pair or (rball and rball.radius_px < 20.) else self.base
        active_rear = (ball is None or rball is not None or not front_goal and not penalty or
                       any(word in state for word in ('SEARCH','ORBIT','REAR','RECOVERY','SCAN','ALIGN','ROUTE')) or
                       bool(motion and (motion.forward < 0 or motion.yaw or motion.strafe)) or
                       kicker_active or (self.armed and not penalty and precision))
        # A configured None still means uncapped. During adaptive operation
        # rear_max_vision_hz is the background cap; active cap is separate.
        rear_hz = (self.active if self.idle is not None else None) if active_rear else self.idle
        if rear_hz is not None:
            # Avoid choosing a lower active rate than the background cap.
            if active_rear and self.idle is not None:
                rear_hz = max(rear_hz, self.idle)
            rear_hz = min(float(self.rear_fps), float(rear_hz))
        return {'front': (None, front_scale), 'rear': (rear_hz, rear_scale)}
