from __future__ import annotations
from dataclasses import dataclass
import math
from control import Motion, PIDController
from safety import robot_in_path, VisualReleaseLatch
from proximity import close_ball, recent_low, visual_approach
from edge_ball import EdgeBallRecovery


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


class SearchTurn:
    """Persist a scan direction. One rear acquisition may select a direction;
    a rear crossing, flicker or brief front dropout never reverses it again."""
    def __init__(self, direction=1):
        self.direction = -1 if direction < 0 else 1
        self.rear_committed = False

    def rear(self, x):
        if not self.rear_committed:
            if abs(x) > .06:
                self.direction = -1 if x > 0 else 1
            self.rear_committed = True
        return self.direction

    def acquired(self):
        self.rear_committed = False


@dataclass(frozen=True)
class NavOutput:
    motion: Motion = Motion()
    reason: str = ""
    fire: bool = False
    state: str = "SEARCH"


class Navigator:
    def __init__(self, pid_cfg, auto_cfg, teams, mode="game"):
        self.mode = mode
        self.cfg = auto_cfg
        self.teams = teams
        self.forward_pid = PIDController(pid_cfg["forward"])
        self.strafe_pid = PIDController(pid_cfg["strafe"])
        self.yaw_pid = PIDController(pid_cfg["yaw"])
        if mode in ('ball', 'center'):
            # Fragment edges and median ToF changes are noisy derivatives.
            # Start with proportional control and the state hysteresis; keep
            # game tuning unchanged and expose per-mode D only for measured tuning.
            self.yaw_pid.kd = auto_cfg.get('ball_yaw_kd', 0.0)
            self.forward_pid.kd = auto_cfg.get('ball_forward_kd', 0.0)
        self.reset()

    def reset(self):
        """Discard target evidence and PID history after an explicit reset."""
        self.state = "SEARCH"
        self.state_since = None
        self.last_front_ball = None
        self.ready_since = None
        self.rearmed = True
        self.ball_absent_since = None
        self.nav_mode = 'CENTER' if self.mode == 'center' else 'BALL'
        self.debug = {}
        self._last_motion = Motion()
        self._front_stamp = None
        self._search = SearchTurn(self.cfg.get('search_direction', 1))
        self._close_hold = False
        self._interrupted_approach = False
        self._range_pause_started = None
        self._range_resume_approach = False
        self._close_backoff_started = None
        self._close_backoff_done = False
        self.edge_ball = EdgeBallRecovery(self.cfg)
        self._candidate_since = None
        self._candidate_count = 0
        self._confirmed = False
        self._align_since = None
        self._align_frames = 0
        self._near_since = None
        self._near_samples = 0
        self._near_camera_frames = 0
        self._near_min = None
        self._near_max = None
        self._range_stamp = None
        self._release_since = None
        self._release_samples = 0
        self._path_latches = {name: VisualReleaseLatch(self.cfg.get('hat_release_s', .20),
                                                      self.cfg.get('ball_max_frame_age_s', .25))
                              for name in ('front', 'rear')}
        self._pending_integrals = {}
        self._reset_yaw_pulse()
        for pid in (self.forward_pid, self.strafe_pid, self.yaw_pid):
            pid.reset()

    def invalidate_visual_evidence(self):
        """A stale gap breaks alignment, not the remembered close hold or search direction."""
        self._confirmed = False
        self._interrupted_approach = False
        self._range_pause_started = None
        self._range_resume_approach = False
        self._close_backoff_started = None
        self._close_backoff_done = True
        self.edge_ball.reset()
        self._candidate_since, self._candidate_count = None, 0
        self._align_since, self._align_frames = None, 0
        self._reset_range_confirmation()
        for latch in self._path_latches.values():
            latch.invalidate_clear()
        self._last_motion = Motion()
        self._pending_integrals = {}
        self._reset_yaw_pulse()
        for pid in (self.forward_pid, self.strafe_pid, self.yaw_pid):
            pid.reset()
        if not self._close_hold:
            self.state = 'WAIT_FRAME'

    def _state(self, state, now):
        if state != self.state:
            self._reset_yaw_pulse()
            self.state = state
            self.state_since = now
            self.ready_since = None
            self._last_motion = Motion()
            self.forward_pid.reset()
            self.strafe_pid.reset()
            self.yaw_pid.reset()

    def _out(self, motion=Motion(), reason="", fire=False):
        return NavOutput(motion, reason, fire, self.state)

    def on_motion_applied(self, request, applied, now=None):
        """Do not integrate an error when a downstream limiter blocked its axis.

        The caller passes nominal allowed body motion, not an invented
        speed estimate from PWM. The current integration increment is rolled
        back; the next distinct camera measurement also freezes that integral.
        """
        if now is not None:
            self.edge_ball.on_motion_applied(request, applied, now)
        for axis, pid in (('forward', self.forward_pid), ('strafe', self.strafe_pid),
                          ('yaw', self.yaw_pid)):
            asked, actual = getattr(request, axis), getattr(applied, axis)
            blocked = bool(asked and (asked * actual <= 0 or abs(actual) + 1e-9 < abs(asked)))
            if blocked and axis in self._pending_integrals:
                pid.integral = self._pending_integrals[axis]
            if hasattr(pid, 'set_integration_enabled'):
                pid.set_integration_enabled(not blocked)
        self._pending_integrals.clear()

    @staticmethod
    def _frame_stamp(observation, now, max_age):
        stamp = getattr(observation, 'frame_timestamp', None)
        if (type(stamp) not in (int, float) or not math.isfinite(stamp) or
                stamp > now or now - stamp > max_age):
            return None
        return float(stamp)

    def _range(self, sensor, now):
        """Return conservative range and real sample time, never loop time."""
        filtered = getattr(sensor, 'tof_cm', None)
        latest = getattr(sensor, 'tof_latest_cm', None)
        if type(filtered) not in (int, float) or not math.isfinite(filtered) or filtered <= 0:
            return None, None, False
        if latest is None:
            latest = filtered
        if type(latest) not in (int, float) or not math.isfinite(latest) or latest <= 0:
            return None, None, False
        stamp = getattr(sensor, 'tof_timestamp', None)
        if stamp is None:
            age = getattr(sensor, 'tof_age_s', float('inf'))
            timestamp = getattr(sensor, 'timestamp', None)
            if (type(age) not in (int, float) or not math.isfinite(age) or age < 0 or
                    type(timestamp) not in (int, float) or not math.isfinite(timestamp)):
                return None, None, False
            stamp = timestamp - age
        if (type(stamp) not in (int, float) or not math.isfinite(stamp) or
                stamp > now or now - stamp > self.cfg.get('ball_range_max_age_s', .25)):
            return None, None, False
        consistent = abs(filtered - latest) <= self.cfg.get('ball_range_jump_cm', 12.0)
        return min(float(filtered), float(latest)), float(stamp), consistent

    def _ball_out(self, motion=Motion(), reason='', blocked=''):
        self._last_motion = motion
        self.debug.update(state=self.state, forward_block_reason=blocked,
                          ball_confirmed=self._confirmed,
                          confirm_frames=self._candidate_count,
                          range_confirm_samples=self._near_samples,
                          pid_yaw=dict(getattr(self.yaw_pid, 'terms', {})),
                          pid_forward=dict(getattr(self.forward_pid, 'terms', {})))
        return self._out(motion, reason)

    def _reset_range_confirmation(self):
        self._near_since = None
        self._near_samples = 0
        self._near_camera_frames = 0
        self._near_min = None
        self._near_max = None
        self._release_since = None
        self._release_samples = 0

    def _pid(self, axis, error, stamp):
        pid = getattr(self, axis + '_pid')
        self._pending_integrals[axis] = pid.integral
        return pid.update(error, stamp)

    def _reset_yaw_pulse(self):
        self._yaw_until = None
        self._yaw_pause_until = None
        self._yaw_command = 0.0

    def _stop_yaw_pulse(self, now):
        self._yaw_until = None
        self._yaw_command = 0.0
        self._yaw_pause_until = now + self.cfg.get('ball_yaw_pause_s', .18)
        self.debug['yaw_pulse'] = 'settling'
        return self._ball_out(reason='Yaw pulse stopped: waiting for settled fresh view', blocked='centering ball')

    def _pulse_yaw(self, error, stamp, new_frame, now):
        # Wall-clock bound even when an image repeats or a motor is blocked.
        # Fresh observations may end a pulse early, never extend it.
        if self._yaw_until is not None:
            if now + 1e-9 >= self._yaw_until or error * self._yaw_command <= 0:
                return self._stop_yaw_pulse(now)
            if new_frame:
                self._pid('yaw', error, stamp)
                predicted = error + self.yaw_pid.filtered_derivative * self.cfg.get('ball_yaw_predict_s', .10)
                self.debug['yaw_predicted_error'] = predicted
                if error * predicted <= 0 or (abs(predicted) <= self.cfg.get('ball_align_enter', .10) and abs(predicted) < abs(error)):
                    return self._stop_yaw_pulse(now)
            self.debug['yaw_pulse'] = 'powered request'
            return self._ball_out(Motion(yaw=self._yaw_command), 'Center ball: bounded yaw pulse', 'centering ball')
        if self._yaw_pause_until is not None:
            if not new_frame or now < self._yaw_pause_until or stamp < self._yaw_pause_until:
                self.debug['yaw_pulse'] = 'settling'
                return self._ball_out(reason='Yaw pulse stopped: waiting for settled fresh view', blocked='centering ball')
            self._yaw_pause_until = None
            self.yaw_pid.reset_derivative()
        if not new_frame:
            return self._ball_out(reason='Yaw: waiting for a distinct camera frame', blocked='centering ball')
        yaw = clamp(self._pid('yaw', error, stamp), -self.cfg['yaw_limit'], self.cfg['yaw_limit'])
        if error * yaw <= 0:
            return self._stop_yaw_pulse(now)
        low, high = self.cfg.get('ball_yaw_pulse_min_s', .08), self.cfg.get('ball_yaw_pulse_max_s', .15)
        duration = low + (high-low)*clamp(abs(error), 0., 1.)
        self._yaw_until = now + duration
        self._yaw_command = yaw
        self.debug.update(yaw_pulse='powered request', yaw_pulse_s=duration)
        return self._ball_out(Motion(yaw=yaw), 'Center ball: bounded yaw pulse', 'centering ball')

    def _step_ball(self, front, rear, sensor, now, obstacle_context=None):
        """Confirm, center, settle, approach; no simultaneous yaw/strafe chase.

        Missing ball pixels never authorize forward pursuit. Fresh camera
        views may permit a bounded reverse recovery, or an IR-directed
        translation away from an edge. Every PID update and visual
        confirmation comes from a distinct camera timestamp.
        """
        age_limit = self.cfg.get('ball_max_frame_age_s', .25)
        stamp = self._frame_stamp(front, now, age_limit)
        if stamp is not None and self._front_stamp is not None and stamp < self._front_stamp:
            stamp = None
        new_frame = stamp is not None and (self._front_stamp is None or stamp > self._front_stamp)
        if new_frame:
            self._front_stamp = stamp
        ball = front.ball if stamp is not None else None
        distance, range_stamp, range_consistent = self._range(sensor, now)
        new_range = (range_stamp is not None and
                     (self._range_stamp is None or range_stamp > self._range_stamp + 1e-6))
        if new_range:
            self._range_stamp = range_stamp
        self.debug = {
            'ball_x': None if ball is None else ball.x,
            'ball_radius_px': None if ball is None else ball.radius_px,
            'ball_confidence': None if ball is None else getattr(ball, 'confidence', 1.0),
            'ball_partial': None if ball is None else bool(getattr(ball, 'partial', False)),
            'ball_radius_reliable': None if ball is None else bool(getattr(ball, 'radius_reliable', True)),
            'ball_close_visible': bool(ball and getattr(ball, 'close_visible', False)),
            'search_direction': self._search.direction,
            'frame_age_s': None if stamp is None else max(0.0, now - stamp),
            'new_frame': new_frame,
            'ball_centered': ball is not None and abs(ball.x) <= self.cfg.get('ball_align_enter', .10),
            'tof_cm': distance,
            'tof_consistent': range_consistent,
            'tof_age_s': None if range_stamp is None else max(0.0, now - range_stamp),
            'range_source': 'ToF stand-off; object identity not proved by distance',
        }
        if not sensor.healthy or not sensor.run_enabled:
            self._interrupted_approach = False
            self._close_backoff_started = None
            self._close_backoff_done = True
            self.edge_ball.reset()
            self._confirmed = False
            self._candidate_since, self._candidate_count = None, 0
            self._reset_range_confirmation()
            self._state('WAIT_ENABLE', now)
            return self._ball_out(reason='Waiting for healthy inputs and run-enable', blocked='run disabled / sensor fault')
        if stamp is None:
            self._interrupted_approach = False
            self._close_backoff_started = None
            self._close_backoff_done = True
            self.edge_ball.reset()
            for latch in self._path_latches.values():
                latch.invalidate_clear()
            self._confirmed = False
            self._candidate_since, self._candidate_count = None, 0
            self._reset_range_confirmation()
            self._state('WAIT_FRAME', now)
            return self._ball_out(reason='Waiting for a fresh front-camera measurement', blocked='front frame stale or missing')
        # BALL and gameplay share one bounded edge escape. CENTER keeps its
        # yaw-only diagnostic contract. Ball displacement is a game decision.
        if self.mode == 'ball':
            recovery = self.edge_ball.step(front, rear, sensor, now, allow_push=False)
            if recovery is not None:
                self._confirmed = False
                self._candidate_since, self._candidate_count = None, 0
                self._align_since, self._align_frames = None, 0
                self._reset_range_confirmation()
                self._close_hold = False
                self._interrupted_approach = False
                self._close_backoff_started = None
                self._close_backoff_done = False
                self.last_front_ball = None
                if recovery.state == 'RECOVERY_DONE':
                    self._state('SEARCH', now)
                    return self._ball_out(reason='Recovery complete: stop and reacquire ball', blocked='edge cleared')
                self._state(recovery.state, now)
                return self._ball_out(recovery.motion, recovery.reason, 'edge recovery')

        target = self.cfg['ball_only_target_cm'] + self.cfg.get('stop_margin_cm', 0.0)
        close_visible = bool(ball and getattr(ball, 'close_visible', False))
        near_visual = close_ball(front, self.cfg.get('ball_align_enter', .10))
        enter = self.cfg.get('ball_align_enter', .10)
        leave = self.cfg.get('ball_align_exit', .20)
        # Numeric below-minimum returns, or loss directly after a low return,
        # can confirm a STOP with a visible close ball. Never drive on them.
        if (self.mode == 'ball' and near_visual and distance is None and
                recent_low(sensor, now, target, self.cfg.get('recent_low_hold_s', .60))):
            self._close_hold = True
            self.last_front_ball = stamp
            self._state('HOLD', now)
            return self._ball_out(reason='Close ball; ToF just read low then became invalid: stopped',
                                  blocked='inferred arrival; no valid forward range')
        if (ball is None and self.mode == 'ball' and self._confirmed and
                (self.state == 'APPROACH_BALL' or self._interrupted_approach) and
                distance is not None and distance <= self.cfg.get('ball_recovery_distance_cm', 20.)):
            # A ball may leave the image directly, without a clipped contour.
            self._close_hold = True
        if ball is not None:
            if self._close_backoff_started is not None or self.state == 'BALL_BACKOFF':
                self._confirmed = False
                self._candidate_since, self._candidate_count = None, 0
                self._interrupted_approach = False
                self._state('CONFIRM_BALL', now)
            self._close_backoff_started = None
            self._close_backoff_done = False
        if close_visible:
            self._close_hold = True
            # Use the established approach exit band, not the narrower entry
            # threshold, when a full ball turns into a clipped ball.
            approach_band = leave if self._confirmed and (self.state == 'APPROACH_BALL' or
                            self._interrupted_approach) else enter
            if self.mode == 'center' or distance is None:
                self.last_front_ball = stamp
                self._reset_range_confirmation()
                self._state('CLOSE_BALL_HOLD', now)
                return self._ball_out(reason='Close ball: stopped pending centered valid range',
                                      blocked='close visual observation')
            if (abs(ball.x) > approach_band and
                    (distance <= self.cfg.get('recovery_forward_cutoff_cm', 12.) or not range_consistent)):
                self.last_front_ball = stamp
                self._interrupted_approach = False
                self._reset_range_confirmation()
                self._state('CLOSE_BALL_HOLD', now)
                return self._ball_out(reason='Close ball: insufficient verified space to turn', blocked='close visual observation')
            # With enough room, the normal confirmation/centering path below
            # corrects an off-center clipped ball instead of freezing.
        elif self._close_hold and ball is None:
            # A brief missing frame stops immediately. If a previously seen
            # close ball remains out of view with valid clearance above the
            # ordinary cutoff, try one bounded reverse burst to recover it.
            if self.state == 'APPROACH_BALL' and self._confirmed:
                self._interrupted_approach = True
            lost_for = float('inf') if self.last_front_ball is None else now-self.last_front_ball
            wait = self.cfg.get('ball_reacquire_s', .40)
            cutoff = self.cfg.get('recovery_forward_cutoff_cm', 12.)
            high = self.cfg.get('ball_recovery_distance_cm', 20.)
            duration = self.cfg.get('ball_recovery_s', .60)
            pause = self.cfg.get('ball_recovery_pause_s', .25)
            active = self._close_backoff_started is not None
            rear_clear = (self._frame_stamp(rear, now, self.cfg.get('rear_max_frame_age_s', .4)) is not None and
                          not robot_in_path(rear, self.cfg['robot_clearance_corridor_fraction'],
                                            self.cfg['robot_exclusion_padding_fraction']) and
                          not (rear.ball and getattr(rear.ball, 'close_visible', False)))
            eligible = (self.mode == 'ball' and self._confirmed and distance is not None and range_consistent and
                        cutoff < distance <= high and rear_clear)
            if active:
                elapsed = now-self._close_backoff_started
                if elapsed < duration and eligible:
                    self._state('BALL_BACKOFF', now)
                    return self._ball_out(Motion(forward=-self.cfg.get('ball_recovery_speed', .55)),
                                          'Lost close ball: reverse to regain visibility', 'close ball recovery')
                self._close_backoff_started = None
                self._close_backoff_done = True
                self._confirmed = False
                self._interrupted_approach = False
                self._candidate_since, self._candidate_count = None, 0
                self._state('CLOSE_BALL_HOLD', now)
                return self._ball_out(reason='Close-ball recovery ended: recheck views', blocked='close recovery pause')
            if (not self._close_backoff_done and eligible and
                    wait <= lost_for <= wait + duration + pause):
                self._close_backoff_started = now
                self._state('BALL_BACKOFF', now)
                return self._ball_out(Motion(forward=-self.cfg.get('ball_recovery_speed', .55)),
                                      'Lost close ball: reverse to regain visibility', 'close ball recovery')
            if (self._close_backoff_done and self.state == 'CLOSE_BALL_HOLD' and
                    self.state_since is not None and now-self.state_since < pause):
                return self._ball_out(reason='Close-ball recovery pause', blocked='close recovery pause')
            if distance is None or distance <= self.cfg.get('ball_close_release_cm', 12.) or lost_for < wait:
                self._state('CLOSE_BALL_HOLD', now)
                return self._ball_out(reason='Close ball temporarily missing; waiting for clear range',
                                      blocked='close observation not cleared')
            self._close_hold = False
            self._interrupted_approach = False
            self._state('SEARCH', now)
        elif self._close_hold:
            # Full and clipped contours of the same target should not trigger
            # a new SEARCH/confirmation cycle while tracking is established.
            self._close_hold = False
        if distance is not None and distance < self.cfg.get('ball_emergency_stop_cm', 4.0):
            self._reset_range_confirmation()
            self._state('RANGE_BLOCKED', now)
            return self._ball_out(reason='Very close ToF return: stopped', blocked='emergency ToF distance')

        corridor = self.cfg['robot_clearance_corridor_fraction']
        pad = self.cfg['robot_exclusion_padding_fraction']
        approach_ignored = ()
        if (self.mode == 'ball' and obstacle_context is not None and ball is not None and
                abs(ball.x) <= self.cfg.get('ball_align_enter', .10)):
            # Enter the normal stopped confirmation/settling sequence before
            # issuing forward motion. Requiring _confirmed here would prevent
            # confirmation forever because the original hat guard runs first.
            approach_ignored = obstacle_context.approach_ignored(
                front, sensor, now, self.cfg['ball_only_target_cm'])
        hazard_front = robot_in_path(front, corridor, pad, approach_ignored)
        self.debug['approach_hats_beyond_ball'] = len(approach_ignored)
        hazard_rear = robot_in_path(rear, corridor, pad)
        front_restricted = self._path_latches['front'].update(hazard_front, stamp)
        rear_restricted = self._path_latches['rear'].update(
            hazard_rear, self._frame_stamp(rear, now, age_limit))
        if hazard_front or hazard_rear:
            self._interrupted_approach = False
            self._align_since, self._align_frames = None, 0
            self._reset_range_confirmation()
            self._state('AVOID', now)
            # Choose an actual corridor blocker, not an unrelated larger hat.
            observation = front if hazard_front else rear
            blockers = [r for r in observation.robots
                        if not (hazard_front and id(r) in approach_ignored)
                        and 2 * r.bbox[0] / observation.width - 1 - pad < corridor
                        and 2 * (r.bbox[0] + r.bbox[2]) / observation.width - 1 + pad > -corridor]
            obstacle = max(blockers, key=lambda r: r.area)
            yaw = self.cfg['avoid_yaw'] if obstacle.x < 0 else -self.cfg['avoid_yaw']
            if hazard_rear and not hazard_front:
                yaw = -yaw
            if self.cfg.get('ball_yaw_pulse_enabled', False):
                if ball is None:
                    self._confirmed = False
                    self._candidate_since, self._candidate_count = None, 0
                elif new_frame:
                    self.last_front_ball = stamp
                return self._ball_out(reason='Nearby robot in path: stopped', blocked='robot in path')
            return self._ball_out(Motion(yaw=yaw), 'Robot in path: turn away or stop', 'robot in path')
        if front_restricted or rear_restricted:
            if self.cfg.get('ball_yaw_pulse_enabled', False):
                if ball is None:
                    self._confirmed = False
                    self._candidate_since, self._candidate_count = None, 0
                elif new_frame:
                    self.last_front_ball = stamp
            return self._ball_out(reason='Waiting for sustained fresh clear frames', blocked='hat clearance settling')
        if self.state == 'AVOID':
            if not (self.cfg.get('ball_yaw_pulse_enabled', False) and ball is not None and self._confirmed and self.last_front_ball is not None and now-self.last_front_ball <= self.cfg.get('ball_reacquire_s', .40)):
                self._confirmed = False
                self._candidate_since, self._candidate_count = None, 0
            self._state('SEARCH', now)

        if ball is None:
            if self.state == 'APPROACH_BALL' and self._confirmed:
                self._interrupted_approach = True
            self._align_since, self._align_frames = None, 0
            self._candidate_since, self._candidate_count = None, 0
            self._reset_range_confirmation()
            if self.last_front_ball is not None and now - self.last_front_ball < self.cfg.get('ball_reacquire_s', .40):
                self._state('REACQUIRE', now)
                return self._ball_out(reason='Ball temporarily missing: stopped for reacquisition', blocked='ball not visible')
            self._confirmed = False
            self._interrupted_approach = False
            rear_stamp = self._frame_stamp(rear, now, age_limit)
            if rear.ball is not None and rear_stamp is not None:
                if getattr(rear.ball, 'close_visible', False):
                    self._state('CLOSE_REAR_HOLD', now)
                    return self._ball_out(reason='Close red region behind robot: holding', blocked='rear clearance uncertain')
                self._state('TURN_FROM_REAR', now)
                direction = self._search.rear(rear.ball.x)
                return self._ball_out(Motion(yaw=direction * self.cfg['rear_turn_yaw']),
                                      'Turn toward rear ball', 'front ball not visible')
            self._state('SEARCH', now)
            return self._ball_out(Motion(yaw=self._search.direction * self.cfg['search_yaw']), 'Searching in persistent direction', 'ball not visible')

        if (self._confirmed and self.last_front_ball is not None and
                stamp - self.last_front_ball >= self.cfg.get('ball_reacquire_s', .40)):
            self._confirmed = False
            self._interrupted_approach = False
            self._candidate_since, self._candidate_count = None, 0
            self._align_since, self._align_frames = None, 0
            self._reset_range_confirmation()
        if new_frame:
            self.last_front_ball = stamp
        if not self._confirmed:
            self._state('CONFIRM_BALL', now)
            if new_frame:
                if self._candidate_since is None:
                    self._candidate_since = stamp
                self._candidate_count += 1
                if (self._candidate_count >= self.cfg.get('ball_confirm_frames', 3) and
                        stamp - self._candidate_since + 1e-9 >= self.cfg.get('ball_confirm_s', .15)):
                    self._confirmed = True
                    self._search.acquired()
                    self._state('CENTER_BALL', now)
            if not self._confirmed:
                return self._ball_out(reason='Stopped: confirming ball on fresh frames', blocked='confirming ball')
        elif (self.mode == 'ball' and self._interrupted_approach and new_frame and
              abs(ball.x) <= leave and distance is not None and range_consistent):
            self._interrupted_approach = False
            self._state('APPROACH_BALL', now)
        elif self.state in ('SEARCH', 'REACQUIRE', 'WAIT_FRAME', 'WAIT_ENABLE', 'TURN_FROM_REAR', 'AVOID', 'CLOSE_REAR_HOLD', 'CLOSE_BALL_HOLD'):
            self._interrupted_approach = False
            self._state('CENTER_BALL', now)

        error = float(ball.x)
        if self.state in ('HOLD', 'HOLD_CENTER') and abs(error) > leave:
            self._reset_range_confirmation()
            self._align_since, self._align_frames = None, 0
            self._state('CENTER_BALL', now)
            return self._ball_out(reason='Ball left alignment band: stopping to recenter', blocked='realigning')
        if self.state == 'HOLD_CENTER':
            return self._ball_out(reason='Ball centered: holding position', blocked='centering-only mode')
        if self.state == 'CENTER_BALL':
            if abs(error) <= enter:
                if new_frame:
                    self._align_since, self._align_frames = stamp, 1
                    self._state('SETTLE_BALL', now)
                return self._ball_out(reason='Ball centered: stopping to settle', blocked='alignment settling')
            if self.cfg.get('ball_yaw_pulse_enabled', False):
                return self._pulse_yaw(error, stamp, new_frame, now)
            if not new_frame:
                return self._ball_out(self._last_motion, 'Centering ball; waiting for next camera frame', 'centering ball')
            yaw = clamp(self._pid('yaw', error, stamp), -self.cfg['yaw_limit'], self.cfg['yaw_limit'])
            return self._ball_out(Motion(yaw=yaw), 'Center ball using yaw only', 'centering ball')
        if self.state == 'SETTLE_BALL':
            if abs(error) > leave:
                self._align_since, self._align_frames = None, 0
                self._state('CENTER_BALL', now)
                return self._ball_out(reason='Alignment changed while settling: recenter', blocked='realigning')
            if new_frame:
                self._align_frames += 1
            if (not new_frame or self._align_since is None or self._align_frames < 2 or
                    stamp - self._align_since + 1e-9 < self.cfg.get('ball_settle_s', .15)):
                return self._ball_out(reason='Stopped: confirming settled alignment', blocked='alignment settling')
            if self.mode == 'center':
                self._state('HOLD_CENTER', now)
                return self._ball_out(reason='Ball centered: holding position', blocked='centering-only mode')
            self._state('APPROACH_BALL', now)

        if self.mode == 'center':
            self._state('CENTER_BALL', now)
            return self._ball_out(reason='Centering-only mode: translation disabled', blocked='centering-only mode')
        if abs(error) > leave:
            self._align_since, self._align_frames = None, 0
            self._reset_range_confirmation()
            self._state('CENTER_BALL', now)
            return self._ball_out(reason='Ball left approach band: stopping to recenter', blocked='realigning')
        if distance is None:
            self._reset_range_confirmation()
            if visual_approach(sensor, front, now,
                    max_age=self.cfg.get('ball_range_max_age_s', .25),
                    gate=min(leave, .15),
                    near_cm=self.cfg.get('recovery_forward_cutoff_cm', 9.),
                    memory_s=self.cfg.get('recent_low_hold_s', .60)):
                self._range_pause_started = None
                self._range_resume_approach = False
                self._state('APPROACH_BALL', now)
                self.debug['range_source'] = 'camera-guided approach; no measured distance'
                return self._ball_out(Motion(forward=self.cfg['approach_limit']),
                                      'Approach complete small ball visually; ToF out of range')
            if self._range_pause_started is None:
                self._range_pause_started = now
                self._range_resume_approach = self.state == 'APPROACH_BALL'
            self._state('WAIT_RANGE', now)
            return self._ball_out(reason='Range unavailable: retaining ball alignment while rechecking',
                                  blocked='no measured range or distant-ball visual permission')

        # Stop early for estimated travel; actual clearance must be measured.
        target = self.cfg['ball_only_target_cm'] + self.cfg.get('stop_margin_cm', 0.0)
        self.debug['stop_threshold_cm'] = target + self.cfg.get('ball_distance_tolerance_cm', 3.0)
        self.debug['desired_clearance_cm'] = self.cfg['ball_only_target_cm']
        self.debug['stop_margin_cm'] = self.cfg.get('stop_margin_cm', 0.0)
        tolerance = self.cfg.get('ball_distance_tolerance_cm', self.cfg['shoot_distance_tolerance_cm'])
        release = target + self.cfg.get('ball_distance_release_cm', 8.0)
        lower = max(self.cfg.get('ball_emergency_stop_cm', 10.0),
                    target - self.cfg.get('ball_arrival_undershoot_cm', 10.0))
        if distance < lower or not range_consistent:
            self._reset_range_confirmation()
            self._state('RANGE_BLOCKED', now)
            return self._ball_out(reason='Unexpected close or changing ToF return: stopped',
                                  blocked='ToF return not stable at target stand-off')
        if distance <= target + tolerance:
            if abs(error) > enter:
                self._reset_range_confirmation()
                self._align_since, self._align_frames = None, 0
                self._state('CENTER_BALL', now)
                return self._ball_out(reason='Near return: center ball before checking stand-off', blocked='realigning')
            if self.state == 'HOLD':
                self._release_since, self._release_samples = None, 0
                return self._ball_out(reason='Holding measured stand-off; no shooting', blocked='target stand-off reached')
            if self.state != 'CONFIRM_RANGE':
                self._reset_range_confirmation()
                self._state('CONFIRM_RANGE', now)
            if new_frame:
                self._near_camera_frames += 1
            if new_range:
                if (self._near_min is not None and
                        max(self._near_max, distance) - min(self._near_min, distance) >
                        self.cfg.get('ball_distance_stable_span_cm', 6.0)):
                    self._reset_range_confirmation()
                if self._near_since is None:
                    self._near_since = range_stamp
                    self._near_min = self._near_max = distance
                else:
                    self._near_min = min(self._near_min, distance)
                    self._near_max = max(self._near_max, distance)
                self._near_samples += 1
            if (self._near_since is not None and new_range and
                    range_stamp - self._near_since + 1e-9 >= self.cfg.get('ball_distance_confirm_s', .25) and
                    self._near_samples >= self.cfg.get('ball_distance_samples', 3) and
                    self._near_camera_frames >= 2):
                self._state('HOLD', now)
                return self._ball_out(reason='Stable ToF stand-off reached; stopped, no shooting', blocked='target stand-off reached')
            return self._ball_out(reason='Stopped: confirming stand-off on fresh ToF samples', blocked='confirming target distance')
        if self.state in ('HOLD', 'CONFIRM_RANGE'):
            # Range noise cannot repeatedly restart 0.50-minimum forward power.
            if distance > release and new_range:
                if self._release_since is None:
                    self._release_since = range_stamp
                self._release_samples += 1
                if (self._release_samples >= 2 and
                        range_stamp - self._release_since + 1e-9 >= self.cfg.get('ball_settle_s', .15)):
                    self._reset_range_confirmation()
                    self._align_since, self._align_frames = None, 0
                    self._state('CENTER_BALL', now)
                    return self._ball_out(reason='Target moved farther away: recheck alignment', blocked='realigning')
            elif distance <= release:
                self._release_since, self._release_samples = None, 0
            return self._ball_out(reason='Holding position inside range hysteresis band', blocked='distance hysteresis')
        if self.state in ('WAIT_RANGE', 'RANGE_BLOCKED'):
            resume = (self.state == 'WAIT_RANGE' and self._range_resume_approach and
                      self._range_pause_started is not None and
                      0 <= now-self._range_pause_started <= self.cfg.get('ball_reacquire_s', .40))
            self._range_pause_started = None
            self._range_resume_approach = False
            if not resume:
                self._state('CENTER_BALL', now)
                return self._ball_out(reason='Range recovered: recheck alignment before approach', blocked='realigning')
        else:
            self._range_pause_started = None
            self._range_resume_approach = False
        self._state('APPROACH_BALL', now)
        if not new_frame:
            return self._ball_out(self._last_motion, 'Approaching ball; waiting for next camera frame')
        forward = clamp(self._pid('forward', (distance - target) / 100.0, stamp),
                        0.0, self.cfg['approach_limit'])
        # The floor is an intentional request while approaching, not an override
        # of a downstream safety cap. Without it tiny errors fall in deadzone.
        forward = min(self.cfg['approach_limit'], max(self.cfg.get('ball_forward_min', 0.0), forward))
        return self._ball_out(Motion(forward=forward), 'Ball approach using forward motion only')

    def on_kick_result(self, succeeded: bool, now):
        self.rearmed = False
        self.ball_absent_since = None
        self._state("HOLD" if succeeded else "FAULT", now)

    def on_kick_denied(self, now):
        self.rearmed = False
        self._state("HOLD", now)

    def step(self, front, rear, sensor, now, *, obstacle_context=None):
        if obstacle_context is not None:
            front, rear = obstacle_context.views_for(front, rear, now)
        if self.mode in ('ball', 'center'):
            return self._step_ball(front, rear, sensor, now, obstacle_context)
        if self.state == "FAULT":
            return self._out(reason="Kicker failed: manual inspection required")
        if self.state == "WAIT_KICK":
            return self._out(reason="Kicker operation in progress")

        if front.ball is None:
            if self.ball_absent_since is None:
                self.ball_absent_since = now
            elif self.state == "HOLD" and now - self.ball_absent_since >= 0.8:
                self.rearmed = True
                self._state("SEARCH", now)
        else:
            self.ball_absent_since = None
            self.last_front_ball = now

        corridor = self.cfg["robot_clearance_corridor_fraction"]
        pad = self.cfg["robot_exclusion_padding_fraction"]
        hazard_front = robot_in_path(front, corridor, pad)
        hazard_rear = robot_in_path(rear, corridor, pad)
        if hazard_front or hazard_rear:
            self._state("AVOID", now)
            # Slow turn AWAY from the hat bearing. Safety may forbid any turn.
            obstacle = (front.robots if hazard_front else rear.robots)
            r = max(obstacle, key=lambda d: d.area)
            yaw = self.cfg["avoid_yaw"] if r.x < 0 else -self.cfg["avoid_yaw"]
            if hazard_rear and not hazard_front:
                yaw = -yaw
            return self._out(Motion(yaw=yaw), "Robot in path: turn away or stop")
        if self.state == "AVOID":
            self._state("SEARCH", now)

        if self.state == "HOLD":
            return self._out(reason="At ball / shot completed; waiting for target to leave")

        if front.ball is None:
            if self.last_front_ball is not None and now-self.last_front_ball < self.cfg["ball_lost_timeout_s"]:
                return self._out(reason="Ball temporarily missing: motors stopped")
            if rear.ball is not None:
                self._state("TURN_FROM_REAR", now)
                # In unmirrored rear view, image-right is robot-left.
                direction = (-1 if rear.ball.x > 0.05 else 1)
                return self._out(Motion(yaw=direction*self.cfg["rear_turn_yaw"]), "Turn toward rear ball")
            self._state("SEARCH", now)
            return self._out(Motion(yaw=self.cfg["search_yaw"]), "Searching for ball")

        # Gameplay: select the intended ordered goal for the current team.
        goal_order = self.teams[sensor.team]["attack_goal_order"]
        target = front.goal_for(goal_order)
        if target is None:
            if self.state != "FIND_LINE":
                self._state("FIND_LINE", now)
            if now - self.state_since > self.cfg["goal_search_timeout_s"]:
                self._state("SEARCH", now)
                return self._out(reason="No correct goal in front: reset search")
            # Keep the ball centered while sliding slowly to seek a shared
            # ball+goal line; do not drive close enough to hit the ball.
            phase = int((now - self.state_since) / self.cfg["goal_search_switch_s"])
            side = 1 if phase % 2 == 0 else -1
            yaw = self.yaw_pid.update(front.ball.x, now)
            strafe = side * self.cfg["goal_search_strafe"]
            # Keep ball at cautious stand-off; never approach blindly.
            forward = 0.0
            if sensor.tof_cm is not None and sensor.tof_cm > self.cfg["target_standoff_cm"] + 8:
                forward = max(0.0, self.forward_pid.update(
                    (sensor.tof_cm-self.cfg["target_standoff_cm"])/100.0, now))
                forward = min(forward, 0.15)
            return self._out(Motion(forward, strafe, clamp(yaw,-.35,.35)),
                             "Seeking visible goal/ball shooting line")

        self._state("ALIGN_SHOT", now)
        ball_error = front.ball.x
        goal_error = target.x
        relative_error = ball_error - goal_error
        yaw = clamp(self.yaw_pid.update(goal_error, now), -self.cfg["yaw_limit"], self.cfg["yaw_limit"])
        strafe = clamp(self.strafe_pid.update(relative_error, now), -self.cfg["strafe_limit"], self.cfg["strafe_limit"])
        aligned = (abs(ball_error) <= self.cfg["ball_center_tolerance"] and
                   abs(goal_error) <= self.cfg["goal_center_tolerance"] and
                   abs(relative_error) <= self.cfg["ball_goal_tolerance"])
        d = sensor.tof_cm
        distance_ok = (d is not None and
                       abs(d-self.cfg["target_shoot_cm"]) <= self.cfg["shoot_distance_tolerance_cm"])
        if aligned and distance_ok:
            if self.ready_since is None:
                self.ready_since = now
            elif now - self.ready_since >= self.cfg["ready_hold_s"] and self.rearmed:
                self._state("WAIT_KICK", now)
                return self._out(reason="Shot aligned and stable", fire=True)
            return self._out(reason="Shot aligned: confirming stability")
        self.ready_since = None

        forward = 0.0
        if aligned and d is not None:
            distance_e = (d - self.cfg["target_shoot_cm"]) / 100.0
            if distance_e > self.cfg["shoot_distance_tolerance_cm"]/100.0:
                forward = max(0.0, self.forward_pid.update(distance_e, now))
            elif distance_e < -self.cfg["shoot_distance_tolerance_cm"]/100.0:
                forward = min(0.0, self.forward_pid.update(distance_e, now))
        return self._out(Motion(clamp(forward,-0.15,self.cfg["approach_limit"]),
                                strafe, yaw),
                         "Align goal with ball; final ToF-controlled approach")
