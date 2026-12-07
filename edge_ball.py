from dataclasses import dataclass
from control import Motion
from proximity import clearance, close_ball, fresh, invalid_return, number, required_views
from safety import robot_in_path

FL, FR, RL, RR = ('ir_front_left', 'ir_front_right',
                  'ir_rear_left', 'ir_rear_right')
KEYS = (FL, FR, RL, RR)


@dataclass(frozen=True)
class EdgeMove:
    state: str
    reason: str
    motion: Motion = Motion()


class EdgeBallRecovery:
    PUSH_S = .60                 # usable forward output before planned braking
    CLEAR_S = .30                # usable inward output after the IR clears
    STOP_HOLD_S = .12
    PREPARE_MAX_S = .80
    CONTACT_MEMORY_S = 2.0       # never refreshed by invalid range returns

    def __init__(self, cfg, *, game=False):
        self.cfg, self.game = cfg, game
        self.push_used = False
        self._output_at = None
        self._output_motion = Motion()
        self._output_generation = -1
        self._generation = 0
        self._relocate_next_at = 0.
        self.reset()

    def reset(self):
        # Camera/enable interruptions do not buy another push at the same
        # tape. A sustained clear interval is needed to release this lock.
        self.phase = None
        self.started = self.deadline = self._brake_deadline = self._attempt_deadline = None
        self.expected = Motion()
        self.side = -1 if self.cfg.get('search_direction', 1) < 0 else 1
        self._clear_since = None
        self._remembered = set()
        self._push_pattern = set()
        self._orbit_entry = False
        self._prefer_lateral = False
        self._relocate_pending = False
        self._relocate_deadline = None
        self._center_turn = 0.
        self._center_end = self._center_wall_end = None
        self._finish_reason = 'Recovery complete: reacquire the ball'
        self.reason = 'Recovery idle'
        self._usable_s = self._powered_s = 0.
        self._generation += 1
        self._stop_at = None
        self._stop_frames = {'front': (None, 0), 'rear': (None, 0)}
        self._forget_ball()

    @property
    def active(self):
        return self.phase is not None

    @property
    def relocation_pending(self):
        return self._relocate_pending

    @property
    def relocation_active(self):
        return self._relocate_deadline is not None

    @property
    def burst(self):
        return max(.1, self.cfg.get('relative_orbit_backoff_s' if self.game else 'ball_recovery_s', .60))

    @property
    def pause(self):
        return max(.12, self.cfg.get('relative_orbit_retry_pause_s' if self.game else 'ball_recovery_pause_s', .25))

    @property
    def speed(self):
        return self.cfg.get('edge_recovery_speed', .60)

    @property
    def push_speed(self):
        return self.cfg.get('push_forward', self.cfg.get('forward_limit', self.speed))

    @property
    def near(self):
        return self.cfg.get('relative_orbit_max_cm' if self.game else 'ball_recovery_distance_cm', 20.)

    @property
    def cutoff(self):
        return self.cfg.get('recovery_forward_cutoff_cm',
            self.cfg.get('push_contact_cm', 7.) + self.cfg.get('stop_margin_cm', 2.))

    @property
    def range_age(self):
        return self.cfg.get('relative_orbit_tof_max_age_s' if self.game else 'ball_range_max_age_s', .25)

    def _fresh(self, front, rear, now):
        return (fresh(front, now, self.cfg.get('relative_orbit_frame_max_age_s' if self.game
                                             else 'ball_max_frame_age_s', .4)) and
                (getattr(rear, 'camera_disabled', False) or
                 fresh(rear, now, self.cfg.get('relative_orbit_frame_max_age_s' if self.game
                                            else 'rear_max_frame_age_s', .4))))

    def _ball(self, front, gate=.15):
        return close_ball(front, gate, self.cfg.get('relative_min_ball_radius_px', 25.))

    def _range(self, sensor, now):
        d, stamp = clearance(sensor), getattr(sensor, 'tof_timestamp', None)
        latest = getattr(sensor, 'tof_latest_cm', None)
        if (d is None or not number(stamp) or not 0 <= now-stamp <= self.range_age or
                not number(latest) or latest <= 0 or abs(sensor.tof_cm-latest) > 12.):
            return None
        # Identity follows the freshest valid sample: a low median cannot
        # hide a newer ground/far return. Ordinary collision filtering still
        # uses the nearest reading independently in SafetyFilter.
        return latest

    def _forget_ball(self):
        self._near_pairs = 0
        self._near_front = self._near_raw = self._near_at = None
        self._contact_pairs = 0
        self._contact_at = None
        self._ball_x = None

    def _observe_ball(self, front, rear, sensor, now):
        if (not sensor.healthy or not sensor.run_enabled or not self._fresh(front, rear, now) or
                front.robots or rear.robots or not self._ball(front, .30)):
            self._forget_ball()
            return
        if self._ball_x is not None and abs(front.ball.x-self._ball_x) > .25:
            self._forget_ball()
        self._ball_x = front.ball.x
        d = self._range(sensor, now)
        minimum = self.cfg.get('min_valid_cm', self.cfg.get('ball_emergency_stop_cm', 4.))
        raw, raw_at = getattr(sensor, 'tof_raw_cm', None), getattr(sensor, 'tof_raw_timestamp', None)
        if (number(raw) and 0 < raw < minimum and number(raw_at) and
                0 <= now-raw_at <= self.range_age):
            if (self._contact_at is None or now-self._contact_at > self.CONTACT_MEMORY_S or
                    getattr(sensor, 'tof_status', '') != 'below_minimum'):
                self._forget_ball()
            return  # compression can retain, but never establish, contact
        if d is not None:
            if not minimum <= d <= self.near:
                self._forget_ball()  # a current floor/far return is not ball contact
                return
            front_at = front.frame_timestamp
            if (number(raw_at) and 0 <= now-raw_at <= self.range_age and
                    (self._near_front is None or front_at > self._near_front) and
                    (self._near_raw is None or raw_at > self._near_raw)):
                if self._near_at is not None and now-self._near_at > max(.60, 2*self.range_age):
                    self._near_pairs = self._contact_pairs = 0
                self._near_front, self._near_raw, self._near_at = front_at, raw_at, now
                self._near_pairs += 1
                contact_cm = min(self.near, max(self.cutoff,
                    self.cfg.get('shoot_tof_cm', self.cfg.get('ball_only_target_cm', 5.)) +
                    self.cfg.get('shoot_distance_tolerance_cm', 2.)))
                if d <= contact_cm and abs(front.ball.x) <= .20:
                    self._contact_pairs += 1
                    if self._contact_pairs >= 2:
                        self._contact_at = now
                else:
                    self._contact_pairs = 0
                    self._contact_at = None
            return
        memory = self.CONTACT_MEMORY_S if self.active else .60
        if (not self._contact_return(sensor, now) or self._contact_at is None or
                now-self._contact_at > memory):
            self._forget_ball()

    def _contact_return(self, sensor, now):
        if invalid_return(sensor, now, self.range_age):
            return True
        raw, stamp = getattr(sensor, 'tof_raw_cm', None), getattr(sensor, 'tof_raw_timestamp', None)
        minimum = self.cfg.get('min_valid_cm', self.cfg.get('ball_emergency_stop_cm', 4.))
        return (getattr(sensor, 'tof_status', '') == 'below_minimum' and
                number(raw) and 0 < raw < minimum and number(stamp) and
                0 <= now-stamp <= self.range_age)

    def _push_inputs(self, front, rear, sensor, now):
        if (not sensor.healthy or not sensor.run_enabled or not self._fresh(front, rear, now) or
                front.robots or rear.robots or not self._ball(front) or self._near_pairs < 2):
            return False
        minimum = self.cfg.get('min_valid_cm', self.cfg.get('ball_emergency_stop_cm', 4.))
        raw, stamp = getattr(sensor, 'tof_raw_cm', None), getattr(sensor, 'tof_raw_timestamp', None)
        confirmed = self._contact_at is not None and 0 <= now-self._contact_at <= self.CONTACT_MEMORY_S
        if number(raw) and 0 < raw < minimum and number(stamp) and 0 <= now-stamp <= self.range_age:
            return confirmed and self._contact_return(sensor, now)
        d = self._range(sensor, now)
        if d is not None:
            hard = self.cfg.get('relative_orbit_hard_min_cm', self.cfg.get('ball_emergency_stop_cm', 4.))
            return minimum <= d <= self.near and (d > hard or confirmed)
        # A fresh invalid sample can continue established close contact, but
        # cannot create contact or renew this fixed evidence lifetime.
        return confirmed and self._contact_return(sensor, now)

    @staticmethod
    def _active(sensor):
        return {k for k in KEYS if sensor.boundaries.get(k)}

    @staticmethod
    def _pair(active):
        return active in ({FL, RL}, {FR, RR}, {RL, RR})

    def _pattern_valid(self, active):
        if not self._push_pattern:
            return not active  # relocation after inward clearance
        if active - self._push_pattern:
            return False
        if self._push_pattern == {FL, RL}:
            return not active or RL in active  # a front-only corner is uncertain
        if self._push_pattern == {FR, RR}:
            return not active or RR in active
        return self._push_pattern == {RL, RR}

    def _allowance(self, speed):
        if not self.cfg.get('recovery_forward_ramp_enabled', True):
            return self.cfg.get('recovery_reversal_pause_s', .15)
        return (speed/max(.01, self.cfg.get('recovery_forward_accel_per_s', 2.)) +
                speed/max(.01, self.cfg.get('recovery_forward_decel_per_s', 3.)) +
                self.cfg.get('recovery_reversal_pause_s', .15))

    def _threshold(self, motion):
        key = 'recovery_reverse_start_min' if motion.forward < 0 else 'recovery_forward_start_min'
        return min(abs(motion.forward), self.cfg.get(key, .50))

    def _account(self, now):
        if self._output_at is None or not number(now) or now < self._output_at:
            return
        dt = now-self._output_at
        self._output_at = now
        if self._output_generation != self._generation or not self.active:
            return
        applied = self._output_motion
        if applied != Motion():
            self._powered_s += dt
        if (self.expected.forward and applied.forward*self.expected.forward > 0 and
                abs(applied.forward)+1e-9 >= self._threshold(self.expected) and
                not applied.strafe and not applied.yaw):
            self._usable_s += dt
        elif (self.expected.strafe and applied.strafe*self.expected.strafe > 0 and
                not applied.forward and not applied.yaw):
            self._usable_s += dt
        elif (self.phase == 'center' and self.expected.yaw and
                applied.yaw*self.expected.yaw > 0 and not applied.forward and not applied.strafe):
            self._usable_s += dt

    def on_motion_applied(self, requested, applied, now):
        self._account(now)
        self._output_at, self._output_motion = now, applied
        self._output_generation = self._generation
        if self.phase in ('prepare', 'settle', 'pause', 'center', 'near_wait'):
            if applied == Motion():
                if self._stop_at is None:
                    self._stop_at = now
            else:
                self._stop_at = None
                self._stop_frames = {'front': (None, 0), 'rear': (None, 0)}

    def _stopped_frames(self, front, rear, now):
        if self._stop_at is None or now-self._stop_at < self.STOP_HOLD_S:
            return False
        for name, observation in required_views(front, rear).items():
            stamp = observation.frame_timestamp
            previous, count = self._stop_frames[name]
            if number(stamp) and stamp > self._stop_at and (previous is None or stamp > previous):
                self._stop_frames[name] = stamp, count+1
        return all(self._stop_frames[name][1] >= 2 for name in required_views(front, rear))

    def _begin(self, phase, now, duration):
        self.phase, self.started, self.deadline = phase, now, now+duration
        self._brake_deadline = None
        self._usable_s = self._powered_s = 0.
        self._generation += 1
        self._stop_at = None
        self._stop_frames = {'front': (None, 0), 'rear': (None, 0)}

    def _out(self, reason, motion=Motion()):
        self.expected = motion
        self.reason = reason
        state = ('RECOVERY_PUSH' if self.phase == 'push' else
                 'RECOVERY_CENTER' if self.phase == 'center' else
                 'RECOVERY_APPROACH' if self.phase == 'approach' else
                 'RECOVERY_ESCAPE' if self.phase in ('escape', 'clear') else 'RECOVERY_WAIT')
        return EdgeMove(state, reason, motion)

    def _finish(self):
        self.phase = None
        self.expected = Motion()
        self._remembered = set()
        self._orbit_entry = False
        self._relocate_pending = False
        self._relocate_deadline = None
        self._forget_ball()
        return EdgeMove('RECOVERY_DONE', self._finish_reason)

    def _rear_clear(self, rear):
        return (not robot_in_path(rear, self.cfg['robot_clearance_corridor_fraction'],
                                  self.cfg['robot_exclusion_padding_fraction']) and
                not (rear.ball and getattr(rear.ball, 'close_visible', False)))

    @staticmethod
    def _side_clear(side, front, rear):
        return not (any(r.x*side >= 0 for r in front.robots) or
                    any(r.x*side <= 0 for r in rear.robots))

    def _escape_motion(self, active, front, rear, sensor, now):
        left, right = bool(active & {FL, RL}), bool(active & {FR, RR})
        at_front, at_rear = bool(active & {FL, FR}), bool(active & {RL, RR})
        lateral = (Motion(strafe=self.speed if left else -self.speed)
                   if left != right and self._side_clear(1 if left else -1, front, rear) else Motion())
        forward = Motion()
        if at_front and not at_rear and self._rear_clear(rear):
            forward = Motion(forward=-self.speed)
        elif at_rear and not at_front:
            d = self._range(sensor, now)
            if (d is not None and d > self.cutoff and
                    not robot_in_path(front, self.cfg['robot_clearance_corridor_fraction'],
                                      self.cfg['robot_exclusion_padding_fraction'])):
                forward = Motion(forward=self.speed)
        # Releasing one corner can make a second axis legal. Keep the
        # already committed axis while it remains safe, so a relaxed IR
        # pattern cannot abruptly turn a ramped reverse into direct strafe.
        # A stopped reassessment leaves expected zero and may choose anew.
        for candidate in (forward, lateral):
            if ((candidate.forward and candidate.forward*self.expected.forward > 0) or
                    (candidate.strafe and candidate.strafe*self.expected.strafe > 0)):
                return candidate
        preferred, alternate = (lateral, forward) if self._prefer_lateral else (forward, lateral)
        return preferred if preferred != Motion() else alternate

    def _begin_escape(self, now, active, *, new_attempt=False):
        if active:
            self._remembered = set(active)
        if new_attempt or self._attempt_deadline is None:
            self._attempt_deadline = now+2*self.burst+self._allowance(self.speed)
        self._begin('escape', now, max(0., self._attempt_deadline-now))

    def _prepare_push(self, now, active):
        self.push_used = True
        self._relocate_pending = False
        self._push_pattern = set(active)
        if active == {FL, RL}:
            self.side = 1
        elif active == {FR, RR}:
            self.side = -1
        duration = self.PREPARE_MAX_S
        if self._relocate_deadline is not None:
            duration = min(duration, max(0., self._relocate_deadline-now))
        self._begin('prepare', now, duration)
        return self._out('Recovery: stop and confirm the near ball before pushing')

    @property
    def approach_budget(self):
        return max(.05, self.cfg.get('edge_relocate_approach_s', .60))

    def _relocation_inputs(self, front, rear, sensor, now, *, centered=False):
        return bool(sensor.healthy and sensor.run_enabled and self._fresh(front, rear, now) and
                    not self._active(sensor) and not front.robots and not rear.robots and
                    self._ball(front, .15 if centered else .95))

    def _approach_inputs(self, front, rear, sensor, now):
        # This permits ordinary movement toward a visible ball. It does not
        # certify that a distant ToF return measures that ball, nor bypass a
        # measured obstacle or a missing/too-near reading.
        d = self._range(sensor, now)
        return bool(self._relocation_inputs(front, rear, sensor, now, centered=True) and
                    d is not None and d > self.cutoff)

    def _near_candidate(self, sensor, now):
        d = self._range(sensor, now)
        minimum = self.cfg.get('min_valid_cm', self.cfg.get('ball_emergency_stop_cm', 4.))
        return d is not None and minimum <= d <= self.near

    def _wait_near(self, now):
        self._begin('near_wait', now, min(self.PREPARE_MAX_S,
                                         max(0., self._relocate_deadline-now)))
        return self._out('Recovery: stop and confirm the new near reading on fresh views')

    def _begin_relocation(self, now):
        self._relocate_pending = False
        self._relocate_next_at = now+max(.6, self.cfg.get('edge_relocate_cooldown_s', 6.))
        self._relocate_deadline = now+max(.5, self.cfg.get('edge_relocate_max_s', 6.))
        self._center_turn = 0.
        self._begin('center', now, self._relocate_deadline-now)
        return self._out('Edge cleared: center the ball for one bounded relocation attempt')

    def _end_relocation(self, now, active, reason):
        self._relocate_pending = False
        self._relocate_deadline = None
        self._center_turn = 0.
        self._finish_reason = reason
        self._relocate_next_at = max(self._relocate_next_at,
            now+max(.6, self.cfg.get('edge_relocate_cooldown_s', 6.)))
        if active:
            self._begin_escape(now, active, new_attempt=True)
            return self._out(reason+'; clear inward before reassessing')
        self._begin('settle', now, self.pause)
        return self._out(reason+'; stop and reassess')

    def _relocate(self, front, rear, sensor, now, allow_push):
        active = self._active(sensor)
        if not allow_push or not self._relocation_inputs(front, rear, sensor, now):
            return self._end_relocation(now, active,
                'Ball relocation interrupted: boundary or live ball evidence changed')
        if self._relocate_deadline is None or now >= self._relocate_deadline:
            return self._end_relocation(now, active, 'Ball relocation time limit reached')
        if self.phase == 'near_wait':
            if (not self._relocation_inputs(front, rear, sensor, now, centered=True) or
                    now >= self.deadline):
                return self._end_relocation(now, active,
                    'Ball relocation stopped: near-ball confirmation unavailable')
            if self._push_inputs(front, rear, sensor, now) and self._stopped_frames(front, rear, now):
                return self._prepare_push(now, active)
            return self._out('Recovery: waiting for two centered near-ball observations')
        if self.phase == 'center':
            if self._center_turn:
                if (self._usable_s < self._center_end and now < self._center_wall_end and
                        abs(front.ball.x) > .12 and front.ball.x*self._center_turn > 0):
                    return self._out('Recovery: short turn toward the live ball',
                                     Motion(yaw=self._center_turn))
                self._center_turn = 0.
                return self._out('Recovery: turn complete; wait for stopped camera views')
            if not self._stopped_frames(front, rear, now):
                return self._out('Recovery: confirming ball after the actual stop')
            if abs(front.ball.x) > .15:
                yaw = self.cfg.get('edge_relocate_yaw', .50)
                self._center_turn = yaw if front.ball.x > 0 else -yaw
                pulse = max(.03, min(self.cfg.get('edge_relocate_yaw_pulse_s', .08),
                                    .12*abs(front.ball.x)))
                self._center_end = self._usable_s+pulse
                self._center_wall_end = min(self._relocate_deadline, now+pulse+.25)
                return self._out('Recovery: short turn toward the live ball',
                                 Motion(yaw=self._center_turn))
            if self._push_inputs(front, rear, sensor, now):
                return self._prepare_push(now, active)
            if self._near_candidate(sensor, now):
                return self._wait_near(now)
            if not self._approach_inputs(front, rear, sensor, now):
                return self._end_relocation(now, active,
                    'Ball relocation held: centered ball needs fresh measurable clearance')
            duration = min(self.approach_budget+self._allowance(self.push_speed),
                           self._relocate_deadline-now)
            self._begin('approach', now, duration)
            return self._out('Recovery: approach centered ball; near contact is not yet confirmed',
                             Motion(forward=self.push_speed))
        if self._push_inputs(front, rear, sensor, now):
            # Planned longitudinal braking finishes before preparation gets
            # its fresh stopped views; no new forward pulse is started yet.
            self._brake(now)
            if now < self.forward_deadline(now) and self._output_motion.forward:
                return self._out('Recovery: braking before confirmed ball push',
                                 Motion(forward=self.push_speed))
            return self._prepare_push(now, active)
        if self._near_candidate(sensor, now):
            self._brake(now)
            if (self._approach_inputs(front, rear, sensor, now) and
                    now < self.forward_deadline(now) and self._output_motion.forward):
                return self._out('Recovery: braking to confirm the new near reading',
                                 Motion(forward=self.push_speed))
            return self._wait_near(now)
        if not self._approach_inputs(front, rear, sensor, now):
            return self._end_relocation(now, active,
                'Ball relocation stopped: alignment or measured clearance changed')
        if self._usable_s >= self.approach_budget:
            self._brake(now)
        if now >= self.forward_deadline(now):
            return self._end_relocation(now, active,
                'Ball relocation approach ended without confirmed near contact')
        return self._out('Recovery: bounded approach to the centered ball',
                         Motion(forward=self.push_speed))

    def _brake(self, now):
        if self._brake_deadline is None:
            # This deadline may shorten the phase's original cap once. It
            # never moves later on subsequent control or output checks.
            remaining = (abs(self._output_motion.forward) /
                         max(.01, self.cfg.get('recovery_forward_decel_per_s', 3.))
                         if self.cfg.get('recovery_forward_ramp_enabled', True) else 0.)
            self._brake_deadline = min(self.deadline, now+remaining)

    def forward_deadline(self, now=None):
        if self.phase not in ('push', 'escape', 'clear', 'approach') or not self.expected.forward:
            return None
        if number(now):
            self._account(now)
            limit = (self.PUSH_S if self.phase == 'push' else self.CLEAR_S if self.phase == 'clear'
                     else self.approach_budget if self.phase == 'approach' else None)
            if limit is not None and self._usable_s >= limit:
                self._brake(now)
        return min(self.deadline, self._brake_deadline) if self._brake_deadline is not None else self.deadline

    def push_allowed(self, front, rear, sensor, now, motion=None):
        # Account the previous applied command through this exact output
        # check, including a delayed loop. Repeated checks charge no extra
        # time and can only shorten the original deadline.
        self._account(now)
        if self.phase == 'push' and self._usable_s >= self.PUSH_S:
            self._brake(now)
        motion = self.expected if motion is None else motion
        deadline = self.forward_deadline(now)
        return bool(self.phase == 'push' and self.push_used and number(now) and
                    deadline is not None and self.started <= now < deadline and
                    self._pattern_valid(self._active(sensor)) and
                    number(motion.forward) and 0 < motion.forward <= self.push_speed+1e-9 and
                    not motion.strafe and not motion.yaw and self._push_inputs(front, rear, sensor, now))

    def step(self, front, rear, sensor, now, *, allow_push=False, orbiting=False, scoring=False):
        self._account(now)
        active = self._active(sensor)
        healthy = sensor.healthy and sensor.run_enabled and self._fresh(front, rear, now)
        self._observe_ball(front, rear, sensor, now)
        if active:
            self._clear_since = None
        elif self._clear_since is None:
            self._clear_since = now
        if not self.active and not active:
            if healthy and now-self._clear_since >= max(.60, self.burst):
                self.push_used = False
            return None
        if not self.active:
            self._orbit_entry = bool(orbiting or scoring)
            self._prefer_lateral = bool(orbiting)
            self._finish_reason = 'Recovery complete: reacquire the ball'
            self._relocate_pending = bool(
                allow_push and self.game and (orbiting or scoring) and not self.push_used and
                self.cfg.get('edge_relocate_enabled', True) and now >= self._relocate_next_at and
                self._fresh(front, rear, now) and self._ball(front, .95))
            left, right = bool(active & {FL, RL}), bool(active & {FR, RR})
            if left != right:
                self.side = 1 if left else -1
            self._begin_escape(now, active, new_attempt=True)
        if not healthy:
            # Keep the attempt/lock and its deadlines; unavailable inputs
            # cannot reset the budget and immediately try another push.
            return self._out('Recovery held: fresh enabled inputs required')

        if self.phase in ('center', 'approach', 'near_wait'):
            return self._relocate(front, rear, sensor, now, allow_push)

        if self.phase in ('escape', 'prepare') and active:
            self._remembered = set(active)
        can_prepare = (allow_push and self.game and self._orbit_entry and not self.push_used and
                       self._pair(active) and self._push_inputs(front, rear, sensor, now))
        if self.phase == 'escape' and can_prepare and not self._output_motion.forward:
            # Orbit S/Y can stop directly. An ongoing F/B escape finishes its
            # planned brake first; do not insert an abrupt longitudinal stop
            # merely because a favorable pair appeared during that escape.
            return self._prepare_push(now, active)
        if self.phase == 'prepare':
            if (not allow_push or active != self._push_pattern or
                    not self._push_inputs(front, rear, sensor, now) or now >= self.deadline):
                if self._relocate_deadline is not None:
                    return self._end_relocation(now, active,
                        'Ball relocation push preparation lost its current evidence')
                self._begin_escape(now, active)
            elif self._stopped_frames(front, rear, now):
                duration = self.PUSH_S+self._allowance(self.push_speed)
                if self._relocate_deadline is not None:
                    duration = min(duration, max(0., self._relocate_deadline-now))
                self._begin('push', now, duration)
                return self._out('Recovery: confirmed near ball; short straight push to free it',
                                 Motion(forward=self.push_speed))
            else:
                return self._out('Recovery: waiting for two fresh views after the actual stop')
        if self.phase == 'push':
            if not allow_push or not self.push_allowed(front, rear, sensor, now,
                                                       Motion(forward=self.push_speed)):
                self._relocate_deadline = None
                self._relocate_pending = False
                self._relocate_next_at = max(self._relocate_next_at,
                    now+max(.6, self.cfg.get('edge_relocate_cooldown_s', 6.)))
                self._finish_reason = 'Ball recovery push ended: clear inward and reacquire'
                self._begin_escape(now, active, new_attempt=True)
            else:
                if self._usable_s >= self.PUSH_S:
                    self._brake(now)
                if now >= self.forward_deadline(now):
                    self._relocate_deadline = None
                    self._relocate_pending = False
                    self._relocate_next_at = max(self._relocate_next_at,
                        now+max(.6, self.cfg.get('edge_relocate_cooldown_s', 6.)))
                    self._finish_reason = 'Ball recovery push complete: reacquire the ball'
                    self._begin_escape(now, active, new_attempt=True)
                else:
                    return self._out('Recovery: bounded straight ball push', Motion(forward=self.push_speed))
        if self.phase == 'escape':
            if now >= self.deadline:
                self._begin('pause', now, self.pause)
                return self._out('Recovery attempt ended: stop and reassess the live IR pattern')
            if not active:
                motion = self._escape_motion(self._remembered, front, rear, sensor, now)
                duration = self.CLEAR_S + (self._allowance(self.speed) if motion.forward else
                    self.cfg.get('recovery_reversal_pause_s', .15))
                self._begin('clear', now, min(duration, max(0., self._attempt_deadline-now)))
                return self._out('IR cleared: gain a little inward room', motion)
            motion = self._escape_motion(active, front, rear, sensor, now)
            return self._out('Recovery: move inward on a permitted axis' if motion != Motion()
                             else 'Recovery: no clear inward direction; hold and reassess', motion)
        if self.phase == 'clear':
            if active:
                self._begin_escape(now, active)
                return self._out('Boundary returned: use its current inward direction',
                                 self._escape_motion(active, front, rear, sensor, now))
            if self._usable_s >= self.CLEAR_S:
                if self.expected.forward:
                    self._brake(now)
                else:
                    self._begin('settle', now, self.pause)
                    return self._out('Recovery: stopped, confirming clear IR')
            end = self.forward_deadline(now) if self.expected.forward else self.deadline
            if end is None or now >= end:
                self._begin('settle', now, self.pause)
                return self._out('Recovery: stopped, confirming clear IR')
            return self._out('Recovery: finish the bounded inward clearance',
                             self._escape_motion(self._remembered, front, rear, sensor, now))
        if self.phase in ('settle', 'pause'):
            stopped = self._stopped_frames(front, rear, now)
            if now < self.deadline or not stopped:
                return self._out('Recovery: stopped and reassessing')
            if not active:
                if (self._relocate_pending and allow_push and
                        self._relocation_inputs(front, rear, sensor, now)):
                    return self._begin_relocation(now)
                if self._relocate_pending:
                    self._finish_reason = 'Edge cleared; ball relocation needs a live close ball'
                return self._finish()
            if can_prepare and not self._output_motion.forward:
                return self._prepare_push(now, active)
            self._prefer_lateral = not self._prefer_lateral
            self._begin_escape(now, active, new_attempt=True)
            return self._out('Recovery: retry from the current IR pattern',
                             self._escape_motion(active, front, rear, sensor, now))
        return self._out('Recovery: waiting for clear inputs')

    def motion_allowed(self, state, motion, front, rear, sensor, now):
        if motion == Motion():
            return True
        if (not self.active or not sensor.healthy or not sensor.run_enabled or
                not self._fresh(front, rear, now) or not number(now)):
            return False
        if self.phase == 'push':
            return state == 'RECOVERY_PUSH' and self.push_allowed(front, rear, sensor, now, motion)
        if self.phase == 'center':
            self._account(now)
            return bool(state == 'RECOVERY_CENTER' and self._center_turn and
                        self._relocate_deadline is not None and now < self._relocate_deadline and
                        now < self._center_wall_end and self._usable_s < self._center_end and
                        self._relocation_inputs(front, rear, sensor, now) and
                        abs(front.ball.x) > .12 and front.ball.x*self._center_turn > 0 and
                        not motion.forward and not motion.strafe and
                        0 < motion.yaw*self._center_turn and
                        abs(motion.yaw) <= abs(self._center_turn)+1e-9)
        if self.phase == 'approach':
            deadline = self.forward_deadline(now)
            return bool(state == 'RECOVERY_APPROACH' and deadline is not None and now < deadline and
                        self._relocate_deadline is not None and now < self._relocate_deadline and
                        self._approach_inputs(front, rear, sensor, now) and
                        0 < motion.forward <= self.push_speed+1e-9 and
                        not motion.strafe and not motion.yaw)
        self.forward_deadline(now)  # charge pending forward clearance before the final guard
        if (self.phase not in ('escape', 'clear') or state != 'RECOVERY_ESCAPE' or
                now >= self.deadline or motion.yaw):
            return False
        if self._brake_deadline is not None and now >= self._brake_deadline:
            return False
        if any(getattr(motion, a) and (getattr(motion, a)*getattr(self.expected, a) <= 0 or
                   abs(getattr(motion, a)) > abs(getattr(self.expected, a))+1e-9)
               for a in ('forward', 'strafe', 'yaw')):
            return False
        active = self._active(sensor)
        # Re-evaluate the exact axis against new GPIO/obstacle evidence; a
        # motor compensation fallback must never invent a different escape.
        if not active:
            active = self._remembered
        permitted = self._escape_motion(active, front, rear, sensor, now)
        return all(not getattr(motion, a) or getattr(motion, a)*getattr(permitted, a) > 0
                   for a in ('forward', 'strafe', 'yaw'))
