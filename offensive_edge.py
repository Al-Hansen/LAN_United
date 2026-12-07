from dataclasses import dataclass
import logging
import math

from ball_contact import _sample, contact_entry_limit, _clear_corridor
from control import Motion
from edge_ball import EdgeBallRecovery, EdgeMove, FL, FR, RL, RR
from field import world_to_body, normalize
from proximity import clearance, close_ball, fresh, number

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttackDirection:
    forward: float
    right: float
    stamp: float
    source: str
    # Only calibrated field evidence can disambiguate a lone front corner.
    parallel: int = 0
    staging: tuple | None = None
    goal_entry: bool = False
    ball_xy: tuple | None = None
    progress_axis: tuple | None = None


def attack_direction(world, field, teams, sensor, front, rear, now, cfg, *, after=-float('inf')):
    """Prefer field axis, then local goal identity. No assumed global pose.

    Near the attacking end outside the goal mouth, aim across toward the
    opening rather than straight into the end rail. A raw camera goal gives
    only an approximate bearing; it cannot prove a corner is parallel.
    """
    age = cfg.get('search_frame_max_age_s', .4)
    team = teams[sensor.team]
    attack = tuple(team['attack_goal_order'])
    defend = attack[::-1]
    sign = 1 if team['attack_goal'] == 'north' else -1
    pose = world.trusted_pose(now)
    if (pose is not None and all(number(v) for v in (pose.x, pose.y, pose.yaw_deg, pose.timestamp))
            and after < pose.timestamp and 0 <= now-pose.timestamp <= age):
        hx, hy = field.half_width, field.half_length
        mouth = max(.10, field.cfg['goal_width_m']/2-field.cfg['robot_radius_m']-.04)
        near_attack = hy-sign*pose.y < .65
        ball = world.active_ball(now)
        ball_xy = None
        if (ball is not None and number(ball.timestamp) and after < ball.timestamp and
                0 <= now-ball.timestamp <= age and all(number(v) for v in (ball.x, ball.y))):
            ball_xy = (ball.x, ball.y)
        lateral = ball_xy[0] if ball_xy is not None else pose.x
        # If close to the attacking end and outside the opening, move
        # laterally toward the opening, not farther into the solid PVC.
        dx, dy = (-lateral, -sign*.15) if near_attack and abs(lateral) > mouth else (0., float(sign))
        dx, dy = normalize(dx, dy)
        f, r = world_to_body(dx, dy, pose.yaw_deg)
        heading_x = math.sin(math.radians(pose.yaw_deg))
        # Must be near a side, clear of the end/corner, and not pointing
        # appreciably outward. This does not claim metric stopping distance.
        parallel = 0
        if (hx-abs(pose.x) < .45 and hy-abs(pose.y) > .55 and
                heading_x*math.copysign(1., pose.x) <= .12 and f >= .70):
            _, wall_side = world_to_body(math.copysign(1., pose.x), 0., pose.yaw_deg)
            parallel = 1 if wall_side > 0 else -1
        staging = None
        if ball_xy is not None:
            back = field.cfg['robot_radius_m'] + field.cfg['ball_diameter_m']/2 + .12
            sx, sy = ball_xy[0]-dx*back, ball_xy[1]-dy*back
            if field.contains_robot_center(sx, sy, margin=field.cfg['robot_radius_m']):
                staging = world_to_body(sx-pose.x, sy-pose.y, pose.yaw_deg)
        # This is the only front-pair exception. It requires a recent trusted
        # pose with the whole projected chassis path inside the attacking
        # opening. It does not allow entering a defending goal or a solid rail.
        hyaw = math.cos(math.radians(pose.yaw_deg))
        distance_to_end = hy-sign*pose.y
        goal_entry = False
        if -.05 <= distance_to_end <= .50 and sign*hyaw >= .85:
            intercept = pose.x+(sign*hy-pose.y)*heading_x/hyaw
            goal_entry = abs(pose.x) <= mouth and abs(intercept) <= mouth and abs(lateral) <= mouth
        return AttackDirection(f, r, pose.timestamp, 'field axis/opening', parallel, staging,
                               goal_entry, ball_xy, (dx,dy))
    front_direction = None
    if fresh(front, now, age) and front.frame_timestamp > after:
        own = front.goal_for(defend)
        if own is not None and number(own.x):
            return AttackDirection(-1., -own.x, front.frame_timestamp, 'front defending goal')
        goal = front.goal_for(attack)
        if goal is not None and number(goal.x):
            front_direction = AttackDirection(1.-min(1., abs(goal.x)), goal.x, front.frame_timestamp, 'front attacking goal')
            if front_direction.forward >= .45:
                return front_direction
    if fresh(rear, now, age) and rear.frame_timestamp > after:
        goal = rear.goal_for(defend)
        if goal is not None and number(goal.x):
            # Rear image right is body left; away from that point is right.
            rear_direction = AttackDirection(1.-min(1., abs(goal.x)), goal.x, rear.frame_timestamp, 'rear defending goal')
            if front_direction is None or rear_direction.forward > front_direction.forward:
                return rear_direction
    if front_direction is not None:
        return front_direction
    # Calibrated partial/rear goal can supply a live navigation reference.
    aim = world.scoring_aim(sensor.team, front, rear, sensor, now, cfg, teams)
    if (aim is not None and aim.navigation_allowed and aim.valid_for(front, rear, now, attack)
            and number(aim.x) and number(aim.evidence_timestamp) and aim.evidence_timestamp > after):
        return AttackDirection(1.-min(1., abs(aim.x)), aim.x, aim.evidence_timestamp, 'live goal geometry')
    # An opposite visible goal is evidence against a forward clearance.
    if fresh(rear, now, age) and rear.frame_timestamp > after and rear.goal_for(attack) is not None:
        g = rear.goal_for(attack)
        return AttackDirection(-1., -g.x, rear.frame_timestamp, 'rear attacking goal')
    return None


class OffensiveEdgeRecovery(EdgeBallRecovery):
    """One encounter owns the ball until a useful push or bounded failure.

    Uses ordinary IR-safe repositioning, plus a scoped straight ball advance
    along a side pair or away from a rear edge. No blanket IR disable. Failed
    actions are remembered for the encounter. A persistent impossible pattern
    waits for a changed observation rather than cycling escape forever.
    """
    MAX_REPOSITIONS = 5
    # A single corner leaves two possible escape axes. Tactical moves made
    # with clear IR must not consume their independent retry budget.
    MAX_SINGLE_ESCAPES = 4
    MAX_ADVANCES = 2
    MAX_EPISODE_S = 10.
    PUSH_POWER_S = 1.65
    REPOSITION_POWER_S = .32
    HEADING_MEMORY_S = 1.2
    BALL_GATE = .35
    corridor_only_hats = True

    def reset(self):
        super().reset()
        self.entry_at = None
        self.entry_motion = Motion()
        self.entry_pattern = set()
        self.last_pattern = set()
        self.tried = set()
        self._single_tried = {}
        self._single_stalled = {}
        self._single_escapes = 0
        self._last_nonempty_pattern = set()
        self.repositions = self.advances = 0
        self._heading = None
        self._heading_invalidated_at = -float('inf')
        self._permission = None
        self._stall = False
        self._contact = False
        self._near_pair = None
        self._near_count = 0
        self._near_at = None
        self._track = None
        self._contact_power = 0.
        self._last_account = None
        self._last_action = Motion()
        self._blocked_signature = None
        self._blocked_since = None
        self._last_reason = ''
        self._step_pattern = set()
        self._changed_since = None
        self._change_stamp = None
        self._side_pair_at = None
        self._side_pair = set()
        self._single_probe_used = False
        self._single_probe_until = None
        self._goal_probe_used = False
        self._goal_probe_until = None
        self._advance_retry_after = -1
        self._advance_pattern = set()
        self._advance_has_contact = False
        self._ever_contact_power = False
        self._moving_with_contact = False
        self._ball_anchor = None
        self._ball_progress = 0.
        self._failed_orbits = set()
        self._previous_failed_moves = set()
        self._clear_attempt_used = False
        self._memory_clear_since = None
        self._relocate_pending = False
        self._relocate_deadline = None

    @property
    def wants_clearance(self):
        return len(self._failed_orbits) >= 2 and not self._clear_attempt_used

    def _clear_history(self):
        self._failed_orbits.clear()
        self._previous_failed_moves.clear()
        self._clear_attempt_used = False
        self._memory_clear_since = None

    @property
    def push_speed(self):
        return min(self.cfg.get('push_forward', self.speed), self.cfg.get('push_near_forward', .65), self.speed)

    def _out(self, reason, motion=Motion()):
        self.expected = motion
        self.reason = reason
        name = {'advance':'RECOVERY_PUSH', 'reposition':'RECOVERY_ESCAPE',
                'turn':'RECOVERY_CENTER', 'blocked':'RECOVERY_BLOCKED'}.get(self.phase, 'RECOVERY_WAIT')
        if reason != self._last_reason:
            LOG.info('EDGE %s: %s', name, reason)
            self._last_reason = reason
        return EdgeMove(name, reason, motion)

    def _stop_and_assess(self, now, reason):
        self._permission = None
        self._begin('assess', now, self.pause)
        return self._out(reason)

    def _forget_contact(self):
        self._contact = False
        self._near_pair = None
        self._near_count = 0
        self._near_at = None
        self._track = None

    def _complete(self, reason):
        # Keep failed directions across consecutive encounters with the
        # same near ball. Actual mapped advancement or powered contact with
        # independently observed chassis motion makes a new geometry likely.
        if self._ball_progress >= .18 or (self._moving_with_contact and self._contact_power > .15):
            self._clear_history()
        else:
            self._previous_failed_moves.update(self.tried)
        self.phase = None
        self.expected = Motion()
        self._permission = None
        self._relocate_deadline = None
        self._relocate_pending = False
        self._heading = None
        self._forget_contact()
        return EdgeMove('RECOVERY_DONE', reason)

    def _start(self, active, now, *, orbiting=False):
        self.entry_at = now
        self.entry_motion = self._output_motion
        if orbiting and abs(self.entry_motion.strafe) > .20:
            self._failed_orbits.add(1 if self.entry_motion.strafe > 0 else -1)
            if len(self._failed_orbits) >= 2:
                LOG.info('EDGE: both orbit directions encountered tape; prefer offensive clearance')
        self.entry_pattern = set(active)
        self.last_pattern = set(active)
        self.tried.clear()
        self._single_tried.clear()
        self._single_stalled.clear()
        self._single_escapes = 0
        self._last_nonempty_pattern = set(active)
        self.repositions = self.advances = 0
        self.push_used = False
        self._blocked_signature = self._blocked_since = None
        self._ever_contact_power = False
        self._moving_with_contact = False
        self._ball_anchor = None
        self._ball_progress = 0.
        self._forget_contact()
        self._stall = False
        self._changed_since = self._change_stamp = None
        self._side_pair_at = None
        self._side_pair = set()
        self._single_probe_used = False
        self._single_probe_until = None
        self._goal_probe_used = False
        self._goal_probe_until = None
        self._advance_retry_after = -1
        self._relocate_pending = True
        self._relocate_deadline = now+max(.5, self.cfg.get('edge_relocate_max_s', self.MAX_EPISODE_S))
        left, right = bool(active & {FL, RL}), bool(active & {FR, RR})
        if left != right:
            self.side = 1 if left else -1
        LOG.info('EDGE ENTER: %s previous applied F=%+.2f S=%+.2f Y=%+.2f',
                 self._pattern_text(active), self.entry_motion.forward, self.entry_motion.strafe, self.entry_motion.yaw)
        self._begin('assess', now, self.pause)

    @staticmethod
    def _pattern_text(active):
        return ','.join(k.removeprefix('ir_') for k in sorted(active)) or 'clear'

    @property
    def direction_after(self):
        return self._heading_invalidated_at

    def _update_heading(self, direction, now):
        if (direction is not None and number(direction.stamp) and
                direction.stamp > self._heading_invalidated_at and
                0 <= now-direction.stamp <= self.cfg.get('search_frame_max_age_s', .4)):
            if self._heading is None or direction.stamp >= self._heading.stamp:
                self._heading = direction
        if self._heading is not None and now-self._heading.stamp > self.HEADING_MEMORY_S:
            self._heading = None

    def _offensive(self, now):
        h = self._heading
        # Field vector is a unit vector, camera fallback is approximate.
        threshold = .65 if h is not None and h.source == 'field axis/opening' else .45
        return bool(h is not None and 0 <= now-h.stamp <= self.HEADING_MEMORY_S and h.forward >= threshold)

    def _pattern_ok(self, active, now):
        if not active or active <= {RL, RR} or active in ({FL, RL}, {FR, RR}):
            return True
        h = self._heading
        if active == {FL, FR}:
            return bool(self._contact and h is not None and h.goal_entry and
                        0 <= now-h.stamp <= self.cfg.get('search_frame_max_age_s', .4) and
                        (not self._goal_probe_used or (self.phase == 'advance' and
                         self._goal_probe_until is not None and now < self._goal_probe_until)))
        if active not in ({FL}, {FR}):
            return False
        side = -1 if FL in active else 1
        if (h is not None and h.parallel == side and
                0 <= now-h.stamp <= self.cfg.get('search_frame_max_age_s', .4)):
            return True
        # A rear sensor can drop off narrow tape during an otherwise valid
        # side-parallel push. Allow a brief continuation, never a new corner.
        if (self.phase == 'advance' and active <= self._side_pair and
                number(self._side_pair_at) and now-self._side_pair_at <= .30):
            return True
        # A lone corner hit by a substantially lateral approach warrants one
        # short forward probe in the contained pitch, rather than reversing
        # every time. A forward/yaw-caused hit does not establish this cue.
        lateral_hit = (self.entry_pattern == active and self.entry_motion.strafe*side > .20 and
                       abs(self.entry_motion.forward) < .10 and
                       abs(self.entry_motion.yaw) < .20)
        return bool(lateral_hit and (not self._single_probe_used or
                    (self.phase == 'advance' and self._single_probe_until is not None and now < self._single_probe_until)))

    def _observe_pattern(self, active, now):
        if active in ({FL, RL}, {FR, RR}):
            self._side_pair_at, self._side_pair = now, set(active)

    def _new_pattern(self, active):
        # A new opposite corner or a newly detected front pair always ends
        # the lease. Adding the same-side rear after a lone-front probe is
        # consistent with travelling along a side, but is re-assessed first.
        return bool(active-self._advance_pattern)

    @property
    def contact_limit(self):
        return max(contact_entry_limit(self.cfg), self.cutoff)

    def _observe_contact(self, front, sensor, now, expected_cm, seed):
        if (front.ball is None or not self._ball(front, self.BALL_GATE) or
                not _clear_corridor(front, self.cfg)):
            self._forget_contact()
            return
        b = front.ball
        current = (front.frame_timestamp, b.x, b.bbox)
        same = False
        if self._track is not None:
            stamp, x, box = self._track
            bx, _, w, _ = b.bbox
            ox, _, ow, _ = box
            same = (0 <= front.frame_timestamp-stamp <= self.cfg.get('search_frame_max_age_s', .4)
                    and abs(b.x-x) <= .35 and min(w, ow) > 0 and
                    min(bx+w, ox+ow)-max(bx, ox) >= .25*min(w, ow))
        if not same:
            self._forget_contact()
        self._track = current
        kind, d = _sample(sensor, now, self.cfg)
        near = self.contact_limit
        # Handoff is only from a previously verified committed push of the
        # same visible ball; not from the strict shot distance alone.
        if number(seed) and 0 <= now-seed <= self.cfg.get('push_dropout_allowance_s', 1.5):
            if kind == 'blind' or (kind == 'range' and d <= near):
                self._contact, self._near_at = True, seed
        if kind == 'range' and d <= near:
            metric = number(expected_cm) and abs(d-expected_cm) <= 100*self.cfg.get('tof_camera_difference_tolerance_m', .12)
            if not self._contact and (metric or getattr(b, 'close_visible', False)) and abs(b.x) <= .30:
                pair = (front.frame_timestamp, sensor.tof_raw_timestamp)
                if self._near_pair is None or not same or pair[1]-self._near_pair[1] > self.range_age:
                    self._near_pair, self._near_count = pair, 1
                elif pair[0] > self._near_pair[0] and pair[1] > self._near_pair[1]:
                    self._near_pair, self._near_count = pair, self._near_count+1
                if self._near_count >= 2:
                    self._contact = True
            elif not self._contact:
                self._near_pair, self._near_count = None, 0
            if self._contact:
                self._near_at = sensor.tof_raw_timestamp
        elif self._contact and kind == 'range' and d <= near+self.cfg.get('contact_range_slack_cm', 2.):
            pass
        elif self._contact and kind == 'blind' and self._dropout(now):
            pass
        else:
            self._forget_contact()
            self._track = current

    def _dropout(self, now):
        return (self.cfg.get('contact_enabled', True) and number(self._near_at) and
                0 <= now-self._near_at <= self.cfg.get('push_dropout_allowance_s', 1.5))

    def _forward_inputs(self, front, rear, sensor, now):
        active = self._active(sensor)
        if (not self._fresh(front, rear, now) or not sensor.healthy or not sensor.run_enabled or
                getattr(sensor, 'penalty_mode', False) or not self._offensive(now) or
                not self._pattern_ok(active, now) or not _clear_corridor(front, self.cfg) or
                front.ball is None or not number(front.ball.x) or abs(front.ball.x) > self.BALL_GATE):
            return False
        kind, d = _sample(sensor, now, self.cfg)
        if self._contact:
            return self._ball(front, self.BALL_GATE) and (kind == 'range' and d <= self.contact_limit+self.cfg.get('contact_range_slack_cm', 2.) or
                                                         kind == 'blind' and self._dropout(now))
        # A distant/ground reading is clearance only, not contact evidence.
        return kind == 'range' and d > self.contact_limit and (clearance(sensor) or 0.) > self.contact_limit

    @staticmethod
    def _axis_key(motion):
        return tuple(0 if not v else 1 if v > 0 else -1 for v in (motion.forward, motion.strafe, motion.yaw))

    def _legal_reposition(self, motion, active, front, rear, sensor, now):
        f, s, y = motion.forward, motion.strafe, motion.yaw
        if y:
            return not active and not front.robots and not rear.robots
        if f < 0:
            return not active & {RL, RR} and self._rear_clear(rear)
        if f > 0:
            kind, d = _sample(sensor, now, self.cfg)
            return (not active & {FL, FR} and kind == 'range' and d > self.contact_limit and
                    (clearance(sensor) or 0.) > self.contact_limit and _clear_corridor(front, self.cfg))
        if s:
            return (not active & ({FR, RR} if s > 0 else {FL, RL}) and
                    self._side_clear(1 if s > 0 else -1, front, rear))
        return False

    def _choose_reposition(self, active, front, rear, sensor, now, *, attempted=None):
        attempted = self.tried if attempted is None else attempted
        # Do not use the high offensive push speed for a clearance move.
        # These caps are separate from push_speed and preserve the HAT's
        # newly usable low-speed range. Existing recovery cap still wins.
        def cap(key, default):
            value = self.cfg.get(key, default)
            if not number(value) or not 0 <= value <= 1:
                value = default
            return min(self.speed, value)
        speed = cap('edge_reposition_speed', max(.35, self.cfg.get('recovery_forward_start_min', .50)))
        reverse = cap('edge_reverse_speed', max(.25, self.cfg.get('recovery_reverse_start_min', .50)))
        yaw = self.cfg.get('edge_relocate_yaw', .50)
        left, right = bool(active & {FL, RL}), bool(active & {FR, RR})
        inward = 1 if left and not right else -1 if right and not left else self.side
        candidates = []
        b = front.ball
        h = self._heading
        # If the ball is in front, prefer an ordinary legal escape that
        # preserves the opportunity to approach it. A rear-only IR hit can
        # be cleared by forward travel without knowing the goal identity.
        # A single front hit still forbids forward unless the existing
        # offensive lease explicitly allows it; prefer lateral clearance.
        if b is not None and active and active <= {RL, RR}:
            candidates.append(Motion(forward=speed))
        if b is not None and len(active) == 1 and active & {FL, FR}:
            candidates.append(Motion(strafe=inward*speed))
        if b is not None and self._offensive(now) and abs(b.x) > self.BALL_GATE:
            candidates.append(Motion(strafe=math.copysign(speed, b.x)))
            if not active:
                candidates.append(Motion(yaw=math.copysign(yaw, b.x)))
        if h is not None and h.staging is not None and now-h.stamp <= self.range_age:
            f, s = h.staging
            if abs(s) > .08:
                candidates.append(Motion(strafe=math.copysign(speed, s)))
            if abs(f) > .10:
                candidates.append(Motion(forward=math.copysign(speed, f)))
        if not active and h is None:
            # Look for an attacking direction before blindly moving the ball.
            if rear.ball is not None and b is None:
                candidates.append(Motion(yaw=math.copysign(yaw, -rear.ball.x if rear.ball.x else inward)))
            else:
                candidates.append(Motion(yaw=inward*yaw))
        # Reverse the offending applied component, rather than defaulting
        # to strafe for every corner that happened during orbiting.
        for axis in sorted(('forward','strafe'), key=lambda a: -abs(getattr(self.entry_motion,a))):
            v = getattr(self.entry_motion, axis)
            if v:
                candidates.append(Motion(**{axis:-math.copysign(speed,v)}))
        if not active and b is None and rear.ball is not None:
            candidates.append(Motion(yaw=math.copysign(yaw, -rear.ball.x if rear.ball.x else inward)))
        # Prefer a lateral reposition over retreat when facing the wrong end.
        candidates += [Motion(strafe=inward*speed), Motion(forward=-speed),
                       Motion(strafe=-inward*speed), Motion(forward=speed)]
        if not active:
            if b is not None and abs(b.x) > .20:
                candidates.append(Motion(yaw=math.copysign(yaw,b.x)))
            candidates += [Motion(yaw=inward*yaw), Motion(yaw=-inward*yaw)]
        # Prefer an action not previously unsuccessful for this ball. Do
        # not forbid the only physically legal escape if geometry changed.
        for avoid in (True, False):
            for m in candidates:
                if m.forward < 0:
                    m = Motion(forward=-min(abs(m.forward), reverse), strafe=m.strafe, yaw=m.yaw)
                key = self._axis_key(m)
                if (key not in attempted and (not avoid or key not in self._previous_failed_moves) and
                        m.magnitude() > 0 and self._legal_reposition(m, active, front, rear, sensor, now)):
                    return m
        return Motion()

    def _single_reposition(self, active, front, rear, sensor, now):
        # A tactical yaw or strafe chosen while the IR was clear is not an
        # escape attempt for this live corner. A bounded second pass is
        # worthwhile if the first move was too short or only partly cleared
        # the tape. Do not deliberately repeat a supported visual stall.
        pattern = frozenset(active)
        tried = self._single_tried.setdefault(pattern, set())
        stalled = self._single_stalled.setdefault(pattern, set())
        if self._single_escapes >= self.MAX_SINGLE_ESCAPES:
            return Motion()
        m = self._choose_reposition(active, front, rear, sensor, now,
                                    attempted=tried | stalled)
        if m == Motion():
            m = self._choose_reposition(active, front, rear, sensor, now,
                                        attempted=stalled)
            if m != Motion():
                tried.clear()
                LOG.info('EDGE: retry a legal single-corner escape after stopped reassessment')
        if m != Motion():
            tried.add(self._axis_key(m))
            self._single_escapes += 1
        return m

    def _signature(self, front, rear, active, now, sensor):
        b, r = front.ball, rear.ball
        # Observe newly available escape corridors too. A ToF/hat restriction
        # can clear without changing the ball or the asserted IR pattern.
        legal = frozenset(self._axis_key(m) for m in (
            Motion(forward=self.speed), Motion(forward=-self.speed),
            Motion(strafe=self.speed), Motion(strafe=-self.speed))
            if m != Motion() and self._legal_reposition(m, active, front, rear, sensor, now))
        return (frozenset(active), None if b is None else (b.x, b.radius_px),
                None if r is None else (r.x, r.radius_px), self._offensive(now), legal)

    @staticmethod
    def _changed(old, new):
        if old[0] != new[0] or (not old[3] and new[3]) or new[4]-old[4]:
            return True
        for a,b in zip(old[1:3], new[1:3]):
            if (a is None) != (b is None):
                return True
            if a is not None and b is not None and (abs(a[0]-b[0]) >= .25 or abs(a[1]-b[1]) >= 40):
                return True
        return False

    def _block(self, now, front, rear, active, reason, sensor):
        self._permission = None
        self._blocked_signature = self._signature(front, rear, active, now, sensor)
        self._blocked_since = now
        self._begin('blocked', now, 0.)
        return self._out(reason+'; waiting for changed evidence or enable reset')

    def note_visual_progress(self, report, applied):
        # Motion of the scene supports chassis progress, not ball odometry.
        if (self.phase == 'advance' and self._contact and applied.forward > 0 and
                report.status == 'moving'):
            self._moving_with_contact = True

    def _observe_mapped_progress(self, direction):
        if direction is None or direction.ball_xy is None or direction.progress_axis is None:
            return
        if self._ball_anchor is None:
            self._ball_anchor = (direction.ball_xy, direction.progress_axis)
            return
        if not self._ever_contact_power:
            return
        (x,y),(dx,dy) = self._ball_anchor
        bx,by = direction.ball_xy
        progress = (bx-x)*dx+(by-y)*dy
        if progress >= .18 and progress >= self._ball_progress+.12:
            self._ball_progress = progress
            LOG.info('EDGE: mapped ball advanced approximately %.2fm along clearance direction', progress)

    def note_stall(self, now):
        if self.phase in ('advance','reposition','turn'):
            self._stall = True
            self._permission = None
            LOG.warning('EDGE STALL: %s; stop and choose a different permitted action', self.phase)
            return True
        return False

    def suspend_visual_evidence(self):
        # Camera loss cancels the motion lease, but not the edge encounter.
        self._permission = None
        self._heading = None
        self._forget_contact()
        if self.active and self.phase != 'blocked':
            self.phase = 'assess'
            self.deadline = self._output_at if self._output_at is not None else 0.
            self._stop_at = None
            self._stop_frames = {'front': (None, 0), 'rear': (None, 0)}

    def _charge_contact(self, now):
        if self._last_account is not None and now >= self._last_account and self.phase == 'advance':
            if self._output_motion.forward > 0 and self._advance_has_contact:
                self._contact_power += now-self._last_account
                self._ever_contact_power = True
        self._last_account = now

    def on_motion_applied(self, requested, applied, now):
        self._charge_contact(now)
        # A stored camera direction is only usable through short straight
        # forward motion. Repositioning requires a new goal observation.
        if applied.yaw or applied.strafe or applied.forward < 0:
            self._heading = None
            self._heading_invalidated_at = now
            self._forget_contact()
        super().on_motion_applied(requested, applied, now)
        if self.phase == 'assess':
            if applied == Motion():
                if self._stop_at is None:
                    self._stop_at = now
            else:
                self._stop_at = None
                self._stop_frames = {'front': (None, 0), 'rear': (None, 0)}

    def forward_deadline(self, now=None):
        if self.phase not in ('advance','reposition') or not self.expected.forward:
            return None
        end = self.deadline
        if self.phase == 'advance':
            if self.last_pattern in ({FL},{FR}) and self._single_probe_until is not None:
                end = min(end, self._single_probe_until)
            if self._advance_has_contact and number(now):
                pending = (max(0., now-self._last_account) if self._last_account is not None and
                           self._output_motion.forward > 0 else 0.)
                end = min(end, now+max(0., self.PUSH_POWER_S-self._contact_power-pending))
        return end

    def _token(self, front, rear, sensor, speed):
        return (front.frame_timestamp, rear.frame_timestamp, sensor.tof_raw_timestamp, speed)

    def _advance(self, front, rear, sensor, now, active, *, starting=False):
        if starting:
            self.advances += 1
            self.push_used = True
            self._advance_pattern = set(active)
            self._contact_power = 0.
            self._moving_with_contact = False
            self._last_account = now
            self._begin('advance', now, min(self.PUSH_POWER_S+self._allowance(self.push_speed),
                                           self._relocate_deadline-now))
            if active == {FL, FR}:
                self._goal_probe_used = True
                self._goal_probe_until = min(self.deadline, now+.35+self._allowance(self.push_speed))
                self.deadline = self._goal_probe_until
            if active in ({FL}, {FR}):
                side = -1 if FL in active else 1
                if self._heading is None or self._heading.parallel != side:
                    self._single_probe_used = True
                    self._single_probe_until = min(self.deadline, now+.45+self._allowance(self.push_speed))
        self._advance_has_contact = self._contact
        self._permission = self._token(front, rear, sensor, self.push_speed)
        source = self._heading.source if self._heading is not None else 'unknown'
        return self._out('Offensive edge '+('push' if self._contact else 'approach')+' toward '+source,
                         Motion(forward=self.push_speed))

    def step(self, front, rear, sensor, now, *, allow_push=False, orbiting=False, scoring=False,
             direction=None, expected_cm=None, seed_contact=None):
        self._account(now)
        self._charge_contact(now)
        active = self._active(sensor)
        if not self.active and not active:
            if self._fresh(front,rear,now) and sensor.healthy and sensor.run_enabled:
                # A sustained loss of the near ball ends the old encounter.
                if not self._ball(front,.95) and not close_ball(rear,.95,self.cfg.get('relative_min_ball_radius_px',25.)):
                    if self._memory_clear_since is None:
                        self._memory_clear_since = now
                    elif now-self._memory_clear_since >= .6:
                        self._clear_history()
                else:
                    self._memory_clear_since = None
                # If both orbit sides failed, allow one offensive clearance
                # while the edge is clear, rather than demanding another
                # complete orbit. Do not interrupt an existing scoring line.
                if (self.wants_clearance and allow_push and not scoring and
                        self.cfg.get('edge_relocate_enabled', True) and
                        direction is not None and self._ball(front,self.BALL_GATE)):
                    self._update_heading(direction,now)
                    if self._offensive(now):
                        self._clear_attempt_used = True
                        self._start(active,now)
                        LOG.info('EDGE: clear-field offensive attempt after both orbit directions failed')
            if not self.active:
                return None
        if not self.active:
            self._start(active, now, orbiting=orbiting)
        if not sensor.healthy or not sensor.run_enabled or not self._fresh(front, rear, now):
            self._permission = None
            self._heading = None
            self._forget_contact()
            return self._out('Edge recovery held: fresh enabled inputs required')
        self._update_heading(direction, now)
        self.last_pattern = set(active)
        if active:
            self._last_nonempty_pattern = set(active)
        self._observe_pattern(active, now)
        self._observe_mapped_progress(direction)
        self._observe_contact(front, sensor, now, expected_cm, seed_contact)
        if self.phase == 'blocked':
            # No repeating identical failed maneuvers at unchanged IR/ball.
            if not active:
                return self._complete('Edge clear; resume normal navigation with failed-action history')
            changed = self._changed(self._blocked_signature,self._signature(front,rear,active,now,sensor))
            if changed:
                if self._changed_since is None:
                    self._changed_since, self._change_stamp = now, front.frame_timestamp
                elif now-self._changed_since >= .30 and front.frame_timestamp > self._change_stamp:
                    self._start(active, now)
                else:
                    return self._out('Edge blocked: confirming changed evidence')
            else:
                self._changed_since = self._change_stamp = None
                return self._out('Edge recovery blocked: no progress; waiting for changed evidence')
            if self.phase == 'blocked':
                return self._out('Edge blocked: confirming changed evidence')
        if self._stall:
            self._stall = False
            if self.phase == 'advance':
                self._advance_retry_after = self.repositions
                self.tried.add(self._axis_key(Motion(forward=self.push_speed)))
            elif self.phase == 'reposition' and len(self._step_pattern) == 1:
                self._single_stalled.setdefault(frozenset(self._step_pattern), set()).add(
                    self._axis_key(self._last_action))
            self._forget_contact()
            return self._stop_and_assess(now, 'Visual stall: change recovery action')
        if now >= self._relocate_deadline:
            if not active:
                return self._complete('Edge recovery budget ended; reassess from clear field')
            return self._block(now, front, rear, active, 'Edge recovery time limit reached', sensor)
        if self.phase == 'advance':
            end = self.forward_deadline(now)
            if now >= end or self._contact_power >= self.PUSH_POWER_S:
                if self._contact_power > .15:
                    # Stay near the ball. Do not automatically retreat after
                    # a useful push; allow a new scoring decision from here.
                    if not active:
                        return self._complete('Edge advance complete; reassess scoring without retreat')
                    if not self._moving_with_contact and self._ball_progress < .18:
                        self._advance_retry_after = self.repositions
                    return self._stop_and_assess(now, 'Edge advance complete; reassess ball and live boundary')
                return self._stop_and_assess(now, 'Edge approach budget ended; reassess')
            if (not allow_push or self._new_pattern(active) or not self._forward_inputs(front,rear,sensor,now)):
                return self._stop_and_assess(now, 'Edge advance interrupted: direction, ball, range or IR changed')
            return self._advance(front,rear,sensor,now,active)
        if self.phase in ('reposition','turn'):
            if now >= self.deadline:
                end_reason = 'time budget'
            elif active-self._step_pattern:
                end_reason = 'new IR corner'
            elif self._step_pattern and not active:
                # Debounced tape clearance ends escape immediately. Do not
                # run out the old movement timer or continue retreating.
                end_reason = 'IR clear; stop repositioning'
            elif not self._legal_reposition(self._last_action,active,front,rear,sensor,now):
                end_reason = 'corridor/IR restriction'
            elif not active and allow_push and self._forward_inputs(front,rear,sensor,now):
                end_reason = 'offensive approach available'
            else:
                end_reason = None
            if end_reason is not None:
                LOG.info('EDGE POSITION END: %s; IR=%s; powered=%.2fs usable=%.2fs',
                         end_reason, self._pattern_text(active), self._powered_s, self._usable_s)
                return self._stop_and_assess(now, 'Positioning segment ended; reassess before continuing')
            return self._out('Edge reposition: bounded alternative', self._last_action)
        # Require actual stop + fresh images, not an arbitrary orbit reversal.
        if self._output_motion != Motion() or now < self.deadline or not self._stopped_frames(front,rear,now):
            return self._out('Edge assess: stop and obtain fresh views')
        if not active and (not allow_push or not self.cfg.get('edge_relocate_enabled', True)):
            return self._complete('Boundary clear; resume previous scoring/shot-hold decision')
        if (allow_push and self.cfg.get('edge_relocate_enabled', True) and
                self.advances < self.MAX_ADVANCES and self.push_speed > 0 and
                self.repositions > self._advance_retry_after and
                self._forward_inputs(front,rear,sensor,now)):
            return self._advance(front,rear,sensor,now,active,starting=True)
        if not active and front.ball is None and rear.ball is None:
            return self._complete('Boundary clear; ball lost, reacquire using available vision')
        # If offensive contact just completed with clear sensors, hand off
        # without an arbitrary second escape or orbit direction change.
        if not active and self._ever_contact_power and self._offensive(now):
            return self._complete('Boundary clear after offensive advance; resume scoring')
        # Keep the current near pair long enough to confirm a second fresh
        # reading, instead of backing off at the first measurement.
        if (allow_push and self._offensive(now) and self._pattern_ok(active,now) and
                self._near_count == 1 and number(sensor.tof_raw_timestamp) and
                now-self._near_pair[1] <= self.range_age and now-self.deadline < .40):
            return self._out('Edge assess: confirming measured near-ball contact')
        # No speculative reverse, strafe or yaw after the tape has cleared.
        # A valid offensive advance above still takes priority; otherwise
        # ordinary ball acquisition owns the decision, even with no goal.
        # Failed-orbit history is retained by _complete for a later attempt.
        if not active:
            return self._complete('IR clear; no immediate offensive advance; resume ball pursuit')
        single = len(active) == 1
        if single:
            m = self._single_reposition(active,front,rear,sensor,now)
        else:
            if self.repositions >= self.MAX_REPOSITIONS:
                if not active:
                    return self._complete('Boundary clear after repositioning; reacquire ball')
                return self._block(now,front,rear,active,'Edge recovery positioning attempts exhausted',sensor)
            m = self._choose_reposition(active,front,rear,sensor,now)
        if m == Motion():
            if not active:
                return self._complete('Boundary clear; no further useful local maneuver')
            reason = ('Single-corner escape retries exhausted or corridors blocked' if single else
                      'No permitted untried recovery movement')
            return self._block(now,front,rear,active,reason,sensor)
        self.tried.add(self._axis_key(m))
        self.repositions += 1
        self._last_action, self._step_pattern = m, set(active)
        self._permission = None
        self._forget_contact()
        power = max(self.REPOSITION_POWER_S, self.burst) if single else self.REPOSITION_POWER_S
        duration = (.13 if m.yaw else power+self._allowance(abs(m.forward)) if m.forward else
                    power + (self.cfg.get('recovery_reversal_pause_s', .15) if single else 0.))
        duration = min(duration, self._relocate_deadline-now)
        LOG.info('EDGE POSITION: IR=%s F=%+.2f S=%+.2f Y=%+.2f budget=%.2fs single_attempt=%d/%d',
                 self._pattern_text(active), m.forward, m.strafe, m.yaw, duration,
                 self._single_escapes, self.MAX_SINGLE_ESCAPES)
        self._begin('turn' if m.yaw else 'reposition', now, duration)
        return self._out('Edge reposition: try another legal axis', m)

    def push_allowed(self, front, rear, sensor, now, motion=None):
        motion = self.expected if motion is None else motion
        active = self._active(sensor)
        end = self.forward_deadline(now)
        return bool(self.phase == 'advance' and self._permission is not None and end is not None and
                    self.started <= now < end and now < self._relocate_deadline and
                    not self._stall and not self._new_pattern(active) and
                    0 < motion.forward <= self.push_speed+1e-9 and not motion.strafe and not motion.yaw and
                    self._permission == self._token(front,rear,sensor,self.push_speed) and
                    self._forward_inputs(front,rear,sensor,now))

    def motion_allowed(self, state, motion, front, rear, sensor, now):
        if motion == Motion():
            return True
        if self.phase == 'advance':
            return state == 'RECOVERY_PUSH' and self.push_allowed(front,rear,sensor,now,motion)
        if (self.phase not in ('reposition','turn') or not sensor.healthy or not sensor.run_enabled or
                not self._fresh(front,rear,now) or self._stall or now >= self.deadline or
                self._active(sensor)-self._step_pattern or
                (self._step_pattern and not self._active(sensor))):
            return False
        if state != ('RECOVERY_CENTER' if self.phase == 'turn' else 'RECOVERY_ESCAPE'):
            return False
        if self._axis_key(motion) != self._axis_key(self._last_action) or motion.magnitude() > self._last_action.magnitude()+1e-9:
            return False
        return self._legal_reposition(motion,self._active(sensor),front,rear,sensor,now)
