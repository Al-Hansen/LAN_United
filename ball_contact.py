from dataclasses import dataclass

from proximity import clearance, close_ball, fresh, number, scoring_aligned, views_fresh, oldest_view_stamp
from scoring import ScoringAim


def contact_entry_limit(cfg):
    """Near evidence includes the operator's calibrated firing window."""
    return max(cfg.get('contact_entry_cm', 8.),
               cfg['shoot_tof_cm']+cfg['shoot_distance_tolerance_cm'])


def contact_reacquire_limit(cfg):
    """A new attempt requires measured space beyond the contact envelope."""
    return max(cfg.get('contact_reacquire_cm', 12.),
               contact_entry_limit(cfg)+cfg.get('contact_range_slack_cm', 2.)+1.)


def _usable_forward_threshold(cfg):
    """Applied PWM threshold bounded by available caps, not measured movement."""
    if not cfg.get('contact_forward_ramp_enabled', True):
        return 0.
    return min(cfg.get('contact_start_forward_min', .50),
               cfg.get('contact_forward', cfg.get('max_final_forward', .60)),
               cfg.get('push_forward', cfg.get('max_final_forward', .60)))


def _seat_startup_allowance(cfg):
    """One bounded allowance to reach usable output under the forward ramp."""
    if not cfg.get('contact_forward_ramp_enabled', True):
        return 0.
    return _usable_forward_threshold(cfg)/cfg.get('contact_forward_accel_per_s', 2.)


def contact_seat_power_limit(cfg):
    return cfg.get('contact_seat_s', .20)+_seat_startup_allowance(cfg)


def contact_seat_timeout(cfg):
    return cfg.get('contact_seat_timeout_s', .60)+_seat_startup_allowance(cfg)


def _contact_attempt_budget(cfg):
    """Keep one complete push interval available within a bounded attempt."""
    return max(cfg.get('contact_attempt_s', 3.),
               cfg.get('push_max_s', 4.)+cfg.get('stability_time_s', .3)+
               contact_seat_timeout(cfg)+cfg.get('push_retry_pause_s', .75))


def _sample(sensor, now, cfg):
    """A newly returned invalid result is different from no new measurement."""
    raw_stamp = getattr(sensor, 'tof_raw_timestamp', None)
    age = cfg.get('relative_orbit_tof_max_age_s', .25)
    if not number(raw_stamp) or not 0 <= now-raw_stamp <= age:
        return None, None
    status = getattr(sensor, 'tof_status', '')
    d = clearance(sensor)
    latest = getattr(sensor, 'tof_latest_cm', None)
    stamp = getattr(sensor, 'tof_timestamp', None)
    if (status == 'valid' and number(d) and number(latest) and number(stamp) and
            0 <= now-stamp <= age and abs(sensor.tof_cm-latest) <= 12. and
            d >= cfg.get('min_valid_cm', 4.)):
        # Contact evidence describes the current hardware return. A nearer
        # historical median cannot hide a new, farther numeric measurement.
        return 'range', latest
    if d is None and status == 'invalid':
        return 'blind', None
    raw = getattr(sensor, 'tof_raw_cm', None)
    if (d is None and status == 'below_minimum' and number(raw) and
            0 < raw < cfg.get('min_valid_cm', 4.)):
        return 'blind', raw
    # An above-maximum numeric result contradicts near contact. An I2C fault,
    # stale sample, or arbitrary status never becomes a contact permission.
    return None, None


def _clear_corridor(front, cfg):
    # Local import avoids a safety -> token -> safety import cycle.
    from safety import robot_in_path
    half = cfg.get('shot_front_image_corridor_fraction', .20)
    pad = cfg.get('shot_front_hat_padding_fraction', .08)
    if robot_in_path(front, half, pad):
        return False
    for candidate in front.diagnostics.get('hat_rejections', []):
        if candidate.get('reason') == 'awaiting fresh confirmation':
            x, _, width, _ = candidate['bbox']
            if x <= front.width*(.5+half+pad) and x+width >= front.width*(.5-half-pad):
                return False
    return True


@dataclass(frozen=True)
class BallContactEvidence:
    """Permission scoped to one observation pair, sample, and fixed attempt."""
    phase: str
    team: int
    front_timestamp: float
    rear_timestamp: float | None
    raw_timestamp: float
    expires_at: float
    forward_limit: float
    generation: int
    tracker: object
    cfg: dict

    @property
    def confirmed(self):
        return self.phase in ('contact', 'preparing')

    @property
    def allows_forward(self):
        return self.phase in ('seating', 'contact')

    def valid_for(self, front, rear, sensor, now, aim):
        if (not number(now) or now > self.expires_at or
                self.generation != self.tracker.generation or
                self.phase != self.tracker.phase or sensor.team != self.team or
                front.frame_timestamp != self.front_timestamp or
                rear.frame_timestamp != self.rear_timestamp or
                getattr(sensor, 'tof_raw_timestamp', None) != self.raw_timestamp):
            return False
        if (self.phase == 'seating' and self.forward_limit > 0 and
                self.tracker._seat_powered+self.tracker._pending_power(now) >= contact_seat_power_limit(self.cfg)):
            return False
        return self.tracker._permission_current(front, rear, sensor, now, self.cfg, aim)


class BallContactTracker:
    def __init__(self):
        self.generation = 0
        self.reset()

    def reset(self, reason='Contact not established', *, blocked=False):
        self.generation += 1
        self.phase = 'idle'
        self.reason = reason
        self.blocked = blocked
        self.team = None
        self.penalty_mode = None
        self._identity = None
        self._identity_frames = 0
        self._seeded = False
        self._measured_ready = False
        self._measured_frame = self._measured_raw = None
        self._measured_frames = 0
        self._near_stamp = self._near_frame = self._near_cm = None
        self._near_count = 0
        self._line_key = self._line_since = None
        self._last_observed_at = None
        self._seat_start = self._deadline = None
        self._seat_powered = self._approach_powered = 0.
        self._approach_usable_powered = 0.
        self._blind_frame = self._blind_raw = None
        self._blind_frames = 0
        self._output_at = None
        self._output = (0., 0., 0.)
        self._output_generation = self.generation
        self._cfg = {}

    def _invalidate(self, reason):
        self.reset(reason, blocked=self.blocked or self.phase in ('seating', 'contact', 'preparing'))

    @staticmethod
    def _same_ball(old, front, cfg):
        if old is None or front.ball is None:
            return False
        frame, x, box = old
        b = front.ball
        stamp = front.frame_timestamp
        if (not number(stamp) or not 0 <= stamp-frame <= cfg.get('contact_frame_max_age_s', .25) or
                not number(b.x) or abs(b.x-x) > .18):
            return False
        bx, _, width, _ = b.bbox
        ox, _, old_width, _ = box
        return (width > 0 and old_width > 0 and
                min(bx+width, ox+old_width)-max(bx, ox) >= .40*min(width, old_width))

    def _inputs_current(self, front, rear, sensor, now, cfg, aim):
        age = cfg.get('contact_frame_max_age_s', .25)
        penalty = bool(getattr(sensor, 'penalty_mode', False))
        return bool(number(now) and sensor.healthy and sensor.run_enabled and
                    not any(sensor.boundaries.values()) and sensor.team == self.team and
                    penalty == self.penalty_mode and
                    views_fresh(front, rear, now, age) and
                    isinstance(aim, ScoringAim) and aim.valid_for(front, rear, now) and
                    (aim.source == 'penalty_line') == penalty and
                    scoring_aligned(front.ball, aim, cfg) and _clear_corridor(front, cfg))

    def _pending_power(self, now):
        if self._output_at is None or self._output_generation != self.generation:
            return 0.
        dt = now-self._output_at
        f, s, y = self._output
        return dt if 0 <= dt <= self._cfg.get('contact_motion_gap_s', .20) and f > 0 and abs(s) < 1e-6 and abs(y) < 1e-6 else 0.

    def _pending_usable_power(self, now):
        # Sub-minimum ramp output still consumes the total powered budget,
        # but cannot establish the powered approach needed to infer contact.
        return (self._pending_power(now)
                if self._output[0]+1e-9 >= _usable_forward_threshold(self._cfg) else 0.)

    def _output_gap(self, now):
        return (self._output_at is not None and self._output_generation == self.generation and
                self._output[0] > 0 and
                now-self._output_at > self._cfg.get('contact_motion_gap_s', .20))

    def on_motion_applied(self, applied, now):
        """Report effective motor output, including every stop and fault."""
        if not number(now) or (self._output_at is not None and now < self._output_at):
            return
        if self._output_gap(now):
            self._invalidate('Forward output interval exceeded contact feedback limit')
        powered = self._pending_power(now)
        self._approach_powered += powered
        self._approach_usable_powered += self._pending_usable_power(now)
        if self.phase == 'seating':
            self._seat_powered += powered
        if (abs(applied.strafe) > 1e-6 or abs(applied.yaw) > 1e-6 or applied.forward < -1e-6):
            self._invalidate('Ball contact revoked by sideways, reverse or turning output')
        self._output_at = now
        self._output = (applied.forward, applied.strafe, applied.yaw)
        self._output_generation = self.generation

    def _permission_current(self, front, rear, sensor, now, cfg, aim):
        if (self.phase not in ('seating', 'contact', 'preparing') or
                self._deadline is None or now >= self._deadline or
                self._output_gap(now) or
                not self._inputs_current(front, rear, sensor, now, cfg, aim) or
                not self._same_ball(self._identity, front, cfg) or
                not close_ball(front, cfg.get('ball_image_tolerance', .15),
                               cfg.get('relative_min_ball_radius_px', 25.)) or
                aim.source_key != self._line_key):
            return False
        kind, d = _sample(sensor, now, cfg)
        if kind is None or (kind == 'range' and d > contact_entry_limit(cfg)+cfg.get('contact_range_slack_cm', 2.)):
            return False
        if self.phase == 'seating':
            return now < self._seat_start+contact_seat_timeout(cfg)
        return True

    def update(self, front, rear, sensor, now, cfg, *, aim, range_verified, permitted=True):
        """Consume current evidence once per control loop, even during a kick."""
        self._cfg = cfg
        if not permitted or not cfg.get('contact_enabled', True):
            self.reset('Contact disabled / run not permitted',
                       blocked=(self.blocked or self.phase in ('seating', 'contact', 'preparing')))
            return
        if self._last_observed_at is not None and now < self._last_observed_at:
            self._invalidate('Contact clock moved backwards')
            return
        self._last_observed_at = now
        if self._output_gap(now):
            self._invalidate('Forward output interval exceeded contact feedback limit')
            return
        kind, d = _sample(sensor, now, cfg)
        if self.team is None:
            self.team = sensor.team
            self.penalty_mode = bool(getattr(sensor, 'penalty_mode', False))
        if self.blocked:
            if kind == 'range' and d >= contact_reacquire_limit(cfg):
                self.reset('Fresh range restored space for a new contact attempt')
                self._cfg, self.team = cfg, sensor.team
                self.penalty_mode = bool(getattr(sensor, 'penalty_mode', False))
            else:
                self.reason = 'Contact attempt ended; restore measured working space'
                return
        if not self._inputs_current(front, rear, sensor, now, cfg, aim):
            self._invalidate('Contact needs current ball, aim, cameras and clear physical inputs')
            return
        if kind is None:
            self._invalidate('Contact requires fresh range or a fresh near-transition invalid result')
            return
        b = front.ball
        stamp = front.frame_timestamp
        same = self._same_ball(self._identity, front, cfg)
        if self._identity is not None and not same:
            self._invalidate('Close ball identity changed or camera track expired')
            return
        if self.phase in ('seating', 'contact', 'preparing'):
            if (d is not None and d > contact_entry_limit(cfg)+cfg.get('contact_range_slack_cm', 2.)):
                self._invalidate('New range contradicts close ball contact')
                return
            if not close_ball(front, cfg.get('ball_image_tolerance', .15), cfg.get('relative_min_ball_radius_px', 25.)):
                self._invalidate('Ball no longer visibly close')
                return
            if aim.source_key != self._line_key:
                # Contact belongs to this continuously tracked ball, not to
                # one particular camera. A current, aligned view of the same
                # attacking goal can take over when the front pair leaves
                # view. Navigation still earns its new-source alignment hold.
                # A remembered line or PK operator line cannot make a handoff.
                if (not aim.navigation_allowed or self.penalty_mode or
                        self._line_key is None or self._line_key[1] != aim.order or
                        self._line_key[0] == 'penalty_line'):
                    self._invalidate('Scoring reference changed during contact')
                    return
                self.generation += 1
                self._line_key, self._line_since = aim.source_key, aim.evidence_timestamp
                self._output_generation = self.generation
            if self._deadline is None or now >= self._deadline:
                self._invalidate('Contact attempt deadline reached')
                return
        if not aim.navigation_allowed and self.phase not in ('contact', 'preparing'):
            # Memory can finish a shot whose ball contact was already proved;
            # missing goal images cannot establish or seat a new contact.
            self.reason = 'Contact waiting for live goal evidence'
            return
        if not self._seeded:
            # The world verifier owns ball/range identification, including a
            # continuously tracked clipped ball. Requiring a complete circle
            # again here discards otherwise verified contact approaches.
            if not range_verified or kind != 'range':
                self.reason = 'Contact waiting for a visually identified ball matched to a measured range'
                return
            self._seeded = True
        elif kind == 'range' and not range_verified and self.phase == 'idle':
            self._invalidate('Measured range no longer identifies the ball')
            return
        if self._identity is None or stamp > self._identity[0]:
            self._identity = (stamp, b.x, b.bbox)
            self._identity_frames += 1
        if self._line_key != aim.source_key:
            self._line_key, self._line_since = aim.source_key, aim.evidence_timestamp
            self._near_count = 0
        if (aim.navigation_allowed and kind == 'range' and
                d <= contact_entry_limit(cfg) and range_verified):
            raw_stamp = sensor.tof_raw_timestamp
            if (self._near_stamp is None or (raw_stamp > self._near_stamp and stamp > self._near_frame)):
                self._near_count += 1
                self._near_stamp, self._near_frame, self._near_cm = raw_stamp, stamp, d
        elif kind == 'range' and self.phase == 'idle':
            self._near_count = 0
            self._near_stamp = self._near_frame = self._near_cm = None
            self._approach_powered = 0.
            self._approach_usable_powered = 0.
        self._measured_ready = bool(kind == 'range' and range_verified and
            abs(d-cfg['shoot_tof_cm']) <= cfg['shoot_distance_tolerance_cm'])
        new_measured_pair = False
        if self._measured_ready:
            if (self._measured_frame is None or
                    (stamp > self._measured_frame and sensor.tof_raw_timestamp > self._measured_raw)):
                self._measured_frames += 1
                self._measured_frame, self._measured_raw = stamp, sensor.tof_raw_timestamp
                new_measured_pair = True
        else:
            self._measured_frames = 0
            self._measured_frame = self._measured_raw = None
        measured_contact_ready = (
            aim.navigation_allowed and cfg.get('contact_mode', 'auto') == 'auto' and self._measured_ready and
            self._measured_frames >= cfg.get('contact_confirm_frames', 2) and
            self._identity_frames >= cfg.get('contact_confirm_frames', 2) and
            close_ball(front, cfg.get('ball_image_tolerance', .15),
                       cfg.get('relative_min_ball_radius_px', 25.)) and
            aim.evidence_timestamp-self._line_since+1e-9 >= cfg.get('relative_preaim_hold_s', .12))
        if self.phase == 'contact' and measured_contact_ready and new_measured_pair:
            # Actual requalified numeric contact can support later push
            # intervals. Missing returns and kicker preparation never renew
            # this deadline, even if their camera frames remain fresh.
            self._deadline = now+_contact_attempt_budget(cfg)
            self.reason = 'Measured ball contact refreshed by current range and live ball'
        if self.phase == 'idle':
            if measured_contact_ready:
                # Establish contact while its calibrated range is measurable.
                # A later compression dropout must not demand another forward
                # pulse from an already stationary, correctly positioned ball.
                self.phase = 'contact'
                self.generation += 1
                self._deadline = now+_contact_attempt_budget(cfg)
                self._output_at = now
                self._output_generation = self.generation
                self.reason = 'Measured ball contact confirmed; live close-ball tracking maintains contact'
                return
            numeric_ready = (kind == 'range' and
                             abs(d-cfg['shoot_tof_cm']) <= cfg['shoot_distance_tolerance_cm'])
            should_seat = cfg.get('contact_mode', 'auto') == 'blind' or kind == 'blind'
            if not should_seat or (numeric_ready and cfg.get('contact_mode', 'auto') != 'blind'):
                self.reason = 'Measured approach tracked; no inferred contact needed'
                return
            if (self._near_count < 1 or self._identity_frames < cfg.get('contact_confirm_frames', 2) or
                    self._near_stamp is None or now-self._near_stamp > contact_seat_timeout(cfg) or
                    not close_ball(front, cfg.get('ball_image_tolerance', .15), cfg.get('relative_min_ball_radius_px', 25.)) or
                    aim.evidence_timestamp-self._line_since < cfg.get('relative_preaim_hold_s', .12)):
                self.reason = 'Contact waiting for distinct near samples and stable scoring line'
                return
            if kind == 'blind' and self._approach_usable_powered+self._pending_usable_power(now) < cfg.get('contact_min_approach_s', .04):
                self.reason = 'Invalid range without a verified powered near-ball approach'
                return
            self.phase = 'seating'
            self.generation += 1
            self._seat_start = now
            self._seat_powered = 0.
            self._deadline = now+_contact_attempt_budget(cfg)
            # Previous output can establish an approach, but cannot be counted
            # against this new seating permission's powered budget.
            self._output_at = now
            self._output_generation = self.generation
        if self.phase == 'seating':
            powered = self._seat_powered+self._pending_power(now)
            approach = self._approach_usable_powered+self._pending_usable_power(now)
            if now-self._seat_start >= contact_seat_timeout(cfg):
                self._invalidate('Bounded seating ended without verified contact')
                return
            if powered >= contact_seat_power_limit(cfg) and self._output[0] > 1e-6:
                # Stop at the powered limit, then allow fresh images to finish
                # confirmation without buying another forward pulse. Timed
                # output is resolved at the control loop's next safety check.
                self.reason = 'Seating power ended; stopping for fresh contact confirmation'
                return
            if (kind == 'blind' and sensor.tof_raw_timestamp > self._near_stamp and
                    stamp > self._near_frame and stamp >= self._seat_start and
                    approach >= cfg.get('contact_min_approach_s', .04) and
                    (self._blind_frame is None or (stamp > self._blind_frame and sensor.tof_raw_timestamp > self._blind_raw))):
                self._blind_frames += 1
                self._blind_frame, self._blind_raw = stamp, sensor.tof_raw_timestamp
            if self._blind_frames >= cfg.get('contact_confirm_frames', 2):
                self.phase = 'contact'
                self.generation += 1
                self.reason = 'Inferred ball contact: verified near approach and live close ball'
                return
            self.reason = 'Bounded straight seating on verified ball and scoring line'
        elif self.phase == 'preparing':
            self.reason = 'Contact maintained by live images during kicker preparation'

    def evidence(self, front, rear, sensor, now, cfg, aim):
        if not self._permission_current(front, rear, sensor, now, cfg, aim):
            return None
        expires = min(self._deadline,
                      oldest_view_stamp(front, rear)+cfg.get('contact_frame_max_age_s', .25),
                      sensor.tof_raw_timestamp+cfg.get('relative_orbit_tof_max_age_s', .25),
                      aim.expires_at)
        if self.phase == 'seating':
            expires = min(expires, self._seat_start+contact_seat_timeout(cfg))
        forward = cfg.get('contact_forward', cfg.get('max_final_forward', .60))
        if not aim.navigation_allowed:
            forward = 0.
        if self.phase == 'seating' and self._seat_powered+self._pending_power(now) >= contact_seat_power_limit(cfg):
            forward = 0.
        return BallContactEvidence(self.phase, self.team, front.frame_timestamp,
            rear.frame_timestamp, sensor.tof_raw_timestamp, expires,
            forward,
            self.generation, self, cfg)

    def geometry_range(self, front, sensor, now, cfg):
        """Uncertain local surface-distance interval, ONLY for rear aiming."""
        age = cfg.get('contact_frame_max_age_s', .25)
        if (self.blocked or not sensor.healthy or not sensor.run_enabled or
                any(sensor.boundaries.values()) or sensor.team != self.team or
                bool(getattr(sensor, 'penalty_mode', False)) != self.penalty_mode or
                not fresh(front, now, age) or not self._same_ball(self._identity, front, cfg) or
                not close_ball(front, cfg.get('ball_image_tolerance', .15), cfg.get('relative_min_ball_radius_px', 25.)) or
                self._near_cm is None or self._near_count < 1 or
                self._identity_frames < cfg.get('contact_confirm_frames', 2) or self._output_gap(now)):
            return None
        kind, d = _sample(sensor, now, cfg)
        if kind is None or (kind == 'range' and d > contact_entry_limit(cfg)+cfg.get('contact_range_slack_cm', 2.)):
            return None
        if self.phase in ('seating', 'contact', 'preparing'):
            if self._deadline is None or now >= self._deadline:
                return None
        elif (self._near_stamp is None or now-self._near_stamp > contact_seat_timeout(cfg) or
              self._approach_usable_powered+self._pending_usable_power(now) < cfg.get('contact_min_approach_s', .04)):
            return None
        return 0., self._near_cm+cfg.get('contact_range_slack_cm', 2.)

    def begin_kick(self, now, preparation_budget, *, measured=False):
        """One fixed extension, only after the physical kicker accepted."""
        inferred = self.phase == 'contact' and self._deadline is not None and now < self._deadline
        measured_contact = (measured and self.phase == 'idle' and self._measured_ready and
                            self._seeded and self._near_count > 0 and
                            self._identity_frames >= self._cfg.get('contact_confirm_frames', 2))
        if inferred or measured_contact:
            self.phase = 'preparing'
            self.generation += 1
            self._deadline = now+preparation_budget
            self._output_at = now
            self._output = (0., 0., 0.)
            self._output_generation = self.generation

    def status(self, now):
        return {'phase': self.phase, 'reason': self.reason,
                'seat_powered_s': round(self._seat_powered+self._pending_power(now), 3),
                'approach_usable_powered_s': round(self._approach_usable_powered+self._pending_usable_power(now), 3),
                'deadline_remaining_s': (round(max(0., self._deadline-now), 2)
                                         if self._deadline is not None else None)}
