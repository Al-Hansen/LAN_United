from proximity import fresh, number, close_ball, scoring_aligned, clearance, views_fresh
from ball_contact import _sample, contact_entry_limit, _clear_corridor
from control import Motion
from motion_model import uncalibrated_forward_cap

STATES = ('COMMITTED_APPROACH', 'COMMITTED_PUSH', 'COMMITTED_HOLD')

class CommittedPush:
    def __init__(self, cfg, *, motion_model=None):
        self.cfg = cfg
        self.motion_model = motion_model
        self.reset()

    def reset(self):
        self.started = self.team = self.order = self.goal_at = None
        self.goal_until = None
        self.contact = False
        self.near_pair = None
        self.near_count = 0
        self.last_ball = None
        self.contact_at = self.near_at = None
        self.output_at = None
        self.output_forward = False
        self.powered = 0.
        self.hold_at = None
        self.permission = None
        self.reason = 'idle'

    @property
    def active(self):
        return self.started is not None

    def _aligned(self, ball, goal):
        c = self.cfg
        relaxed = dict(c, ball_image_tolerance=c.get('push_ball_tolerance', .35),
                       goal_image_tolerance=c.get('push_goal_tolerance', .40),
                       ball_goal_alignment_tolerance=c.get('push_line_tolerance', .25))
        return scoring_aligned(ball, goal, relaxed)

    def _physical(self, front, rear, sensor, now):
        age = self.cfg.get('search_frame_max_age_s', .4)
        return (sensor.healthy and sensor.run_enabled and sensor.team == self.team and
                not getattr(sensor, 'penalty_mode', False) and not any(sensor.boundaries.values()) and
                views_fresh(front, rear, now, age) and _clear_corridor(front, self.cfg))

    def _visible(self, front):
        b = front.ball
        return b is not None and number(b.x) and abs(b.x) <= self.cfg.get('push_ball_tolerance', .35)

    def _close(self, front):
        return close_ball(front, self.cfg.get('push_ball_tolerance', .35),
                          self.cfg.get('relative_min_ball_radius_px', 25.))

    def _same(self, front):
        if self.last_ball is None or front.ball is None:
            return False
        stamp, x, box = self.last_ball
        b = front.ball
        bx, _, w, _ = b.bbox
        ox, _, ow, _ = box
        return (0 <= front.frame_timestamp-stamp <= self.cfg.get('search_frame_max_age_s', .4) and
                abs(b.x-x) <= .35 and min(w, ow) > 0 and
                min(bx+w, ox+ow)-max(bx, ox) >= .25*min(w, ow))

    def _power(self, now):
        return self.powered + (max(0., now-self.output_at)
            if self.output_forward and self.output_at is not None else 0.)

    def on_motion_applied(self, motion, now):
        if not self.active:
            return
        self.powered = self._power(now)
        self.output_at = now
        self.output_forward = bool(self.contact and motion.forward > 0 and not motion.strafe and not motion.yaw)
        if motion.forward < 0 or motion.strafe or motion.yaw:
            self.reset()

    def deadline(self, now):
        if not self.active:
            return None
        end = self.started+self.cfg.get('push_approach_max_s', 5.)
        if self.contact:
            end = min(self.contact_at+self.cfg.get('push_max_s', 4.)+1.,
                      now+max(0., self.cfg.get('push_max_s', 4.)-self._power(now)))
        return end

    def _goal_loss_deadline(self):
        duration = self.cfg.get('push_goal_loss_s', 1.5)
        return self.goal_at + (duration if self.contact else min(.75, duration))

    def _dropout_ok(self, now):
        return (self.cfg.get('contact_enabled', True) and self.near_at is not None and
                self.cfg.get('push_dropout_allowance_s', 1.5) > 0 and
                0 <= now-self.near_at <= self.cfg.get('push_dropout_allowance_s', 1.5))

    def _stop(self, reason):
        self.permission = None
        self.reason = reason
        return None, Motion(), reason

    def _hold(self, now, reason):
        self.permission = None
        if self.hold_at is None:
            self.hold_at = now
        if now-self.hold_at >= .65:
            return self._stop(reason+'; reassess')
        self.reason = reason
        return 'COMMITTED_HOLD', Motion(), reason

    def step(self, front, rear, sensor, now, goal, *, initial_ready=False, expected=None, verified_contact=False):
        self.permission = None
        c = self.cfg
        if not self.active:
            if (not initial_ready or goal is None or not goal.navigation_allowed or
                    not goal.valid_for(front, rear, now) or not scoring_aligned(front.ball, goal, c)):
                return None, Motion(), 'Push: waiting for live initial scoring alignment'
            self.started, self.team, self.order = now, sensor.team, goal.order
            self.goal_at = goal.evidence_timestamp
        if not self._physical(front, rear, sensor, now):
            return self._stop('Push stopped: unsafe or stale inputs')
        if now >= self.deadline(now):
            return self._stop('Push interval complete: reassess')
        if not self._visible(front):
            return self._hold(now, 'Push held: ball missing or outside push corridor')
        live_goal = goal is not None and goal.navigation_allowed and goal.valid_for(front, rear, now, self.order)
        if live_goal:
            if not self._aligned(front.ball, goal):
                return self._stop('Push: scoring line needs correction')
            self.goal_at = max(self.goal_at, goal.evidence_timestamp)
        self.goal_until = (max(goal.expires_at, self._goal_loss_deadline())
                           if live_goal else self._goal_loss_deadline())
        if now >= self.goal_until:
            return self._stop('Push: goal visibility allowance expired')
        kind, d = _sample(sensor, now, c)
        near = max(contact_entry_limit(c), c.get('push_contact_cm', 7.)+c.get('stop_margin_cm', 1.))
        same = self._same(front)
        if self.contact and (not same or not self._close(front)):
            return self._stop('Push stopped: close ball track changed')
        if kind == 'range' and d <= near:
            # Full metric ball or stable clipped close-ball/near-range pairs.
            # No near permission from a ground return or a lone invalid sample.
            metric = number(expected) and abs(d-expected) <= 100*c.get('tof_camera_difference_tolerance_m', .12)
            clipped = getattr(front.ball, 'close_visible', False)
            if not self.contact and self._close(front) and (metric or clipped) and abs(front.ball.x) <= .25:
                pair = (front.frame_timestamp, sensor.tof_raw_timestamp)
                if (self.near_pair is None or not same or
                        pair[0]-self.near_pair[0] > c.get('search_frame_max_age_s', .4) or
                        pair[1]-self.near_pair[1] > c.get('relative_orbit_tof_max_age_s', .25)):
                    self.near_count = 1
                    self.near_pair = pair
                elif pair[0] > self.near_pair[0] and pair[1] > self.near_pair[1]:
                    self.near_count += 1
                    self.near_pair = pair
                if self.near_count >= 2 or verified_contact:
                    self.contact = True
                    self.contact_at = now
                    self.output_forward = False
                    self.output_at = now
            elif not self.contact:
                self.near_pair, self.near_count = None, 0
            if self.contact:
                self.near_at = sensor.tof_raw_timestamp
        elif (not self.contact and kind == 'blind' and verified_contact and self._close(front)):
            # The strict existing tracker may already have proved contact
            # before the game selected pushing (e.g. an auto kick fallback).
            # Only a real recent near measurement permits this handoff.
            low = getattr(sensor, 'tof_last_valid_cm', None)
            stamp = getattr(sensor, 'tof_last_valid_timestamp', None)
            if number(low) and 0 < low <= near and number(stamp) and 0 <= now-stamp <= c.get('push_dropout_allowance_s', 1.5):
                self.near_at = stamp
                if self._dropout_ok(now):
                    self.contact = True
                    self.contact_at = now
                    self.output_forward = False
                    self.output_at = now
        elif not self.contact:
            self.near_pair, self.near_count = None, 0
        self.last_ball = (front.frame_timestamp, front.ball.x, front.ball.bbox)
        if self.contact:
            if kind == 'range' and d <= near+c.get('contact_range_slack_cm', 2.):
                if d <= near:
                    self.near_at = sensor.tof_raw_timestamp
            elif kind == 'blind' and self._dropout_ok(now):
                pass
            else:
                return self._stop('Push stopped: range no longer supports ball contact')
            state = 'COMMITTED_PUSH'
        else:
            if kind != 'range' or d <= near or (clearance(sensor) or 0.) <= near:
                return self._hold(now, 'Push held: waiting for measured near-ball evidence')
            state = 'COMMITTED_APPROACH'
        speed = c['push_forward']
        if self.contact or (d is not None and d <= c.get('relative_orbit_max_cm', 20.)):
            speed = min(speed, c.get('push_near_forward', .65))
        if not self.contact and kind == 'range':
            distance = min(d, clearance(sensor))
            if self.motion_model is not None and self.motion_model.forward:
                speed = self.motion_model.forward_cap(speed, distance, near, now-sensor.tof_raw_timestamp)
            else:
                speed = uncalibrated_forward_cap(speed, distance, near, c.get('near_approach_forward', speed))
        self.hold_at = None
        self.permission = (front.frame_timestamp, rear.frame_timestamp, sensor.tof_raw_timestamp, speed)
        self.reason = ('Committed push: close ball tracked' if self.contact else 'Committed approach: forward on scoring line')
        if not live_goal:
            self.reason += ' (brief goal dropout)'
        return state, Motion(forward=speed), self.reason

    def valid_for(self, front, rear, sensor, now, motion):
        if motion == Motion():
            return True
        if (not self.active or self.permission is None or not self._physical(front, rear, sensor, now) or
                not self._visible(front) or now >= self.deadline(now) or self.goal_until is None or now >= self.goal_until or
                motion.strafe or motion.yaw or not number(motion.forward) or motion.forward <= 0):
            return False
        f, r, raw, speed = self.permission
        if (f, r, raw) != (front.frame_timestamp, rear.frame_timestamp, sensor.tof_raw_timestamp) or motion.forward > speed+1e-9:
            return False
        kind, d = _sample(sensor, now, self.cfg)
        near = max(contact_entry_limit(self.cfg), self.cfg.get('push_contact_cm', 7.)+self.cfg.get('stop_margin_cm', 1.))
        if self.contact:
            return self._close(front) and (kind == 'range' and d <= near+self.cfg.get('contact_range_slack_cm', 2.) or
                kind == 'blind' and self._dropout_ok(now))
        return kind == 'range' and d > near and clearance(sensor) > near
