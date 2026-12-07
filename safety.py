from __future__ import annotations
from dataclasses import dataclass
import math
from control import Motion
from scoring import ScoringAim
from ball_contact import BallContactEvidence
from proximity import (clearance, close_ball, contact_dropout, number,
                       invalid_return, measured_near, scoring_aligned,
                       final_shot_approach_cutoff,
                       visual_approach as visual_approach_allowed)


@dataclass(frozen=True)
class SafetyResult:
    motion: Motion
    reasons: tuple[str, ...]
    hard_stop: bool = False


def robot_in_path(observation, corridor, padding, ignored=()):
    for robot in observation.robots:
        if id(robot) in ignored:
            continue
        x, _, w, _ = robot.bbox
        left = 2 * x / observation.width - 1 - padding
        right = 2 * (x+w) / observation.width - 1 + padding
        if left < corridor and right > -corridor:
            return True
    return False


def edge_escape(boundaries, speed, front, rear, sensor, corridor, padding, forward_cutoff, *, prefer_lateral=False):
    """Prefer a single translation axis so all four mecanum wheels contribute.

    A front edge calls for reverse, a rear edge for forward. If that axis is
    obstructed or contradictory, try the lateral direction away from the
    active side. The normal SafetyFilter still checks every requested axis.
    """
    fl, fr, rl, rr = (bool(boundaries.get(k)) for k in (
        'ir_front_left', 'ir_front_right', 'ir_rear_left', 'ir_rear_right'))
    at_front, at_rear = fl or fr, rl or rr
    at_left, at_right = fl or rl, fr or rr
    if prefer_lateral and at_left != at_right:
        return Motion(strafe=speed if at_left else -speed)
    if at_front and not at_rear and not robot_in_path(rear, corridor, padding):
        if not (rear.ball and getattr(rear.ball, 'close_visible', False)):
            return Motion(forward=-speed)
    if at_rear and not at_front and not robot_in_path(front, corridor, padding):
        d = clearance(sensor)
        if d is not None and d > forward_cutoff:
            return Motion(forward=speed)
    if at_left != at_right:
        return Motion(strafe=speed if at_left else -speed)
    return Motion()


class EdgeRecovery:
    """If a lone corner remains active, try the other permitted axis.

    An asserted front-left sensor does not distinguish the front edge from
    the left edge. Backward motion may therefore be insufficient. Never
    rotate or select a direction toward an active corner.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.signature = None
        self.started = None

    def prefer_lateral(self, boundaries, now, burst_s):
        signature = tuple(sorted(k for k, v in boundaries.items() if v))
        if not signature:
            self.reset()
            return False
        if self.started is None:
            self.started = now
        self.signature = signature
        return int(max(0., now-self.started) / max(.1, burst_s)) % 2 == 1


class VisualReleaseLatch:
    """Assert immediately; release only after distinct, sustained clear frames.

    A control loop can inspect the same camera observation more than once.
    Those repeated reads never add clearance evidence. Missing or backwards
    timestamps cannot clear an existing restriction.
    """
    def __init__(self, delay, max_gap=.4):
        self.delay = max(0.0, delay)
        self.max_gap = max_gap
        self.active = False
        self.last_stamp = None
        self.clear_since = None
        self.clear_frames = 0

    def invalidate_clear(self):
        """A camera outage breaks the continuous-clear evidence, not the block."""
        self.clear_since = None
        self.clear_frames = 0

    def update(self, asserted, stamp):
        valid_stamp = type(stamp) in (int, float) and math.isfinite(stamp)
        new_frame = valid_stamp and (self.last_stamp is None or stamp > self.last_stamp)
        if new_frame:
            if self.last_stamp is not None and stamp - self.last_stamp > self.max_gap:
                self.invalidate_clear()
            self.last_stamp = stamp
        if asserted:
            self.active = True
            self.clear_since = None
            self.clear_frames = 0
        elif self.active and new_frame:
            if self.clear_since is None:
                self.clear_since = stamp
            self.clear_frames += 1
            if self.clear_frames >= 2 and stamp - self.clear_since + 1e-9 >= self.delay:
                self.active = False
                self.clear_since = None
                self.clear_frames = 0
        return self.active


class SafetyFilter:
    def __init__(self, tof_cfg, auto_cfg, camera_max_age, mode="game", *, rear_enabled=True):
        self.tof_cfg, self.auto_cfg, self.max_age = tof_cfg, auto_cfg, camera_max_age
        self.mode = mode
        self.rear_enabled = bool(rear_enabled)
        self._hat_latches = {
            (camera, rule): VisualReleaseLatch(auto_cfg.get('hat_release_s', .20), camera_max_age)
            for camera in ('front', 'rear')
            for rule in ('path', 'left', 'right', 'large')
        }

    def invalidate_visual_clear(self):
        for latch in self._hat_latches.values():
            latch.invalidate_clear()

    def _hat_constraints(self, name, observation, corridor, padding, approach_ignored=()):
        """Camera-relative restrictions; the rear view is inverted below."""
        lateral_min = self.auto_cfg.get('hat_lateral_min_area_fraction', 0.0)
        frame_area = max(1, observation.width * observation.height)
        lateral_hats = [r for r in observation.robots
                        if getattr(r, 'oversized_hat', False) or getattr(r, 'uncertain_hat', False)
                        or r.area / frame_area >= lateral_min]
        current = {
            'path': robot_in_path(observation, corridor, padding, approach_ignored),
            'left': any(r.x < 0 for r in lateral_hats),
            'right': any(r.x >= 0 for r in lateral_hats),
            'large': any(getattr(r, 'oversized_hat', False) or getattr(r, 'uncertain_hat', False) or r.area / (observation.width * observation.height) >=
                         self.auto_cfg['avoid_stop_hat_area_fraction']
                         for r in observation.robots),
        }
        stamp = getattr(observation, 'frame_timestamp', None)
        return {rule: self._hat_latches[name, rule].update(asserted, stamp)
                for rule, asserted in current.items()}

    def apply(self, req: Motion, sensor, front, rear, front_age, rear_age, *, ball_target_cm=None, push_goal_order=None, push_dropout=False, now=None, obstacle_context=None, hat_approach=False, recovery=None, visual_approach=False, shot_approach_goal_order=None, shot_range_verified=False, scoring_aim=None, contact_evidence=None, shot_approach_cutoff_cm=None, committed_push=None):
        reasons = []
        if not sensor.healthy or not sensor.run_enabled:
            return SafetyResult(Motion(), (sensor.fault or "RUN DISABLED / GPIO ERROR",), True)
        ages = (front_age, rear_age) if self.rear_enabled else (front_age,)
        if any(not math.isfinite(age) or age < 0 or age > self.max_age for age in ages):
            for latch in self._hat_latches.values():
                latch.invalidate_clear()
            return SafetyResult(Motion(), ("STALE CAMERA FRAME",), True)
        if obstacle_context is not None and now is not None:
            front, rear = obstacle_context.views_for(front, rear, now)
        def scoring_target(order):
            if order is None:
                return None
            if (isinstance(scoring_aim, ScoringAim) and
                    scoring_aim.valid_for(front, rear, now, order)):
                return scoring_aim
            return front.goal_for(order)

        f, s, y = req.forward, req.strafe, req.yaw
        b = sensor.boundaries
        if (isinstance(scoring_aim, ScoringAim) and not scoring_aim.navigation_allowed and
                (f or s or y)):
            return SafetyResult(Motion(), ('Remembered goal: stopped pending live geometry',), False)
        if getattr(scoring_aim, 'source', None) == 'penalty_line' and (
                self.mode != 'penalty' or not getattr(sensor, 'penalty_mode', False)):
            return SafetyResult(Motion(), ('PK reference outside penalty mode',), True)
        if self.mode == 'penalty' and (any(b.values()) or f < 0 or s or y):
            return SafetyResult(Motion(), ('PK: straight forward motion only; boundary stop',), True)
        # Only the shared contact tracker can authorize the small, bounded
        # straight seating movement or a verified close-ball push. Repeated
        # safety/output checks do not update it or extend its deadline.
        contact_scope = False
        if contact_evidence is not None:
            contact_scope = (
                self.mode in ('game', 'penalty') and
                isinstance(contact_evidence, BallContactEvidence) and
                isinstance(scoring_aim, ScoringAim) and
                contact_evidence.valid_for(front, rear, sensor, now, scoring_aim) and
                contact_evidence.allows_forward and
                number(req.forward) and 0 <= req.forward <= contact_evidence.forward_limit + 1e-9 and
                not req.strafe and not req.yaw and not any(b.values()))
            if not contact_scope:
                return SafetyResult(Motion(), ('BALL CONTACT: evidence, deadline or motion changed',), False)
        committed_scope = False
        if committed_push is not None and req != Motion():
            from committed_push import CommittedPush
            committed_scope = (self.mode in ('game','penalty') and isinstance(committed_push, CommittedPush) and
                               committed_push.valid_for(front, rear, sensor, now, req))
            if not committed_scope:
                return SafetyResult(Motion(), ('COMMITTED PUSH: evidence or deadline changed',), False)
        range_age = self.tof_cfg['max_sample_age_s']
        range_stamp = getattr(sensor, 'tof_timestamp', None)
        current_range = (clearance(sensor) is not None and number(now) and
                         number(range_stamp) and 0 <= now-range_stamp <= range_age)
        hard_near = measured_near(sensor, now, self.tof_cfg['emergency_stop_cm'], range_age)
        # Only the active controller instance can authorize the bounded
        # straight push. It authenticates entry geometry, stopped-frame
        # evidence, ball identity, current inputs and an immutable time cap.
        # A zero output during the reversal guard is always a permitted stop.
        recovery_scope = False
        if recovery is not None and req != Motion():
            from edge_ball import EdgeBallRecovery
            recovery_scope = (isinstance(recovery, EdgeBallRecovery) and
                              self.mode in ('game', 'penalty') and
                              recovery.push_allowed(front, rear, sensor, now, req))
            if not recovery_scope:
                return SafetyResult(Motion(), ('RECOVERY: ball push evidence changed',), True)
        advance_edge_scope = bool(committed_scope and getattr(committed_push, 'edge_permission', False))
        if any(b.values()):
            y = 0.0  # avoid swinging corners outward
            reasons.append('RECOVERY: bounded boundary-aligned ball push' if recovery_scope or advance_edge_scope else "BOUNDARY: rotation blocked")
            if b.get("ir_front_left"):
                if not (recovery_scope or advance_edge_scope):
                    f = min(f, 0.0)
                s = max(s, 0.0)
            if b.get("ir_front_right"):
                if not (recovery_scope or advance_edge_scope):
                    f = min(f, 0.0)
                s = min(s, 0.0)
            if b.get("ir_rear_left"):
                f = max(f, 0.0); s = max(s, 0.0)
            if b.get("ir_rear_right"):
                f = max(f, 0.0); s = min(s, 0.0)

        corridor = self.auto_cfg["robot_clearance_corridor_fraction"]
        padding = self.auto_cfg["robot_exclusion_padding_fraction"]
        approach_ignored = ()
        if (hat_approach and not contact_scope and obstacle_context is not None and now is not None and
                self.mode in ('ball', 'game', 'penalty') and ball_target_cm is not None and
                push_goal_order is None and req.forward >= 0 and not req.strafe and not req.yaw):
            # A zero output while the release latch settles must not reassert
            # the same far hat on the drivetrain's second safety pass. The
            # explicit flag belongs to planned straight-approach intent; this
            # branch only supplies clearance evidence and never adds motion.
            approach_ignored = obstacle_context.approach_ignored(front, sensor, now, ball_target_cm)
            if approach_ignored:
                reasons.append('Far hat beyond ball stop horizon: approach only')
        front_constraints = self._hat_constraints('front', front, corridor, padding, approach_ignored)
        rear_constraints = self._hat_constraints('rear', rear, corridor, padding)
        if front_constraints['path']:
            f = min(f, 0.0)
            reasons.append("FRONT ROBOT IN PATH")
        if rear_constraints['path']:
            f = max(f, 0.0)
            reasons.append("REAR ROBOT IN PATH")

        # Block toward a visible hat, retaining that restriction briefly after
        # disappearance. Rear camera right corresponds to robot left.
        if front_constraints['right'] or rear_constraints['left']:
            s = min(s, 0.0)
        if front_constraints['left'] or rear_constraints['right']:
            s = max(s, 0.0)
        if any(front_constraints[k] or rear_constraints[k] for k in ('left', 'right')):
            reasons.append("HAT: lateral exclusion")
        if ((any(front_constraints.values()) and not front.robots) or
                (any(rear_constraints.values()) and not rear.robots)):
            reasons.append("HAT: waiting for sustained clear frames")
        # Larger visible hats indicate possible nearby robots. Avoid swinging chassis.
        if front_constraints['large'] or rear_constraints['large']:
            y = 0.0
            reasons.append("LARGE HAT: no rotation")

        if contact_scope or recovery_scope or committed_scope:
            # A newly plausible hat must not be bypassed merely because its
            # ordinary driving confirmation needs one more camera frame.
            pending_hat = False
            for candidate in front.diagnostics.get('hat_rejections', []):
                if candidate.get('reason') != 'awaiting fresh confirmation':
                    continue
                x, _, w, _ = candidate['bbox']
                left = 2*x/front.width - 1 - padding
                right = 2*(x+w)/front.width - 1 + padding
                if left < corridor and right > -corridor:
                    pending_hat = True
                    break
            if (front_constraints['path'] or front_constraints['large'] or
                    rear_constraints['large'] or pending_hat):
                return SafetyResult(Motion(), tuple(reasons +
                    ['BALL CONTACT: hat blocks forward corridor']), False)

        if recovery_scope and not getattr(recovery, 'corridor_only_hats', False) and (
                any(front_constraints.values()) or any(rear_constraints.values())):
            return SafetyResult(Motion(), tuple(reasons + ['RECOVERY: hat blocks ball push']), True)
        if f > 0.0:
            d = clearance(sensor)
            margin = self.tof_cfg.get('stop_margin_cm', 0.0)
            obstacle_cutoff = self.tof_cfg['obstacle_stop_cm'] + margin
            cap = self.tof_cfg['ball_near_max_forward']
            visible_ball = close_ball(front, self.tof_cfg['ball_center_tof_gate'],
                                      self.tof_cfg['min_ball_radius_for_close_tof_px'])
            # Deliberate ball contact is a separate permission, never an
            # exception for ordinary route following or an unavailable range.
            push_goal = scoring_target(push_goal_order)
            pushing = (push_goal_order is not None and self.mode in ('game','penalty') and
                       visible_ball and scoring_aligned(front.ball, push_goal, self.tof_cfg) and
                       not any(b.values()) and not front_constraints['path'] and
                       not front_constraints['large'] and not rear_constraints['large'] and
                       not s and not y)
            approaching = (ball_target_cm is not None and visible_ball and
                           self.mode in ('ball','game','penalty') and not s and not y and
                           not front_constraints['large'] and not rear_constraints['large'])
            approach_cutoff = ball_target_cm + margin if ball_target_cm is not None else obstacle_cutoff
            verified_entry_cutoff = None
            shot_goal = scoring_target(shot_approach_goal_order)
            if (shot_approach_goal_order is not None and
                    not scoring_aligned(front.ball, shot_goal, self.tof_cfg)):
                return SafetyResult(Motion(), tuple(reasons +
                    ['Scoring approach blocked: aiming evidence changed']), False)
            if (approaching and self.mode in ('game', 'penalty') and
                    shot_range_verified and current_range and not any(b.values()) and
                    not req.strafe and not req.yaw and not front_constraints['path'] and
                    scoring_aligned(front.ball, shot_goal, self.tof_cfg)):
                # This narrow permission is rechecked at actuation; BALL and
                # ordinary approach retain their full stopping margin.
                approach_cutoff = final_shot_approach_cutoff(ball_target_cm, margin,
                    self.tof_cfg.get('shoot_distance_tolerance_cm',
                                     self.auto_cfg['shoot_distance_tolerance_cm']))
                # A blind-at-contact mount first approaches a separately
                # configured entry distance. Only its authenticated contact
                # token can continue through the normal hard-near/unknown
                # range limits below.
                if (number(shot_approach_cutoff_cm) and
                        shot_approach_cutoff_cm > self.tof_cfg['emergency_stop_cm']):
                    approach_cutoff = shot_approach_cutoff_cm
                    verified_entry_cutoff = shot_approach_cutoff_cm
            if contact_scope:
                f = min(f, cap, contact_evidence.forward_limit)
                reasons.append('Verified ball seating' if contact_evidence.phase == 'seating'
                               else 'Verified ball-contact push')
            elif committed_scope and (committed_push.contact or getattr(committed_push,'seating',False)):
                f = min(f, cap, committed_push.cfg.get('push_near_forward', .65))
                reasons.append('Committed push: current near-ball evidence')
            elif recovery_scope:
                f = min(f, cap, recovery.push_speed)
                reasons.append('Bounded offensive edge advance' if getattr(recovery, 'corridor_only_hats', False) else 'Verified bounded ball-recovery push')
            elif hard_near:
                f = 0.0
                reasons.append('Measured emergency-near return: forward blocked')
            elif d is None:
                if (visual_approach and self.mode in ('ball', 'game', 'penalty') and
                        ball_target_cm is not None and push_goal_order is None and
                        not req.strafe and not req.yaw and not any(b.values()) and
                        not any(front_constraints.values()) and not any(rear_constraints.values()) and
                        visual_approach_allowed(sensor, front, now, max_age=range_age,
                            gate=self.tof_cfg['ball_center_tof_gate'],
                            near_radius=self.tof_cfg['min_ball_radius_for_close_tof_px'],
                            near_cm=obstacle_cutoff,
                            memory_s=self.tof_cfg.get('recent_low_hold_s', .60))):
                    f = min(f, cap)
                    reasons.append('Camera-guided ball approach; ToF out of range')
                elif (pushing and push_dropout and now is not None and contact_dropout(sensor, front, now,
                        self.tof_cfg.get('push_target_cm', self.auto_cfg['ball_only_target_cm'])+margin,
                        self.tof_cfg.get('push_contact_dropout_s', .50), self.tof_cfg['max_sample_age_s'])):
                    f = min(f, cap)
                    reasons.append('Brief established ball-contact dropout')
                else:
                    f = 0.0
                    reasons.append('ToF unknown: forward blocked')
            elif d < self.tof_cfg['min_valid_cm']:
                f = 0.0
                reasons.append('ToF below valid range: forward blocked')
            elif (approaching and not pushing and
                  d <= approach_cutoff):
                # The calibrated ball stop may be farther away than ordinary
                # obstacle clearance. Enforce it independently; established
                # contact and deliberate push permissions were handled above.
                f = 0.0
                reasons.append('Ball stop margin')
            elif d <= max(obstacle_cutoff, verified_entry_cutoff or 0.):
                if pushing:
                    f = min(f, cap)
                    reasons.append('Controlled visible-ball push')
                elif approaching and d > max(approach_cutoff, self.tof_cfg['emergency_stop_cm']):
                    f = min(f, cap)
                    reasons.append('Confirmed close ball: continuous near speed')
                else:
                    f = 0.0
                    reasons.append('Ball stop margin' if approaching else 'ToF obstacle clearance')
            if d is not None and d <= self.tof_cfg.get('near_speed_distance_cm', obstacle_cutoff):
                f = min(f, cap)
        # Push permission can never be used to authorize sideways motion or
        # rotation. If the controller requested a push but evidence changed,
        # stop all axes rather than let a mixed command fall through.
        if push_goal_order is not None and (req.forward <= 0 or req.strafe or req.yaw or
                not scoring_aligned(front.ball, scoring_target(push_goal_order), self.tof_cfg) or
                not close_ball(front, self.tof_cfg.get('ball_image_tolerance', .15),
                    self.tof_cfg['min_ball_radius_for_close_tof_px']) or any(b.values()) or
                front_constraints['path'] or front_constraints['large'] or rear_constraints['large']):
            return SafetyResult(Motion(), tuple(reasons + ['PUSH blocked: alignment or clearance']), False)

        return SafetyResult(Motion(f,s,y), tuple(reasons), False)
