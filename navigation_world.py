from __future__ import annotations
import math
from control import Motion, PIDController
from field import wrap_angle_deg, world_to_body, heading_toward, normalize, distance
from navigation import NavOutput, SearchTurn
from proximity import clearance, close_ball, fresh, recent_low, number, visual_approach, scoring_aligned, final_shot_approach_cutoff, views_fresh, oldest_view_stamp, required_views
from safety import robot_in_path
from offensive_edge import OffensiveEdgeRecovery, attack_direction
from ball_contact import contact_entry_limit
from committed_push import CommittedPush, STATES as COMMITTED_STATES
from motion_model import uncalibrated_forward_cap


def clamp(value, limit):
    return max(-limit, min(limit, value))


class WorldNavigator:
    # Normal orbit keeps its strafe direction and gently corrects the arc
    # from live bearing. It never chases the midpoint with alternating turns.
    # Each block is a decision checkpoint, NOT a stop. Periodic straight
    # blocks keep rotation from hiding a stalled sideways drive in vision.
    ORBIT_STRAFE_COMMIT_S = .70
    ORBIT_YAW_PULSE_S = .20
    ORBIT_ENTRY_MIN_PULSE_S = .05
    ORBIT_ENTRY_SETTLE_S = .20
    ORBIT_ENTRY_RECENTER_GRACE_S = .20
    ORBIT_PHASE_WALL_S = 1.4
    ORBIT_ENTRY_NO_PROGRESS_S = 1.0
    ORBIT_ENTRY_CENTER_MAX_S = 4.0
    ORBIT_ENTRY_PROGRESS_X = .04
    ORBIT_STRAIGHT_CHECK_EVERY = 3
    ORBIT_STRAFE_OUTER_X = .75
    ORBIT_INWARD_X = .92
    ORBIT_FINISH_X = .45
    ORBIT_FINISH_LINE = .16
    ORBIT_FINISH_HOLD_S = .10
    ORBIT_MAX_S = 10.0
    ORBIT_BLOCK_SWITCH_S = .45
    ORBIT_DRIFT_CONFIRM_S = .20
    ORBIT_OFFAXIS_FAR_S = 1.0

    def __init__(self, pid_cfg, nav_cfg, planner_cfg, field, team_cfg, *, motion_model=None):
        self.motion_model = motion_model
        self.cfg, self.plan_cfg, self.field, self.teams = nav_cfg, planner_cfg, field, team_cfg
        self.pid_forward = PIDController(pid_cfg['forward'])
        self.pid_strafe = PIDController(pid_cfg['strafe'])
        self.pid_yaw = PIDController(pid_cfg['yaw'])
        # The robot has no wheel feedback. Camera edges and quantized range
        # changes are poor derivative signals; allow world-mode tuning without
        # changing the diagnostic controllers' settings.
        for axis in ('forward', 'strafe', 'yaw'):
            getattr(self, 'pid_' + axis).kd = nav_cfg.get(
                'pid_' + axis + '_kd', pid_cfg[axis].get('kd', 0.))
        self.reset()

    def reset(self):
        self.state = 'REL_SEARCH'
        self._penalty_finished = False
        self.committed_push = CommittedPush(self.cfg, motion_model=self.motion_model)
        # A PK contact maneuver starts with either powered seating or a
        # confirmed push. Lost evidence ends that one attempt in both cases.
        self._penalty_contact_started = False
        self.nav_mode = 'RELATIVE'
        self.good_pose_since = None
        self.has_used_relative = False
        self.last_guard_reason = 'not evaluated'
        self.last_shot_tof_cm = None
        self.ball_absent_since = None
        self.ready_since = None
        self.relative_preaim_since = None
        self._score_since = self._score_stamp = self._score_last_confirmed = None
        self._score_source = None
        self.scoring_source = 'none'
        self.scoring_landmark_camera = None
        self.scoring_navigation_allowed = True
        self._score_capture_started = None
        self._score_capture_first = self._score_capture_stamp = None
        self._score_capture_source = None
        self._score_capture_retry_at = 0.
        self.front_candidate_since = None
        self.heading_ready_since = None
        self.path = []
        self.path_time = float('-inf')
        self.path_goal = None
        self.ball_for_path = None
        self.route_variant = 0
        self._search = SearchTurn(self.cfg.get('search_direction', 1))
        self._searching_for_ball = False
        self._last_front_seen = None
        self._candidate_stamp = None
        self._candidate_frames = 0
        self._close_seen = None
        self._orbit_backoff_started = None
        self._orbit_backoff_blocked = False
        self._orbit_backoff_retry_at = 0.
        self._orbit_side = self._search.direction
        self._orbit_active = False
        self._orbit_started = None
        self._orbit_retry_at = 0.
        self._orbit_block_since = None
        self._orbit_block_stamp = None
        self._orbit_drift_since = self._orbit_drift_stamp = None
        self._orbit_side_reason = 'initial search direction'
        self._orbit_entry_reason = 'not started'
        self._final_range_wait_since = None
        self._orbit_final_aim = False
        self._orbit_steps = 0
        self._orbit_line_since = self._orbit_line_stamp = None
        self._orbit_line_source = None
        self._orbit_centering = False
        self._orbit_center_sign = 0
        self._orbit_strafe_since = None
        self._orbit_strafe_direction = 0
        self._orbit_arc_base_yaw = 0.
        self._orbit_arc_yaw = 0.
        self._orbit_arc_powered_s = 0.
        self._orbit_center_since = None
        self._orbit_center_wait_stamp = None
        self._orbit_center_pulse_s = self.ORBIT_YAW_PULSE_S
        self._orbit_center_speed = None
        self._reset_orbit_entry_center()
        self._orbit_powered_s = 0.
        self._orbit_generation = 0
        self._orbit_feedback_available = False
        self._orbit_output_time = None
        self._orbit_output_motion = Motion()
        self._orbit_output_generation = -1
        self._orbit_recovering = False
        self._orbit_recovery_since = None
        self._orbit_frame_stamps = {'front': None, 'rear': None}
        self._orbit_frame_counts = {'front': 0, 'rear': 0}
        self._orbit_unstick_until = 0.
        self._orbit_unstick_pause_until = 0.
        self._edge_orbit_side = None
        self._orbit_expected_cm = None
        self.edge_ball = OffensiveEdgeRecovery(self.cfg, game=True)
        self.landmark_candidate_since = None
        self.missing_front_since = None
        self.guard_blocked_since = None
        self.progress_anchor = None
        self.progress_since = None
        self.recovery_until = 0.0
        self.hold_since = None
        self._shot_hold_mode = None
        self.last_shot_ball = None
        self.fault = ''
        self.rearmed = True
        self.shots_for_ball = 0
        self._push_fallback = False
        self._push_since = None
        self._push_started = None
        self._push_stamp = None
        self._push_pause_until = 0.0
        self._push_range_missing_since = None
        self._coarse_since = None
        self._coarse_stamp = None
        self._coarse_frames = 0
        self._coarse_recenter_since = None
        self._reset_final_alignment()
        for pid in (self.pid_forward, self.pid_strafe, self.pid_yaw):
            pid.reset()

    def invalidate_visual_evidence(self):
        """Require new alignment after vision loss; preserve kicker/shot history."""
        self.committed_push.reset()
        self.ready_since = None
        self.relative_preaim_since = None
        self._clear_score_line()
        self.heading_ready_since = None
        # Stopped recovery skips step(), so wall time in the camera outage
        # cannot establish ball departure or a continuously trusted pose.
        self.ball_absent_since = None
        self.good_pose_since = None
        # An outage breaks the burst and requires a fresh, steady stream before
        # recovery. It does not leave the navigator permanently latched off.
        self._orbit_backoff_started = None
        self._orbit_backoff_blocked = False
        self._orbit_unstick_until = 0.
        self._clear_orbit_phase()
        self._reset_orbit_entry_center()
        self._orbit_final_aim = False
        self._reset_final_alignment()
        self._orbit_unstick_pause_until = 0.
        self.edge_ball.suspend_visual_evidence()
        self._orbit_recovering = True
        self._orbit_recovery_since = None
        self._orbit_frame_counts = {'front': 0, 'rear': 0}
        # Do not reset shot counters or release a mechanical fault/cooldown.

    def _state(self, name):
        if name not in COMMITTED_STATES and self.committed_push.active:
            self.committed_push.reset()
        if self.state != name:
            if name not in ('REL_ALIGN', 'FINAL_ALIGN', 'READY_NO_KICK'):
                self._reset_final_alignment()
            if name != 'REL_ORBIT_SCORE_CHECK':
                self._score_capture_started = None
                self._score_capture_first = self._score_capture_stamp = None
                self._score_capture_source = None
            if name not in ('REL_ALIGN', 'FINAL_ALIGN', 'READY_NO_KICK'):
                self._final_range_wait_since = None
            if name in ('REL_REACQUIRE', 'REL_CONFIRM_FRONT'):
                self._orbit_line_since = self._orbit_line_stamp = None
                self._orbit_drift_since = self._orbit_drift_stamp = None
                self._orbit_block_since = self._orbit_block_stamp = None
            if not name.startswith('REL_ORBIT_') and name not in ('REL_REACQUIRE', 'REL_CONFIRM_FRONT'):
                self._orbit_active = False
                self._orbit_started = None
                self._orbit_block_since = self._orbit_block_stamp = None
                self._orbit_drift_since = self._orbit_drift_stamp = None
                self._orbit_line_since = self._orbit_line_stamp = None
                if name != 'REL_ALIGN':
                    self._orbit_final_aim = False
            self._orbit_powered_s = 0.
            self._orbit_generation += 1
            if name != 'REL_ORBIT_STRAFE':
                self._orbit_strafe_since = None
                self._orbit_strafe_direction = 0
                self._orbit_arc_base_yaw = 0.
                self._orbit_arc_yaw = 0.
                self._orbit_arc_powered_s = 0.
            if name != 'REL_ORBIT_CENTER':
                self._orbit_centering = False
                self._orbit_center_sign = 0
                self._orbit_center_since = None
                self._orbit_center_wait_stamp = None
                self._orbit_center_pulse_s = self.ORBIT_YAW_PULSE_S
                self._orbit_center_speed = None
                # Preserve the entry budget through unsuccessful approach handoffs.
                if name not in ('REL_ORBIT_APPROACH', 'REL_ORBIT_VISUAL_APPROACH'):
                    self._reset_orbit_entry_center()
            self.state = name
            self.front_candidate_since = None
            self._candidate_stamp = None
            self._candidate_frames = 0
            self._coarse_since = self._coarse_stamp = None
            self._coarse_frames = 0
            self._coarse_recenter_since = None
            self.ready_since = None
            self.relative_preaim_since = None
            self.heading_ready_since = None
            self.progress_anchor = None
            self.progress_since = None
            self.missing_front_since = None
            self.guard_blocked_since = None
            for pid in (self.pid_forward, self.pid_strafe, self.pid_yaw):
                pid.reset()

    def _out(self, motion=Motion(), reason='', fire=False):
        if (not self.scoring_navigation_allowed and motion != Motion() and self.state in (
                'REL_ALIGN', 'FINAL_ALIGN', 'CONTACT_SEAT', 'PUSH_CONTACT',
                'PUSH_APPROACH', 'PUSH_BALL', 'PUSH_CONTACT_DROPOUT')):
            motion = Motion()
            fire = False
            reason = 'Goal briefly hidden: hold still for a live scoring reference'
        if (self.scoring_source == 'rear_goal' and self.state in (
                'REL_ALIGN', 'FINAL_ALIGN', 'REL_ORBIT_SCORE_CHECK', 'READY_NO_KICK',
                'WAIT_KICK', 'CONTACT_SEAT', 'PUSH_APPROACH', 'PUSH_BALL',
                'PUSH_CONTACT',
                'PUSH_WAIT', 'PUSH_PAUSE')):
            reason += ' [rear goal]'
        elif self.scoring_source == 'partial_goal':
            reason += f' [{self.scoring_landmark_camera} single-marker goal]'
        elif self.scoring_source == 'goal_memory':
            reason += ' [stationary goal hold]'
        return NavOutput(motion, reason, fire, self.state)


    def _forget_route(self):
        self.path = []
        self.path_time = float('-inf')
        self.path_goal = None
        self.ball_for_path = None


    def on_kick_started(self, now):
        """Called only AFTER the physical kicker accepted a cycle."""
        self.shots_for_ball += 1

    def on_kick_result(self, succeeded, now):
        self.ball_absent_since = None
        self.rearmed = False
        self.hold_since = now
        self._shot_hold_mode = 'HOLD_AFTER_SHOT' if succeeded else None
        self._state('HOLD_AFTER_SHOT' if succeeded else 'FAULT')
        if not succeeded:
            self.fault = 'Kicker fault; operator inspection required'

    def on_kick_denied(self, now, reason=''):
        # No shot happened. Never wait for ball displacement after a denial.
        self.rearmed = True
        self._shot_hold_mode = None
        self.recovery_until = now + self.cfg['denied_kick_retry_s']
        self._state('SHOT_DENIED')

    def _post_shot_step(self, world, front, rear, snapshot, now):
        """Advance shot locks independently of the current recovery state.

        An IR escape may temporarily own motion without erasing cooldown or
        retry history. Camera loss never counts as the ball leaving, and the
        robot's own edge movement does not establish visual/range departure.
        """
        if self._shot_hold_mode is None:
            return None
        age = self.cfg.get('search_frame_max_age_s', .4)
        current = views_fresh(front, rear, now, age)
        recovering = self.edge_ball.active or any(snapshot.boundaries.values())
        moved = False
        if current:
            pose_method = getattr(world, 'trusted_pose', world.pose)
            pose = pose_method(now)
            ball = world.active_ball(now) if pose is not None else None
            moved = (self.last_shot_ball is not None and ball is not None and
                     distance(ball.position(now), self.last_shot_ball) > self.cfg['post_shot_moved_m'])
        if current and not recovering and front.ball is None:
            if self.ball_absent_since is None:
                self.ball_absent_since = now
        else:
            self.ball_absent_since = None
        held = self.hold_since is not None and now-self.hold_since >= self.cfg['post_shot_hold_s']
        if self.ball_absent_since is not None and now-self.ball_absent_since >= .55:
            moved = True
        measured = self._orbit_range(snapshot, now) if current and not recovering else None
        if (self.last_shot_tof_cm is not None and measured is not None and
                abs(measured-self.last_shot_tof_cm) > 12):
            moved = True
        if moved and held:
            self.shots_for_ball = 0
            self._push_fallback = False
            self.rearmed = True
            self._shot_hold_mode = None
            return 'SEARCH_BALL', 'Post-shot ball departure confirmed: reacquire'
        if self._shot_hold_mode == 'SHOT_RETRY_LOCK':
            return 'SHOT_RETRY_LOCK', 'Repeated kick at unmoved ball blocked; wait for ball movement/reset'
        if self.hold_since is not None and now-self.hold_since >= self.cfg['post_shot_retry_s']:
            if self.cfg.get('score_method') == 'auto':
                self._push_fallback = True
                self.rearmed = True
                self._shot_hold_mode = None
                self._forget_route()
                return 'REL_ALIGN', 'Completed kick did not move ball: recheck for push fallback'
            if self.shots_for_ball < self.cfg['max_shots_same_ball']:
                self.rearmed = True
                self._shot_hold_mode = None
                return 'FINAL_ALIGN', 'Post-shot retry: recheck current ball alignment'
            self._shot_hold_mode = 'SHOT_RETRY_LOCK'
            return 'SHOT_RETRY_LOCK', 'Kick attempts exhausted for this unmoved ball'
        return 'HOLD_AFTER_SHOT', 'Post-shot cooldown; checking whether ball moved'


    def _clear_score_line(self):
        self._score_since = self._score_stamp = self._score_last_confirmed = None
        self._score_source = None

    def _reset_final_alignment(self):
        self._align_phase = None
        self._align_axis = None
        self._align_sign = 0
        self._align_started = None
        self._align_duration = 0.
        self._align_speed = 0.
        self._align_powered_s = 0.
        self._align_generation = 0
        self._align_output_generation = -1
        self._align_output_time = None
        self._align_output_active = False
        self._align_stopped_at = None
        self._align_source = None
        self._align_progress_at = None
        self._align_progress_error = None
        self._align_progress_stamp = None

    def _align_pending_powered(self, now):
        if (self._align_output_time is None or not self._align_output_active or
                self._align_output_generation != self._align_generation):
            return 0.
        dt = now-self._align_output_time
        # This is an upper power budget, not evidence of physical progress.
        # A delayed control tick cannot erase time with the PWM still active.
        return max(0., dt)

    def _stop_final_alignment_pulse(self):
        if self._align_phase == 'drive':
            self._align_phase = 'observe'
            self._align_stopped_at = None
            # Moving images cannot count toward scoring stability.
            self._clear_score_line()
            self.ready_since = None

    def final_alignment_settled(self, front, rear, goal, now):
        """A correction must stop before fresh observations can authorize scoring."""
        if self._align_phase == 'drive':
            if scoring_aligned(front.ball, goal, self.cfg):
                self._stop_final_alignment_pulse()
            return False
        if self._align_phase != 'observe':
            return True
        stopped = self._align_stopped_at
        if (stopped is None or now-stopped < self.cfg.get('final_align_pause_s', .12) or
                goal is None or not goal.valid_for(front, rear, now) or
                not views_fresh(front, rear, now, self.cfg.get('search_frame_max_age_s', .4)) or
                min(oldest_view_stamp(front, rear), goal.evidence_timestamp) <= stopped):
            return False
        self._align_phase = None
        self._align_axis = None
        self._align_sign = 0
        self._align_source = None
        return True

    def final_alignment_motion_allowed(self, state, motion, front, rear, now):
        """Recheck a pulse at actual output time, after planning and I/O work."""
        if state not in ('REL_ALIGN', 'FINAL_ALIGN') or self._align_phase is None:
            return True
        if motion == Motion():
            return True
        if self._align_phase != 'drive':
            return False
        active = (not motion.forward and
            (self._align_axis == 'strafe' and not motion.yaw and motion.strafe*self._align_sign > 0 or
             self._align_axis == 'yaw' and not motion.strafe and motion.yaw*self._align_sign > 0))
        age = self.cfg.get('search_frame_max_age_s', .4)
        expired = (self._align_started is None or
            now-self._align_started >= self.cfg.get('final_align_pulse_wall_s', .60) or
            self._align_powered_s+self._align_pending_powered(now)+1e-9 >= self._align_duration)
        if expired or not views_fresh(front, rear, now, age):
            self._stop_final_alignment_pulse()
            return False
        return bool(active)

    def _final_alignment_step(self, front, rear, goal, now, *, heading_error=None):
        """Use one effective axis, then inspect images captured after its stop."""
        age = self.cfg.get('search_frame_max_age_s', .4)
        if (goal is None or front.ball is None or not goal.valid_for(front, rear, now) or
                not views_fresh(front, rear, now, age)):
            self._stop_final_alignment_pulse()
            return self._out(reason='Final aim: waiting for ball and scoring reference')
        if not getattr(goal, 'navigation_allowed', True):
            self._stop_final_alignment_pulse()
            return self._out(reason='Final aim: hold still until live goal geometry returns')
        ball_x, goal_x = front.ball.x, goal.x
        ball_gate = self.cfg['ball_image_tolerance']
        goal_gate = self.cfg['goal_image_tolerance']
        line_gate = self.cfg['ball_goal_alignment_tolerance']
        line_error = ball_x-goal_x
        heading_gate = self.cfg['goal_heading_tolerance_deg']
        # A rear/partial pose can reject the shot opening even while the
        # wider image gates pass. Its live ball-to-goal heading supplies the
        # remaining correction; otherwise final aim would repeatedly stop
        # with no axis selected until the no-progress recovery fired.
        geometry_heading = getattr(goal, 'heading_error_deg', None)
        geometry_turn = (not getattr(goal, 'shooting_line_clear', True) and
                         number(geometry_heading) and abs(geometry_heading) > .5)
        if geometry_turn:
            heading_error = geometry_heading
            heading_gate = .5
        error = (max(0., abs(ball_x)-ball_gate)+max(0., abs(goal_x)-goal_gate)+
                 max(0., abs(line_error)-line_gate))
        if heading_error is not None:
            error += max(0., abs(heading_error)-heading_gate)/90.
        if self._align_progress_at is None:
            self._align_progress_at = now
            self._align_progress_error = error
        elif (self._align_phase is None and self._align_stopped_at is not None and
                goal.evidence_timestamp > self._align_stopped_at and
                goal.evidence_timestamp != self._align_progress_stamp and
                error < self._align_progress_error-self.cfg.get('final_align_progress_x', .03)):
            self._align_progress_at = now
            self._align_progress_error = error
            self._align_progress_stamp = goal.evidence_timestamp
        if now-self._align_progress_at >= self.cfg.get('final_align_no_progress_s', 2.5):
            self._stop_final_alignment_pulse()
            if self.request_motion_recovery(now):
                self._orbit_side_reason = 'final alignment made no fresh progress'
            return self._out(reason='Final aim: no fresh progress; bounded recovery')
        if self._align_phase == 'observe':
            if not self.final_alignment_settled(front, rear, goal, now):
                return self._out(reason='Final aim: stopped for fresh observations')
            # Evaluate progress from this first post-stop observation next tick.
            return self._out(reason='Final aim: fresh stopped view acquired')
        if abs(goal_x) > goal_gate:
            axis, axis_error = 'yaw', goal_x
        elif heading_error is not None and abs(heading_error) >= heading_gate:
            axis, axis_error = 'yaw', heading_error/90.
        elif abs(ball_x) > ball_gate or abs(line_error) > line_gate:
            axis = 'strafe'
            # Correct the ball's individual gate even when the goal happens
            # to lie slightly farther out on the same side of the image.
            axis_error = ball_x if abs(ball_x) > ball_gate else line_error
        else:
            self._stop_final_alignment_pulse()
            reason = ('Final aim: scoring geometry rejected; stopped'
                      if not getattr(goal, 'shooting_line_clear', True) else
                      'Final aim: holding scoring geometry')
            return self._out(reason=reason)
        sign = 1 if axis_error > 0 else -1
        if self._align_phase == 'drive':
            changed = (axis != self._align_axis or sign != self._align_sign or
                       goal.source_key != self._align_source)
            done = (self._align_powered_s+self._align_pending_powered(now)+1e-9 >= self._align_duration or
                    now-self._align_started >= self.cfg.get('final_align_pulse_wall_s', .60))
            if changed or done:
                self._stop_final_alignment_pulse()
                return self._out(reason='Final aim: stopped for fresh observations')
        else:
            self._align_phase = 'drive'
            self._align_axis, self._align_sign = axis, sign
            self._align_started = now
            self._align_source = goal.source_key
            self._align_generation += 1
            self._align_powered_s = 0.
            minimum = self.cfg.get('final_align_pulse_min_s', .08)
            maximum = self.cfg.get('final_align_pulse_max_s', .16)
            self._align_duration = minimum+(maximum-minimum)*min(1., abs(axis_error)/.50)
            axis_cap = self.cfg['max_final_strafe' if axis == 'strafe' else 'max_final_yaw']
            self._align_speed = min(axis_cap, self.cfg.get('final_align_'+axis+'_speed', axis_cap))
            if axis == 'yaw' and self.motion_model is not None:
                # The branch above chooses goal x first, then a metric heading
                # error. Only the latter is already expressed in degrees.
                degrees = (abs(heading_error) if abs(goal_x) <= goal_gate and heading_error is not None
                           else self.motion_model.bearing_deg(goal_x))
                calibrated = self.motion_model.yaw_pulse(sign, degrees, axis_cap, maximum)
                if calibrated is not None:
                    self._align_speed, self._align_duration = calibrated
        return self._out(Motion(**{axis: sign*self._align_speed}), 'Final aim: '+axis+' pulse')

    def _scoring_aim(self, world, front, rear, snapshot, now):
        """Resolve explicit current aim evidence; never synthesize a camera goal."""
        goal = world.scoring_aim(snapshot.team, front, rear, snapshot, now,
                                 self.cfg, self.teams)
        order = self.teams[snapshot.team]['attack_goal_order']
        if goal is not None and not goal.valid_for(front, rear, now, order):
            goal = None
        self.scoring_source = goal.source if goal is not None else 'none'
        self.scoring_landmark_camera = getattr(goal, 'landmark_camera', None)
        self.scoring_navigation_allowed = getattr(goal, 'navigation_allowed', True)
        return goal


    def _contact_evidence(self, world, front, rear, snapshot, now, goal):
        """Read shared evidence; navigation never invents contact from None."""
        factory = getattr(world, 'ball_contact_evidence', None)
        if not callable(factory) or goal is None:
            return None
        contact = factory(front, rear, snapshot, now, self.cfg, aim=goal)
        if contact is None or not contact.valid_for(front, rear, snapshot, now, goal):
            return None
        return contact


    def _final_approach(self, world, front, snapshot, now, aligned, face_ready, goal, *, range_verified=False):
        """Forward-only approach to numeric firing range or contact entry."""
        d = clearance(snapshot)
        target = self.cfg['shoot_tof_cm'] + self.cfg.get('stop_margin_cm', 0.0)
        if (range_verified and scoring_aligned(front.ball, goal, self.cfg) and
                fresh(front, now, self.cfg.get('relative_orbit_frame_max_age_s', .4))):
            target = final_shot_approach_cutoff(self.cfg['shoot_tof_cm'],
                self.cfg.get('stop_margin_cm', 0.), self.cfg['shoot_distance_tolerance_cm'])
            if self.cfg.get('contact_mode', 'auto') == 'blind':
                target = contact_entry_limit(self.cfg)
        if not aligned or not face_ready or d is None or d <= target:
            return 0.0
        # At near range require a plausible close ball. The safety layer
        # independently enforces the non-ball obstacle clearance and cap.
        expected = world.front_ball_expected_tof_cm(front, self.cfg)
        if d <= self.cfg.get('push_contact_cm', 10.)+self.cfg.get('stop_margin_cm', 0.):
            if not close_ball(front, .15, self.cfg['relative_min_ball_radius_px']):
                return 0.0
            if (expected is not None and abs(d-expected) > 100*self.cfg['tof_camera_difference_tolerance_m']):
                return 0.0
        value = self.pid_forward.update((d-target)/100., now)
        speed = min(self.cfg['max_final_forward'], max(self.cfg.get('push_forward', .50), value))
        return self._measured_forward_cap(speed, d, target, snapshot, now)

    def _measured_forward_cap(self, speed, d, target, snapshot, now):
        stamp = getattr(snapshot, 'tof_raw_timestamp', None)
        if (not number(stamp) or
                not 0 <= now-stamp <= self.cfg.get('relative_orbit_tof_max_age_s', .25) or
                getattr(snapshot, 'tof_status', None) != 'valid'):
            return speed
        if self.motion_model is not None and self.motion_model.forward:
            return self.motion_model.forward_cap(speed, d, target, now-stamp)
        return uncalibrated_forward_cap(speed, d, target, self.cfg.get('near_approach_forward', speed))

    def orbit_limits(self):
        """Requested ToF band, with only the configured hard clearance floor.

        ToF measures from its own face, not the robot centre. The old hidden
        18 cm minimum and 5 cm band expansion made 10--20 cm impossible.
        """
        hard = max(0., float(self.cfg.get('relative_orbit_hard_min_cm', 4.)))
        low = max(hard, float(self.cfg.get('relative_orbit_min_cm', 10.)))
        high = max(low, float(self.cfg.get('relative_orbit_max_cm', 20.)))
        return low, high

    def _clear_orbit_phase(self):
        self._orbit_strafe_since = None
        self._orbit_strafe_direction = 0
        self._orbit_arc_base_yaw = 0.
        self._orbit_arc_yaw = 0.
        self._orbit_arc_powered_s = 0.
        self._orbit_centering = False
        self._orbit_center_sign = 0
        self._orbit_center_since = None
        self._orbit_center_wait_stamp = None
        self._orbit_center_pulse_s = self.ORBIT_YAW_PULSE_S
        self._orbit_center_speed = None
        self._orbit_powered_s = 0.
        self._orbit_generation += 1
        self._orbit_line_since = self._orbit_line_stamp = None
        self._orbit_line_source = None

    def _reset_orbit_entry_center(self):
        # This budget belongs to the whole entry maneuver, not each pulse.
        self._orbit_entry_center_started = None
        self._orbit_entry_center_anchor = None
        self._orbit_entry_center_frame = None
        self._orbit_entry_center_powered = 0.
        self._orbit_entry_center_total_powered = 0.

    def on_motion_applied(self, requested, applied, now=None):
        """Account for the PREVIOUS motor output's time, never requested time.

        The runtime passes effective_body after all safety, minimum-torque and
        reversal decisions. A nonzero value is commanded wheel output, not an
        encoder claim that the chassis moved. Elapsed time consumes the pulse
        budget even when processing is delayed: the previous PWM stays active
        until the runtime reports its stop.
        """
        if now is None or not number(now):
            return
        self.edge_ball.on_motion_applied(requested, applied, now)
        self.committed_push.on_motion_applied(applied, now)
        if self._orbit_output_time is not None and now < self._orbit_output_time:
            return
        self._align_powered_s += self._align_pending_powered(now)
        self._align_output_active = bool(self._align_phase == 'drive' and
            not applied.forward and
            (self._align_axis == 'strafe' and not applied.yaw and applied.strafe*self._align_sign > 0 or
             self._align_axis == 'yaw' and not applied.strafe and applied.yaw*self._align_sign > 0))
        self._align_output_time = now
        self._align_output_generation = self._align_generation
        if self._align_phase == 'observe':
            if applied == Motion():
                if self._align_stopped_at is None:
                    self._align_stopped_at = now
            else:
                self._align_stopped_at = None
        self._orbit_feedback_available = True
        if self.state in ('REL_ORBIT_APPROACH', 'REL_ORBIT_VISUAL_APPROACH') and applied.forward > 0:
            # Only a real forward output completes the centering handoff.
            self._reset_orbit_entry_center()
        powered = self._orbit_pending_powered(now)
        self._orbit_powered_s += powered
        if (self.state == 'REL_ORBIT_CENTER' and not self._orbit_active and
                self._orbit_entry_center_anchor is not None):
            self._orbit_entry_center_powered += powered
            self._orbit_entry_center_total_powered += powered
            if (self._orbit_entry_center_started is None and
                    applied.yaw*self._orbit_center_sign > 0 and
                    abs(applied.forward) < 1e-6 and abs(applied.strafe) < 1e-6):
                self._orbit_entry_center_started = now
        if self.state == 'REL_ORBIT_STRAFE' and self._orbit_output_motion.yaw*self._orbit_strafe_direction < 0:
            self._orbit_arc_powered_s += powered
        if (self.state == 'REL_ORBIT_CENTER' and self._orbit_center_wait_stamp is not None and
                self._orbit_output_generation == self._orbit_generation and
                self._orbit_output_motion.yaw and not applied.yaw):
            # Require a capture after the motor stop, not merely after the
            # slightly earlier planning timestamp that requested it.
            self._orbit_center_wait_stamp = max(self._orbit_center_wait_stamp, now)
        self._orbit_output_time = now
        self._orbit_output_motion = applied
        self._orbit_output_generation = self._orbit_generation

    def _orbit_pending_powered(self, now):
        if (self._orbit_output_time is None or
                self._orbit_output_generation != self._orbit_generation):
            return 0.
        # This is a limit on commanded power time, not proof of travel. A
        # slow camera/control tick cannot erase time spent at the previous
        # PWM and buy a longer yaw pulse or orbit segment. The loop watchdog
        # independently stops genuine outages; its stop is reported as zero.
        dt = max(0., now-self._orbit_output_time)
        motion = self._orbit_output_motion
        if self.state == 'REL_ORBIT_STRAFE':
            active = (motion.strafe*self._orbit_strafe_direction > 0 and
                      not motion.forward and motion.yaw*self._orbit_strafe_direction <= 0)
        elif self.state == 'REL_ORBIT_CENTER':
            active = (motion.yaw*self._orbit_center_sign > 0 and
                      not motion.forward and not motion.strafe)
        else:
            active = False
        return dt if active else 0.

    def _orbit_phase_powered(self, now, started):
        if self._orbit_feedback_available:
            return self._orbit_powered_s + self._orbit_pending_powered(now)
        # Direct navigation callers/tests have no drive output to report.
        # Live operation reports even stopped output on its very first tick.
        return max(0., now-started) if started is not None else 0.

    def orbit_progress(self, now):
        """Small diagnostic record explaining phase timing in live logs."""
        started = (self._orbit_strafe_since if self.state == 'REL_ORBIT_STRAFE'
                   else self._orbit_center_since)
        return {'side': self._orbit_side, 'phase': self.state,
                'powered_s': round(self._orbit_phase_powered(now, started), 3),
                'arc_yaw_request': self._orbit_arc_yaw if self.state == 'REL_ORBIT_STRAFE' else 0.,
                'arc_base_yaw': self._orbit_arc_base_yaw if self.state == 'REL_ORBIT_STRAFE' else 0.,
                'arc_powered_s': round(self._orbit_arc_powered_s, 3),
                'output_feedback': self._orbit_feedback_available,
                'active': self._orbit_active, 'completed_steps': self._orbit_steps,
                'elapsed_s': round(now-self._orbit_started, 2) if self._orbit_started is not None else None,
                'entry_reason': self._orbit_entry_reason, 'side_reason': self._orbit_side_reason,
                'blocked_since': self._orbit_block_since,
                'expected_ball_tof_cm': self._orbit_expected_cm,
                'edge_orbit_side': self._edge_orbit_side,
                'recovery_phase': self.edge_ball.phase,
                'final_aim': self._orbit_final_aim,
                'entry_center_elapsed_s': (round(now-self._orbit_entry_center_started, 2)
                                           if self._orbit_entry_center_started is not None else None),
                'entry_center_powered_since_progress_s': round(self._orbit_entry_center_powered +
                    (self._orbit_pending_powered(now) if self.state == 'REL_ORBIT_CENTER' and
                     not self._orbit_active else 0.), 3),
                'awaiting_post_yaw_frame': self._orbit_center_wait_stamp is not None}

    def _orbit_range(self, snapshot, now):
        """Fresh measured range, including an explicit numeric near return.

        Generic invalid is unknown near OR far. It does not authorize forward
        travel and does not erase visual lateral/yaw progress.
        """
        age = self.cfg.get('relative_orbit_tof_max_age_s', .25)
        stamp = getattr(snapshot, 'tof_timestamp', None)
        if number(stamp) and 0 <= now-stamp <= age:
            d = clearance(snapshot)
            if d is not None:
                return d
        raw, stamp = (getattr(snapshot, 'tof_raw_cm', None),
                      getattr(snapshot, 'tof_raw_timestamp', None))
        if (getattr(snapshot, 'tof_status', '') == 'below_minimum' and
                number(raw) and raw > 0 and number(stamp) and 0 <= now-stamp <= age):
            return raw
        return None

    def _orbit_strafe_committed(self, now):
        return (self.state == 'REL_ORBIT_STRAFE' and
                self._orbit_strafe_since is not None and
                0 <= now-self._orbit_strafe_since < self.ORBIT_PHASE_WALL_S and
                self._orbit_phase_powered(now, self._orbit_strafe_since)+1e-9 < self.ORBIT_STRAFE_COMMIT_S)

    def _orbit_outer_x(self):
        enter = self.cfg.get('relative_orbit_center_enter', .22)
        return max(enter, self.ORBIT_STRAFE_OUTER_X)

    def _orbit_bearing_ok(self, x, side):
        # Right strafe moves a stationary ball left in the image, and vice
        # versa. Let that naturally correct a wide same-side bearing rather
        # than reverse yaw after a scheduled turn overshoots.
        return abs(x) <= self._orbit_outer_x() or (x*side > 0 and abs(x) <= self.ORBIT_INWARD_X)


    def orbit_motion_allowed(self, state, motion, front, rear, snapshot, now):
        """Recheck after planning and motor minimum compensation."""
        if motion == Motion():
            return True
        if (not self.orbit_inputs_fresh(front, rear, snapshot, now) or
                not snapshot.healthy or not snapshot.run_enabled or any(snapshot.boundaries.values())):
            return False
        d = self._orbit_range(snapshot, now)
        low, high = self.orbit_limits()
        hard = self.cfg.get('relative_orbit_hard_min_cm', 4.)
        if state == 'REL_ORBIT_UNSTICK':
            return ((d is None or d > hard) and now < self._orbit_unstick_until and not motion.forward and
                    not motion.yaw and motion.strafe*self._orbit_side > 0)
        if state == 'REL_ORBIT_BACKOFF':
            return ((d is None or d < low) and motion.forward < 0 and not motion.strafe and not motion.yaw
                    and not robot_in_path(rear, self.cfg.get('robot_clearance_corridor_fraction', .35),
                                          self.cfg.get('robot_exclusion_padding_fraction', .12))
                    and not self._orbit_backoff_blocked and self._orbit_backoff_started is not None
                    and now < self.orbit_backoff_deadline()
                    and (front.ball is not None or (self._close_seen is not None and
                         now-self._close_seen <= self.cfg.get('relative_orbit_close_memory_s', 1.2))))
        if front.ball is None:
            return False
        if state == 'REL_ORBIT_VISUAL_APPROACH':
            return (self._visual_approach(snapshot, front, now) and motion.forward > 0 and
                    not motion.strafe and not motion.yaw)
        if state == 'REL_ORBIT_APPROACH':
            return (d is not None and d > high and abs(front.ball.x) <= self.cfg['relative_center_ball_for_tof'] and
                    motion.forward > 0 and not motion.strafe and not motion.yaw)
        if state == 'REL_ORBIT_CENTER':
            return ((d is None or d >= low) and not motion.forward and not motion.strafe and
                    self._orbit_center_wait_stamp is None and
                    self._orbit_center_since is not None and
                    now-self._orbit_center_since < self.ORBIT_PHASE_WALL_S and
                    self._orbit_phase_powered(now, self._orbit_center_since)+1e-9 < self._orbit_center_pulse_s and
                    not (abs(front.ball.x) > self._orbit_outer_x() and front.ball.x*self._orbit_center_sign < 0) and
                    motion.yaw*self._orbit_center_sign > 0)
        if state == 'REL_ORBIT_STRAFE':
            return ((d is None or d >= low) and self._orbit_strafe_committed(now) and
                    self._orbit_bearing_ok(front.ball.x, self._orbit_strafe_direction) and
                    not motion.forward and motion.strafe*self._orbit_strafe_direction > 0 and
                    (not motion.yaw or (self._orbit_arc_yaw != 0 and
                     motion.yaw*self._orbit_strafe_direction < 0 and
                     abs(motion.yaw) <= abs(motion.strafe)*abs(self._orbit_arc_yaw)/
                     max(1e-9, self.cfg.get('relative_orbit_strafe', .65))+1e-9 and
                     front.ball.x*self._orbit_strafe_direction <= .60)))
        return False


    def _visual_approach(self, snapshot, front, now):
        return visual_approach(snapshot, front, now,
            max_age=self.cfg.get('relative_orbit_tof_max_age_s', .25),
            gate=self.cfg['relative_center_ball_for_tof'],
            near_radius=self.cfg['relative_min_ball_radius_px'],
            near_cm=self.cfg.get('push_contact_cm', 7.)+self.cfg.get('stop_margin_cm', 2.),
            memory_s=self.cfg.get('recent_low_hold_s', .60))

    def orbit_backoff_deadline(self):
        """One fixed reverse-burst deadline, including longitudinal ramp time.

        backoff_s is the nominal useful burst. The extra time is for ramp-up,
        reversal neutral and braking, not a renewed permission on each tick.
        Live clearance and safety still terminate the maneuver immediately.
        """
        if self._orbit_backoff_started is None:
            return None
        duration = self.cfg.get('relative_orbit_backoff_s', .60)
        if self.cfg.get('recovery_forward_ramp_enabled', True):
            speed = self.cfg.get('relative_orbit_backoff_forward', .55)
            duration += (speed / self.cfg.get('recovery_forward_accel_per_s', 2.) +
                         speed / self.cfg.get('recovery_forward_decel_per_s', 3.) +
                         self.cfg.get('recovery_reversal_pause_s', .15))
        return self._orbit_backoff_started + duration
