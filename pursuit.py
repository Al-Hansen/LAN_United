from dataclasses import replace
import math
import logging
from control import Motion
from navigation import NavOutput
from navigation_world import WorldNavigator
from committed_push import CommittedPush
from offensive_edge import attack_direction, AttackDirection
from ball_contact import _sample, _clear_corridor, contact_entry_limit
from proximity import (clearance, number, fresh, views_fresh, scoring_aligned,
                       visual_approach)
from motion_model import uncalibrated_forward_cap

LOG = logging.getLogger(__name__)
FL, FR, RL, RR = ('ir_front_left','ir_front_right','ir_rear_left','ir_rear_right')
SIDE_PAIRS = ({FL,RL}, {FR,RR})


def pattern(sensor):
    return {k for k,v in sensor.boundaries.items() if v}


def visible(front, gate=.35):
    b = front.ball
    return bool(b and number(b.x) and abs(b.x) <= gate and
                number(b.confidence) and b.confidence >= .55)


def near_visual(front):
    # A large partial contour is a candidate, not a fabricated distance.
    b = front.ball
    return visible(front) and (b.close_visible or b.radius_px >= 45 or
                              (b.radius_reliable and b.radius_px >= 25))


class AdvanceContact(CommittedPush):
    """Bounded forward permission, independent of strict firing geometry.

    Only fresh, credible visual+numeric near evidence can start seating.
    Two distinct near pairs establish contact. Invalid/floor returns can only
    maintain previously established contact; never create it. Output checks
    are read-only and bind the actual camera/range samples and IR pattern.
    """
    def reset(self):
        super().reset()
        self.seat_at = None
        self.edge_at = None
        self.edge_pattern = set()
        self.edge_permission = False
        self.penalty = False
        self.contact_radius = None
        self.seating = False

    def _physical(self, front, rear, sensor, now):
        return (sensor.healthy and sensor.run_enabled and sensor.team == self.team and
                bool(sensor.penalty_mode) == self.penalty and
                views_fresh(front,rear,now,self.cfg.get('search_frame_max_age_s',.4)) and
                _clear_corridor(front,self.cfg))

    def _range_ok(self, front, sensor, now):
        kind,d = _sample(sensor,now,self.cfg)
        near = contact_entry_limit(self.cfg)
        if kind == 'range' and d <= near + self.cfg.get('contact_range_slack_cm',2.):
            return near_visual(front)
        if self.seating and not self.contact and kind=='blind' and near_visual(front):
            return self.near_at is not None and 0<=now-self.near_at<=.35
        # Floor return must be close to the observed ~25 cm floor distance,
        # and the ball must remain large and in the pushing corridor.
        floor = kind == 'range' and 20 <= d <= 30
        if self.contact and near_visual(front) and (kind == 'blind' or floor):
            b = front.ball
            consistent = self.contact_radius is not None and (b.close_visible or b.radius_px >= .70*self.contact_radius)
            return consistent and self._dropout_ok(now)
        return False

    def deadline(self, now):
        if not self.active:
            return None
        end = super().deadline(now)
        if self.seating and not self.contact:
            end = min(end,self.seat_at+.65)
        if self.edge_at is not None:
            end = min(end,self.edge_at+(0.65 if self.edge_pattern == {FL,FR} else 1.65))
        return end

    def drive(self, front, rear, sensor, now, *, offensive, expected=None,
              edge_authorized=False, penalty=False):
        self.permission = None
        c = self.cfg
        active = pattern(sensor)
        if not self.active:
            self.started,self.team,self.penalty = now,sensor.team,penalty
        if (not self._physical(front,rear,sensor,now) or not visible(front) or
                not offensive or (active and penalty)):
            return None, Motion(), 'Advance: ball/direction or inputs unavailable'
        if active:
            if self.edge_at is None:
                self.edge_at,self.edge_pattern = now,set(active)
            if active-self.edge_pattern:
                return None,Motion(),'Advance: new IR corner'
        else:
            self.edge_at,self.edge_pattern = None,set()
        self.edge_permission = bool(edge_authorized and active and (active in SIDE_PAIRS or active == {FL,FR}))
        if active & {FL,FR} and not self.edge_permission:
            return None,Motion(),'Advance: front boundary requires repositioning'
        if now >= self.deadline(now):
            return None,Motion(),'Advance: bounded attempt complete'
        kind,d = _sample(sensor,now,c)
        near = contact_entry_limit(c)
        # Reacquisition within a brief stopped hold is allowed without the
        # old 0.4 s inter-frame identity deadline. Large appearance changes
        # still invalidate contact.
        if self.contact and not self._range_ok(front,sensor,now):
            return None,Motion(),'Advance: ball contact no longer supported'
        if not self.contact and self.seating and kind=='range' and d>near:
            self.seating=False
            self.near_pair,self.near_count,self.seat_at=None,0,None
        if kind == 'range' and d <= near and near_visual(front):
            metric = number(expected) and abs(d-expected) <= 100*c.get('tof_camera_difference_tolerance_m',.12)
            credible = metric or front.ball.close_visible or front.ball.radius_px >= 45
            if credible:
                if self.seat_at is None:
                    self.seat_at = now
                pair = (front.frame_timestamp,sensor.tof_raw_timestamp)
                if self.near_pair is None or pair[0]-self.near_pair[0]>.4 or pair[1]-self.near_pair[1]>.25:
                    self.near_pair,self.near_count = pair,1
                elif pair[0]>self.near_pair[0] and pair[1]>self.near_pair[1]:
                    self.near_pair,self.near_count = pair,self.near_count+1
                self.near_at = sensor.tof_raw_timestamp
                if not self.contact and self.near_count >= 2:
                    self.contact = True
                    self.contact_at = now
                    self.contact_radius = front.ball.radius_px
                    self.output_at = now
                    self.output_forward = False
                self.seating = not self.contact
        if self.contact:
            state = 'COMMITTED_PUSH'
            speed = min(c['push_forward'],c.get('push_near_forward',.65))
            # A single floor/dropout sample no longer cancels contact, but
            # cannot authorize a fresh high-speed push or renew the timer.
            if kind != 'range' or d > near+c.get('contact_range_slack_cm',2.):
                speed = min(speed,.35)
        elif self.seating and self._range_ok(front,sensor,now):
            state = 'COMMITTED_PUSH'
            speed = min(c['push_forward'],c.get('push_near_forward',.65),
                        max(.20,c.get('near_approach_forward',.15)))
        elif kind == 'range' and d > near and clearance(sensor) > near:
            state = 'COMMITTED_APPROACH'
            speed = c['push_forward']
            if self.motion_model is not None and self.motion_model.forward:
                speed = self.motion_model.forward_cap(speed,clearance(sensor),near,now-sensor.tof_raw_timestamp)
            else:
                speed = uncalibrated_forward_cap(speed,clearance(sensor),near,c.get('near_approach_forward',speed))
        else:
            return None,Motion(),'Advance: no credible near-ball or approach range'
        # A front-tape exception requires actual contact or a currently
        # measured seating pair. Never drive blindly through the tape.
        if self.edge_permission:
            if active == {FL,FR} and not self.contact:
                return None,Motion(),'Advance: goal entry requires established contact'
            # A side pair and a clear numeric corridor permit a short,
            # slow approach parallel to the tape as well as a push.
            speed = min(speed,.35 if active == {FL,FR} or not self.contact else .50)
        self.last_ball = (front.frame_timestamp,front.ball.x,front.ball.bbox)
        self.permission = (front.frame_timestamp,rear.frame_timestamp,sensor.tof_raw_timestamp,speed,frozenset(active))
        self.reason = 'Advance: '+('bounded contact push' if self.contact else 'slow contact seating' if self.seating else 'straight approach')
        return state,Motion(forward=speed),self.reason

    def valid_for(self,front,rear,sensor,now,motion):
        if motion == Motion():
            return True
        if (not self.active or self.permission is None or not self._physical(front,rear,sensor,now) or
                not visible(front) or now >= self.deadline(now) or motion.strafe or motion.yaw or motion.forward <= 0):
            return False
        f,r,raw,speed,active = self.permission
        if (f,r,raw)!=(front.frame_timestamp,rear.frame_timestamp,sensor.tof_raw_timestamp) or motion.forward>speed+1e-9:
            return False
        current = pattern(sensor)
        if (current-set(active) or (current & {FL,FR} and not self.edge_permission) or
                (self.edge_permission and set(active) in SIDE_PAIRS and current & {FL,FR} and not current & {RL,RR})):
            return False
        kind,d = _sample(sensor,now,self.cfg)
        if self.contact or self.seating:
            return self._range_ok(front,sensor,now)
        return kind=='range' and d>contact_entry_limit(self.cfg) and clearance(sensor)>contact_entry_limit(self.cfg)


class PursuitNavigator(WorldNavigator):
    """One pursuit strategy, with the proven strict shot and escape interfaces."""
    def reset(self):
        super().reset()
        self.state = 'SEARCH_BALL'
        self.committed_push = AdvanceContact(self.cfg,motion_model=self.motion_model)
        self._attack = None
        self._direction_after = -float('inf')
        self._applied = Motion()
        self._last_seen = None
        self._scan_until = 0.
        self._scan_pause_until = 0.
        self._position_side = self._search.direction
        self._position_since = None
        self._stall_until = 0.
        self._stalls = 0
        self._advance_pause = 0.
        self._edge_spent = False
        self._edge_signature = None
        self._ball_hold_since = None
        self._moving_since = None
        self._yaw_retry_until = 0.
        self._kick_wait_since = None
        self._kick_stamp = None
        self._kick_first = None
        self._kick_stop_at = None
        self._kick_retry_at = 0.
        self._backoff_until = None
        self._backoff_used = False
        self.debug = {}

    def invalidate_visual_evidence(self):
        super().invalidate_visual_evidence()
        self._attack = None
        self._kick_first = self._kick_stamp = self._kick_stop_at = None
        self._scan_until = 0.

    def orbit_inputs_fresh(self,front,rear,snapshot,now):
        return views_fresh(front,rear,now,self.cfg.get('search_frame_max_age_s',.4))

    def on_motion_applied(self,requested,applied,now=None):
        super().on_motion_applied(requested,applied,now)
        if now is None:
            return
        if applied.yaw or applied.strafe:
            self._direction_after = now
            self._attack = None
        if applied != Motion():
            self._kick_stop_at = None
        elif self._applied != Motion() or self._kick_stop_at is None:
            self._kick_stop_at = now
        self._applied = applied

    def request_motion_recovery(self,now):
        if self.edge_ball.active or now<self._stall_until:
            return False
        self.committed_push.reset()
        self._stalls += 1
        if self._applied.yaw and not self._applied.forward and not self._applied.strafe:
            self._yaw_retry_until=now+1.0
            self._stall_until=now+.12
        else:
            self._position_side *= -1
            self._position_since = None
            self._stall_until = now+.65
        self._moving_since=None
        self._attack = None
        return True

    def note_visual_progress(self,report,now):
        if report.status=='moving':
            if self._moving_since is None:
                self._moving_since=now
            elif now-self._moving_since>=.5:
                self._stalls=0
        elif report.status in ('still','stalled'):
            self._moving_since=None

    def _emit(self,state,motion=Motion(),reason='',fire=False):
        # Deliberately avoid the legacy state-transition resets. A push/edge
        # handoff is not a new game strategy or a new ball identity.
        if state not in ('REL_ALIGN','FINAL_ALIGN','CONTACT_SEAT') and self._align_phase is not None:
            self._reset_final_alignment()
        self.state = state
        return NavOutput(motion,reason,fire,state)

    def _direction(self,world,front,rear,sensor,now):
        c=self.cfg
        direction=attack_direction(world,self.field,self.teams,sensor,front,rear,now,c)
        order=tuple(self.teams[sensor.team]['attack_goal_order'])
        # An actually observed own goal ahead overrides approximate memory.
        own=front.goal_for(order[::-1])
        wrong=rear.goal_for(order)
        if own is not None and fresh(front,now,c.get('search_frame_max_age_s',.4)):
            direction=AttackDirection(-1.,-own.x,front.frame_timestamp,'front defending goal')
        elif wrong is not None and direction is None and fresh(rear,now,c.get('search_frame_max_age_s',.4)):
            direction=AttackDirection(-1.,-wrong.x,rear.frame_timestamp,'rear attacking goal')
        if direction is not None:
            if direction.stamp>self._direction_after:
                self._attack=direction
            return direction
        if self._attack is not None and 0<=now-self._attack.stamp<=max(c.get('push_goal_loss_s',1.5),3.0 if self.committed_push.contact else 0.):
            return replace(self._attack,source='remembered straight direction',parallel=0,goal_entry=False,staging=None)
        return None

    def _yaw(self,x,now=None):
        # Use continuous low-speed tracking, not timed center/settle pulses.
        if abs(x)<.07:
            return 0.
        cap=self.cfg['max_final_yaw']
        floor=min(cap,self.cfg['final_align_yaw_speed']*(1.5 if now is not None and now<self._yaw_retry_until else 1.))
        return math.copysign(min(cap,max(floor,abs(x)*.45)),x)

    def _forward(self,d,sensor,now,target):
        c=self.cfg
        cap=c['relative_orbit_approach_forward']
        if self.motion_model is not None and self.motion_model.forward and number(sensor.tof_raw_timestamp):
            return self.motion_model.forward_cap(cap,d,target,now-sensor.tof_raw_timestamp)
        return uncalibrated_forward_cap(cap,d,target,c.get('near_approach_forward',cap))

    def _kick(self,world,front,rear,sensor,now,allow_shot):
        c=self.cfg
        if (not allow_shot or c.get('score_method')=='push' or not self.rearmed or
                not c.get('allow_relative_shots',False) or self._push_fallback or now<self._kick_retry_at or pattern(sensor)):
            return None
        goal=self._scoring_aim(world,front,rear,sensor,now)
        if goal is None or not scoring_aligned(front.ball,goal,c):
            self._kick_first=self._kick_stamp=self._kick_wait_since=None
            return None
        d=clearance(sensor)
        if d is not None and d>contact_entry_limit(c)+2:
            self._kick_wait_since=self._kick_first=self._kick_stamp=None
            return None
        if self._kick_wait_since is None:
            self._kick_wait_since=now
        # Don't let auto wait forever for impossible strict contact evidence.
        if now-self._kick_wait_since>1.5 and c.get('score_method')=='auto':
            self._kick_retry_at=now+3.
            self._kick_wait_since=self._kick_first=self._kick_stamp=None
            return None
        clear,reason=world.shot_clear(sensor.team,front,rear,sensor,now,c,self.teams,require_pose=False)
        self.last_guard_reason=reason
        if clear:
            self.committed_push.reset()
            # Count distinct capture times after the real stop, not loop reads.
            stamp=front.frame_timestamp
            if self._kick_stop_at is None or stamp<=self._kick_stop_at:
                self._kick_first=self._kick_stamp=None
                return self._emit('REL_ALIGN',reason='Score: stop for fresh firing evidence')
            if self._kick_first is None:
                self._kick_first=stamp
            self._kick_stamp=stamp
            if stamp-self._kick_first>=c['stability_time_s']:
                self.last_shot_ball=None
                self.last_shot_tof_cm=d
                self._kick_first=self._kick_wait_since=None
                return self._emit('WAIT_KICK',reason='Score: stable strict firing guard',fire=True)
            return self._emit('REL_ALIGN',reason='Score: confirming stationary shot')
        self._kick_first=self._kick_stamp=None
        evidence=self._contact_evidence(world,front,rear,sensor,now,goal)
        if evidence is not None and evidence.allows_forward and not evidence.confirmed:
            self.committed_push.reset()
            return self._emit('CONTACT_SEAT',Motion(forward=evidence.forward_limit),'Score: strict contact seating')
        # Let ordinary advancement establish contact. Kick-only still requires
        # verified guard to fire; it may approach but does not push at full speed.
        if d is None or d<=c['shoot_tof_cm']+c['shoot_distance_tolerance_cm']:
            return self._emit('REL_ALIGN',reason='Score: '+reason)
        return None

    def step(self,world,front,rear,sensor,now,allow_shot=True,*,obstacle_context=None):
        if obstacle_context is not None:
            front,rear=obstacle_context.views_for(front,rear,now)
        c=self.cfg
        if self.state=='FAULT' or self.state=='WAIT_KICK':
            return self._emit(self.state,reason=self.fault or 'Kicker cycle in progress')
        if not sensor.healthy or not sensor.run_enabled or not self.orbit_inputs_fresh(front,rear,sensor,now):
            self.committed_push.reset()
            return self._emit('WAIT_FRAME',reason='Fresh enabled inputs required')
        active=pattern(sensor)
        b=front.ball
        d=clearance(sensor)
        pk=bool(sensor.penalty_mode)
        if pk and (self._penalty_finished or active):
            self._penalty_finished=True
            self.committed_push.reset()
            return self._emit('PK_DONE',reason='PK complete or boundary')
        if self._shot_hold_mode is not None:
            post=self._post_shot_step(world,front,rear,sensor,now)
            if post is not None and not active:
                return self._emit(post[0],reason=post[1])
        if self.state=='SHOT_DENIED' and now<self.recovery_until:
            return self._emit('SHOT_DENIED',reason='Shot denied; wait briefly before retry')
        direction=None if pk else self._direction(world,front,rear,sensor,now)
        attacking=bool(direction and direction.forward>=.50)
        kick_only=bool(allow_shot and c.get('score_method')=='kick' and not pk)
        self.debug={'attack_direction':direction.source if direction else 'unknown',
                    'forward_attack':attacking,'contact':self.committed_push.contact}
        expected=world.front_ball_expected_tof_cm(front,c) if b else None
        self._orbit_expected_cm=expected
        if not active:
            self._edge_spent=False
            self._edge_signature=None
        if self.edge_ball.active or active:
            # Side/rear continuation is part of the same forward controller,
            # not a second push/contact state machine. Only the legacy bounded
            # escape controller may reposition if that direction is blocked.
            front_edge=bool(active & {FL,FR})
            side=active in SIDE_PAIRS and attacking
            mouth=active=={FL,FR} and attacking and direction.goal_entry and self.committed_push.contact
            direct=side or mouth or (not front_edge and (attacking or d is not None and d>contact_entry_limit(c)+2))
            if (not self.edge_ball.active and direct and not self._edge_spent and visible(front) and
                    (attacking or not front_edge) and (not kick_only or d is not None and d>contact_entry_limit(c)+2) and now>=self._advance_pause):
                state,motion,reason=self.committed_push.drive(front,rear,sensor,now,offensive=True,expected=expected,edge_authorized=side or mouth)
                if state:
                    return self._emit(state,motion,reason+' [edge]')
                self._edge_spent=True
            self.committed_push.reset()
            recovery=self.edge_ball.step(front,rear,sensor,now,allow_push=False,
                                         orbiting=self.state=='POSITION',direction=direction,
                                         expected_cm=expected)
            if recovery is not None:
                if recovery.state=='RECOVERY_DONE':
                    self._position_side=self.edge_ball.side
                    return self._emit('APPROACH',reason=recovery.reason)
                return self._emit(recovery.state,recovery.motion,recovery.reason)
        if now<self._stall_until and not pk:
            if now<self._yaw_retry_until:
                return self._emit('POSITION',reason='Visual stall: pause, then retry turn with more torque')
            # First try lateral repositioning rather than repeating a stalled
            # push. The output filter still checks obstacles/IR immediately.
            if self._stalls>=3:
                return self._emit('POSITION',reason='Repeated visual stall: pause before reacquiring')
            return self._emit('POSITION',Motion(strafe=self._position_side*min(.35,c['max_final_strafe'])), 'Visual stall: try different approach')
        if b is None:
            if self.committed_push.contact and not pk:
                if self._ball_hold_since is None:
                    self._ball_hold_since=now
                if now-self._ball_hold_since<.65:
                    self.committed_push.permission=None
                    return self._emit('COMMITTED_HOLD',reason='Advance: brief ball loss; stop and reacquire')
            self.committed_push.reset()
            self._ball_hold_since=None
            if pk:
                if self._penalty_contact_started:
                    self._penalty_finished=True
                return self._emit('PK_DONE' if self._penalty_finished else 'APPROACH',reason='PK: ball unavailable')
            if self._last_seen is not None and now-self._last_seen<.25:
                return self._emit('APPROACH',reason='Ball briefly hidden; reacquire')
            if rear.ball is not None:
                return self._emit('SEARCH_BALL',Motion(yaw=self._search.rear(rear.ball.x)*c['search_yaw']),'Search: turn toward rear ball')
            return self._emit('SEARCH_BALL',Motion(yaw=self._search.direction*c['search_yaw']),'Search: scan for ball')
        self._last_seen=front.frame_timestamp
        self._ball_hold_since=None
        self._search.acquired()
        if pk:
            if not visible(front):
                if self._penalty_contact_started:
                    self._penalty_finished=True
                return self._emit('PK_DONE' if self._penalty_finished else 'APPROACH',reason='PK: ball outside straight corridor')
            state,motion,reason=self.committed_push.drive(front,rear,sensor,now,offensive=True,expected=expected,penalty=True)
            self._penalty_contact_started |= self.committed_push.contact or self.committed_push.seating
            if state:
                return self._emit(state,motion,'PK: '+reason)
            if self._penalty_contact_started or self.committed_push.active and now>=self.committed_push.deadline(now):
                self._penalty_finished=True
            return self._emit('PK_DONE' if self._penalty_finished else 'APPROACH',reason=reason)
        if now<self._advance_pause:
            return self._emit('APPROACH',reason='Advance complete: short reassessment')
        shot=self._kick(world,front,rear,sensor,now,allow_shot) if attacking else None
        if shot is not None:
            return shot
        if kick_only and attacking and (d is None or d<=contact_entry_limit(c)+2):
            self.committed_push.reset()
            goal=self._scoring_aim(world,front,rear,sensor,now)
            if goal is not None and scoring_aligned(b,goal,c):
                verified=world.scoring_range_verified(front,goal,sensor,now,c)
                forward=self._final_approach(world,front,sensor,now,True,True,goal,range_verified=verified)
                return self._emit('REL_ALIGN',Motion(forward=forward),'Score: strict approach')
            if goal is not None and goal.navigation_allowed and d is not None and d>c['relative_orbit_hard_min_cm']:
                self.state='REL_ALIGN'
                return self._final_alignment_step(front,rear,goal,now)
            return self._emit('POSITION',reason='Kick-only: wait for valid shot line/contact')
        if attacking and visible(front) and (abs(b.x)<.18 or self.committed_push.contact or self.committed_push.seating or d is not None and d<=contact_entry_limit(c)+2):
            state,motion,reason=self.committed_push.drive(front,rear,sensor,now,offensive=True,expected=expected)
            if state:
                self._position_since=None
                return self._emit(state,motion,reason)
            if self.committed_push.active and now>=self.committed_push.deadline(now):
                self._advance_pause=now+.25
                self.committed_push.reset()
                return self._emit('APPROACH',reason=reason)
            if self.committed_push.contact or self.committed_push.seating:
                # Lost contact: do not immediately reverse. Stop once, then
                # ordinary pursuit resumes from actual new observations.
                self._advance_pause=now+.25
                self.committed_push.reset()
                return self._emit('APPROACH',reason=reason)
        self.committed_push.reset()
        # Approach distant balls first, even without a goal. One broad
        # centering threshold, continuous yaw, then forward when feasible.
        if d is not None and d>(c['relative_orbit_max_cm'] if direction is not None and not attacking else max(12.,contact_entry_limit(c)+3)):
            self._position_since=None
            self._backoff_used=False
            self._backoff_until=None
            yaw=self._yaw(b.x,now)
            forward=self._forward(d,sensor,now,max(12.,contact_entry_limit(c)+3)) if abs(b.x)<.40 else 0.
            if abs(b.x)>.18:
                forward=min(forward,.40)
            return self._emit('APPROACH',Motion(forward=forward,yaw=yaw),'Pursue: approach visible ball')
        if d is None and visual_approach(sensor,front,now,max_age=c.get('relative_orbit_tof_max_age_s',.25),
                    gate=.15,near_radius=c['relative_min_ball_radius_px'],near_cm=contact_entry_limit(c)):
            return self._emit('VISUAL_APPROACH',Motion(forward=min(.35,c['relative_orbit_approach_forward'])), 'Pursue: visual approach to small ball')
        if attacking:
            # No orbit merely because goal/ball tolerances for firing fail.
            if abs(b.x)>.18:
                return self._emit('APPROACH',Motion(yaw=self._yaw(b.x,now)),'Pursue: center ball for advance')
            return self._emit('APPROACH',reason='Pursue: wait for credible contact/clearance')
        if direction is None:
            # Bounded goal search near ball, never blindly drive it toward an
            # unknown end. Keep a scan direction across brief ball dropouts.
            if now>=self._scan_until:
                if now<self._scan_pause_until:
                    return self._emit('SEARCH_BALL',reason='Near ball: look for attacking reference')
                self._scan_until=now+.8
                self._scan_pause_until=self._scan_until+.15
            return self._emit('SEARCH_BALL',Motion(yaw=self._search.direction*min(.30,c['search_yaw'])),'Near ball: scan for goal direction')
        # Wrong side: take a single persistent lateral arc, with continuous
        # bearing feedback. Only retreat if there is truly no turning room.
        if self._position_since is None:
            self._position_since=now
            if abs(direction.right)>.12:
                self._position_side=-1 if direction.right>0 else 1
        if d is not None and d<c['relative_orbit_hard_min_cm'] and not self._backoff_used:
            if self._backoff_until is None:
                self._backoff_until=now+.40
            if now<self._backoff_until:
                return self._emit('POSITION',Motion(forward=-min(.20,c['relative_orbit_backoff_forward'])),'Position: short clearance for inaccessible attacking angle')
            self._backoff_used=True
            return self._emit('POSITION',reason='Position: bounded clearance complete')
        if abs(b.x)>.65:
            return self._emit('POSITION',Motion(yaw=self._yaw(b.x,now)),'Position: keep ball in view')
        side=self._position_side
        s=c['relative_orbit_strafe'] if self.motion_model is not None and self.motion_model.radius is not None else min(.50,c['relative_orbit_strafe'])
        ratio=c['relative_orbit_arc_ratio']
        if self.motion_model is not None:
            ratio=self.motion_model.orbit_ratio(side,s,ratio,c['relative_orbit_yaw'])
        y=max(-c['relative_orbit_yaw'],min(c['relative_orbit_yaw'],-side*s*ratio+self._yaw(b.x,now)))
        return self._emit('POSITION',Motion(strafe=side*s,yaw=y),'Position: move to useful attacking side')
