from __future__ import annotations
from proximity import views_fresh, oldest_view_stamp, required_views
from dataclasses import dataclass, replace
import math
from field import body_to_world, world_to_body, heading_toward, wrap_angle_deg, Field, distance
from localization import PoseFilter, CameraGeometry
from scoring import ScoringAim
from ball_contact import BallContactTracker, contact_entry_limit


@dataclass
class Track:
    x: float
    y: float
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    label: str = ''
    source: str = ''

    def position(self,now,max_predict_s=0.15):
        dt = min(max(0.0,now-self.timestamp),max_predict_s)
        return (self.x+self.vx*dt,self.y+self.vy*dt)


@dataclass
class _GoalMemoryLease:
    valid: bool = True


class WorldModel:
    def __init__(self,field_cfg,loc_cfg,camera_cfg):
        self.field = Field(field_cfg)
        self.cfg = loc_cfg
        self.cameras = {name:CameraGeometry.from_config(name,camera_cfg[name])
                        for name in ('front','rear')}
        self.pose_filter = PoseFilter(loc_cfg)  # trusted: PnP corners
        # Each camera earns its own landmark stability; alternating front/rear
        # observations cannot repeatedly reset the other's scoring evidence.
        self._camera_pose_filters = {name: PoseFilter(loc_cfg) for name in self.cameras}
        approx_settings = dict(loc_cfg)
        approx_settings['max_pose_age_s'] = loc_cfg.get('approx_pose_max_age_s',0.45)
        self.approx_filter = PoseFilter(approx_settings)
        self.ball_contact = BallContactTracker()
        self.reset()

    def reset(self):
        self.pose_filter.reset()
        for camera_filter in self._camera_pose_filters.values():
            camera_filter.reset()
        self._goal_seeds = {}
        self._partial_goal_cache = {}
        self._goal_stopped_at = None
        self._clear_goal_memory()
        self.approx_filter.reset()
        self.ball_contact.reset('World model reset')
        self._contact_team_cfg = None
        self.ball = None
        self._scoring_range_track = None
        self._scoring_range_candidate = None
        self._rear_scoring_pose = None
        self._rear_scoring_order = None
        self.last_scoring_aim_reason = 'No scoring direction evaluated'
        self.robots = []
        self.last_pose_source = ''
        self.last_pose_diagnostics = {name: {
            'reason':'No goal landmarks seen yet','stamp':None,'corners':0,
            'centers':0,'method':'none'} for name in self.cameras}

    def trusted_pose(self,now):
        """Only successfully filtered CORNER-PnP poses may guide global A*."""
        return self.pose_filter.fresh(now)

    def pose(self,now):
        """Best display estimate. `source=*centers` means approximate only."""
        return self.trusted_pose(now) or self.approx_filter.fresh(now)

    def localization_status(self,now):
        trusted=self.trusted_pose(now)
        approx=self.approx_filter.fresh(now)
        if trusted is not None:
            return 'TRUSTED', trusted
        if approx is not None:
            return 'APPROX', approx
        return 'NO POSE',None

    def _global_point(self,relative,pose):
        if relative is None or pose is None:
            return None
        dx,dy = body_to_world(relative[0],relative[1],pose.yaw_deg)
        return (pose.x+dx,pose.y+dy)

    def _track_update(self,track,xy,now,label,source):
        if track is None or now <= track.timestamp:
            return Track(*xy,now,label=label,source=source)
        dt = now-track.timestamp
        if dt > 1.0:
            return Track(*xy,now,label=label,source=source)
        alpha = self.cfg['track_alpha']
        px = alpha*xy[0]+(1-alpha)*track.x
        py = alpha*xy[1]+(1-alpha)*track.y
        dx,dy = (px-track.x)/dt,(py-track.y)/dt
        maxspeed = self.cfg['max_tracked_speed_m_s']
        speed = math.hypot(dx,dy)
        if speed > maxspeed:
            dx *= maxspeed/speed
            dy *= maxspeed/speed
        va = self.cfg['track_velocity_alpha']
        return Track(px,py,now,track.vx*(1-va)+va*dx,
                     track.vy*(1-va)+va*dy,label,source)

    def update(self,name,observation,stamp):
        """Call ONLY once per new timestamp. Both views are used continuously."""
        if stamp is None:
            return
        cam = self.cameras[name]
        if name == 'rear':
            # A processed ambiguous/lost rear landmark revokes its old pose.
            # Frames between world-model updates still need live identity and
            # bearing consistency in scoring_aim().
            self._rear_scoring_pose = None
            self._rear_scoring_order = None
        count_corners=sum(len(v) for goal in observation.goals
                          for v in goal.marker_corners.values())
        count_centers=sum(len(goal.marker_centers) for goal in observation.goals)
        diagnostic={'stamp':stamp,'corners':count_corners,'centers':count_centers,
                    'method':'none','reason':'No goal pair detected'}
        self.last_pose_diagnostics[name]=diagnostic
        if not self.field.cfg.get('marker_geometry_verified', False):
            diagnostic['reason'] = 'Goal marker measurements unverified'
            return
        if not cam.cfg.get('mount_verified', False):
            diagnostic['reason'] = f'{name} camera mount measurements unverified'
            return
        if not cam.valid:
            diagnostic['reason'] = 'Lens calibration missing: cannot estimate pose'
            return
        for goal in observation.goals:
            candidate = cam.pose_from_goal(goal,self.field,stamp,self.cfg)
            if candidate is not None:
                self.pose_filter.update(candidate)
                camera_filter = self._camera_pose_filters[name]
                camera_filter.update(candidate)
                filtered = camera_filter.fresh(stamp)
                accepted = filtered is not None and filtered.timestamp == stamp
                if accepted:
                    self.last_pose_source = name
                    self._goal_seeds[name] = {
                        'order': tuple(goal.order), 'pose': candidate,
                        'identified_at': stamp,
                    }
                    self._partial_goal_cache.pop(name, None)
                    if name == 'rear':
                        # Stability is established by the shared filter, but
                        # its smoothed yaw can lag a fast orbit. Aim from the
                        # accepted current measurement; mapped navigation
                        # continues to use the filtered pose above.
                        self._rear_scoring_pose = candidate
                        self._rear_scoring_order = tuple(goal.order)
                diagnostic.update(
                    method='PnP',
                    reason=(cam.last_pose_reason if accepted else
                            f'PnP candidate; waiting for {self.cfg["min_consecutive_poses"]} stable frames '
                            f'(have {camera_filter.consecutive})'))
                break
            diagnostic['reason']=cam.last_pose_reason
            approx = cam.pose_from_marker_centers(goal,self.field,stamp,self.cfg)
            if approx is not None:
                self.approx_filter.update(approx)
                diagnostic.update(method='CENTERS',reason='Approximate centers, NOT trusted for planning')
        # IMPORTANT: an approximate center-only pose must NOT generate
        # supposedly mapped ball/opponent tracks used by the A* planner.
        pose = self.trusted_pose(stamp)
        if pose is None:
            return
        # A shadowed fragment can supply a bearing, but its apparent diameter
        # cannot supply trusted metric depth. Let prior tracks expire normally.
        if observation.ball is not None and getattr(observation.ball, 'radius_reliable', True):
            rel = cam.target_body(observation.ball,
                                  self.field.cfg['ball_diameter_m'],
                                  self.cfg['min_ball_range_m'],self.cfg['max_ball_range_m'])
            point = self._global_point(rel,pose)
            # Ball can be at or slightly inside goal; reject wild depth estimates.
            if point is not None and (abs(point[0]) < self.field.half_width+0.4 and
                                      abs(point[1]) < self.field.half_length+0.5):
                if self.ball is None or stamp>=self.ball.timestamp:
                    self.ball = self._track_update(self.ball,point,stamp,'ball',name)
        # A track may explain at most one hat per image, even when two
        # same-team robots are within the association radius of each other.
        unmatched = set(range(len(self.robots)))
        for hat in observation.robots:
            if getattr(hat, 'oversized_hat', False) or getattr(hat, 'uncertain_hat', False):
                continue  # unclassified large blob: image-space safety only
            rel = cam.target_body(hat,self.cfg['hat_approx_diameter_m'],
                                  self.cfg['min_hat_range_m'],self.cfg['max_hat_range_m'])
            point = self._global_point(rel,pose)
            if point is None or abs(point[0]) > self.field.half_width+0.3 or abs(point[1]) > self.field.half_length+0.3:
                continue
            # Nearest-neighbor data association: cautious, not unique identity.
            same_color = [(i,self.robots[i]) for i in unmatched
                          if self.robots[i].label==hat.color and
                          distance(self.robots[i].position(stamp),point) < 0.65]
            if same_color:
                index,_ = min(same_color,key=lambda item:distance(item[1].position(stamp),point))
                unmatched.remove(index)
                if stamp >= self.robots[index].timestamp:
                    self.robots[index] = self._track_update(
                        self.robots[index],point,stamp,hat.color,name)
            else:
                self.robots.append(Track(*point,stamp,label=hat.color,source=name))
        self.prune(stamp)

    def prune(self,now):
        self.robots = [r for r in self.robots
                       if now-r.timestamp <= self.cfg['max_robot_age_s']]
        if self.ball is not None and now-self.ball.timestamp > self.cfg['max_ball_age_s']:
            self.ball = None

    def active_ball(self,now):
        return self.ball if (self.ball is not None and
                             now-self.ball.timestamp <= self.cfg['max_ball_age_s']) else None

    def robot_positions(self,now):
        return [track.position(now) for track in self.robots
                if now-track.timestamp <= self.cfg['max_robot_age_s']]

    @staticmethod
    def _camera_bearing(cam, x, y, width, height):
        """Calibrated horizontal bearing in robot axes, including rear yaw."""
        ray = cam.normalized_ray((x+1.)*width/2., (y+1.)*height/2.)
        if ray is None or not all(math.isfinite(v) for v in ray):
            return None
        pitch = math.radians(cam.cfg['pitch_down_deg'])
        forward = math.cos(pitch)-ray[1]*math.sin(pitch)
        return wrap_angle_deg(cam.cfg['yaw_offset_deg']+
                              math.degrees(math.atan2(ray[0], forward)))

    @staticmethod
    def _front_project_x(cam, forward, right, height):
        """Project a real field target through the front camera calibration."""
        import cv2
        import numpy as np
        forward -= cam.cfg['mount_forward_m']
        right -= cam.cfg['mount_right_m']
        yaw = math.radians(cam.cfg['yaw_offset_deg'])
        f = forward*math.cos(yaw)+right*math.sin(yaw)
        r = -forward*math.sin(yaw)+right*math.cos(yaw)
        up = height-cam.cfg['mount_height_m']
        pitch = math.radians(cam.cfg['pitch_down_deg'])
        depth = f*math.cos(pitch)-up*math.sin(pitch)
        down = -f*math.sin(pitch)-up*math.cos(pitch)
        if depth <= .01 or not all(math.isfinite(v) for v in (r, down, depth)):
            return None
        point = np.asarray([[[r, down, depth]]], dtype=float)
        zero = np.zeros((3, 1), dtype=float)
        if cam.lens_model == 'fisheye':
            image, _ = cv2.fisheye.projectPoints(point, zero, zero, cam.K, cam.dist)
        else:
            image, _ = cv2.projectPoints(point, zero, zero, cam.K, cam.dist)
        x = 2.*float(image.reshape(-1, 2)[0, 0])/cam.cfg['width']-1.
        return x if math.isfinite(x) else None

    def _ball_body_at_tof_cm(self, front, distance_cm, cfg):
        """Convert a sensor-face distance to local geometry, without sampling."""
        from proximity import number
        ball = front.ball
        cam = self.cameras['front']
        if ball is None or not number(distance_cm) or distance_cm < 0:
            return None
        radius = self.field.cfg['ball_diameter_m']/2.
        height = cfg.get('tof_mount_height_m', radius)
        half_chord = math.sqrt(max(0., radius*radius-(radius-height)**2))
        forward = cfg['tof_mount_forward_m']+distance_cm/100.+half_chord
        bearing = self._camera_bearing(cam, ball.x, ball.y, front.width, front.height)
        if bearing is None or abs(bearing) >= 45.:
            return None
        right = cam.cfg['mount_right_m']+(forward-cam.cfg['mount_forward_m'])*math.tan(math.radians(bearing))
        return ((forward, right) if forward > 0 and
                all(math.isfinite(value) for value in (forward, right)) else None)

    def _scoring_ball_body(self, front, snapshot, now, cfg):
        """Local ball position from live vision or range, never a ToF sample."""
        from proximity import clearance, number
        ball = front.ball
        cam = self.cameras['front']
        if ball is None:
            return None
        if getattr(ball, 'radius_reliable', True):
            # A contact ball can be much closer than the mapping minimum.
            rel = cam.target_body(ball, self.field.cfg['ball_diameter_m'],
                                  .02, self.cfg['max_ball_range_m'])
            if rel is not None and rel[0] > 0 and all(math.isfinite(v) for v in rel):
                return rel
        if not getattr(ball, 'close_visible', False) or abs(ball.x) > cfg.get('ball_image_tolerance', .15):
            return None
        d = clearance(snapshot)
        stamp = getattr(snapshot, 'tof_timestamp', None)
        age = cfg.get('relative_orbit_tof_max_age_s', .25)
        if not (number(d) and number(stamp) and 0 <= now-stamp <= age):
            return None
        return self._ball_body_at_tof_cm(front, d, cfg)

    def _scoring_ball_body_bounds(self, front, snapshot, now, cfg):
        """Local endpoints for a shot line, retaining contact-depth uncertainty."""
        from proximity import number
        interval = self.ball_contact.geometry_range(front, snapshot, now, cfg)
        if interval is not None:
            low, high = interval
            if not (number(low) and number(high) and 0 <= low <= high):
                return ()
            points = tuple(self._ball_body_at_tof_cm(front, d, cfg) for d in (low, high))
            return points if all(point is not None for point in points) else ()
        measured = self._scoring_ball_body(front, snapshot, now, cfg)
        return (measured,) if measured is not None else ()

    def update_ball_contact(self, front, rear, snapshot, now, nav_cfg, team_cfg, *, permitted=True):
        """Consume current evidence once per control loop, including kicker waits."""
        self._contact_team_cfg = team_cfg
        if not permitted:
            self._scoring_range_track = self._scoring_range_candidate = None
            self.ball_contact.update(front, rear, snapshot, now, nav_cfg,
                                     aim=None, range_verified=False, permitted=False)
            return
        aim = self.scoring_aim(snapshot.team, front, rear, snapshot, now, nav_cfg, team_cfg)
        verified = self.scoring_range_verified(front, aim, snapshot, now, nav_cfg)
        self.ball_contact.update(front, rear, snapshot, now, nav_cfg,
                                 aim=aim, range_verified=verified, permitted=permitted)

    def ball_contact_evidence(self, front, rear, snapshot, now, cfg, *, aim=None):
        """Read current contact permission; repeated output checks cannot renew it."""
        if aim is None:
            if self._contact_team_cfg is None:
                return None
            aim = self.scoring_aim(snapshot.team, front, rear, snapshot, now,
                                   cfg, self._contact_team_cfg)
        if aim is None:
            return None
        return self.ball_contact.evidence(front, rear, snapshot, now, cfg, aim)

    def _clear_goal_memory(self):
        if getattr(self, '_goal_memory', None) is not None:
            self._goal_memory['lease'].valid = False
        self._goal_memory = None

    def on_motion_applied(self, motion, now):
        """Record actual drive output; PWM is never integrated as odometry."""
        from proximity import number
        values = tuple(getattr(motion, axis, None) for axis in ('forward','strafe','yaw'))
        if not number(now) or not all(number(v) for v in values) or any(abs(v)>1e-8 for v in values):
            self._goal_stopped_at = None
            self._clear_goal_memory()
        elif self._goal_stopped_at is None:
            self._goal_stopped_at = now

    def _remember_goal(self, aim, front, rear, now, cfg):
        from proximity import scoring_aligned
        settled = cfg.get('goal_memory_settle_s', .12)
        if (self._goal_stopped_at is None or
                min(aim.evidence_timestamp,oldest_view_stamp(front, rear)) < self._goal_stopped_at+settled or
                not scoring_aligned(front.ball,aim,cfg)):
            self._clear_goal_memory()
            return
        old = self._goal_memory
        if (old is None or old['aim'].source_key != aim.source_key or
                aim.evidence_timestamp < old['aim'].evidence_timestamp or
                abs(aim.x-old['aim'].x) > cfg.get('goal_memory_ball_shift_x',.08)):
            self._clear_goal_memory()
            old = {'since':aim.evidence_timestamp, 'frames':0, 'stamp':None,
                   'lease':_GoalMemoryLease()}
        if old['stamp'] != aim.evidence_timestamp:
            old['frames'] += 1
            old['stamp'] = aim.evidence_timestamp
        old.update(aim=aim, ball_x=front.ball.x, ball_box=front.ball.bbox,
                   ball_radius=front.ball.radius_px)
        self._goal_memory = old

    def _remembered_goal(self, team, front, rear, snapshot, now, cfg, teams):
        from proximity import fresh, number
        old = self._goal_memory
        if old is None or self._goal_stopped_at is None:
            return None
        aim = old['aim']
        hold = cfg.get('goal_memory_max_age_s',.50)
        age = cfg.get('search_frame_max_age_s',.4)
        stable = (old['frames'] >= 2 and
                  aim.evidence_timestamp-old['since']+1e-9 >= cfg.get('relative_preaim_hold_s',.12))
        ball = front.ball
        if (team not in teams or not stable or not number(now) or not snapshot.healthy or
                not snapshot.run_enabled or any(snapshot.boundaries.values()) or
                not views_fresh(front, rear, now, age) or ball is None or
                tuple(teams[team]['attack_goal_order']) != aim.order or
                not 0 <= now-aim.evidence_timestamp <= hold or
                (aim.identity_expires_at is not None and now > aim.identity_expires_at) or
                any(tuple(goal.order) != aim.order for goal in front.goals) or
                any(tuple(goal.order) != tuple(reversed(aim.order)) for goal in rear.goals) or
                abs(ball.x-old['ball_x']) > cfg.get('goal_memory_ball_shift_x',.08) or
                not .75 <= ball.radius_px/max(1.,old['ball_radius']) <= 1.25):
            self._clear_goal_memory()
            return None
        # The old evidence timestamp is deliberately retained. Missing images
        # cannot earn another alignment hold or extend this original deadline.
        self.last_scoring_aim_reason = 'Brief stationary goal memory; waiting for live goal geometry'
        return replace(aim, source='goal_memory', continuity_source=aim.source_key[0],
                       front_timestamp=front.frame_timestamp,rear_timestamp=rear.frame_timestamp,
                       expires_at=min(aim.evidence_timestamp+hold,
                                      oldest_view_stamp(front, rear)+age),
                       navigation_allowed=False,memory_lease=old['lease'])

    def _partial_landmark(self, name, observation, now):
        """One small calibrated fit per distinct image, rooted in a full pair."""
        from proximity import number
        if not self.cfg.get('partial_goal_enabled',True):
            return None
        stamp = observation.frame_timestamp
        cache = self._partial_goal_cache.get(name)
        if cache is not None and cache[0] == stamp:
            return cache[1]
        self._partial_goal_cache[name] = (stamp,None)
        seed = self._goal_seeds.get(name)
        cam = self.cameras[name]
        if (seed is None or not number(stamp) or not number(now) or stamp>now or
                not cam.valid or not cam.cfg.get('mount_verified',False) or
                not self.field.cfg.get('marker_geometry_verified',False) or
                not 0 < stamp-seed['pose'].timestamp <= self.cfg.get('partial_goal_seed_max_age_s',.8) or
                not 0 <= stamp-seed['identified_at'] <= self.cfg.get('partial_goal_max_chain_s',2.)):
            return None
        if observation.goals:
            if any(tuple(g.order) != seed['order'] for g in observation.goals):
                self._goal_seeds.pop(name, None)
            # Do not rescue a rejected full pair using one of its squares, or
            # reinterpret an opposite-goal sighting with the old goal identity.
            return None
        fitted = cam.continue_goal_from_markers(
            getattr(observation,'goal_markers',()),seed['order'],seed['pose'],self.field,stamp,self.cfg)
        if fitted is None:
            return None
        pose, markers = fitted
        seed['pose'] = pose
        result = (pose,seed['order'],markers)
        self._partial_goal_cache[name] = (stamp,result)
        return result

    def _partial_scoring_aim(self, team, front, rear, snapshot, now, cfg, teams):
        from proximity import fresh
        age = cfg.get('search_frame_max_age_s',.4)
        if (team not in teams or not snapshot.healthy or not snapshot.run_enabled or
                front.ball is None or not views_fresh(front, rear, now, age)):
            return None
        order = tuple(teams[team]['attack_goal_order'])
        attack = teams[team]['attack_goal']
        defend_order = ('B','A') if attack == 'north' else ('A','B')
        for name, observation, required_order in (('front',front,order),('rear',rear,defend_order)):
            if name == 'rear' and (not cfg.get('rear_goal_scoring_enabled',False) or
                    not fresh(observation,now,min(age,cfg.get('rear_goal_max_age_s',age)))):
                continue
            evidence = self._partial_landmark(name,observation,now)
            if evidence is None or evidence[1] != required_order:
                continue
            pose, landmark_order, markers = evidence
            front_cam = self.cameras['front']
            if not front_cam.valid or not front_cam.cfg.get('mount_verified',False):
                continue
            goal_xy = self.field.attack_goal(attack)
            gf,gr = world_to_body(goal_xy[0]-pose.x,goal_xy[1]-pose.y,pose.yaw_deg)
            if gf <= 0:
                continue
            radius = self.field.cfg['ball_diameter_m']/2.
            target_x = self._front_project_x(front_cam,gf,gr,radius)
            ball_bodies = self._scoring_ball_body_bounds(front,snapshot,now,cfg)
            if target_x is None or not ball_bodies:
                continue
            dx,dy = body_to_world(1.,0.,pose.yaw_deg)
            # A single square constrains the pose less strongly than a pair.
            # Reserve additional opening margin instead of treating the fit
            # residual as proof of exact chassis position.
            opening = (self.field.cfg['goal_width_m']/2.-radius-
                       cfg.get('rear_goal_shot_margin_m',.08)-cfg.get('partial_goal_shot_margin_m',.12))
            line_clear = abs(dy)>1e-6 and opening>0
            errors = []
            for local in ball_bodies:
                ball_xy = self._global_point(local,pose)
                error = wrap_angle_deg(heading_toward(goal_xy[0]-ball_xy[0],goal_xy[1]-ball_xy[1])-pose.yaw_deg)
                errors.append(error)
                if abs(dy)>1e-6 and opening>0:
                    along = (goal_xy[1]-ball_xy[1])/dy
                    line_clear = (line_clear and along>0 and abs(ball_xy[0]+along*dx)<=opening and
                                  abs(error)<=cfg.get('rear_goal_max_heading_error_deg',8.))
            identity_expiry = (self._goal_seeds[name]['identified_at']+
                               self.cfg.get('partial_goal_max_chain_s',2.))
            expires = min(oldest_view_stamp(front, rear)+age,
                          pose.timestamp+cfg.get('rear_goal_pose_max_age_s',.4),identity_expiry)
            if name == 'rear':
                expires = min(expires,rear.frame_timestamp+cfg.get('rear_goal_max_age_s',age))
            if expires < now:
                continue
            self.last_scoring_aim_reason = ('Known '+name+' goal continued from a live complete marker; '+
                                           ('forward line clear' if line_clear else 'alignment needed'))
            return ScoringAim(target_x,order,'partial_goal',front.frame_timestamp,rear.frame_timestamp,
                              min(oldest_view_stamp(front, rear),pose.timestamp),expires,
                              shooting_line_clear=line_clear,pose_timestamp=pose.timestamp,
                              rear_order=landmark_order if name=='rear' else None,
                              heading_error_deg=max(errors,key=abs),landmark_camera=name,
                              landmark_markers=markers,identity_expires_at=identity_expiry)
        return None

    def scoring_aim(self, team, front, rear, snapshot, now, nav_cfg, team_cfg):
        """Current identified geometry, then bounded stationary continuity."""
        if getattr(snapshot, 'penalty_mode', False):
            # In PK the operator sets the chassis on the shooting line. Do
            # not infer a goal or require visible markers to push straight.
            from proximity import fresh, number
            age = nav_cfg.get('search_frame_max_age_s', .4)
            if (team not in team_cfg or not snapshot.healthy or not snapshot.run_enabled or
                    any(snapshot.boundaries.values()) or not number(now) or
                    front.ball is None or not number(front.ball.x) or
                    not views_fresh(front, rear, now, age)):
                self.last_scoring_aim_reason = 'PK: waiting for live ball and clear inputs'
                return None
            fs, rs = front.frame_timestamp, rear.frame_timestamp
            self.last_scoring_aim_reason = 'PK: operator-aligned forward direction'
            return ScoringAim(0.0, tuple(team_cfg[team]['attack_goal_order']),
                              'penalty_line', fs, rs, oldest_view_stamp(front, rear), oldest_view_stamp(front, rear)+age)
        aim = self._live_scoring_aim(team,front,rear,snapshot,now,nav_cfg,team_cfg)
        if aim is None:
            aim = self._partial_scoring_aim(team,front,rear,snapshot,now,nav_cfg,team_cfg)
        if aim is not None and aim.valid_for(front,rear,now,team_cfg[team]['attack_goal_order']):
            self._remember_goal(aim,front,rear,now,nav_cfg)
            return aim
        remembered = self._remembered_goal(team,front,rear,snapshot,now,nav_cfg,team_cfg)
        return remembered

    def _live_scoring_aim(self, team, front, rear, snapshot, now, nav_cfg, team_cfg):
        """Live front goal, or a rear landmark's explicit forward direction.

        Rear fallback reuses accepted PnP; it does not rerun localization on
        every navigation/motor check. Goal centers alone never create a pose.
        """
        from proximity import fresh, number
        def unavailable(reason):
            self.last_scoring_aim_reason = reason
            return None
        frame_age = nav_cfg.get('search_frame_max_age_s', .4)
        if (team not in team_cfg or not number(now) or not snapshot.healthy or
                not snapshot.run_enabled or front.ball is None or
                not views_fresh(front, rear, now, frame_age)):
            return unavailable('Scoring needs a live front ball and fresh enabled inputs')
        order = tuple(team_cfg[team]['attack_goal_order'])
        goal = front.goal_for(order)
        front_stamp, rear_stamp = front.frame_timestamp, rear.frame_timestamp
        expires = oldest_view_stamp(front, rear)+frame_age
        if goal is not None:
            if not number(goal.x):
                return unavailable('Invalid front goal bearing')
            self.last_scoring_aim_reason = 'Attacking goal visible in front'
            return ScoringAim(goal.x, order, 'front_goal', front_stamp, rear_stamp,
                              front_stamp, expires, front_goal=goal)
        if not nav_cfg.get('rear_goal_scoring_enabled', False):
            return unavailable('Attacking goal not visible; rear-goal scoring disabled')
        rear_age = nav_cfg.get('rear_goal_max_age_s', frame_age)
        pose_age = nav_cfg.get('rear_goal_pose_max_age_s', .4)
        pose = self._rear_scoring_pose
        attack_name = team_cfg[team]['attack_goal']
        defend_name = 'south' if attack_name == 'north' else 'north'
        defend_order = ('B', 'A') if defend_name == 'south' else ('A', 'B')
        own_goal = next((g for g in rear.goals if tuple(g.order) == defend_order), None)
        rear_cam, front_cam = self.cameras['rear'], self.cameras['front']
        if (own_goal is None or not fresh(rear, now, rear_age) or
                pose is None or pose.source != 'rear' or
                self._rear_scoring_order != defend_order or
                not number(pose.timestamp) or not 0 <= now-pose.timestamp <= pose_age or
                pose.timestamp > rear_stamp or not rear_cam.valid or not front_cam.valid or
                not rear_cam.cfg.get('mount_verified', False) or
                not front_cam.cfg.get('mount_verified', False) or
                not self.field.cfg.get('marker_geometry_verified', False)):
            return unavailable('Rear defending goal needs a fresh trusted marker pose')
        # Current marker quads must still support the accepted goal identity.
        corners = getattr(own_goal, 'marker_corners', {})
        if not (any(k.endswith('_left') and len(v) == 4 for k, v in corners.items()) and
                any(k.endswith('_right') and len(v) == 4 for k, v in corners.items())):
            return unavailable('Rear goal corners no longer support scoring')
        if not all(number(v) for v in (pose.x, pose.y, pose.yaw_deg, pose.reprojection_error_px)):
            return unavailable('Rear pose is not a finite calibrated estimate')
        if (pose.reprojection_error_px > self.cfg['max_reprojection_error_px'] or
                not self.field.contains_robot_center(pose.x, pose.y, margin=0.)):
            return unavailable('Rear pose failed field or image consistency')
        own_xy = self.field.attack_goal(defend_name)
        own_f, own_r = world_to_body(own_xy[0]-pose.x, own_xy[1]-pose.y, pose.yaw_deg)
        expected_bearing = math.degrees(math.atan2(
            own_r-rear_cam.cfg['mount_right_m'], own_f-rear_cam.cfg['mount_forward_m']))
        observed_bearing = self._camera_bearing(rear_cam, own_goal.x, own_goal.y,
                                               rear.width, rear.height)
        heading_limit = nav_cfg.get('rear_goal_max_heading_error_deg', 8.)
        if observed_bearing is None:
            return unavailable('Rear goal bearing unavailable')
        if getattr(own_goal, 'localization_only', False):
            if pose.timestamp != rear_stamp:
                return unavailable('Rear diagonal landmark needs its current calibrated pose')
            heading_delta = 0.
        else:
            heading_delta = wrap_angle_deg(expected_bearing-observed_bearing)
        if abs(heading_delta) > heading_limit:
            return unavailable('Rear image changed beyond the trusted pose heading')
        # Use today's rear bearing, not an old aligned yaw during a fast turn.
        # Translation still comes only from the short-lived accepted PnP pose.
        aim_pose = replace(pose, yaw_deg=wrap_angle_deg(pose.yaw_deg+heading_delta))
        goal_xy = self.field.attack_goal(attack_name)
        goal_f, goal_r = world_to_body(goal_xy[0]-aim_pose.x, goal_xy[1]-aim_pose.y,
                                      aim_pose.yaw_deg)
        if goal_f <= 0:
            return unavailable('Attacking goal is behind the forward shooting direction')
        radius = self.field.cfg['ball_diameter_m']/2.
        target_x = self._front_project_x(front_cam, goal_f, goal_r, radius)
        if target_x is None:
            return unavailable('Attacking-goal projection unavailable')
        ball_bodies = self._scoring_ball_body_bounds(front, snapshot, now, nav_cfg)
        if not ball_bodies:
            # A zero image correction with no usable ball geometry must not
            # leave final alignment waiting forever. Reacquire/orbit instead.
            return unavailable('Rear-goal aim needs current ball-position evidence')
        direction_x, direction_y = body_to_world(1., 0., aim_pose.yaw_deg)
        opening = self.field.cfg['goal_width_m']/2.-radius-nav_cfg.get('rear_goal_shot_margin_m', .08)
        line_clear = abs(direction_y) > 1e-6 and opening > 0
        heading_errors = []
        for ball_body in ball_bodies:
            ball_xy = self._global_point(ball_body, aim_pose)
            heading_error = wrap_angle_deg(heading_toward(goal_xy[0]-ball_xy[0],
                                                          goal_xy[1]-ball_xy[1])-aim_pose.yaw_deg)
            heading_errors.append(heading_error)
            if abs(direction_y) > 1e-6 and opening > 0:
                along = (goal_xy[1]-ball_xy[1])/direction_y
                hit_x = ball_xy[0]+along*direction_x
                line_clear = (line_clear and along > 0 and abs(hit_x) <= opening and
                              abs(heading_error) <= heading_limit)
        # Both ends of an inferred contact interval must fit through the goal.
        # Report the larger heading error rather than hiding it in a midpoint.
        heading_error = max(heading_errors, key=abs)
        expires = min(expires, rear_stamp+rear_age, pose.timestamp+pose_age)
        self.last_scoring_aim_reason = ('Rear goal establishes forward scoring line' if line_clear else
                                       'Rear goal supplies direction; final ball/heading alignment needed')
        return ScoringAim(target_x, order, 'rear_goal', front_stamp, rear_stamp,
                          min(front_stamp, rear_stamp, pose.timestamp), expires,
                          shooting_line_clear=line_clear, pose_timestamp=pose.timestamp,
                          rear_order=defend_order, heading_error_deg=heading_error,
                          rear_goal=own_goal)

    def front_ball_expected_tof_cm(self,front_obs,world_nav_cfg):
        """Crude range-consistency check, independent from world-coordinate pose."""
        if front_obs.ball is None or not getattr(front_obs.ball, 'radius_reliable', True):
            return None
        cam = self.cameras['front']
        if not cam.cfg.get('mount_verified', False):
            return None
        rel = cam.target_body(front_obs.ball,self.field.cfg['ball_diameter_m'],
                              .02,self.cfg['max_ball_range_m'])
        if rel is None or rel[0] <= 0:
            return None
        radius = self.field.cfg['ball_diameter_m']/2
        height = world_nav_cfg.get('tof_mount_height_m', radius)
        # Horizontal central ray through a grounded sphere. A real ToF sees
        # a finite area; this is only the existing loose consistency check.
        # A ray missing an off-axis ball must not assign a wall's range to it.
        chord_sq = radius*radius - (radius-height)**2 - rel[1]*rel[1]
        if chord_sq <= 0:
            return None
        surface_m = rel[0] - world_nav_cfg['tof_mount_forward_m'] - math.sqrt(chord_sq)
        return 100 * max(0.0,surface_m)

    def _near_partial_range_verified(self, front, goal, snapshot, now, cfg, d):
        """Confirm an initially clipped close ball using distinct near pairs.

        Repeated guard queries cannot count the same camera or ToF sample
        twice. A missing/far range never starts or advances this candidate.
        """
        from proximity import close_ball, number
        age = cfg.get('relative_orbit_tof_max_age_s', .25)
        frame_age = cfg.get('relative_orbit_frame_max_age_s', .4)
        raw = getattr(snapshot, 'tof_raw_timestamp', None)
        sample = getattr(snapshot, 'tof_latest_cm', None)
        ball = front.ball
        box = ball.bbox
        if (not getattr(ball, 'close_visible', False) or
                not close_ball(front, cfg.get('ball_image_tolerance', .15),
                               cfg.get('relative_min_ball_radius_px', 25.)) or
                d > contact_entry_limit(cfg) or not number(sample) or
                not cfg.get('relative_orbit_hard_min_cm', 4.) <= sample <= contact_entry_limit(cfg) or
                getattr(snapshot, 'tof_status', '') != 'valid' or
                not number(raw) or not 0 <= now-raw <= age or
                len(box) != 4 or not all(number(v) for v in box) or
                box[2] <= 0 or box[3] <= 0):
            self._scoring_range_candidate = None
            return False
        frame = front.frame_timestamp
        aim_key = goal.source_key if isinstance(goal, ScoringAim) else tuple(goal.order)
        old = self._scoring_range_candidate
        same = False
        if old is not None:
            x, _, width, _ = box
            ox, _, old_width, _ = old['box']
            same = (old['team'] == snapshot.team and old['aim'] == aim_key and
                    0 <= frame-old['frame'] <= frame_age and
                    0 <= raw-old['raw'] <= age and abs(ball.x-old['x']) <= .18 and
                    min(x+width, ox+old_width)-max(x, ox) >= .40*min(width, old_width) and
                    -12. <= sample-old['range'] <= 3.)
        if not same:
            self._scoring_range_candidate = {
                'first': max(frame, raw), 'frame': frame, 'raw': raw,
                'team': snapshot.team, 'aim': aim_key, 'x': ball.x,
                'box': box, 'range': sample, 'count': 1}
            return False
        if frame <= old['frame'] or raw <= old['raw']:
            return False
        old.update(frame=frame, raw=raw, x=ball.x, box=box, range=sample,
                   count=old['count']+1)
        return (old['count'] >= max(2, cfg.get('contact_confirm_frames', 2)) and
                min(frame, raw)-old['first']+1e-9 >= cfg.get('relative_preaim_hold_s', .12))

    def scoring_range_verified(self, front, goal, snapshot, now, cfg):
        """Verify metric range, or carry a verified identity into live clipping.

        The continuation is renewed only by new, aligned images and fresh
        measured range. A close clipped ball may establish identity from a
        sustained sequence of distinct near pairs. Inferred contact has its
        own separate permission.
        """
        from proximity import clearance, fresh, number, scoring_aligned
        ball = front.ball
        d = clearance(snapshot)
        latest = getattr(snapshot, 'tof_latest_cm', None)
        stamp = getattr(snapshot, 'tof_timestamp', None)
        age = cfg.get('relative_orbit_tof_max_age_s', .25)
        frame_age = cfg.get('relative_orbit_frame_max_age_s', .4)
        aim_current = (not isinstance(goal, ScoringAim) or
                       (goal.front_timestamp == front.frame_timestamp and
                        goal.evidence_timestamp <= now <= goal.expires_at and
                        (goal.identity_expires_at is None or now <= goal.identity_expires_at) and
                        (goal.source != 'goal_memory' or
                         bool(getattr(goal.memory_lease,'valid',False)))))
        if (not snapshot.healthy or not snapshot.run_enabled or any(snapshot.boundaries.values()) or
                not fresh(front, now, frame_age) or not aim_current or not scoring_aligned(ball, goal, cfg) or
                not number(d) or not number(latest) or not number(stamp) or
                not 0 <= now-stamp <= age or abs(snapshot.tof_cm-latest)>12 or
                d < cfg.get('relative_orbit_hard_min_cm', 4.)):
            self._scoring_range_track = self._scoring_range_candidate = None
            return False
        if isinstance(goal, ScoringAim) and not goal.navigation_allowed:
            # Stationary memory retains an established contact permission,
            # but absent goal evidence cannot qualify new range identity.
            return False
        frame = front.frame_timestamp
        if getattr(ball, 'radius_reliable', True):
            self._scoring_range_candidate = None
            expected = self.front_ball_expected_tof_cm(front, cfg)
            verified = expected is not None and abs(d-expected)<=100*cfg['tof_camera_difference_tolerance_m']
        else:
            old = self._scoring_range_track
            verified = False
            if old is not None and getattr(ball, 'close_visible', False):
                old_frame, old_team, old_x, old_box, old_d = old
                x, _, w, _ = ball.bbox
                ox, _, ow, _ = old_box
                # A different region, an implausible range jump or a lost
                # visual track cannot continue the previous range identity.
                verified = (old_team == snapshot.team and 0 <= frame-old_frame <= frame_age and
                            abs(ball.x-old_x)<=.18 and
                            min(x+w,ox+ow)-max(x,ox)>=.40*min(w,ow) and
                            d<=35. and -12.<=d-old_d<=3.)
            if verified:
                self._scoring_range_candidate = None
            else:
                verified = self._near_partial_range_verified(front, goal, snapshot, now, cfg, d)
        if not verified:
            self._scoring_range_track = None
            return False
        self._scoring_range_candidate = None
        if self._scoring_range_track is None or frame>self._scoring_range_track[0]:
            self._scoring_range_track = ((frame, snapshot.team, ball.x, ball.bbox, d)
                                         if d<=50. else None)
        return True

    def shot_clear(self,team,front,rear,snapshot,now,world_nav_cfg,team_cfg,
                   require_pose=True, *, obstacle_context=None):
        """Firing guard for a live front target or explicit rear-derived aim.

        Rear-goal aiming always requires trusted rear landmark geometry, even
        during relative navigation. Neither source excludes hidden opponents.
        """
        if obstacle_context is not None:
            front, rear = obstacle_context.views_for(front, rear, now)
        if getattr(snapshot, 'penalty_mode', False):
            return False, 'PK: straight push only; kicker not requested'
        if world_nav_cfg.get('require_native_shot', False) and not all(
                obs.diagnostics.get('native_objects', False) for obs in required_views(front, rear).values()):
            return False, 'Waiting for native-resolution shot verification on required cameras' 
        pose=self.trusted_pose(now)
        ball=self.active_ball(now)
        if not snapshot.healthy or not snapshot.run_enabled:
            self._scoring_range_track = self._scoring_range_candidate = None
            return False,'sensor fault / run-enable OFF'
        if any(snapshot.boundaries.values()):
            self._scoring_range_track = self._scoring_range_candidate = None
            return False,'field boundary active'
        target=self.scoring_aim(team, front, rear, snapshot, now, world_nav_cfg, team_cfg)
        if target is None or not target.valid_for(front, rear, now, team_cfg[team]['attack_goal_order']):
            self._scoring_range_track = self._scoring_range_candidate = None
            return False,self.last_scoring_aim_reason
        from proximity import scoring_aligned
        if not scoring_aligned(front.ball, target, world_nav_cfg):
            self._scoring_range_track = self._scoring_range_candidate = None
            return False,('rear-derived shot line misses the goal opening' if
                          target.source == 'rear_goal' and not target.shooting_line_clear else
                          'ball / correct goal not aligned in forward shooting corridor')
        contact = self.ball_contact_evidence(front, rear, snapshot, now, world_nav_cfg, aim=target)
        contact_ready = bool(contact is not None and contact.confirmed and
                             contact.valid_for(front, rear, snapshot, now, target))
        if not target.navigation_allowed and not contact_ready:
            return False, 'Remembered goal requires already confirmed stationary ball contact'
        if require_pose and (pose is None or (ball is None and not contact_ready)):
            return False,'trusted pose or mapped ball unavailable'
        from safety import robot_in_path
        # A newly plausible hat may need another image for ordinary driving,
        # but it is not permission to release a loaded kicker.
        for candidate in front.diagnostics.get('hat_rejections', []):
            if candidate.get('reason') != 'awaiting fresh confirmation':
                continue
            x,y,w,h = candidate['bbox']
            half = world_nav_cfg['shot_front_image_corridor_fraction'] + world_nav_cfg['shot_front_hat_padding_fraction']
            if x <= front.width*(.5+half) and x+w >= front.width*(.5-half):
                return False,'unconfirmed hat candidate in firing corridor'
        if robot_in_path(front,world_nav_cfg['shot_front_image_corridor_fraction'],
                         world_nav_cfg['shot_front_hat_padding_fraction']):
            return False,'front camera detects robot hat in firing corridor'
        if not contact_ready:
            # Establish measured-range identity during approach as well as at
            # firing distance. Blind mode deliberately seats past ball_cm.
            verified=self.scoring_range_verified(front,target,snapshot,now,world_nav_cfg)
            if world_nav_cfg.get('contact_mode', 'auto') == 'blind':
                return False,'blind mount needs confirmed close-ball contact'
            if snapshot.tof_cm is None:
                return False,'ToF unavailable; close-ball contact not confirmed'
            latest = getattr(snapshot, 'tof_latest_cm', None)
            if latest is not None and abs(latest-world_nav_cfg['shoot_tof_cm'])>world_nav_cfg['shoot_distance_tolerance_cm']:
                return False,'latest ToF outside calibrated kicking distance'
            if abs(snapshot.tof_cm-world_nav_cfg['shoot_tof_cm'])>world_nav_cfg['shoot_distance_tolerance_cm']:
                return False,'ball outside calibrated kicking distance'
            if not verified:
                return False,'camera/ToF range or continuous close-ball identity not verified'
        if pose is not None:
            from field import heading_toward,wrap_angle_deg
            goal_xy=self.field.attack_goal(team_cfg[team]['attack_goal'])
            if contact_ready:
                # Slivers cannot refresh the ordinary mapped ball track. Use
                # current local contact bounds only for this shot check.
                # Neither these positions nor inferred ToF enter the map.
                local = self._scoring_ball_body_bounds(front, snapshot, now, world_nav_cfg)
                shot_balls = tuple(self._global_point(point, pose) for point in local)
            else:
                shot_balls = (ball.position(now),) if ball is not None else ()
            if require_pose and not shot_balls:
                return False,'current local ball geometry unavailable'
            for ball_xy in shot_balls:
                heading=heading_toward(goal_xy[0]-ball_xy[0],goal_xy[1]-ball_xy[1])
                if require_pose and abs(wrap_angle_deg(heading-pose.yaw_deg))>world_nav_cfg['goal_heading_tolerance_deg']:
                    return False,'world heading inconsistent with goal'
                if self.field.shot_corridor_blocked(ball_xy,goal_xy,
                        self.robot_positions(now),world_nav_cfg['shot_corridor_radius_m']):
                    return False,'tracked opponent near ball-to-goal corridor'
        elif require_pose:
            return False,'trusted world pose / ball unavailable'
        # This is only visual risk mitigation, not an occlusion-proof guarantee.
        return True,('confirmed close-ball contact and scoring line clear (vision can still miss opponents)'
                     if contact_ready else
                     'rear-goal scoring line clear (vision can still miss opponents)'
                     if target.source == 'rear_goal' else
                     'mapped alignment clear (vision can still miss opponents)'
                     if require_pose else
                     'relative alignment clear (hidden opponents NOT ruled out)')
