from __future__ import annotations

from dataclasses import dataclass, replace
import math

from field import body_to_world
from localization import CameraGeometry
from proximity import number, fresh


DEFAULTS = {
    'enabled': True,
    'dimensions_verified': False,
    'allow_ball_approach': True,
    'reject_outside_field': True,
    'hat_width_min_m': .18,
    'hat_width_max_m': .23,
    'min_visible_width_fraction': .70,
    'range_error_fraction': .35,
    'range_error_m': .10,
    'opponent_radius_m': .27,
    'own_front_extent_m': .23,
    'max_frame_age_s': .25,
    'max_pose_age_s': .40,
    'pose_error_m': .20,
    'pose_yaw_error_deg': 10.,
    'min_hat_fill': .65,
    'min_hat_width_px': 12.,
    'border_margin_px': 3.,
    'ball_center_gate': .10,
    'ball_min_confidence': .65,
    'separation_extra_m': .10,
    'max_relative_speed_m_s': 3.,
}


def validate_hat_avoidance_config(settings):
    """Validate optional settings without loading cameras or hardware."""
    cfg = dict(DEFAULTS, **settings)
    for key in ('enabled', 'dimensions_verified', 'allow_ball_approach', 'reject_outside_field'):
        if type(cfg[key]) is not bool:
            raise ValueError(f'HAT_AVOIDANCE.{key} must be bool')
    for key in DEFAULTS:
        if key in ('enabled', 'dimensions_verified', 'allow_ball_approach', 'reject_outside_field'):
            continue
        if not number(cfg[key]):
            raise ValueError(f'HAT_AVOIDANCE.{key} must be a finite number')
        if cfg[key] < 0:
            raise ValueError(f'HAT_AVOIDANCE.{key} cannot be negative')
    for key in ('hat_width_min_m', 'hat_width_max_m', 'opponent_radius_m',
                'own_front_extent_m', 'max_frame_age_s', 'max_pose_age_s', 'min_hat_width_px'):
        if cfg[key] <= 0:
            raise ValueError(f'HAT_AVOIDANCE.{key} must be positive')
    if cfg['hat_width_min_m'] > cfg['hat_width_max_m']:
        raise ValueError('HAT_AVOIDANCE hat width minimum exceeds maximum')
    for key in ('min_visible_width_fraction', 'min_hat_fill', 'ball_center_gate', 'ball_min_confidence'):
        if not 0 < cfg[key] <= 1:
            raise ValueError(f'HAT_AVOIDANCE.{key} must be in (0, 1]')
    if not 0 <= cfg['range_error_fraction'] < 1:
        raise ValueError('HAT_AVOIDANCE.range_error_fraction must be in [0, 1)')
    if not 0 <= cfg['pose_yaw_error_deg'] <= 45:
        raise ValueError('HAT_AVOIDANCE.pose_yaw_error_deg must be between 0 and 45')
    return cfg


@dataclass(frozen=True)
class HatRange:
    detection: object
    camera: str
    near_body: tuple[float, float] | None = None
    far_body: tuple[float, float] | None = None
    reason: str = 'hat distance unknown'

    @property
    def known(self):
        return self.near_body is not None and self.far_body is not None


class HatObstacleContext:
    """One immutable-source assessment; permission is rechecked at each use."""
    def __init__(self, builder, front, rear, sensor, now, ranges, pose):
        self.cfg, self.tof_cfg, self.field_cfg = builder.cfg, builder.tof_cfg, builder.field_cfg
        self.front, self.rear, self.created = front, rear, now
        self.front_stamp, self.rear_stamp = front.frame_timestamp, rear.frame_timestamp
        self.front_ball = front.ball
        self.ranges, self.pose = ranges, pose
        self.range_stamp = getattr(sensor, 'tof_timestamp', None)
        self.tof_values = (getattr(sensor, 'tof_cm', None), getattr(sensor, 'tof_latest_cm', None))
        status = ('disabled' if not self.cfg['enabled'] else
                  'width and chassis measurements unverified' if not self.cfg['dimensions_verified'] else
                  'bounded visual estimates enabled')
        self.diagnostics = {'status': status, 'front': [], 'rear': [],
                            'outside_field_count': 0, 'approach_beyond_ball_count': 0,
                            'approach_reason': 'not evaluated'}
        for name in ('front', 'rear'):
            for record in ranges[name]:
                info = {'color': record.detection.color, 'bbox': record.detection.bbox,
                        'reason': record.reason}
                if record.known:
                    info['body_range_m'] = [round(math.hypot(*record.near_body), 2),
                                            round(math.hypot(*record.far_body), 2)]
                    info['forward_bounds_m'] = [round(min(record.near_body[0], record.far_body[0]), 2),
                                                round(max(record.near_body[0], record.far_body[0]), 2)]
                self.diagnostics[name].append(info)

    def _fresh_views(self, now):
        return (number(now) and now >= self.created and
                self.front.frame_timestamp == self.front_stamp and self.rear.frame_timestamp == self.rear_stamp and
                all(fresh(obs, now, self.cfg['max_frame_age_s']) for obs in (self.front, self.rear)))

    def _pose_valid(self, now):
        return (self.pose is not None and number(getattr(self.pose, 'timestamp', None)) and
                0 <= now-self.pose.timestamp <= self.cfg['max_pose_age_s'])

    def _outside(self, record, now):
        if (not self.cfg['enabled'] or not self.cfg['dimensions_verified'] or
                not self.cfg['reject_outside_field'] or not record.known or
                not self._fresh_views(now) or not self._pose_valid(now)):
            return False
        # The entire conservative segment must lie beyond one side of an
        # expanded field rectangle. Include goal recesses, chassis footprint,
        # pose/yaw error, and possible relative motion since the image.
        pose = self.pose
        obs = self.front if record.camera == 'front' else self.rear
        # Pose updates are slower than video delivery. Cover movement since
        # the older of the pose and image, not only camera delivery latency.
        # max_relative_speed bounds the combined relative motion over that
        # interval; stale evidence still expires independently above.
        age = max(0., now-obs.frame_timestamp, now-pose.timestamp)
        radial = max(math.hypot(*record.near_body), math.hypot(*record.far_body))
        margin = (self.cfg['opponent_radius_m'] + self.cfg['pose_error_m'] +
                  2*radial*math.sin(math.radians(self.cfg['pose_yaw_error_deg'])/2) +
                  self.cfg['max_relative_speed_m_s']*age)
        points = []
        for body in (record.near_body, record.far_body):
            dx, dy = body_to_world(*body, pose.yaw_deg)
            points.append((pose.x+dx, pose.y+dy))
        half_w = self.field_cfg['width_m']/2 + margin
        half_l = self.field_cfg['length_m']/2 + self.field_cfg.get('goal_depth_m', 0.) + margin
        return (all(p[0] > half_w for p in points) or all(p[0] < -half_w for p in points) or
                all(p[1] > half_l for p in points) or all(p[1] < -half_l for p in points))

    def views(self, now):
        """Return new views, restoring every raw detection when evidence expires."""
        result, removed = [], 0
        for name, obs in (('front', self.front), ('rear', self.rear)):
            outside = {id(r.detection) for r in self.ranges[name] if self._outside(r, now)}
            removed += len(outside)
            for record, info in zip(self.ranges[name], self.diagnostics[name]):
                info['outside_field'] = id(record.detection) in outside
            result.append(replace(obs, robots=[hat for hat in obs.robots if id(hat) not in outside],
                                  diagnostics={**obs.diagnostics, 'hat_outside_field': len(outside)}))
        self.diagnostics['outside_field_count'] = removed
        return tuple(result)

    def views_for(self, front, rear, now):
        # Do not apply an assessment to a newer observation or another camera.
        if front is not self.front or rear is not self.rear:
            return front, rear
        return self.views(now)

    def approach_ignored(self, front, sensor, now, target_cm):
        """Hat identities beyond the *stop at ball* travel horizon only.

        Callers must additionally require pure forward approach. No yaw,
        strafe, push, fire or ordinary route receives this exception.
        """
        def fail(reason):
            self.diagnostics.update(approach_reason=reason, approach_beyond_ball_count=0)
            for info in self.diagnostics['front']:
                info['beyond_ball_stop'] = False
            return frozenset()
        if not self.cfg['enabled'] or not self.cfg['allow_ball_approach']:
            return fail('distance-aware approach disabled')
        if not self.cfg['dimensions_verified']:
            return fail('width and chassis measurements unverified')
        if not self._fresh_views(now) or front.frame_timestamp != self.front_stamp or front.ball is not self.front_ball:
            return fail('camera evidence changed or expired')
        if not sensor.healthy or not sensor.run_enabled or any(sensor.boundaries.values()):
            return fail('disabled or boundary input')
        if not number(target_cm) or target_cm < 0:
            return fail('no stop-at-ball target')
        ball = front.ball
        if (ball is None or abs(ball.x) > self.cfg['ball_center_gate'] or
                not number(getattr(ball, 'confidence', None)) or ball.confidence < self.cfg['ball_min_confidence']):
            return fail('ball not confidently centered')
        values = (getattr(sensor, 'tof_cm', None), getattr(sensor, 'tof_latest_cm', None))
        stamp = getattr(sensor, 'tof_timestamp', None)
        if (values != self.tof_values or stamp != self.range_stamp or not number(stamp) or
                not 0 <= now-stamp <= self.tof_cfg['max_sample_age_s'] or
                any(not number(v) or not self.tof_cfg['min_valid_cm'] <= v <= self.tof_cfg.get('max_valid_cm', 360.) for v in values) or
                abs(values[0]-values[1]) > 12.):
            return fail('ToF evidence changed, inconsistent or expired')
        # Use the farther of the current readings for a conservative travel
        # horizon. The front of our chassis, not the lens or hat, must stop
        # before the other chassis. The navigation range guard stays in force.
        endpoint = self.cfg['own_front_extent_m'] + max(0., (max(values)-target_cm)/100.)
        required = (endpoint + self.tof_cfg['obstacle_stop_cm']/100. +
                    self.tof_cfg.get('stop_margin_cm', 0.)/100. + self.cfg['separation_extra_m'])
        ids = set()
        for record, info in zip(self.ranges['front'], self.diagnostics['front']):
            info['beyond_ball_stop'] = False
            if not record.known:
                continue
            age = now-self.front.frame_timestamp
            nearest_body_edge = (min(record.near_body[0], record.far_body[0]) -
                                 self.cfg['opponent_radius_m'] - self.cfg['max_relative_speed_m_s']*age)
            if nearest_body_edge > required:
                ids.add(id(record.detection))
                info['beyond_ball_stop'] = True
            info['nearest_body_edge_m'] = round(nearest_body_edge, 2)
            info['required_stop_horizon_m'] = round(required, 2)
        self.diagnostics.update(approach_beyond_ball_count=len(ids),
                                approach_reason=('hat bounds beyond ball stop horizon' if ids else
                                                 'hat distance unknown or insufficient separation'))
        return frozenset(ids)


class HatObstacleContextBuilder:
    def __init__(self, settings, camera_cfg, field_cfg, tof_cfg):
        self.cfg = validate_hat_avoidance_config(settings)
        self.field_cfg, self.tof_cfg = dict(field_cfg), dict(tof_cfg)
        # Ordinary relative/ball operation must not acquire a new dependency
        # on optional metric calibration while depth permissions are disabled.
        self.cameras = ({name: CameraGeometry.from_config(name, camera_cfg[name]) for name in ('front', 'rear')}
                        if self.cfg['enabled'] and self.cfg['dimensions_verified'] else {})

    def _range(self, name, hat, obs):
        unknown = lambda reason: HatRange(hat, name, reason=reason)
        if not self.cfg['enabled']:
            return unknown('distance filtering disabled')
        if not self.cfg['dimensions_verified']:
            return unknown('width and chassis measurements unverified')
        camera = self.cameras.get(name)
        if camera is None or not camera.valid or not camera.cfg.get('mount_verified', False):
            return unknown('lens or camera mount unverified')
        if (obs.width, obs.height) != (camera.cfg['width'], camera.cfg['height']):
            return unknown('camera resolution differs from lens calibration')
        if (getattr(hat, 'partial', False) or getattr(hat, 'oversized_hat', False) or
                getattr(hat, 'uncertain_hat', False)):
            return unknown('partial, oversized or uncertain hat')
        x, y, w, h = hat.bbox
        if not all(number(v) for v in (x,y,w,h,hat.area)) or hat.area <= 0:
            return unknown('invalid hat measurement')
        margin = self.cfg['border_margin_px']
        if (w < self.cfg['min_hat_width_px'] or h <= 0 or
                min(x, y) <= margin or x+w >= obs.width-margin or y+h >= obs.height-margin):
            return unknown('hat too small or touches image edge')
        if hat.area/(w*h) < self.cfg['min_hat_fill']:
            return unknown('fragmented hat color coverage')
        low_width = (self.cfg['hat_width_min_m']*self.cfg['min_visible_width_fraction']*
                     (1-self.cfg['range_error_fraction']))
        high_width = self.cfg['hat_width_max_m']*(1+self.cfg['range_error_fraction'])
        near = camera.target_body(hat, low_width, .01, 100.)
        far = camera.target_body(hat, high_width, .01, 100.)
        if near is None or far is None or not all(number(v) for p in (near, far) for v in p):
            return unknown('calibrated angular range unavailable')
        # Extend both ends along the optical bearing. This bound includes the
        # configured uncertainty; a camera-relative result is not world pose.
        f0, r0 = camera.cfg['mount_forward_m'], camera.cfg['mount_right_m']
        df, dr = far[0]-f0, far[1]-r0
        distance = math.hypot(df, dr)
        if distance <= 0:
            return unknown('invalid optical bearing')
        unit = (df/distance, dr/distance)
        error = self.cfg['range_error_m']
        near = (near[0]-unit[0]*error, near[1]-unit[1]*error)
        far = (far[0]+unit[0]*error, far[1]+unit[1]*error)
        if (near[0]-f0)*unit[0] + (near[1]-r0)*unit[1] <= 0:
            return unknown('range uncertainty reaches camera')
        return HatRange(hat, name, near, far, 'bounded width estimate')

    def build(self, front, rear, sensor, now, world=None):
        ranges = {name: tuple(self._range(name, hat, obs) for hat in obs.robots)
                  for name, obs in (('front', front), ('rear', rear))}
        pose = None
        if world is not None and self.field_cfg.get('marker_geometry_verified', False):
            method = getattr(world, 'trusted_pose', None)
            candidate = method(now) if method is not None else None
            if candidate is not None:
                values = (getattr(candidate, 'x', None), getattr(candidate, 'y', None),
                          getattr(candidate, 'yaw_deg', None), getattr(candidate, 'timestamp', None))
                if all(number(v) for v in values):
                    # PoseFilter can replace its estimate later. Keep this
                    # assessment tied to the exact pose used for its bounds.
                    from types import SimpleNamespace
                    pose = SimpleNamespace(x=values[0], y=values[1], yaw_deg=values[2], timestamp=values[3])
        return HatObstacleContext(self, front, rear, sensor, now, ranges, pose)
