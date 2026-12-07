from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import logging
import math
from field import body_to_world, wrap_angle_deg


LOG = logging.getLogger(__name__)
_CALIBRATION_WARNED = set()


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw_deg: float
    timestamp: float
    reprojection_error_px: float
    source: str


class CameraGeometry:
    def __init__(self, name, cfg, calibration=None):
        self.name, self.cfg = name, cfg
        self.calibration = calibration
        # Older synthetic tests/calibration files without a model are pinhole.
        # from_config() ignores unusable saved data and leaves geometry unavailable.
        self.lens_model = (calibration.get('lens_model', 'pinhole') if calibration
                           else cfg.get('lens_model', 'pinhole'))
        if self.lens_model not in ('pinhole', 'fisheye'):
            raise ValueError(f'{name}: unsupported lens model {self.lens_model!r}')
        self.valid = calibration is not None
        self.calibration_issue = None
        self.last_pose_reason = 'no attempt' 
        self.K = None
        self.dist = None
        if calibration is not None:
            import numpy as np
            width,height = calibration['image_size']
            if (int(width),int(height)) != (cfg['width'],cfg['height']):
                raise ValueError(f'{name}: calibration resolution {width}x{height} '
                                 f'differs from configured {cfg["width"]}x{cfg["height"]}')
            self.K = np.asarray(calibration['camera_matrix'],dtype=float).reshape((3,3))
            self.dist = np.asarray(calibration['dist_coeffs'],dtype=float).reshape(-1,1)
            if not np.isfinite(self.K).all() or not np.isfinite(self.dist).all():
                raise ValueError(f'{name}: camera calibration contains non-finite values')
            if self.lens_model == 'fisheye' and self.dist.shape != (4,1):
                raise ValueError(f'{name}: fisheye calibration needs exactly 4 coefficients')
            if self.lens_model == 'pinhole' and self.dist.size not in (4, 5, 8, 12, 14):
                raise ValueError(f'{name}: pinhole calibration needs 4, 5, 8, 12 or 14 coefficients')
            if not 0 < self.K[0,0] < 1e5 or not 0 < self.K[1,1] < 1e5:
                raise ValueError(f'{name}: invalid camera focal length')

    @classmethod
    def from_config(cls,name,cfg):
        """Use saved calibration only when it is compatible and well formed.

        An unusable calibration disables metric geometry, not camera capture or
        image-space navigation. Configuration errors such as an unsupported
        lens model still propagate; no guessed calibration is substituted.
        """
        uncalibrated = cls(name,cfg)
        path = Path(cfg['calibration_file'])
        size = (cfg['width'], cfg['height'])
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            if not isinstance(data, dict):
                raise ValueError('saved calibration must be a JSON object')
            if data.get('calibrated') is not True:
                raise ValueError('saved file is not marked calibrated')
            stored = data.get('lens_model', 'pinhole')
            expected = cfg.get('lens_model', 'pinhole')
            if stored != expected:
                raise ValueError(f'saved lens model {stored!r} differs from configured {expected!r}')
            return cls(name,cfg,data)
        except (OSError, UnicodeError, ValueError, TypeError, KeyError, OverflowError) as exc:
            reason = str(exc)
            uncalibrated.calibration_issue = reason
            uncalibrated.last_pose_reason = 'Calibration unavailable: ' + reason
            warning = (name, str(path), size, reason)
            if warning not in _CALIBRATION_WARNED:
                _CALIBRATION_WARNED.add(warning)
                LOG.warning('%s calibration unavailable for %sx%s (%s): %s; '
                            'continuing without calibrated geometry',
                            name, *size, path, reason)
            return uncalibrated

    def normalized_ray(self,u,v):
        """Lens-undistorted camera ray, (right, down, forward) normalized by z."""
        if not self.valid:
            return None
        import cv2
        import numpy as np
        point = np.array([[[u,v]]],dtype=float)
        if self.lens_model == 'fisheye':
            pt = cv2.fisheye.undistortPoints(point,self.K,self.dist)
        else:
            pt = cv2.undistortPoints(point,self.K,self.dist)
        return (float(pt[0,0,0]),float(pt[0,0,1]))

    def target_body(self,det,physical_width_m,min_range=0.15,max_range=5.0):
        """Rough metric target location based on calibrated angular size.

        Best for round ball of KNOWN diameter; hat sizes are only approximate.
        Distances are estimates, not collision or shot clearance certificates.
        """
        if not self.valid or physical_width_m <= 0:
            return None
        u,v = det.pixel_center
        ray = self.normalized_ray(u,v)
        if ray is None:
            return None
        # For a ball use the fitted radius; for a hat use its bounding width.
        apparent = 2*det.radius_px if det.radius_px > 0 else det.bbox[2]
        if apparent < 4:
            return None
        if self.lens_model == 'fisheye':
            # An apparent pixel diameter does NOT scale linearly with range on
            # a wide-angle lens. Infer angular diameter from undistorted rays.
            left = self.normalized_ray(u - apparent/2, v)
            right = self.normalized_ray(u + apparent/2, v)
            if left is None or right is None:
                return None
            a = (left[0], left[1], 1.)
            b = (right[0], right[1], 1.)
            dot = sum(i*j for i,j in zip(a,b))
            ma = math.sqrt(sum(i*i for i in a))
            mb = math.sqrt(sum(i*i for i in b))
            angular_width = math.acos(max(-1., min(1., dot/(ma*mb))))
            if not 0.001 < angular_width < 1.7:
                return None
            # Approximate sphere diameter (for hats this is a rough width).
            range_m = physical_width_m / (2*math.sin(angular_width/2))
            depth = range_m / math.sqrt(1 + ray[0]**2 + ray[1]**2)
        else:
            depth = float(self.K[0,0]) * physical_width_m / apparent
        if not min_range <= depth <= max_range:
            return None
        rx,ry = ray
        pitch = math.radians(self.cfg['pitch_down_deg'])
        forward_cam = depth * (math.cos(pitch)-ry*math.sin(pitch))
        right_cam = depth * rx
        # Positive yaw offset is clockwise from robot front to camera forward.
        yaw = math.radians(self.cfg['yaw_offset_deg'])
        f = forward_cam*math.cos(yaw) - right_cam*math.sin(yaw)
        r = forward_cam*math.sin(yaw) + right_cam*math.cos(yaw)
        return (f+self.cfg['mount_forward_m'], r+self.cfg['mount_right_m'])

    def _marker_layouts(self, goal, field, settings):
        """Return bounded row assignments (physical key -> observed key).

        Two colors are required to identify the goal end. A single observed
        square in a column is not inherently a lower square. Calibrated ray
        elevation resolves its row when sufficiently far from the horizon;
        otherwise try both, with physical PnP checks and ambiguity rejection.
        """
        from itertools import product
        centers = dict(getattr(goal, 'marker_centers', {}))
        corners = getattr(goal, 'marker_corners', {})
        for key, points in corners.items():
            if len(points) == 4 and key not in centers:
                centers[key] = tuple(sum(p[i] for p in points)/4 for i in (0,1))
        keys = ('bottom_left','top_left','bottom_right','top_right')
        centers = {k:v for k,v in centers.items() if k in keys}
        use_top = settings.get('use_top_markers', True)
        if not getattr(goal,'rows_unverified',False):
            return [{k:k for k in centers if use_top or k.startswith('bottom_')}]
        pitch = math.radians(self.cfg['pitch_down_deg'])
        height = self.cfg['mount_height_m']
        lower = field.cfg['marker_bottom_center_z_m']
        upper = field.cfg['marker_top_center_z_m']
        # Do not assume the camera always lies between the two marker rows.
        bracketed = lower < height < upper
        horizon_margin = math.radians(settings.get('marker_horizon_margin_deg', 2.0))

        def elevation(k):
            ray = self.normalized_ray(*centers[k])
            if ray is None or not all(math.isfinite(v) for v in ray):
                return None
            rx,ry=ray
            up=-math.sin(pitch)-ry*math.cos(pitch)
            f=math.cos(pitch)-ry*math.sin(pitch)
            return math.atan2(up,math.hypot(f,rx))

        options=[]
        for side in ('left','right'):
            seen=[k for k in centers if k.endswith('_'+side)]
            if not seen:
                return []
            angles={k:elevation(k) for k in seen}
            if any(v is None for v in angles.values()):
                return []
            if len(seen)==2:
                lo,hi=sorted(seen,key=lambda k:angles[k])
                opts=[{'bottom_'+side:lo,'top_'+side:hi}]
            else:
                k=seen[0]; angle=angles[k]
                rows=('bottom','top')
                if bracketed and abs(angle)>horizon_margin:
                    rows=('top',) if angle>0 else ('bottom',)
                opts=[{row+'_'+side:k} for row in rows]
            options.append(opts)
        result=[]
        for left,right in product(*options):
            layout={**left,**right}
            if not use_top:
                layout={k:v for k,v in layout.items() if k.startswith('bottom_')}
            if (any(k.endswith('_left') for k in layout) and
                any(k.endswith('_right') for k in layout)):
                result.append(layout)
        return result

    def pose_from_goal(self,goal,field,now,settings):
        """Use all available reliable corners on both sides of an identified goal.

        A row assignment must satisfy calibrated height, pitch, roll,
        positive depth, field bounds and reprojection checks. Conflicting
        nearly equal pose hypotheses are rejected instead of guessed.
        """
        self.last_pose_reason = 'pose attempt started'
        if not self.valid:
            self.last_pose_reason = 'lens intrinsics missing'
            return None
        import numpy as np
        name = field.goal_for_order(goal.order)
        if name is None:
            self.last_pose_reason = 'unknown marker color order'
            return None
        world=field.marker_world_corners(name)
        centers=field.marker_world_points(name)
        corner_data=getattr(goal,'marker_corners',{})
        valid=[]; reasons=[]
        for layout in self._marker_layouts(goal,field,settings):
            keys=[k for k,v in layout.items() if len(corner_data.get(v,()))==4]
            if any(k.endswith('_left') for k in keys) and any(k.endswith('_right') for k in keys):
                points_3d=np.asarray([p for k in keys for p in world[k]],dtype=np.float64)
                points_2d=np.asarray([p for k in keys for p in corner_data[layout[k]]],dtype=np.float64)
            elif len(layout)==4 and all(v in goal.marker_centers for v in layout.values()):
                # Four non-collinear known centers retain the legacy planar PnP
                # path. Two or three centers alone are diagnostic only.
                keys=list(layout)
                points_3d=np.asarray([centers[k] for k in keys],dtype=np.float64)
                points_2d=np.asarray([goal.marker_centers[layout[k]] for k in keys],dtype=np.float64)
            else:
                continue
            solved=self._solve_goal_points(points_3d,points_2d,name,field,now,settings)
            if solved is None:
                reasons.append(self.last_pose_reason)
            else:
                score,pose=solved
                valid.append((score,pose,tuple(keys)))
        if not valid:
            self.last_pose_reason = ('; '.join(dict.fromkeys(reasons)) if reasons else
                                    'need two different-color square quads or four centers; check row geometry')
            return None
        valid.sort(key=lambda item:item[0])
        score,pose,keys=valid[0]
        for other_score,other,_ in valid[1:]:
            if other_score-score > 1.0:
                break
            if (math.hypot(pose.x-other.x,pose.y-other.y)>.20 or
                    abs(wrap_angle_deg(pose.yaw_deg-other.yaw_deg))>10.):
                self.last_pose_reason='ambiguous marker rows: no trusted pose'
                return None
        self.last_pose_reason = ('PnP accepted ['+'+'.join(keys)+
                                 f']; reprojection {pose.reprojection_error_px:.1f}px')
        return pose

    def _refine_level_pose(self, pose, points_3d, points_2d, field, name, settings):
        """Fit only X/Y/yaw with the measured rigid camera mount held fixed.

        A planar solve can admit near-mirror solutions when markers are small.
        This bounded least-squares fit uses the known height/pitch/zero roll to
        resolve that ambiguity, but only if it also fits the original pixels.
        No additional dependency or persistent state is required.
        """
        import cv2
        import numpy as np
        pitch=math.radians(self.cfg['pitch_down_deg'])
        sp,cp=math.sin(pitch),math.cos(pitch)
        def residual(v):
            x,y,yaw=v
            th=yaw+math.radians(self.cfg['yaw_offset_deg'])
            st,ct=math.sin(th),math.cos(th)
            R=np.array([[ct,-st,0.],[-sp*st,-sp*ct,-cp],[cp*st,cp*ct,-sp]])
            ox,oy=body_to_world(self.cfg['mount_forward_m'],self.cfg['mount_right_m'],math.degrees(yaw))
            camera=np.array([x+ox,y+oy,self.cfg['mount_height_m']])
            t=-R@camera.reshape(3,1)
            if np.any(points_3d@R[2]+t.ravel()[2]<=.01):
                return None
            rv,_=cv2.Rodrigues(R)
            if self.lens_model=='fisheye':
                uv,_=cv2.fisheye.projectPoints(points_3d.reshape(-1,1,3),rv,t,self.K,self.dist)
            else:
                uv,_=cv2.projectPoints(points_3d,rv,t,self.K,self.dist)
            return (uv.reshape(-1,2)-points_2d).ravel()
        v=np.array([pose.x,pose.y,math.radians(pose.yaw_deg)])
        for _ in range(6):
            r=residual(v)
            if r is None or not np.isfinite(r).all():
                return None
            columns=[]
            for axis in range(3):
                shifted=v.copy(); shifted[axis]+=.0001
                q=residual(shifted)
                if q is None:
                    return None
                columns.append((q-r)/.0001)
            delta,_,rank,_=np.linalg.lstsq(np.column_stack(columns),-r,rcond=None)
            if rank<3 or not np.isfinite(delta).all() or np.linalg.norm(delta)>.6:
                return None
            candidate=v+delta
            q=residual(candidate)
            if q is None or np.linalg.norm(q)>np.linalg.norm(r)+1e-6:
                break
            v=candidate
            if np.linalg.norm(delta)<1e-5:
                break
        r=residual(v)
        if r is None or not np.isfinite(r).all() or not field.contains_robot_center(v[0],v[1],margin=0.):
            return None
        yaw=wrap_angle_deg(math.degrees(v[2]))
        _,oy=body_to_world(self.cfg['mount_forward_m'],self.cfg['mount_right_m'],yaw)
        goal_y=field.marker_world_points(name)['bottom_left'][1]
        if (name=='north' and v[1]+oy>=goal_y) or (name=='south' and v[1]+oy<=goal_y):
            return None
        err=float(np.linalg.norm(r.reshape(-1,2),axis=1).mean())
        if err>min(settings['max_reprojection_error_px'],settings.get('mount_fit_max_error_px',2.5)):
            return None
        return Pose(float(v[0]),float(v[1]),yaw,pose.timestamp,err,self.name)

    def continue_goal_from_markers(self, markers, order, seed, field, now, settings):
        """Fit live complete squares only after a full pair established identity.

        One color never identifies a goal from scratch. The known camera mount
        constrains this small fit; ambiguous rows/objects and jumps are rejected.
        No PWM integration or invented square corners are used.
        """
        if not self.valid or seed is None:
            return None
        import cv2
        import numpy as np
        name = field.goal_for_order(order)
        if name is None:
            return None
        world = field.marker_world_corners(name)
        pitch = math.radians(self.cfg['pitch_down_deg'])
        yaw = math.radians(seed.yaw_deg+self.cfg['yaw_offset_deg'])
        sp, cp, st, ct = math.sin(pitch), math.cos(pitch), math.sin(yaw), math.cos(yaw)
        rotation = np.array([[ct,-st,0.],[-sp*st,-sp*ct,-cp],[cp*st,cp*ct,-sp]])
        ox, oy = body_to_world(self.cfg['mount_forward_m'], self.cfg['mount_right_m'], seed.yaw_deg)
        camera = np.array([seed.x+ox, seed.y+oy, self.cfg['mount_height_m']])
        translation = -rotation@camera.reshape(3,1)
        rv, _ = cv2.Rodrigues(rotation)
        hypotheses = []
        for marker in markers:
            if (getattr(marker, 'clipped', True) or len(getattr(marker, 'corners', ())) != 4 or
                    min(marker.bbox[2:]) < 12):
                continue
            for side, color in zip(('left', 'right'), order):
                if marker.key != color:
                    continue
                for row in (('bottom','top') if settings.get('use_top_markers',True) else ('bottom',)):
                    key = row+'_'+side
                    physical = np.asarray(world[key], dtype=float)
                    if np.any(physical@rotation[2]+translation.ravel()[2] <= .01):
                        continue
                    if self.lens_model == 'fisheye':
                        projected, _ = cv2.fisheye.projectPoints(physical.reshape(-1,1,3), rv,
                                                               translation, self.K, self.dist)
                    else:
                        projected, _ = cv2.projectPoints(physical, rv, translation, self.K, self.dist)
                    projected = projected.reshape(-1,2)
                    width = float(np.ptp(projected[:,0]))
                    height = float(np.ptp(projected[:,1]))
                    offset = math.dist(tuple(projected.mean(axis=0)), marker.pixel_center)
                    if (not all(math.isfinite(v) for v in (width,height,offset)) or
                            min(width,height) < 5 or offset > self.cfg['width']*.22 or
                            not .35 <= marker.bbox[2]/width <= 2.8 or
                            not .35 <= marker.bbox[3]/height <= 2.8):
                        continue
                    hypotheses.append((offset/max(12.,width,height), key, marker, physical))
        # Bounded work: the nearest plausible square associations only.
        hypotheses.sort(key=lambda item:item[0])
        matches = []
        for _, key, marker, physical in hypotheses[:4]:
            fitted = self._refine_level_pose(
                Pose(seed.x,seed.y,seed.yaw_deg,now,seed.reprojection_error_px,self.name),
                physical, np.asarray(marker.corners,dtype=float), field, name, settings)
            if (fitted is None or fitted.reprojection_error_px > settings.get('partial_goal_max_reprojection_error_px',2.) or
                    math.hypot(fitted.x-seed.x,fitted.y-seed.y) > settings.get('partial_goal_max_position_jump_m',.20) or
                    abs(wrap_angle_deg(fitted.yaw_deg-seed.yaw_deg)) > settings.get('partial_goal_max_yaw_jump_deg',12.)):
                continue
            matches.append((fitted, marker, key))
        if not matches:
            return None
        matches.sort(key=lambda item:item[0].reprojection_error_px)
        best, marker, key = matches[0]
        for other, _, _ in matches[1:]:
            if (other.reprojection_error_px-best.reprojection_error_px <= .5 and
                    (math.hypot(best.x-other.x,best.y-other.y) > .05 or
                     abs(wrap_angle_deg(best.yaw_deg-other.yaw_deg)) > 3.)):
                return None
        return best, (marker,)

    def _solve_goal_points(self,points_3d,points_2d,name,field,now,settings):
        import numpy as np
        import cv2
        try:
            if self.lens_model == 'fisheye':
                undist = cv2.fisheye.undistortPoints(
                    points_2d.reshape(-1,1,2), self.K, self.dist, P=self.K)
                pixels=undist.reshape(-1,2)
                distortion=None
            else:
                pixels=points_2d
                distortion=self.dist
            # IPPE returns possible planar poses, but its approximate solutions
            # can be biased by single-pixel errors on small, distant markers.
            # Also solve with ITERATIVE; reject candidates that violate the
            # camera mounting constraints and choose the best valid fit.
            solutions=[]
            if len(points_3d)>=8:
                n,rv,tv,_ = cv2.solvePnPGeneric(
                    points_3d,pixels,self.K,distortion,flags=cv2.SOLVEPNP_IPPE)
                if n:
                    solutions.extend(zip(rv,tv))
            ok,rvec,tvec=cv2.solvePnP(
                points_3d,pixels,self.K,distortion,flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                solutions.append((rvec,tvec))
            valid=[]
            rejected = {'height':0, 'pitch':0, 'outside field':0, 'reprojection':0,
                        'orientation':0, 'roll':0, 'backside':0, 'invalid projection':0}
            for rvec,tvec in solutions:
                if not (np.isfinite(rvec).all() and np.isfinite(tvec).all()):
                    rejected['invalid projection'] += 1
                    continue
                R,_=cv2.Rodrigues(rvec)
                if np.any((points_3d @ R[2] + tvec.ravel()[2]) <= 0):
                    rejected['invalid projection'] += 1
                    continue
                cam_xyz=(-R.T@tvec).reshape(3)
                direction=(R.T@np.array([0.,0.,1.])).reshape(3)
                if np.linalg.norm(direction[:2])<0.1:
                    rejected['orientation'] += 1
                    continue
                camera_yaw=math.degrees(math.atan2(float(direction[0]),float(direction[1])))
                robot_yaw=wrap_angle_deg(camera_yaw-self.cfg['yaw_offset_deg'])
                # The camera must view the goal from inside its end plane.
                goal_y=field.marker_world_points(name)['bottom_left'][1]
                if (name=='north' and cam_xyz[1]>=goal_y) or (name=='south' and cam_xyz[1]<=goal_y):
                    rejected['backside'] += 1
                    continue
                roll=math.degrees(math.atan2(float(R[0,2]),-float(R[1,2])))
                if abs(roll)>settings.get('max_camera_roll_error_deg',15.0):
                    rejected['roll'] += 1
                    continue
                cam_height=float(cam_xyz[2])
                height_error=abs(cam_height-self.cfg['mount_height_m'])
                if height_error>settings['max_camera_height_error_m']:
                    rejected['height'] += 1
                    continue
                camera_pitch=math.degrees(math.atan2(
                    -float(direction[2]), math.hypot(float(direction[0]),float(direction[1]))))
                if abs(camera_pitch-self.cfg['pitch_down_deg']) > settings.get('max_camera_pitch_error_deg', 20.0):
                    rejected['pitch'] += 1
                    continue
                offx,offy=body_to_world(
                    self.cfg['mount_forward_m'],self.cfg['mount_right_m'],robot_yaw)
                x=float(cam_xyz[0])-offx
                y=float(cam_xyz[1])-offy
                if not field.contains_robot_center(x, y, margin=0.0):
                    rejected['outside field'] += 1
                    continue
                if self.lens_model=='fisheye':
                    projected,_=cv2.fisheye.projectPoints(
                        points_3d.reshape(-1,1,3),rvec,tvec,self.K,self.dist)
                else:
                    projected,_=cv2.projectPoints(points_3d,rvec,tvec,self.K,self.dist)
                error=float(np.linalg.norm(projected.reshape(-1,2)-points_2d,axis=1).mean())
                if not math.isfinite(error) or error>settings['max_reprojection_error_px']:
                    rejected['reprojection'] += 1
                    continue
                pose=Pose(x,y,robot_yaw,now,error,self.name)
                # Prefer low reprojection error, with weak physical pose prior.
                score=error+6.0*height_error+.05*abs(camera_pitch-self.cfg['pitch_down_deg'])+.05*abs(roll)
                valid.append((score,pose))
            if valid:
                valid.sort(key=lambda item:item[0])
                score,pose=valid[0]
                # Prefer a mount-constrained fit only when it explains the
                # image almost as well as the unrestricted PnP candidates.
                # Fit the best candidates, not arbitrary locations.
                refined=[]
                best_error=min(p.reprojection_error_px for _,p in valid)
                for _,seed in valid[:2]:
                    fitted=self._refine_level_pose(seed,points_3d,points_2d,field,name,settings)
                    if fitted is not None and fitted.reprojection_error_px <= best_error+.75:
                        refined.append(fitted)
                if refined:
                    refined.sort(key=lambda p:p.reprojection_error_px)
                    chosen=refined[0]
                    if not any(p.reprojection_error_px-chosen.reprojection_error_px<=.5 and
                               (math.hypot(p.x-chosen.x,p.y-chosen.y)>.20 or
                                abs(wrap_angle_deg(p.yaw_deg-chosen.yaw_deg))>10.)
                               for p in refined[1:]):
                        return chosen.reprojection_error_px,chosen
                for other_score,other in valid[1:]:
                    if other_score-score>1.0:
                        break
                    if (math.hypot(pose.x-other.x,pose.y-other.y)>.20 or
                        abs(wrap_angle_deg(pose.yaw_deg-other.yaw_deg))>10.):
                        self.last_pose_reason='PnP rejected: ambiguous planar pose'
                        return None
                return score,pose
            self.last_pose_reason = ('PnP rejected: ' + ', '.join(
                f'{key}={count}' for key,count in rejected.items() if count)
                if any(rejected.values()) else 'PnP produced no valid solution')
            return None
        except (cv2.error,ValueError) as exc:
            self.last_pose_reason = 'PnP exception: ' + str(exc)[:90]
            return None


    def pose_from_marker_centers(self, goal, field, now, settings):
        """Approximate diagnostic pose from two known-height colored centers.

        Intersect each calibrated ray at its own physical marker height.
        Works for top, bottom and diagonal pairs. Never authorizes mapped
        planning or firing; near-horizon intersections are rejected.
        """
        if not self.valid or not settings.get('approx_centers_enabled',False):
            return None
        name=field.goal_for_order(goal.order)
        if name is None:
            return None
        centers=getattr(goal,'marker_centers',{})
        physical=field.marker_world_points(name)
        pitch=math.radians(self.cfg['pitch_down_deg'])
        camera_yaw=math.radians(self.cfg['yaw_offset_deg'])
        camera_height=self.cfg['mount_height_m']

        def to_body(pixel,elevation):
            ray=self.normalized_ray(*pixel)
            if ray is None or not all(math.isfinite(v) for v in ray):
                return None
            rx,ry=ray
            down=math.sin(pitch)+ry*math.cos(pitch)
            if abs(down)<=.015:
                return None
            depth=(camera_height-elevation)/down
            distance=depth*math.sqrt(1+rx*rx+ry*ry)
            if not .08<distance<settings['center_pair_max_range_m']:
                return None
            f=depth*(math.cos(pitch)-ry*math.sin(pitch)); r=depth*rx
            return (f*math.cos(camera_yaw)-r*math.sin(camera_yaw)+self.cfg['mount_forward_m'],
                    f*math.sin(camera_yaw)+r*math.cos(camera_yaw)+self.cfg['mount_right_m'])

        valid=[]
        for layout in self._marker_layouts(goal,field,settings):
            for lk,lv in layout.items():
                if not lk.endswith('_left') or lv not in centers:
                    continue
                for rk,rv in layout.items():
                    if not rk.endswith('_right') or rv not in centers:
                        continue
                    lp,rp=centers[lv],centers[rv]
                    if math.dist(lp,rp)<settings['center_pair_min_sep_px']:
                        continue
                    left,right=physical[lk],physical[rk]
                    lb,rb=to_body(lp,left[2]),to_body(rp,right[2])
                    if lb is None or rb is None:
                        continue
                    df,dr=rb[0]-lb[0],rb[1]-lb[1]
                    baseline=math.hypot(right[0]-left[0],right[1]-left[1])
                    residual=abs(math.hypot(df,dr)-baseline)/baseline
                    if residual>settings['center_pair_max_baseline_error_fraction']:
                        continue
                    yaw=wrap_angle_deg(math.degrees(math.atan2(right[0]-left[0],right[1]-left[1]))-
                                       math.degrees(math.atan2(dr,df)))
                    ol=body_to_world(*lb,yaw); or_=body_to_world(*rb,yaw)
                    x=(left[0]-ol[0]+right[0]-or_[0])/2
                    y=(left[1]-ol[1]+right[1]-or_[1])/2
                    if field.contains_robot_center(x,y,margin=0.0):
                        valid.append((residual,Pose(x,y,yaw,now,float('nan'),self.name+'_centers')))
        if not valid:
            return None
        valid.sort(key=lambda item:item[0])
        score,pose=valid[0]
        if any(s-score<.05 and (math.hypot(pose.x-p.x,pose.y-p.y)>.30 or
                               abs(wrap_angle_deg(pose.yaw_deg-p.yaw_deg))>15.)
               for s,p in valid[1:]):
            return None
        return pose

    # Compatibility for existing diagnostic callers.
    pose_from_bottom_centers = pose_from_marker_centers


class PoseFilter:
    def __init__(self,cfg):
        self.cfg = cfg
        self.pose = None
        self.consecutive = 0
        self.last_candidate = None

    def reset(self):
        self.pose = None
        self.consecutive = 0
        self.last_candidate = None

    def _compatible(self, a, b):
        return (math.hypot(a.x-b.x, a.y-b.y) <= self.cfg['max_position_jump_m']
                and abs(wrap_angle_deg(a.yaw_deg-b.yaw_deg)) <= self.cfg['max_yaw_jump_deg'])

    def update(self,candidate):
        if candidate is None or not all(math.isfinite(v) for v in (
                candidate.x, candidate.y, candidate.yaw_deg, candidate.timestamp)):
            return self.pose
        prev = self.last_candidate
        if prev is not None and candidate.timestamp <= prev.timestamp:
            return self.pose
        max_age = self.cfg['max_pose_age_s']
        if (prev is not None and candidate.timestamp-prev.timestamp <= max_age
                and self._compatible(candidate, prev)):
            self.consecutive += 1
        else:
            self.consecutive = 1
        self.last_candidate = candidate
        if self.consecutive < self.cfg['min_consecutive_poses']:
            return self.pose
        if (self.pose is None or candidate.timestamp-self.pose.timestamp > max_age
                or not self._compatible(candidate, self.pose)):
            self.pose = candidate
        else:
            alpha = self.cfg['position_smoothing']
            self.pose = Pose(self.pose.x*(1-alpha)+candidate.x*alpha,
                             self.pose.y*(1-alpha)+candidate.y*alpha,
                             wrap_angle_deg(self.pose.yaw_deg+alpha*wrap_angle_deg(
                                 candidate.yaw_deg-self.pose.yaw_deg)),
                             candidate.timestamp,candidate.reprojection_error_px,
                             candidate.source)
        return self.pose

    def fresh(self,now):
        return self.pose if (self.pose is not None
                            and 0 <= now-self.pose.timestamp <= self.cfg['max_pose_age_s']) else None
