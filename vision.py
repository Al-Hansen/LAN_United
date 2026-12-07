from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Optional
import math
import json
from pathlib import Path
import time


@dataclass(frozen=True)
class Detection:
    color: str
    x: float                        # -1 left, +1 right
    y: float                        # -1 top, +1 bottom
    area: float
    bbox: tuple[int, int, int, int]
    radius_px: float = 0.0
    # Confidence is a heuristic image-quality score, not a probability.
    confidence: float = 1.0
    partial: bool = False
    # A red fragment's enclosing radius is not the physical ball's radius.
    radius_reliable: bool = True
    close_visible: bool = False   # bottom-clipped, large red region; hold, not range evidence
    oversized_hat: bool = False  # not an accepted hat size; possible close obstacle
    uncertain_hat: bool = False  # plausible near silhouette, unreliable hat geometry
    hat_filter_reason: str = ''

    @property
    def pixel_center(self):
        x, y, w, h = self.bbox
        return (x + w / 2.0, y + h / 2.0)


@dataclass(frozen=True)
class GoalMarker:
    """One current colored marker, without an inferred goal or physical row.

    ``key`` is the configured A/B identity; ``color`` is its HSV profile key.
    Corners are real contour vertices in native image coordinates. Clipped
    contours keep their visible extent but never invent metric square corners.
    """
    key: str
    color: str
    pixel_center: tuple[float, float]
    bbox: tuple[int, int, int, int]
    area: float
    corners: tuple[tuple[float, float], ...] = ()
    clipped: bool = False


@dataclass
class Goal:
    order: tuple[str, str]
    x: float
    y: float
    bbox: tuple[int, int, int, int]
    marker_boxes: tuple[tuple[int, int, int, int], ...] = ()
    # keys: top_left, top_right, bottom_left, bottom_right
    marker_centers: dict[str, tuple[float, float]] = field(default_factory=dict)
    # Each marker has 4 image corners ordered TL, TR, BR, BL (clockwise).
    marker_corners: dict[str, tuple[tuple[float, float], ...]] = field(default_factory=dict)

    # Live vision groups by image column; a single square may be top or bottom.
    rows_unverified: bool = False
    localization_only: bool = False

    @property
    def bottom_pair(self):
        return all(k in self.marker_corners and len(self.marker_corners[k]) == 4
                   for k in ('bottom_left', 'bottom_right'))

    @property
    def four_markers(self):
        return all(k in self.marker_centers for k in
                   ('top_left', 'top_right', 'bottom_left', 'bottom_right'))


@dataclass
class GoalBox:
    """Visible light-gray 48x24in floor area, NOT an identified target goal.

    marker_order is filled ONLY when a nearby colored-marker pair identifies
    the field end. Without it, both end boxes are visually indistinguishable.
    corners, when available, are far-left/far-right/near-right/near-left.
    """
    x: float
    y: float
    area: float
    bbox: tuple[int, int, int, int]
    corners: tuple[tuple[float, float], ...] = ()
    marker_order: Optional[tuple[str, str]] = None


@dataclass
class Observation:
    ball: Optional[Detection] = None
    robots: list[Detection] = field(default_factory=list)
    goals: list[Goal] = field(default_factory=list)
    goal_boxes: list[GoalBox] = field(default_factory=list)
    width: int = 640
    height: int = 480
    frame_timestamp: Optional[float] = None
    diagnostics: dict = field(default_factory=dict)
    # Individual current-frame markers survive loss of the opposite column.
    # They are evidence for a geometry solver, not independent goal identity.
    goal_markers: tuple[GoalMarker, ...] = ()
    camera_disabled: bool = False  # Explicit operator selection, never a failed frame

    def goal_for(self, order):
        return next((g for g in self.goals if g.order == tuple(order) and not g.localization_only), None)


def _normalized(pixel, extent):
    return 2.0 * pixel / extent - 1.0


def _overlap_fraction(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax+aw, bx+bw), min(ay+ah, by+bh)
    return max(0, x1-x0) * max(0, y1-y0) / max(1, aw*ah)


class VisionProcessor:
    def __init__(self, hsv_ranges, vision_cfg, goal_colors, team_cfg, gray_enabled=False,
                 camera_cfg=None):
        import cv2
        import numpy as np
        self.cv2, self.np = cv2, np
        self.ranges, self.cfg, self.goal_colors, self.team_cfg = (
            hsv_ranges, vision_cfg, goal_colors, team_cfg)
        n = vision_cfg['morph_kernel']
        self.kernel = np.ones((n, n), dtype=np.uint8)
        self.gray_enabled = bool(gray_enabled and "goal_gray" in hsv_ranges)
        # Threshold arrays and morphology kernels are constant for a launched
        # profile. Avoid allocating them repeatedly for every color/frame.
        self.thresholds = {color: [(np.asarray(lo, dtype=np.uint8),
                                    np.asarray(hi, dtype=np.uint8)) for lo, hi in bands]
                           for color, bands in hsv_ranges.items()}
        self.marker_kernel = self._kernel(vision_cfg.get('marker_morph_kernel', n))
        self.ball_open_kernel = self._kernel(vision_cfg.get('ball_open_kernel', 3))
        self.ball_close_kernel = self._kernel(vision_cfg.get('ball_close_kernel', 5))
        self.gray_surround_kernel = np.ones((17, 17), dtype=np.uint8)
        self.camera_cfg = dict(camera_cfg) if camera_cfg is not None else None
        self.hats_enabled = vision_cfg.get('hats_enabled', True)
        self.height_bands = self._resolve_height_bands()
        self._tracked_ball = None
        self._track_stamp = None
        self._last_processed_stamp = None
        self._track_shape = None
        self._hat_candidates = []
        self._hat_stamp = None
        self._hat_frame_shape = None
        self.runtime_scale = 1.0
        self._small_processor = None
        self._small_shape = None
        self._pixel_scale = 1.0
        self.retain_oversized_hats = True
        if not self.hats_enabled:
            return
        maximum = self.cfg.get('hat_max_area_px')
        if maximum is not None and (type(maximum) not in (int, float) or
                not math.isfinite(maximum) or maximum < self.cfg['hat_min_area_px']):
            raise ValueError('hat_max_area_px must be None or >= hat_min_area_px')
        for key, default, low, high in (
                ('hat_min_aspect', .70, .1, 2.), ('hat_max_aspect', 5.5, 2., 20.),
                ('hat_min_fill', .55, 0., 1.), ('hat_min_solidity', .78, 0., 1.),
                ('hat_confirm_area_fraction', .012, 0., .10),
                ('hat_confirm_max_gap_s', .40, .05, 1.)):
            v = self.cfg.get(key, default)
            if type(v) not in (int,float) or not math.isfinite(v) or not low <= v <= high:
                raise ValueError(f'{key} must be in [{low}, {high}]')
        if type(self.cfg.get('hat_confirm_frames', 2)) is not int or not 1 <= self.cfg.get('hat_confirm_frames', 2) <= 4:
            raise ValueError('hat_confirm_frames must be 1..4')

    @classmethod
    def for_camera(cls, name, *, hats_enabled=None):
        """Use the camera's selected HSV profile, including calibrated gray."""
        import config as C
        from color_profiles import has_calibrated_color, profile_path, ranges_for
        path = profile_path()
        settings = (C.VISION if hats_enabled is None else
                    dict(C.VISION, hats_enabled=hats_enabled))
        return cls(ranges_for(name, path=path), settings, C.GOAL_MARKER_COLORS,
                   C.TEAMS, gray_enabled=has_calibrated_color(name, 'goal_gray', path),
                   camera_cfg=C.CAMERAS[name])

    def _kernel(self, size):
        if type(size) is not int or size < 1 or size > 15 or size % 2 == 0:
            raise ValueError('Vision morphology kernels must be odd integers from 1 to 15')
        return self.np.ones((size, size), dtype=self.np.uint8)

    def _horizon_fraction(self):
        """Reference row for empirical bands, not a physical height proof.

        For a level, unrolled camera a compatible lens calibration supplies
        the principal row. Otherwise use an explicit manual adjustment or the
        image midpoint. Wide-angle distortion and mounting errors still need
        visual checking of the drawn bands.
        """
        cfg = self.camera_cfg or {}
        manual = cfg.get('horizon_y_fraction')
        if manual is not None:
            value = float(manual)
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError('horizon_y_fraction must be between 0 and 1')
            return value, 'manual row'
        filename = cfg.get('calibration_file')
        if filename:
            path = Path(filename)
            if not path.is_absolute():
                path = Path(__file__).resolve().parent / path
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(data, dict):
                    return .5, 'image midpoint'
                size = data.get('image_size')
                if (data.get('calibrated') and
                        tuple(size) == (cfg.get('width'), cfg.get('height')) and
                        data.get('lens_model', 'pinhole') == cfg.get('lens_model', 'pinhole')):
                    cy = float(data['camera_matrix'][1][2]) / float(size[1])
                    if math.isfinite(cy) and 0 < cy < 1:
                        return cy, 'lens principal row'
            except (OSError, TypeError, ValueError, KeyError, IndexError):
                pass
        return .5, 'image midpoint'

    def _resolve_height_bands(self):
        # Direct, camera-agnostic construction keeps the legacy unrestricted
        # image behavior used by offline callers and existing saved fixtures.
        result = {'enabled': False, 'reason': 'no camera mounting configuration'}
        if self.camera_cfg is None:
            return result
        settings = {'enabled': True, 'max_abs_pitch_deg': 3.0,
                    'hat_center': [.30, .58], 'ball_center': [.48, 1.0],
                    'show': True, 'allow_tilted': False,
                    # Opt in in the release config. Older/custom callers keep
                    # their previous center-only behavior until configured.
                    'hat_extent_check_enabled': False,
                    'hat_extent_y_min': .20, 'hat_extent_y_max': .65,
                    'hat_max_outside_fraction': .15, 'hat_extent_margin_px': 3,
                    'hat_extent_near_min_width_fraction': .30,
                    'hat_extent_near_min_aspect': 1.5,
                    'hat_extent_near_min_area_fraction': .035}
        global_settings = self.cfg.get('object_bands', {})
        overrides = self.camera_cfg.get('object_bands', {})
        if not isinstance(global_settings, dict) or not isinstance(overrides, dict):
            raise ValueError('object_bands must be a configuration object')
        settings.update(global_settings)
        settings.update(overrides)
        if not settings['enabled']:
            result['reason'] = 'disabled in configuration'
            return result
        pitch = float(self.camera_cfg.get('pitch_down_deg', float('nan')))
        maximum = float(settings['max_abs_pitch_deg'])
        if not math.isfinite(maximum) or maximum < 0:
            raise ValueError('object_bands.max_abs_pitch_deg must be finite and nonnegative')
        if (not math.isfinite(pitch) or abs(pitch) > maximum) and not settings['allow_tilted']:
            result['reason'] = 'camera is not configured level; broad detection retained'
            return result
        horizon, source = self._horizon_fraction()
        shift = horizon - .5
        result = {'enabled': True, 'horizon': horizon, 'source': source,
                  'show': bool(settings['show'])}
        for key in ('hat_center', 'ball_center'):
            if key == 'hat_center' and not self.hats_enabled:
                continue
            values = settings[key]
            if (not isinstance(values, (tuple, list)) or len(values) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in values) or
                    not 0 <= values[0] < values[1] <= 1):
                raise ValueError(f'object_bands.{key} requires two increasing fractions in [0,1]')
            # Configured bands use .5 as their reference horizon; move both
            # edges with a measured/manual principal row, clamping at the frame.
            result[key] = [max(0., values[0] + shift),
                           min(1., values[1] + shift)]
            if result[key][0] >= result[key][1]:
                raise ValueError(f'object_bands.{key} lies outside the image after row adjustment')
        result['hat_extent_check_enabled'] = bool(self.hats_enabled and settings['hat_extent_check_enabled'])
        if result['hat_extent_check_enabled']:
            lo, hi = settings['hat_extent_y_min'], settings['hat_extent_y_max']
            if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (lo, hi))
                    or not 0 <= lo < hi <= 1):
                raise ValueError('Hat extent bounds require increasing fractions in [0,1]')
            result['hat_extent'] = [max(0., lo + shift), min(1., hi + shift)]
            if result['hat_extent'][0] >= result['hat_extent'][1]:
                raise ValueError('Hat extent band lies outside the image after row adjustment')
            for key in ('hat_max_outside_fraction', 'hat_extent_near_min_width_fraction',
                        'hat_extent_near_min_area_fraction'):
                value = settings[key]
                if (type(value) not in (int, float) or not math.isfinite(value)
                        or not 0 <= value < 1):
                    raise ValueError(f'object_bands.{key} must be a fraction in [0,1)')
                result[key] = float(value)
            aspect = settings['hat_extent_near_min_aspect']
            if type(aspect) not in (int, float) or not math.isfinite(aspect) or aspect < 1:
                raise ValueError('object_bands.hat_extent_near_min_aspect must be >= 1')
            result['hat_extent_near_min_aspect'] = float(aspect)
            margin = settings['hat_extent_margin_px']
            if type(margin) is not int or not 0 <= margin <= 32:
                raise ValueError('object_bands.hat_extent_margin_px must be an integer from 0 to 32')
            result['hat_extent_margin_px'] = margin
        return result

    def _in_height_band(self, kind, center_y, height):
        if not self.height_bands['enabled']:
            return True
        lo, hi = self.height_bands[kind + '_center']
        return lo <= center_y / height <= hi

    def _mask(self, hsv, color):
        cv2, np = self.cv2, self.np
        bands = self.thresholds[color]
        # Most colors have one interval. Start with its result rather than
        # clearing and OR-ing an additional full-frame allocation every time.
        mask = (cv2.inRange(hsv, *bands[0]) if bands
                else np.zeros(hsv.shape[:2], dtype=np.uint8))
        for lower, upper in bands[1:]:
            cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper), dst=mask)
        if color == self.cfg['ball_color']:
            # Modest closing joins narrow shadow gaps without expanding the
            # HSV color definition. Avoid a large closing kernel which could
            # merge the ball with unrelated red objects.
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.ball_close_kernel)
            return cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.ball_open_kernel)
        kernel = self.marker_kernel if color in self.goal_colors.values() else self.kernel
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    def _contours(self, mask):
        return self.cv2.findContours(mask, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE)[0]

    def _filter_hat_extents(self, mask, color, diagnostics):
        """Inspect full colored components before ball/goal exclusions.

        A vertical crop could manufacture a convincing hat from a tall object.
        Component labels let us remove that whole object while preserving a
        separate hat at the same horizontal position. This is an empirical
        height filter, not proof that an object is outside the playing field.
        A hat touching a same-color background may become inseparable from it.

        Broad nearby silhouettes can outgrow the configured band. Retain them
        as uncertain obstacles, without claiming a usable hat diameter/range.
        """
        cv2, np = self.cv2, self.np
        bands = self.height_bands
        if not bands.get('enabled') or not bands.get('hat_extent_check_enabled'):
            return mask.copy(), None
        if not cv2.countNonZero(mask):
            return mask.copy(), None
        height, width = mask.shape
        # Label only the occupied rectangle, retaining whole connected regions.
        rx, ry, rw, rh = cv2.boundingRect(mask)
        roi = mask[ry:ry+rh, rx:rx+rw]
        count, labels, stats, _ = cv2.connectedComponentsWithStats(roi, connectivity=8)
        lo, hi = bands['hat_extent']
        margin = bands['hat_extent_margin_px']
        y0 = max(0, math.floor(lo * height) - margin)
        y1 = min(height, math.ceil(hi * height) + margin)
        inside = np.bincount(labels[max(0,y0-ry):max(0,min(rh,y1-ry))].ravel(), minlength=count)
        keep = np.full(count, 255, dtype=np.uint8)
        keep[0] = 0
        uncertain = np.zeros(count, dtype=np.uint8)
        minimum = max(35. * self._pixel_scale**2, self.cfg['hat_min_area_px'] * .25)
        for label in range(1, count):
            x, y, bw, bh, pixels = map(int, stats[label])
            x, y = x+rx, y+ry
            if pixels < minimum:
                continue
            outside = 1. - float(inside[label]) / pixels
            decision, reason = 'accept', 'within expected height'
            if outside > bands['hat_max_outside_fraction']:
                centered = self._in_height_band('hat', y + bh / 2., height)
                broad = (bw / width >= bands['hat_extent_near_min_width_fraction']
                         and bw / max(1, bh) >= bands['hat_extent_near_min_aspect'])
                clipped = (x <= margin or x + bw >= width - margin
                           or y <= margin or y + bh >= height - margin)
                large = pixels / (width * height) >= bands['hat_extent_near_min_area_fraction']
                if centered and broad and (clipped or large):
                    decision = 'uncertain'
                    reason = 'height extent; possible nearby or clipped hat'
                    uncertain[label] = 255
                    diagnostics['hat_extent_uncertain'] += 1
                else:
                    decision, reason = 'reject', 'color extends outside expected height'
                    keep[label] = 0
                    diagnostics['hat_extent_rejected'] += 1
                    if not centered:
                        diagnostics['hat_band_rejected'] += 1
                        if len(diagnostics['rejected_bands']) < 16:
                            diagnostics['rejected_bands'].append(
                                {'kind': 'hat', 'bbox': (x, y, bw, bh)})
            if len(diagnostics['hat_extent_components']) < 24:
                diagnostics['hat_extent_components'].append({
                    'color': color, 'bbox': (x, y, bw, bh), 'pixels': pixels,
                    'outside_fraction': round(outside, 4),
                    'decision': decision, 'reason': reason})
        filtered = np.zeros_like(mask)
        filtered[ry:ry+rh, rx:rx+rw] = keep[labels]
        if not np.any(uncertain):
            return filtered, None
        flags = np.zeros_like(mask)
        flags[ry:ry+rh, rx:rx+rw] = uncertain[labels]
        return filtered, flags

    @staticmethod
    def _quad_corners(contour, cv2):
        """Return image corners TL/TR/BR/BL only for a real quadrilateral.

        Do not manufacture corners from a bounding box for metric pose:
        under perspective, bounding-box corners are not square corners.
        """
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        if perimeter <= 0:
            return None
        poly = cv2.approxPolyDP(hull, 0.025 * perimeter, True)
        if len(poly) != 4 or not cv2.isContourConvex(poly):
            return None
        points = [(float(p[0][0]), float(p[0][1])) for p in poly]
        # A level robot and vertically mounted squares normally produce two
        # upper and two lower points. Reject extreme/ambiguous views.
        ordered = sorted(points, key=lambda p: p[1])
        top = sorted(ordered[:2], key=lambda p: p[0])
        bottom = sorted(ordered[2:], key=lambda p: p[0])
        return (top[0], top[1], bottom[1], bottom[0])

    def _markers(self, mask, width, height, diagnostic=None):
        cv2 = self.cv2
        results = []
        for contour in self._contours(mask):
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            ratio = w / max(1, h)
            reason = ('area' if area < self.cfg['marker_min_area_px'] else
                      'aspect' if not self.cfg['marker_min_aspect'] <= ratio <= self.cfg['marker_max_aspect'] else
                      'image height' if (y+h/2) / height > self.cfg['marker_top_fraction'] else None)
            if diagnostic is not None:
                key = 'accepted' if reason is None else 'rejected'
                diagnostic[key] += 1
                if reason is not None:
                    diagnostic['reasons'][reason] = diagnostic['reasons'].get(reason, 0) + 1
                # Avoid clutter from single-pixel noise; still count it above.
                if area >= 12 and len(diagnostic['candidates']) < 20:
                    diagnostic['candidates'].append({'bbox': (x,y,w,h), 'area_px': round(area),
                        'aspect': round(ratio,2), 'reason': reason or 'accepted'})
            if reason is not None:
                continue
            # A square clipped by the image boundary may still supply a
            # center, but the artificial edge is not a physical corner.
            quad = (self._quad_corners(contour, cv2)
                    if x>1 and y>1 and x+w<width-1 and y+h<height-1 else None)
            results.append((x+w/2, y+h/2, (x,y,w,h), area, quad))
        return results

    def _goal(self, markers_a, markers_b, width, height, diagnostic=None):
        """Group opposite colors across a goal, retaining partial columns.

        Row names are provisional for live observations. The calibrated solver
        resolves upper/lower heights. A diagonal-only pair can help localize,
        but is not sufficient evidence for direct camera-relative shooting.
        """
        best, best_score = None, None
        minsep = width * self.cfg['marker_min_horizontal_separation']
        maxtop = height * self.cfg['marker_y_tolerance']
        minvert = height * self.cfg['marker_vertical_separation_fraction']
        xtol = width * self.cfg['marker_column_x_tolerance_fraction']
        max_ratio = self.cfg['marker_max_size_ratio']

        def comparable(a, b):
            return max(a[3], b[3]) / max(1.0, min(a[3], b[3])) <= max_ratio

        def column(seed, pool, sep):
            peers = [m for m in pool if m is not seed and comparable(m, seed)
                     and abs(m[0]-seed[0]) <= min(xtol, .30*sep)
                     and max(minvert, .18*sep) <= abs(m[1]-seed[1]) <= 1.4*sep]
            peer = min(peers, key=lambda m: abs(m[0]-seed[0]) +
                       .4*abs(abs(m[1]-seed[1])-.5*sep), default=None)
            return sorted([seed] if peer is None else [seed, peer], key=lambda m: m[1])

        def rejected(reason):
            if diagnostic is not None:
                diagnostic[reason] = diagnostic.get(reason, 0) + 1

        for aa in markers_a:
            for bb in markers_b:
                sep = abs(aa[0]-bb[0])
                dy = abs(aa[1]-bb[1])
                if sep < minsep:
                    rejected('horizontal separation')
                    continue
                if not comparable(aa,bb):
                    rejected('size ratio')
                    continue
                # A steep opposite-color pair need not be a single goal.
                if dy > max(maxtop, 1.25*sep):
                    rejected('vertical separation')
                    continue
                left,right = (aa,bb) if aa[0] < bb[0] else (bb,aa)
                order = ('A','B') if left is aa else ('B','A')
                ls=column(left, markers_a if left is aa else markers_b, sep)
                rs=column(right, markers_b if right is bb else markers_a, sep)
                # Keep a same-row pair for the existing relative goal bearing.
                pairs=[(l,r) for l in ls for r in rs
                       if abs(l[1]-r[1]) <= maxtop and comparable(l,r)]
                if pairs:
                    anchor_l,anchor_r = max(pairs,key=lambda pair: pair[0][1]+pair[1][1])
                else:
                    rejected('no same-row pair')
                    anchor_l,anchor_r=left,right
                # Prefer more coherent markers, then usable quadrilaterals,
                # then a same-row pair and a larger detection.
                score=(len(ls)+len(rs),sum(m[4] is not None for m in ls+rs),bool(pairs),
                       sum(m[3] for m in ls+rs),anchor_l[1]+anchor_r[1])
                # Keep only the winning description. Dense colored backgrounds
                # can produce many pairs; allocating a Goal plus dictionaries
                # for each loser adds avoidable Python/GIL work in both cameras.
                # Strict > preserves the original first-candidate tie policy.
                if best_score is None or score > best_score:
                    best_score = score
                    best = (order, ls, rs, anchor_l, anchor_r, bool(pairs))
        if best is None:
            return None
        order, ls, rs, anchor_l, anchor_r, has_pair = best
        boxes=[]; centers={}; corners={}
        for side, items in (('left',ls),('right',rs)):
            for i,m in enumerate(items):
                # Preserve legacy bottom labels for one observation per
                # column, but never assume these are physical rows.
                row='top' if len(items)==2 and i==0 else 'bottom'
                key=row+'_'+side
                boxes.append(m[2]); centers[key]=(m[0],m[1])
                if m[4] is not None:
                    corners[key]=m[4]
        x0=min(b[0] for b in boxes); y0=min(b[1] for b in boxes)
        x1=max(b[0]+b[2] for b in boxes); y1=max(b[1]+b[3] for b in boxes)
        return Goal(order,_normalized((anchor_l[0]+anchor_r[0])/2,width),
                    _normalized((anchor_l[1]+anchor_r[1])/2,height),
                    (x0,y0,x1-x0,y1-y0),tuple(boxes),centers,corners,
                    rows_unverified=True,localization_only=not has_pair)

    def _goal_boxes(self, hsv, mask, width, height):
        """Segment calibrated low-saturation floor patches with local contrast.

        Colored markers remain the only way to identify WHICH goal is seen.
        Gray alone is never a shot target or proof of a global field pose.
        """
        cv2, np = self.cv2, self.np
        results = []
        min_area = self.cfg.get('goal_box_min_area_px', 450)
        min_y = self.cfg.get('goal_box_min_bottom_fraction', 0.34)
        max_frac = self.cfg.get('goal_box_max_area_fraction', 0.78)
        for contour in self._contours(mask):
            area = cv2.contourArea(contour)
            if area < min_area or area > width*height*max_frac:
                continue
            x,y,bw,bh = cv2.boundingRect(contour)
            aspect = bw / max(1,bh)
            if not self.cfg.get('goal_box_min_aspect',0.30) <= aspect <= self.cfg.get('goal_box_max_aspect',10.0):
                continue
            if (y+bh)/height < min_y:
                continue
            # Compare the detected patch to its immediate surroundings so
            # matching a uniformly gray FLOOR or wall is not enough by itself.
            # The 17px dilation only reaches eight pixels beyond this contour.
            # Crop to exactly that neighborhood at native resolution. Using an
            # offset keeps the original contour/corner geometry unchanged and
            # image-edge clipping matches the previous full-frame operation.
            x0, y0 = max(0, x-8), max(0, y-8)
            x1, y1 = min(width, x+bw+8), min(height, y+bh+8)
            contour_mask = np.zeros((y1-y0,x1-x0), dtype=np.uint8)
            cv2.drawContours(contour_mask, [contour], -1, 255, thickness=-1,
                             offset=(-x0,-y0))
            outside = cv2.dilate(contour_mask, self.gray_surround_kernel)
            outside[contour_mask!=0] = 0
            if cv2.countNonZero(outside) < 40:
                continue
            values = hsv[y0:y1,x0:x1,2]
            gray_v = float(np.median(values[contour_mask!=0]))
            outside_v = float(np.median(values[outside!=0]))
            if gray_v-outside_v < self.cfg.get('goal_box_min_contrast_v',7):
                continue
            quad=self._quad_corners(contour,cv2)
            results.append(GoalBox(_normalized(x+bw/2,width),
                                   _normalized(y+bh/2,height),
                                   float(area),(x,y,bw,bh),quad or ()))
        return sorted(results,key=lambda r:r.area,reverse=True)[:self.cfg.get('goal_box_max_candidates',2)]

    def _ball_candidates(self, mask, width, height, diagnostics):
        cv2 = self.cv2
        candidates = []
        for contour in self._contours(mask):
            area = float(cv2.contourArea(contour))
            if area < self.cfg['ball_min_area_px']:
                continue
            x, y, bw, bh = cv2.boundingRect(contour)
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < self.cfg['ball_min_radius_px']:
                continue
            if not self._in_height_band('ball', cy, height):
                diagnostics['ball_band_rejected'] += 1
                if len(diagnostics['rejected_bands']) < 16:
                    diagnostics['rejected_bands'].append({'kind': 'ball', 'bbox': (x, y, bw, bh)})
                continue
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * math.pi * area / max(1e-9, perimeter ** 2)
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / max(1.0, hull_area)
            fill = area / max(1.0, math.pi * radius ** 2)
            aspect = min(bw, bh) / max(1, bw, bh)
            vertices = len(cv2.approxPolyDP(contour, .025 * perimeter, True))
            clipped = x <= 0 or y <= 0 or x + bw >= width or y + bh >= height
            full = (not clipped and vertices >= 6 and
                    circularity >= max(self.cfg['ball_min_circularity'],
                                       self.cfg.get('ball_full_min_circularity', .72)) and
                    fill >= self.cfg.get('ball_full_min_fill', .76) and
                    aspect >= self.cfg.get('ball_full_min_aspect', .72))
            partial = (self.cfg.get('ball_partial_enabled', True) and vertices >= 5 and
                       circularity >= self.cfg.get('ball_partial_min_circularity', .30) and
                       solidity >= self.cfg.get('ball_partial_min_solidity', .72) and
                       aspect >= self.cfg.get('ball_partial_min_aspect', .30) and
                       fill >= self.cfg.get('ball_partial_min_fill', .20))
            # A large sphere can be cut off at the bottom, leaving only a
            # broad red region (even a nearly rectangular contour). Never use
            # it for a trusted radius, and do not infer range from its area.
            close = (self.cfg.get('ball_close_enabled', True) and
                     y + bh >= height - self.cfg.get('ball_close_bottom_margin_px', 3) and
                     bw >= width * self.cfg.get('ball_close_min_width_fraction', .30) and
                     bh >= height * self.cfg.get('ball_close_min_height_fraction', .10) and
                     area >= width * height * self.cfg.get('ball_close_min_area_fraction', .045) and
                     solidity >= self.cfg.get('ball_close_min_solidity', .68) and
                     area / max(1, bw * bh) >= self.cfg.get('ball_close_min_fill', .40))
            if not full and not partial and not close:
                diagnostics['ball_shape_rejected'] += 1
                continue
            confidence = (min(1., .55 + .25 * circularity + .20 * fill) if full else
                          min(.79, .35 + .20 * circularity + .15 * solidity + .10 * fill))
            # This circle encloses only the observed red region. Never enlarge
            # a short arc into a guessed full sphere for steering or distance.
            if close:
                # Center of the visible region, not a guessed hidden sphere.
                cx, cy = x + bw / 2.0, y + bh / 2.0
                confidence = min(confidence, .65)
            detection = Detection(self.cfg['ball_color'], _normalized(cx, width),
                                  _normalized(cy, height), area, (x, y, bw, bh), float(radius),
                                  confidence=float(confidence), partial=not full,
                                  radius_reliable=bool(full and not close),
                                  close_visible=bool(close))
            candidates.append((detection, contour))
        diagnostics['ball_candidates'] = len(candidates)
        return candidates

    def _contact_sliver(self, hsv, timestamp, width, height, diagnostics):
        """Recover a visible bottom-edge sliver of an already tracked close ball.

        Keep the calibrated hue bands. Relax only S/V locally, and never
        initialize a ball track from the relaxed mask or infer metric range.
        """
        prev = self._tracked_ball
        if (not self.cfg.get('ball_contact_sliver_enabled', False) or
                prev is None or not prev.close_visible or timestamp is None or
                self._track_stamp is None or not 0 < timestamp-self._track_stamp <=
                    self.cfg.get('ball_track_max_gap_s', .40) or
                self._track_shape != (width, height)):
            return None
        cv2, np = self.cv2, self.np
        px, py, pw, ph = prev.bbox
        pad = max(2, int(width*.06))
        left, right = max(0, px-pad), min(width, px+pw+pad)
        top = max(py, int(height*.80))
        if right <= left or top >= height:
            return None
        crop = hsv[top:, left:right]
        local = np.zeros(crop.shape[:2], dtype=np.uint8)
        scale = self.cfg.get('ball_contact_sliver_sv_scale', .65)
        for lower, upper in self.thresholds[self.cfg['ball_color']]:
            lo = lower.copy()
            lo[1] = max(35, int(lo[1]*scale))
            lo[2] = max(25, int(lo[2]*scale))
            cv2.bitwise_or(local, cv2.inRange(crop, lo, upper), dst=local)
        # Closing connects small shadow gaps without opening away a thin arc.
        local = cv2.morphologyEx(local, cv2.MORPH_CLOSE, self.ball_close_kernel)
        options = []
        for contour in self._contours(local):
            x, y, w, h = cv2.boundingRect(contour)
            area = float(cv2.contourArea(contour))
            x, y = x+left, y+top
            if (y+h < height-max(2, int(height*.015)) or
                    w < width*self.cfg.get('ball_contact_sliver_min_width_fraction', .16) or
                    h < max(2, int(height*.005)) or
                    area < .35*w*h or abs(_normalized(x+w/2, width)-prev.x) > .20 or
                    min(x+w, px+pw)-max(x, px) < .45*min(w,pw)):
                continue
            shifted = contour + np.array([[[left, top]]], dtype=contour.dtype)
            _, radius = cv2.minEnclosingCircle(shifted)
            det = Detection(self.cfg['ball_color'], _normalized(x+w/2, width),
                            _normalized(y+h/2, height), area, (x,y,w,h), float(radius),
                            confidence=.58, partial=True, radius_reliable=False,
                            close_visible=True)
            options.append((det, shifted))
        if not options:
            return None
        diagnostics['ball_contact_sliver'] = True
        return max(options, key=lambda item: item[0].area)

    def _select_ball(self, candidates, timestamp, width, height, diagnostics):
        """Associate visible components without predicting a ball through loss.

        Association retains the selected target when a second red object
        appears. Only strictly newer capture timestamps update that memory.
        Calls without a timestamp keep stateless legacy behavior.
        """
        if timestamp is None:
            diagnostics['ball_track'] = 'stateless (no capture timestamp)'
            return max(candidates, key=lambda item: item[0].area * (.5 + .5 * item[0].confidence),
                       default=None)
        fresh = self._last_processed_stamp is None or timestamp > self._last_processed_stamp
        diagnostics['fresh_frame'] = fresh
        if fresh:
            if self._track_shape != (width, height):
                self._tracked_ball = None
                self._track_stamp = None
                self._track_shape = (width, height)
            if (self._track_stamp is not None and
                    timestamp - self._track_stamp > self.cfg.get('ball_track_max_gap_s', .40)):
                self._tracked_ball = None
                self._track_stamp = None
            self._last_processed_stamp = timestamp
        selected = None
        if self._tracked_ball is not None:
            previous = self._tracked_ball
            gate = self.cfg.get('ball_track_gate_fraction', .20) * max(width, height)
            area_limit = self.cfg.get('ball_track_area_ratio_limit', 5.0)
            matched = []
            for item in candidates:
                d = item[0]
                distance = math.hypot((d.x - previous.x) * width / 2,
                                      (d.y - previous.y) * height / 2)
                ratio = d.area / max(1., previous.area)
                # Close-up can grow rapidly and the visible center shifts down.
                # Associate only if the prior observed box overlaps the new
                # bottom-clipped region and the horizontal centers agree.
                close_overlap = ((d.close_visible or previous.close_visible) and
                                 abs(d.x - previous.x) <= .30 and
                                 max(_overlap_fraction(previous.bbox, d.bbox),
                                     _overlap_fraction(d.bbox, previous.bbox)) >= .30)
                if (distance <= gate and 1.0 / area_limit <= ratio <= area_limit) or close_overlap:
                    score = distance / max(1., gate) + .10 * abs(math.log(ratio)) - .05 * d.confidence
                    matched.append((score, item))
            if matched:
                selected = min(matched, key=lambda pair: pair[0])[1]
                diagnostics['ball_track'] = 'associated'
            else:
                diagnostics['ball_track'] = ('candidate outside track gate' if candidates else
                                             'missing; association memory only')
        else:
            selected = max(candidates, key=lambda item: item[0].area * (.5 + .5 * item[0].confidence),
                           default=None)
            diagnostics['ball_track'] = 'acquired' if selected is not None else 'missing'
        if fresh and selected is not None:
            self._tracked_ball = selected[0]
            self._track_stamp = timestamp
        if not fresh:
            diagnostics['ball_track'] += '; timestamp not newer'
        # selected remains None on missing/off-track input: the remembered
        # bearing never masquerades as a fresh observation for motion control.
        return selected

    def _merge_hats(self, fragments, width, height):
        """Conservative union of nearby same-color fragments of a hat.

        This does not delay a new obstacle. Separate colors remain separate,
        and merged boxes conservatively cover all contributing pixels.
        """
        gap = max(0., float(self.cfg.get('hat_merge_gap_px', 10.0)))
        groups = []
        for fragment in fragments:
            x, y, w, h, area = fragment
            group = [x, y, x + w, y + h, area]
            merged = True
            while merged:
                merged = False
                for index, other in enumerate(groups):
                    gx = max(0., max(group[0], other[0]) - min(group[2], other[2]))
                    gy = max(0., max(group[1], other[1]) - min(group[3], other[3]))
                    if gx <= gap and gy <= gap:
                        group = [min(group[0], other[0]), min(group[1], other[1]),
                                 max(group[2], other[2]), max(group[3], other[3]),
                                 group[4] + other[4]]
                        del groups[index]
                        merged = True
                        break
            groups.append(group)
        return [(int(g[0]), int(g[1]), int(g[2] - g[0]), int(g[3] - g[1]), float(g[4]))
                for g in groups if g[4] >= self.cfg['hat_min_area_px']]

    def _confirm_hats(self, candidates, timestamp, width, height, diagnostics):
        """Weak/distant shapes need fresh temporal support; no ghost tracks.

        A same-frame reread never creates confirmation. Possible nearby or
        clipped silhouettes remain immediate obstacles. Without a timestamp
        (e.g. an offline photo), geometry is reported but not tracked.
        """
        if timestamp is None:
            return candidates
        gap = self.cfg.get('hat_confirm_max_gap_s', .40)
        if (self._hat_frame_shape != (width, height) or self._hat_stamp is None or
                timestamp < self._hat_stamp or timestamp-self._hat_stamp > gap):
            self._hat_candidates = []
            self._hat_stamp = None
        fresh_capture = self._hat_stamp is None or timestamp > self._hat_stamp
        tracks = []
        accepted = []
        previous = self._hat_candidates
        used = set()
        for det in candidates:
            x,y,bw,bh = det.bbox
            immediate = (det.oversized_hat or det.uncertain_hat or
                         det.area/(width*height) >= self.cfg.get('hat_confirm_area_fraction', .012) or
                         (bw/width >= .12 and bh/height >= .055))
            matches = [(i, old, count) for i,(old,count) in enumerate(previous)
                       if i not in used and old.color == det.color and .35 <= det.area/max(1.,old.area) <= 2.85 and
                       abs(old.x-det.x) <= max(.12, 2.*bw/width) and
                       abs(old.y-det.y) <= max(.12, 2.*bh/height)]
            match = min(matches, key=lambda item: abs(item[1].x-det.x)+abs(item[1].y-det.y), default=None)
            if match is not None:
                used.add(match[0])
            count = min(self.cfg.get('hat_confirm_frames',2), (match[2]+int(fresh_capture)) if match else 1)
            tracks.append((det,count))
            if immediate or count >= self.cfg.get('hat_confirm_frames', 2):
                accepted.append(det)
            else:
                diagnostics['hat_pending'] += 1
                if len(diagnostics['hat_rejections']) < 24:
                    diagnostics['hat_rejections'].append({'bbox':det.bbox, 'color':det.color,
                        'reason':'awaiting fresh confirmation', 'count':count})
        if fresh_capture:
            self._hat_candidates = tracks
            self._hat_stamp = timestamp
            self._hat_frame_shape = (width,height)
        return accepted

    def set_runtime_scale(self, scale):
        """Use reduced resolution only for ball/hats, not calibrated landmarks."""
        scale = float(scale)
        if scale not in (.5, .75, 1.):
            raise ValueError('vision scale must be 0.5, 0.75 or 1.0')
        # Keep the cached reduced processor across native verification bursts.
        # The latest real association is copied across resolutions below.
        self.runtime_scale = scale

    @staticmethod
    def _transfer_ball_track(source, dest, width, height):
        if (source._tracked_ball is None or source._track_stamp is None or
                source._track_shape is None or
                (dest._track_stamp is not None and dest._track_stamp >= source._track_stamp)):
            return
        old_w, old_h = source._track_shape
        sx, sy = width/old_w, height/old_h
        d = source._tracked_ball
        x,y,w,h = d.bbox
        dest._tracked_ball = replace(d, bbox=(round(x*sx),round(y*sy),max(1,round(w*sx)),max(1,round(h*sy))),
                                     area=d.area*sx*sy, radius_px=d.radius_px*math.sqrt(sx*sy))
        dest._track_stamp = source._track_stamp
        dest._track_shape = (width,height)

    def process(self, frame, timestamp=None, include_landmarks=True):
        if self.runtime_scale == 1.0:
            if self._small_processor is not None and hasattr(frame, 'shape') and len(frame.shape) >= 2:
                self._transfer_ball_track(self._small_processor, self, frame.shape[1], frame.shape[0])
            return self._process_native(frame, timestamp, include_landmarks)
        started = time.perf_counter()
        if not isinstance(frame, self.np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Vision requires a three-channel BGR image')
        h, w = frame.shape[:2]
        scale = self.runtime_scale
        sw, sh = round(w * scale), round(h * scale)
        # Configured capture is 640x480; do not distort non-divisible inputs.
        if (sw / w != scale or sh / h != scale or min(sw, sh) < 16):
            return self._process_native(frame, timestamp, include_landmarks)
        if self._small_processor is None or self._small_shape != (sw, sh):
            cfg = dict(self.cfg)
            cfg['hats_enabled'] = self.hats_enabled
            for key in ('ball_min_area_px', 'hat_min_area_px', 'hat_max_area_px'):
                if key.startswith('hat_') and not self.hats_enabled:
                    continue
                if cfg.get(key) is not None:
                    cfg[key] *= scale**2
            if 'ball_min_radius_px' in cfg:
                cfg['ball_min_radius_px'] = max(1, round(cfg['ball_min_radius_px'] * scale))
            for key in ('hat_merge_gap_px', 'ball_hat_exclusion_padding_px',
                        'ball_close_bottom_margin_px'):
                if key != 'ball_close_bottom_margin_px' and not self.hats_enabled:
                    continue
                if key in cfg:
                    # Zero disables these margins; downscaling must not add
                    # merging or exclusion that the operator removed.
                    cfg[key] = 0 if cfg[key] == 0 else max(1, round(cfg[key] * scale))
            for key in ('morph_kernel', 'ball_open_kernel', 'ball_close_kernel'):
                value = cfg.get(key, 3 if key == 'ball_open_kernel' else 5)
                # Preserve thin distant targets rather than over-eroding them.
                cfg[key] = max(1, 2 * round((value - 1) * scale / 2) + 1)
            small = VisionProcessor(self.ranges, cfg, self.goal_colors, self.team_cfg,
                                    camera_cfg=self.camera_cfg)
            small.height_bands = dict(self.height_bands)
            if 'hat_extent_margin_px' in small.height_bands:
                margin = small.height_bands['hat_extent_margin_px']
                small.height_bands['hat_extent_margin_px'] = (
                    0 if margin == 0 else max(1, round(margin * scale)))
            small._pixel_scale = scale
            self._small_processor, self._small_shape = small, (sw, sh)
        small = self._small_processor
        self._transfer_ball_track(self, small, sw, sh)
        small.hats_enabled = self.hats_enabled
        small.retain_oversized_hats = self.retain_oversized_hats
        # Landmarks and gray boxes use the original image and the original
        # pixel thresholds. Same capture timestamp; never replay old goals.
        landmark = (self._process_native(frame, timestamp, True, include_objects=False)
                    if include_landmarks else Observation(width=w, height=h, frame_timestamp=timestamp))
        t_landmark = time.perf_counter()
        reduced = self.cv2.resize(frame, (sw, sh), interpolation=self.cv2.INTER_AREA)
        t_resize = time.perf_counter()
        exclude = [tuple(round(v * scale) for v in box)
                   for goal in landmark.goals if not goal.localization_only for box in goal.marker_boxes]
        obs = small._process_native(reduced, timestamp, False, goal_exclude=exclude)
        def box_up(box):
            x, y, bw, bh = box
            left, top = math.floor(x/scale), math.floor(y/scale)
            right, bottom = min(w, math.ceil((x+bw)/scale)), min(h, math.ceil((y+bh)/scale))
            return left, top, right-left, bottom-top
        def detection_up(det):
            # Small quantized contours are not reliable metric ball radii or
            # hat-width measurements. Preserve them for collision/steering.
            reliable = det.radius_reliable
            partial = det.partial
            if det.color == self.cfg['ball_color'] and det.radius_px < 8:
                reliable = False
                partial = True
            if det.color != self.cfg['ball_color'] and det.bbox[2] < 12:
                partial = True
            return replace(det, bbox=box_up(det.bbox), area=det.area/scale**2,
                           radius_px=det.radius_px/scale, radius_reliable=reliable, partial=partial)
        obs.ball = detection_up(obs.ball) if obs.ball is not None else None
        obs.robots = [detection_up(d) for d in obs.robots]
        obs.goals, obs.goal_boxes = landmark.goals, landmark.goal_boxes
        obs.goal_markers = landmark.goal_markers
        obs.width, obs.height = w, h
        d = obs.diagnostics
        d['height_bands'] = self.height_bands
        d['hat_areas_px'] = [round(v/scale**2) for v in d.get('hat_areas_px', [])]
        d['oversized_hat_boxes'] = [box_up(b) for b in d.get('oversized_hat_boxes', [])]
        for item in d.get('rejected_bands', []) + d.get('hat_extent_components', []) + d.get('hat_rejections', []):
            item['bbox'] = box_up(item['bbox'])
            if 'pixels' in item:
                item['pixels'] = round(item['pixels']/scale**2)
        d['object_resolution'] = [sw, sh]
        d['landmarks_processed'] = bool(include_landmarks)
        d['goal_markers'] = landmark.diagnostics.get('goal_markers', {})
        d['goal_pair'] = landmark.diagnostics.get('goal_pair', {})
        d['landmark_resolution'] = [w, h] if include_landmarks else None
        landmark_stages = landmark.diagnostics.get('stages_ms', {})
        d['stages_ms'] = {**d.get('stages_ms', {}),
                          'landmarks_full': round((t_landmark-started)*1000, 2) if include_landmarks else 0.,
                          'landmark_hsv': landmark_stages.get('hsv', 0.),
                          'landmark_markers': landmark_stages.get('goal_markers', 0.),
                          'landmark_gray': landmark_stages.get('goal_gray', 0.),
                          'resize': round((t_resize-t_landmark)*1000, 2)}
        d['processing_ms'] = (time.perf_counter()-started)*1000
        return obs

    def _process_native(self, frame, timestamp=None, include_landmarks=True,
                        include_objects=True, goal_exclude=()):
        started = time.perf_counter()
        cv2, np = self.cv2, self.np
        if timestamp is not None:
            timestamp = float(timestamp)
            if not math.isfinite(timestamp):
                raise ValueError('Vision capture timestamp must be finite')
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Vision requires a three-channel BGR image')
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        diagnostics = {'ball_band_rejected': 0, 'hat_band_rejected': 0,
                       'ball_shape_rejected': 0, 'rejected_bands': [],
                       'height_bands': self.height_bands,
                       'landmarks_processed': bool(include_landmarks),
                       'hats_enabled': self.hats_enabled, 'hat_area_rejected': 0,
                       'oversized_hat_boxes': [], 'hat_areas_px': [],
                       'hat_extent_rejected': 0, 'hat_extent_uncertain': 0,
                       'hat_extent_components': [], 'hat_rejections': [],
                       'hat_shape_rejected': 0, 'hat_pending': 0}
        obs = Observation(width=w, height=h, frame_timestamp=timestamp, diagnostics=diagnostics)
        stages = {'hsv': (time.perf_counter()-started)*1000}
        masks = {}
        def mask(color):
            if color not in masks:
                masks[color] = self._mask(hsv, color)
            return masks[color]

        phase = time.perf_counter()
        selected = (self._select_ball(self._ball_candidates(mask(self.cfg['ball_color']), w, h, diagnostics),
                                      timestamp, w, h, diagnostics) if include_objects else None)
        if include_objects and selected is None:
            selected = self._contact_sliver(hsv, timestamp, w, h, diagnostics)
            if selected is not None:
                self._tracked_ball, self._track_stamp = selected[0], timestamp
                diagnostics['ball_track'] = 'associated bottom contact sliver'
        if selected is not None:
            obs.ball, ball_contour = selected
        else:
            ball_contour = None

        diagnostics['ball_close_visible'] = bool(obs.ball and obs.ball.close_visible)
        stages['ball'] = (time.perf_counter()-phase)*1000
        phase = time.perf_counter()
        a, b = self.goal_colors.get('A'), self.goal_colors.get('B')
        if include_landmarks and a in self.ranges and b in self.ranges and a != b:
            marker_info = {c: {'accepted':0, 'rejected':0, 'reasons':{}, 'candidates':[]} for c in (a,b)}
            pair_info = {}
            markers_a = self._markers(mask(a), w, h, marker_info[a])
            markers_b = self._markers(mask(b), w, h, marker_info[b])
            obs.goal_markers = tuple(
                GoalMarker(key, color, (mx, my), box, area, tuple(quad or ()),
                           not (box[0] > 1 and box[1] > 1 and
                                box[0]+box[2] < w-1 and box[1]+box[3] < h-1))
                for key, color, markers in (('A', a, markers_a), ('B', b, markers_b))
                for mx, my, box, area, quad in markers)
            goal = self._goal(markers_a, markers_b, w, h, pair_info)
            diagnostics['goal_markers'] = marker_info
            diagnostics['goal_pair'] = {'rejections': pair_info,
                'selected_order': goal.order if goal else None,
                'localization_only': goal.localization_only if goal else False}
            if goal is not None:
                obs.goals = [goal]

        after_markers = time.perf_counter()
        stages['goal_markers'] = (after_markers-phase)*1000
        if include_landmarks and self.gray_enabled:
            obs.goal_boxes = self._goal_boxes(hsv, mask('goal_gray'), w, h)
            for patch in obs.goal_boxes:
                options = [g for g in obs.goals if not g.localization_only and
                           abs(g.x-patch.x) <= self.cfg.get('goal_box_assoc_x_tolerance', .34)
                           and patch.y >= g.y-self.cfg.get('goal_box_assoc_y_tolerance', .20)]
                if len(options) == 1:
                    patch.marker_order = options[0].order

        stages['goal_gray'] = (time.perf_counter()-after_markers)*1000
        stages['landmarks'] = (time.perf_counter()-phase)*1000
        phase = time.perf_counter()
        hats = ({t['hat_color'] for t in self.team_cfg.values()
                 if t.get('hat_color') in self.ranges} if self.hats_enabled and include_objects else set())
        exclude = [box for goal in obs.goals if not goal.localization_only
                   for box in goal.marker_boxes] + list(goal_exclude)
        ball_exclusion = None
        if obs.ball is not None and hats:
            ball_exclusion = np.zeros((h, w), dtype=np.uint8)
            padding = max(0, int(self.cfg.get('ball_hat_exclusion_padding_px', 6)))
            if obs.ball.radius_reliable:
                cx = (obs.ball.x + 1.0) * w / 2.0
                cy = (obs.ball.y + 1.0) * h / 2.0
                radius = int(math.ceil(obs.ball.radius_px *
                                       self.cfg.get('ball_hat_exclusion_scale', 1.10) + padding))
                cv2.circle(ball_exclusion, (round(cx), round(cy)), radius, 255, -1)
            else:
                # A partial contour cannot justify excluding a full guessed
                # circle which could conceal a real nearby robot hat.
                cv2.drawContours(ball_exclusion, [ball_contour], -1, 255, -1)
                if padding:
                    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                       (padding * 2 + 1, padding * 2 + 1))
                    ball_exclusion = cv2.dilate(ball_exclusion, kernel)

        stages['ball_exclusion'] = (time.perf_counter()-phase)*1000
        for color in sorted(hats):
            hat_started = time.perf_counter()
            # Do not crop/mask the object first: its removed portion may be
            # precisely the evidence that it extends beyond the hat band.
            hat_mask, uncertain_mask = self._filter_hat_extents(mask(color), color, diagnostics)
            if ball_exclusion is not None:
                hat_mask[ball_exclusion != 0] = 0
                if uncertain_mask is not None:
                    uncertain_mask[ball_exclusion != 0] = 0
            fragments = []
            for contour in self._contours(hat_mask):
                area = float(cv2.contourArea(contour))
                if area < max(35. * self._pixel_scale**2, self.cfg['hat_min_area_px'] * .25):
                    continue
                x, y, bw, bh = cv2.boundingRect(contour)
                uncertain = (uncertain_mask is not None and
                             cv2.countNonZero(uncertain_mask[y:y+bh, x:x+bw]) > 0)
                if y/h > self.cfg['hat_max_y_fraction']:
                    continue
                if not uncertain and not self._in_height_band('hat', y + bh/2, h):
                    diagnostics['hat_band_rejected'] += 1
                    if len(diagnostics['rejected_bands']) < 16:
                        diagnostics['rejected_bands'].append({'kind': 'hat', 'bbox': (x, y, bw, bh)})
                    continue
                if any(_overlap_fraction((x, y, bw, bh), box) >= .65 for box in exclude):
                    if len(diagnostics['hat_rejections']) < 24:
                        diagnostics['hat_rejections'].append({'bbox':(x,y,bw,bh), 'color':color, 'reason':'goal marker overlap'})
                    continue
                fragments.append((x, y, bw, bh, area))
            for x, y, bw, bh, area in self._merge_hats(fragments, w, h):
                uncertain = (uncertain_mask is not None and
                             cv2.countNonZero(uncertain_mask[y:y+bh, x:x+bw]) > 0)
                box = (x,y,bw,bh)
                limit = self.cfg.get('hat_max_area_px')
                oversized = limit is not None and area > limit
                # Check the union after fragment merging, not only individual
                # contour area. Pixel fill catches gaps and hollow blobs;
                # convex-hull solidity catches sparse or irregular silhouettes.
                roi = hat_mask[y:y+bh, x:x+bw]
                pixels = cv2.countNonZero(roi)
                fill = pixels/max(1,bw*bh)
                contours = self._contours(roi)
                hull = cv2.convexHull(np.concatenate(contours)) if contours else None
                hull_area = cv2.contourArea(hull) if hull is not None else 0.
                solidity = min(1., area/max(1.,hull_area))
                # A narrow connected spur may distort the overall bounding
                # box. Measure a substantial compact core if opening removes
                # only a small minority of colored pixels. Keep the original
                # conservative obstacle box for safety.
                if pixels and area/(w*h) >= .015 and (fill < self.cfg.get('hat_min_fill',.55) or solidity < self.cfg.get('hat_min_solidity',.78) or bw/max(1,bh) < self.cfg.get('hat_min_aspect',.70)):
                    size = max(3, 2*round(3*self._pixel_scale)+1)
                    core = cv2.morphologyEx(roi, cv2.MORPH_OPEN, self._kernel(size))
                    cores = self._contours(core)
                    if cores:
                        largest = max(cores,key=cv2.contourArea)
                        ca = cv2.contourArea(largest)
                        if ca >= .80*area:
                            cx,cy,cw,ch = cv2.boundingRect(largest)
                            fill = cv2.countNonZero(core[cy:cy+ch,cx:cx+cw])/max(1,cw*ch)
                            solidity = ca/max(1.,cv2.contourArea(cv2.convexHull(largest)))
                            aspect = cw/max(1,ch)
                        else:
                            aspect = bw/max(1,bh)
                    else:
                        aspect = bw/max(1,bh)
                else:
                    aspect = bw/max(1,bh)
                clipped = x<=1 or x+bw>=w-1 or y<=1 or y+bh>=h-1
                near = area/(w*h) >= .035 or (clipped and bw/w >= .20)
                reason = ''
                if aspect < self.cfg.get('hat_min_aspect', .70) or aspect > self.cfg.get('hat_max_aspect',5.5):
                    reason = 'aspect'
                elif fill < self.cfg.get('hat_min_fill',.55):
                    reason = 'color fill'
                elif solidity < (min(.65,self.cfg.get('hat_min_solidity',.78)) if len(contours)>1 else self.cfg.get('hat_min_solidity',.78)):
                    reason = 'solidity'
                if reason and not uncertain and not oversized:
                    if near:
                        # Do not erase a plausible large/clipped obstacle just
                        # because its geometry cannot establish a hat range.
                        uncertain = True
                    else:
                        diagnostics['hat_shape_rejected'] += 1
                        if len(diagnostics['hat_rejections']) < 24:
                            diagnostics['hat_rejections'].append({'bbox':box,'color':color,
                                'reason':reason,'aspect':round(aspect,2),'fill':round(fill,2),
                                'solidity':round(solidity,2)})
                        continue
                diagnostics['hat_areas_px'].append(round(area))
                oversized = limit is not None and area > limit
                if oversized:
                    diagnostics['hat_area_rejected'] += 1
                    diagnostics['oversized_hat_boxes'].append((x, y, bw, bh))
                    if not self.retain_oversized_hats:
                        continue
                confidence = min(1., .6 + .4 * area / max(1., self.cfg['hat_min_area_px'] * 4))
                if uncertain:
                    confidence = min(confidence, .5)
                obs.robots.append(Detection(color, _normalized(x + bw/2, w),
                                            _normalized(y + bh/2, h), area, (x, y, bw, bh),
                                            confidence=confidence, oversized_hat=oversized,
                                            radius_reliable=not uncertain,
                                            uncertain_hat=uncertain,
                                            hat_filter_reason=(('geometry: '+reason+'; possible nearby hat') if uncertain and reason else
                                                               'height extent; possible nearby or clipped hat' if uncertain else '')))
            stages['hat_'+color] = (time.perf_counter()-hat_started)*1000
        if include_objects:
            if not self.hats_enabled:
                self._hat_candidates = []
                self._hat_stamp = None
                self._hat_frame_shape = None
            else:
                obs.robots = self._confirm_hats(obs.robots, timestamp, w, h, diagnostics)
        diagnostics['stages_ms'] = {key: round(value, 2) for key,value in stages.items()}
        diagnostics['object_resolution'] = [w,h] if include_objects else None
        diagnostics['mask_count'] = len(masks)
        diagnostics['processing_ms'] = (time.perf_counter() - started) * 1000
        return obs

    def annotated(self, frame, obs: Observation, label='front', hat_context=None):
        cv2 = self.cv2
        image = frame.copy()
        def caption(text, x, y, color, scale=.36):
            # Keep diagnostic labels readable at the frame edges.
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
            x = max(3, min(x, obs.width-width-3))
            y = min(obs.height-24, max(42, y))
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        scale, color, 1, cv2.LINE_AA)
        bands = obs.diagnostics.get('height_bands', {})
        if bands.get('enabled') and bands.get('show'):
            for name, color in (('hat', (0, 190, 220)), ('ball', (90, 90, 240))):
                if name + '_center' not in bands:
                    continue
                for edge in bands[name + '_center']:
                    y = min(obs.height - 1, max(0, round(edge * obs.height)))
                    cv2.line(image, (0, y), (obs.width - 1, y), color, 1)
                y = min(obs.height - 8, max(40, round(bands[name + '_center'][0] * obs.height) + 14))
                cv2.putText(image, name.upper() + ' center band', (8, y),
                            cv2.FONT_HERSHEY_SIMPLEX, .40, color, 1)
            if bands.get('hat_extent_check_enabled'):
                for edge in bands['hat_extent']:
                    y = min(obs.height - 1, max(0, round(edge * obs.height)))
                    cv2.line(image, (0, y), (obs.width - 1, y), (155, 130, 210), 1)
                y = max(38, min(obs.height - 8, round(bands['hat_extent'][0] * obs.height) - 5))
                cv2.putText(image, 'HAT extent limits', (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                            .38, (185, 160, 240), 1)
            for rejected in obs.diagnostics.get('rejected_bands', []):
                if any(component['decision'] == 'reject' and
                       tuple(component['bbox']) == tuple(rejected['bbox'])
                       for component in obs.diagnostics.get('hat_extent_components', [])):
                    continue  # The more specific extent label below covers it.
                x, y, w, h = rejected['bbox']
                cv2.rectangle(image, (x, y), (x+w, y+h), (110, 110, 110), 1)
                cv2.putText(image, rejected['kind'] + ' outside band', (x, max(12, y-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .33, (160, 160, 160), 1)
            for component in obs.diagnostics.get('hat_extent_components', []):
                if component['decision'] != 'reject':
                    continue
                x, y, w, h = component['bbox']
                cv2.rectangle(image, (x, y), (x+w, y+h), (140, 140, 140), 1)
                title = (f'{component["color"]}: rejected height '
                         f'{100 * component["outside_fraction"]:.0f}% outside')
                caption(title, x, y+h+14 if y < 20 else y-5, (190, 190, 190))
        for item in obs.diagnostics.get('hat_rejections', []):
            x,y,w,h = item['bbox']
            cv2.rectangle(image,(x,y),(x+w,y+h),(130,130,130),1)
            caption('HAT '+item['reason'],x,y-4,(180,180,180))
        if obs.ball is not None:
            x,y,w,h = obs.ball.bbox
            cv2.rectangle(image,(x,y),(x+w,y+h),(0,0,255),2)
            kind = 'CLOSE (no range)' if obs.ball.close_visible else ('partial' if obs.ball.partial else 'round')
            title = f'BALL {kind} score={obs.ball.confidence:.2f}' 
            cv2.putText(image,title,(x,max(14,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
            cx = round((obs.ball.x + 1) * obs.width / 2)
            cy = round((obs.ball.y + 1) * obs.height / 2)
            cv2.drawMarker(image, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 10, 1)
        for robot in obs.robots:
            x,y,w,h = robot.bbox
            metric = next((entry for entry in (hat_context or {}).get(label.lower(), [])
                           if tuple(entry.get('bbox', ())) == robot.bbox and
                           entry.get('color') == robot.color), {})
            outline = (150, 150, 150) if metric.get('outside_field') else (0,210,255)
            cv2.rectangle(image,(x,y),(x+w,y+h),outline,2)
            title = ('UNCERTAIN: possible near hat' if robot.uncertain_hat else
                     'OVERSIZE: possible obstacle' if robot.oversized_hat else
                     f'HAT {robot.color} {robot.area:.0f}px2')
            if metric.get('outside_field'):
                title = f'{robot.color}: outside field bounds'
            elif metric.get('beyond_ball_stop'):
                title += ' beyond ball stop'
            caption(title, x, y-6, outline, scale=.45)
            bounds = metric.get('body_range_m')
            if bounds:
                distance_label = f'est. range {bounds[0]:.2f}..{bounds[1]:.2f}m'
                caption(distance_label, x, y+h+14, outline)
        if not obs.diagnostics.get('hats_enabled', True):
            cv2.putText(image,'HATS OFF',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255),2)
        elif not self.retain_oversized_hats:
            for x,y,w,h in obs.diagnostics.get('oversized_hat_boxes', []):
                cv2.rectangle(image,(x,y),(x+w,y+h),(128,128,128),1)
                cv2.putText(image,'hat over area limit',(x,max(14,y-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,(128,128,128),1)
        for color, info in obs.diagnostics.get('goal_markers', {}).items():
            for item in info['candidates']:
                x,y,w,h = item['bbox']
                accepted = item['reason'] == 'accepted'
                outline = ((0,230,0) if color == 'green' else (220,90,220)) if accepted else (140,140,140)
                cv2.rectangle(image,(x,y),(x+w,y+h),outline,1)
                caption(f'{color} {item["area_px"]} {item["reason"]}', x, y-4, outline)
        for goal in obs.goals:
            x,y,w,h = goal.bbox
            cv2.rectangle(image,(x,y),(x+w,y+h),(0,220,0),2)
            text = (f'GOAL {goal.order[0]}-{goal.order[1]} '
                    f'corners={sum(len(v) for v in goal.marker_corners.values())}'
                    + (' POSE ONLY' if goal.localization_only else ''))
            cv2.putText(image,text,(x,max(14,y-6)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),1)
            for cx,cy in goal.marker_centers.values():
                cv2.circle(image,(int(cx),int(cy)),4,(255,255,255),-1)
        for patch in obs.goal_boxes:
            x,y,w,h=patch.bbox
            cv2.rectangle(image,(x,y),(x+w,y+h),(200,190,35),2)
            title=('GRAY BOX '+''.join(patch.marker_order) if patch.marker_order
                   else 'GRAY BOX (END UNKNOWN)')
            cv2.putText(image,title,(x,min(obs.height-8,max(17,y-9))),
                        cv2.FONT_HERSHEY_SIMPLEX,.45,(200,190,35),2)
            if patch.corners:
                for p in patch.corners:
                    cv2.circle(image,tuple(map(int,p)),3,(200,190,35),-1)
        cv2.line(image,(obs.width//2,0),(obs.width//2,obs.height),(255,255,255),1)
        cv2.putText(image,label,(8,25),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
        detail = (f'vision {obs.diagnostics.get("processing_ms", 0):.1f} ms | '
                  f'track: {obs.diagnostics.get("ball_track", "n/a")}')
        cv2.putText(image, detail[:95], (8, obs.height - 9),
                    cv2.FONT_HERSHEY_SIMPLEX, .39, (235, 235, 235), 1)
        return image
