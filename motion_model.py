from __future__ import annotations
import json
import logging
import math
from pathlib import Path

LOG = logging.getLogger(__name__)


def finite(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def uncalibrated_forward_cap(limit, distance_cm, target_cm, near_limit):
    """Simple distance schedule, not a measured stopping-distance guarantee.

    Near the target, cap the approach (not contact or a push). At 35 cm
    remaining clearance the original speed is available. Existing range and
    contact permissions are unchanged. With near_limit==limit this is a no-op.
    """
    if not all(finite(v) for v in (limit, distance_cm, target_cm, near_limit)):
        return limit
    if limit <= 0 or distance_cm <= target_cm:
        return limit
    near = min(limit, max(0., near_limit))
    fraction = max(0., min(1., (distance_cm-target_cm-5.)/30.))
    return near+(limit-near)*fraction


def setup_signature(drive, motors):
    """Settings affecting physical response; omit advisory floors (tests cap PWM)."""
    keys = ('pwm_frequency', 'decay_mode', 'loop_hz', 'forward_ramp_enabled',
            'forward_accel_per_s', 'forward_decel_per_s', 'reversal_neutral_s',
            'max_wheel_throttle', 'max_forward', 'max_backward', 'max_strafe_left',
            'max_strafe_right', 'max_yaw_cw', 'max_yaw_ccw')
    defaults = {'pwm_frequency': 100, 'decay_mode': 'slow'}
    return {'drive': {k: drive.get(k, defaults.get(k)) for k in keys},
            'motors': {n: {k: m[k] for k in ('channel', 'invert', 'trim')}
                       for n, m in motors.items()}}


def _rows(data, key, bounds, unique, minimum=1):
    """Accept only valid numeric records; discard malformed rows, not the robot."""
    raw = data.get(key, [])
    if not isinstance(raw, list):
        LOG.warning('Motion model: ignoring %s (expected list)', key)
        return []
    clean = []
    for row in raw:
        if (isinstance(row, list) and len(row) == len(bounds) and
                all(finite(v) and lo <= v <= hi for v, (lo, hi) in zip(row, bounds))):
            clean.append(tuple(float(v) for v in row))
        else:
            LOG.warning('Motion model: ignoring malformed %s row: %r', key, row)
    clean.sort(key=lambda r: tuple(r[i] for i in unique))
    if len({tuple(r[i] for i in unique) for r in clean}) != len(clean):
        LOG.warning('Motion model: duplicate %s rows; combine repeats before use', key)
        return []
    return clean if len(clean) >= minimum else []


class MotionModel:
    def __init__(self, profile, options, drive, front_fov=None):
        self.forward = _rows(profile, 'forward', ((.025,1),(.001,5),(0,500)), (0,), 2)
        self.pulses = {sign: _rows(profile, key, ((.025,1),(.02,1),(.01,180)), (0,1))
                       for sign, key in ((1,'yaw_pulses_cw'),(-1,'yaw_pulses_ccw'))}
        self.arcs = {sign: _rows(profile, key, ((.025,1),(.001,1),(.001,5),(.01,720)), (0,1))
                     for sign, key in ((1,'orbit_right'),(-1,'orbit_left'))}
        # Other measured directions are retained for future use/analysis, but
        # not integrated as global pose or assumed to describe mixed motion.
        self.period = 1/max(1., drive['loop_hz'])
        self.latency = options.get('response_delay_s', .12)
        if not finite(self.latency) or not .025 <= self.latency <= 1:
            LOG.warning('Motion model: invalid response_delay_s; using 0.12 s')
            self.latency = .12
        self.fov = front_fov if finite(front_fov) and 1 < front_fov < 170 else None
        radius = options.get('orbit_radius_m')
        self.radius = radius if finite(radius) and .15 <= radius <= 3 else None
        if radius is not None and self.radius is None:
            LOG.warning('Motion model: invalid orbit_radius_m; using configured throttle ratio')
        self.voltage_factor = 1.
        if options.get('voltage_compensation', False):
            ref, cur = profile.get('reference_voltage'), options.get('current_voltage')
            if finite(ref) and finite(cur) and ref > 0 and cur > 0 and .85 <= cur/ref <= 1.15:
                self.voltage_factor = cur/ref
            else:
                LOG.warning('Motion model: voltage compensation skipped (missing/invalid voltage or outside ±15%% band)')

    @property
    def active(self):
        return bool(self.forward or any(self.pulses.values()) or (self.radius and any(self.arcs.values())))

    def forward_cap(self, limit, distance_cm, target_cm, sample_age=0.):
        """Distance-dependent speed cap, never increases or authorizes motion.

        Below the lowest measured stopping envelope, crawl at the lowest
        measured moving throttle (or existing lower limit). Existing contact
        thresholds remain responsible for stopping. Do not extrapolate a
        higher speed than the largest calibrated throttle.
        """
        if (not self.forward or not all(finite(v) for v in (limit, distance_cm, target_cm, sample_age))
                or limit <= 0 or distance_cm <= target_cm):
            return limit
        delay = max(self.latency, max(0.,sample_age)+self.period)
        available = (distance_cm-target_cm)/100.
        envelope = []
        worst = 0.
        for pwm, speed, brake_cm in self.forward:
            # Conservative monotonic envelope. Never reduce measured brake
            # distance on the assumption that a lower battery brakes better.
            worst = max(worst, speed*self.voltage_factor*delay +
                        brake_cm/100.*max(1., self.voltage_factor**2))
            envelope.append((pwm, worst))
        selected = envelope[0][0]
        for (a, da), (b, db) in zip(envelope, envelope[1:]):
            if available >= db:
                selected = b
            elif available > da and db > da:
                selected = a+(b-a)*(available-da)/(db-da)
                break
            else:
                break
        return min(limit, selected)

    def bearing_deg(self, x):
        if self.fov is None or not finite(x):
            return None
        # Nominal pinhole approximation, not calibrated pose. Only used to
        # choose a bounded correction pulse, then fresh imagery rechecks it.
        return math.degrees(math.atan(abs(x)*math.tan(math.radians(self.fov/2))))

    def yaw_pulse(self, sign, error_deg, limit, maximum):
        """Choose a measured pulse below desired angle when possible.

        No extrapolation, no invented angle or sub-tick pulse. Data at lower
        throttle can be used for small corrections. If only large measured
        pulses exist, use the smallest available; normal stop gates remain.
        """
        if not finite(error_deg) or error_deg <= 0:
            return None
        rows = [(u,t,angle*self.voltage_factor) for u,t,angle in self.pulses.get(sign, [])
                if u <= limit+1e-9 and self.period-.002 <= t <= maximum+1e-9]
        if not rows:
            return None
        target = abs(error_deg)*.85
        below = [r for r in rows if r[2] <= target]
        selected = max(below, key=lambda r: r[2]) if below else min(rows, key=lambda r:r[2])
        return selected[0], selected[1]

    def orbit_ratio(self, side, strafe, fallback, yaw_cap):
        if self.radius is None or fallback <= 0:
            return fallback
        # Actual mixed-motion points, same strafe throttle. Do not infer mixed
        # wheel performance from independent steady strafe and yaw tests.
        rows = [(ratio, speed/math.radians(omega)) for s,ratio,speed,omega in self.arcs.get(side, [])
                if abs(s-strafe) <= .005 and ratio*strafe <= yaw_cap+1e-9]
        if not rows:
            return fallback
        # Choose closest observed radius, with no extrapolation beyond tests.
        # Both speed and omega scale equally in the simple voltage model.
        return min(rows, key=lambda r: abs(r[1]-self.radius))[0]


def load_model(options, drive, motors, front_fov=None):
    if not options.get('enabled', False):
        LOG.info('Motion calibration disabled; using uncalibrated throttle control')
        return None
    try:
        path = Path(options.get('file', 'calibration/motion_profile.json'))
        if not path.is_absolute():
            path = Path(__file__).resolve().parent/path
        profile = json.loads(path.read_text())
        if not isinstance(profile, dict) or profile.get('schema') != 1:
            raise ValueError('unsupported motion profile schema')
        if profile.get('setup') != setup_signature(drive, motors):
            raise ValueError('profile HAT, loop, ramps, limits or motor trim/wiring differs from current setup; recalibrate or restore settings')
        model = MotionModel(profile, options, drive, front_fov)
        if not model.active:
            raise ValueError('no usable measured forward, yaw pulse or selected-radius orbit data')
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        LOG.warning('Motion calibration unavailable; using uncalibrated throttle control: %s', exc)
        return None
    LOG.info('Motion calibration active: %d forward points, %d yaw pulses, %d orbit points, voltage factor %.3f',
             len(model.forward), sum(map(len,model.pulses.values())), sum(map(len,model.arcs.values())), model.voltage_factor)
    return model
