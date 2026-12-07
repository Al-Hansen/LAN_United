from __future__ import annotations
from math import isfinite
from control import Motion
import logging
import time


LOG = logging.getLogger(__name__)


def clamp(v, lo=-1.0, hi=1.0):
    return max(lo, min(hi, v))


def _raw_mix(m: Motion) -> dict[str, float]:
    # Mecanum wheels in standard X arrangement.
    # For CW positive, left wheels go forwards and right wheels reverse.
    return {
        "FL": m.forward + m.strafe + m.yaw,
        "FR": m.forward - m.strafe - m.yaw,
        "RL": m.forward - m.strafe + m.yaw,
        "RR": m.forward + m.strafe - m.yaw,
    }


def mix_mecanum(m: Motion) -> dict[str, float]:
    raw = _raw_mix(m)
    maximum = max(1.0, *(abs(v) for v in raw.values()))
    return {key: value / maximum for key, value in raw.items()}


def limit_body(m: Motion, cfg) -> Motion:
    return Motion(
        forward=clamp(m.forward, -cfg["max_backward"], cfg["max_forward"]),
        strafe=clamp(m.strafe, -cfg["max_strafe_left"], cfg["max_strafe_right"]),
        yaw=clamp(m.yaw, -cfg["max_yaw_ccw"], cfg["max_yaw_cw"]),
    )


class Drivetrain:
    def __init__(self, mapping, drive_cfg, i2c_address, armed: bool):
        self.mapping = mapping
        self.cfg = dict(drive_cfg)
        self.max_wheel_throttle = drive_cfg.get('max_wheel_throttle', 1.0)
        self.armed = armed
        self._kit = None
        self._motors = {}
        self.last = Motion()
        self.last_update = None
        self._forward_resume = None
        self.last_wheels = {k: 0.0 for k in mapping}
        self._known_wheels = set()
        self._writes = 0
        self._skipped_writes = 0
        self._warned_minimum_conflicts = set()
        self.diagnostics = {'status': 'idle', 'minimum_active': False,
                            'minimum_limited': False, 'fallback_axis': None, 'scale': 1.0,
                            'reversal_remaining_s': 0.0}
        # Direction history survives a stop, so stop->reverse still observes
        # the neutral interval. A coordinated reversal pauses all four wheels.
        self._last_sign = {name: 0 for name in mapping}
        self._zero_since = {name: None for name in mapping}
        self._powered_since = {name: None for name in mapping}
        self._shared_signature = None
        self._shared_ready_since = None
        self._validate_configuration()
        if armed:
            from adafruit_motorkit import MotorKit
            from adafruit_motor import motor
            frequency = self.cfg.get('pwm_frequency', 100)
            decay = self.cfg.get('decay_mode', 'slow')
            self._kit = MotorKit(address=i2c_address, pwm_frequency=frequency)
            try:
                for name, settings in mapping.items():
                    dc = getattr(self._kit, f"motor{settings['channel']}")
                    self._motors[name] = dc
                    dc.throttle = 0.0
                    dc.decay_mode = motor.SLOW_DECAY if decay == 'slow' else motor.FAST_DECAY
                self.stop()
            except BaseException:
                # Initialization failure must not leave initialized outputs live.
                for dc in self._motors.values():
                    try:
                        dc.throttle = 0.0
                    except Exception:
                        LOG.exception('Could not stop motor during HAT initialization cleanup')
                raise
            LOG.info('Motor HAT: requested PWM=%g Hz, decay=%s', frequency, decay)

    def _write_wheel(self, name, value, *, force=False):
        # Suppress exact repeats and machine round-off at the same PWM.
        # Never suppress a transition to/from zero or a direction change.
        if not isfinite(value) or abs(value) > self.max_wheel_throttle:
            raise ValueError('Wheel output exceeds the global PWM ceiling')
        previous = self.last_wheels[name]
        same = (value == previous or (value * previous > 0 and
                abs(value - previous) <= 1e-12))
        if (self.cfg.get('cache_motor_writes', False) and not force and
                name in self._known_wheels and same):
            self._skipped_writes += 1
        else:
            self._known_wheels.discard(name)
            if self.armed:
                self._motors[name].throttle = value
            self._known_wheels.add(name)
            self._writes += 1
            self.last_wheels[name] = value
        self.diagnostics.update(motor_writes=self._writes, motor_writes_skipped=self._skipped_writes)

    def _validate_configuration(self):
        # A malformed optional tuning value falls back to a known supported setup.
        frequency = self.cfg.get('pwm_frequency', 100)
        if type(frequency) not in (int, float) or not isfinite(frequency) or not 25 <= frequency <= 1600:
            LOG.warning('Invalid HAT pwm_frequency; using 100 Hz (supported tuning range 25..1600)')
            self.cfg['pwm_frequency'] = 100
        if self.cfg.get('decay_mode', 'slow') not in ('slow', 'fast'):
            LOG.warning('Invalid HAT decay_mode; using slow')
            self.cfg['decay_mode'] = 'slow'
        if set(self.mapping) != {'FL', 'FR', 'RL', 'RR'}:
            raise ValueError('Mecanum mapping requires FL, FR, RL and RR')
        if self.cfg.get('minimum_compensation', 'uniform') != 'uniform':
            raise ValueError('minimum_compensation must be uniform')
        # Legacy values remain readable; minimum conflicts now preserve the
        # requested axes and warn instead of dropping axes or refusing motion.
        if self.cfg.get('infeasible_mix', 'preserve') not in ('preserve', 'dominant_axis', 'stop'):
            raise ValueError('infeasible_mix must be preserve, dominant_axis or stop')
        for key in ('max_forward', 'max_backward', 'max_strafe_left', 'max_strafe_right',
                    'max_yaw_cw', 'max_yaw_ccw', 'max_test_throttle'):
            if not isfinite(self.cfg[key]) or not 0 <= self.cfg[key] <= 1:
                raise ValueError(f'{key} must be finite and in [0,1]')
        if not isfinite(self.max_wheel_throttle) or not 0 <= self.max_wheel_throttle <= 1:
            raise ValueError('max_wheel_throttle must be finite and in [0,1]')
        neutral = self.cfg.get('reversal_neutral_s', .15)
        if not isfinite(neutral) or neutral < 0:
            raise ValueError('reversal_neutral_s must be finite and nonnegative')
        if neutral < .15:
            from config_validation import warn_tuning
            warn_tuning('DRIVE.reversal_neutral_s is below 0.15s; using the 0.15s motor direction-change pause')
            self.cfg['reversal_neutral_s'] = .15
        elif neutral > 2:
            from config_validation import warn_tuning
            warn_tuning('DRIVE.reversal_neutral_s exceeds 2s; direction changes will wait for the configured pause')
        yaw_min = self.cfg.get('pure_yaw_minimum')
        if yaw_min is not None and (not isfinite(yaw_min) or not 0 <= yaw_min <= 1):
            raise ValueError('pure_yaw_minimum must be finite and in [0,1]')
        for axis in ('translation', 'forward', 'strafe', 'rotation'):
            start, run = (self.cfg.get(axis + suffix) for suffix in ('_start_minimum', '_running_minimum'))
            for value in (start, run):
                if value is not None and (type(value) not in (int, float) or not isfinite(value) or not 0 <= value <= 1):
                    raise ValueError(f'{axis} shared minimum must be finite and in [0,1] or None')
            if start is not None and run is not None and run > start:
                LOG.warning('%s running minimum above starting minimum; using starting minimum', axis)
                self.cfg[axis + '_running_minimum'] = start
        duration = self.cfg.get('startup_boost_s', .15)
        if (self.cfg.get('startup_boost_enabled', False) or any(self.cfg.get(axis + '_start_minimum') is not None
                                                                for axis in ('translation', 'forward', 'strafe', 'rotation'))):
            if not isfinite(duration) or duration < 0:
                raise ValueError('startup_boost_s must be finite and nonnegative')
            if not .05 <= duration <= 1:
                from config_validation import warn_tuning
                warn_tuning('DRIVE.startup_boost_s is outside the usual 0.05..1s range; using the configured duration')
        if type(self.cfg.get('forward_ramp_enabled', True)) is not bool:
            raise ValueError('forward_ramp_enabled must be a boolean')
        for key, default in (('forward_accel_per_s', 2.0), ('forward_decel_per_s', 3.0)):
            value = self.cfg.get(key, default)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        for name, settings in self.mapping.items():
            if not isfinite(settings['trim']) or settings['trim'] <= 0:
                raise ValueError(f'{name}: trim must be finite and positive')
            for direction in ('forward', 'reverse'):
                start = settings['min_' + direction]
                if not isfinite(start) or not 0 <= start <= 1:
                    raise ValueError(f'{name}: minimum throttle must be finite and in [0,1]')
                if self.cfg.get('startup_boost_enabled', False):
                    run = settings.get('running_min_' + direction)
                    if run is None or not isfinite(run) or not 0 <= run <= 1:
                        raise ValueError(f'{name}: running_min_{direction} must be finite and in [0,1]')
                    if run > start:
                        from config_validation import warn_tuning
                        warn_tuning(f'{name}: running_min_{direction} exceeds the starting minimum; output caps still take priority')

    @staticmethod
    def _body_dict(motion):
        return {'forward': motion.forward, 'strafe': motion.strafe, 'yaw': motion.yaw}

    def _remember_outputs(self, now):
        for name, value in self.last_wheels.items():
            if value:
                self._last_sign[name] = 1 if value > 0 else -1
                if self._powered_since[name] is None:
                    self._powered_since[name] = now
                self._zero_since[name] = None
            else:
                if self._zero_since[name] is None:
                    self._zero_since[name] = now
                self._powered_since[name] = None

    def stop(self, now=None, reason='stop', *, force=False):
        # Stop immediately, including when an independent safety check fails.
        # A bad I2C write on one channel must not skip the remaining motors.
        failures = []
        force = force or any(self.last_wheels.values()) or len(self._known_wheels) != len(self.mapping)
        for name in self.mapping:
            try:
                self._write_wheel(name, 0.0, force=force)
            except Exception as exc:
                failures.append((name, exc))
        now = time.monotonic() if now is None else now
        self._remember_outputs(now)
        self.last = Motion()
        self.last_update = now
        self._forward_resume = None
        self._shared_signature = self._shared_ready_since = None
        self.diagnostics.update(status=reason, minimum_active=False,
                                effective_body=self._body_dict(Motion()),
                                wheel_pwm=dict(self.last_wheels))
        if failures:
            names = ", ".join(name for name, _ in failures)
            raise OSError(f"Could not confirm motor stop on {names}") from failures[0][1]

    @staticmethod
    def _motion_signature(motion):
        # Minor changes of amplitude do not restart a startup interval. New
        # direction/axis combinations and real stops do. Wheel reversal also
        # goes through stop(), so its startup interval cannot carry over.
        return tuple(1 if v > 1e-9 else -1 if v < -1e-9 else 0
                     for v in (motion.forward, motion.strafe, motion.yaw))

    def _shared_running(self, motion, now):
        return (self._shared_signature == self._motion_signature(motion) and
                self._shared_ready_since is not None and
                now-self._shared_ready_since >= self.cfg.get('startup_boost_s', .15))

    def _axis_floor(self, motion, now, legacy):
        """Mixed commands use the larger active-axis floor, preserving ratios."""
        running = self._shared_running(motion, now)
        floors = []
        for axis, active in (('forward', motion.forward), ('strafe', motion.strafe), ('rotation', motion.yaw)):
            if not active:
                continue
            if axis in ('forward','strafe') and self.cfg.get(axis+'_start_minimum') is None:
                axis = 'translation'
            start = self.cfg.get(axis + '_start_minimum')
            run = self.cfg.get(axis + '_running_minimum')
            floors.append(legacy if start is None else (run if running and run is not None else start))
        return max(floors, default=legacy)

    def _floor(self, name, signed_wheel, now, extra_minimum, pure_yaw=False):
        settings = self.mapping[name]
        direction = 'forward' if signed_wheel > 0 else 'reverse'
        minimum = settings['min_' + direction]
        since = self._powered_since[name]
        if (self.cfg.get('startup_boost_enabled', False) and since is not None
                and now - since >= self.cfg.get('startup_boost_s', .15)):
            minimum = settings['running_min_' + direction]
        if pure_yaw and self.cfg.get('pure_yaw_minimum') is not None:
            minimum = self.cfg['pure_yaw_minimum']
        return clamp(minimum + extra_minimum, 0, 1)

    def _wheel_plan(self, motion, now, extra_minimum, wheel_limit, orbit_minimum=None,
                    body_limits=None, *, suppress_minimum=False):
        wheel_limit = min(wheel_limit, self.max_wheel_throttle)
        raw = _raw_mix(motion)
        normalizer = max(1.0, *(abs(value) for value in raw.values()))
        wheels = {name: raw[name] / normalizer * p['trim'] * (-1 if p['invert'] else 1)
                  for name, p in self.mapping.items()}
        # Keep exact zero wheels stopped. Near-cancellation is not separately
        # floored: all wheels share a scale, and minimum feasibility is reported.
        wheels = {name: 0.0 if abs(value) < 1e-10 else value for name, value in wheels.items()}
        active = {name: value for name, value in wheels.items() if value}
        pure_yaw = bool(motion.yaw and not motion.forward and not motion.strafe)
        # Orbit uses its own measured/tunable floor, including straight
        # checkpoints. Do not apply adaptive or ordinary wheel-floor boosts.
        def preferred(name, value):
            if suppress_minimum:
                return 0.0
            legacy = (orbit_minimum if orbit_minimum is not None else
                      self._floor(name, value, now, 0., pure_yaw))
            floor = self._axis_floor(motion, now, legacy)
            return clamp(floor + (0. if orbit_minimum is not None else extra_minimum), 0, 1)
        required = max((preferred(name, value) / abs(value)
                        for name, value in active.items()), default=0.0)
        cap = min((wheel_limit / abs(value) for value in active.values()), default=1.0)
        # Minimum compensation cannot silently defeat a configured directional
        # maximum. Account for the mixer's common normalization before scaling.
        for axis, value, positive, negative in (
                ('forward', motion.forward, 'max_forward', 'max_backward'),
                ('strafe', motion.strafe, 'max_strafe_right', 'max_strafe_left'),
                ('yaw', motion.yaw, 'max_yaw_cw', 'max_yaw_ccw')):
            if value:
                ceiling = self.cfg[positive if value > 0 else negative]
                if body_limits is not None:
                    ceiling = min(ceiling, getattr(body_limits, axis))
                cap = min(cap, ceiling * normalizer / abs(value))
        # An orbit command is an upper bound: never accelerate it to meet a
        # floor. The caller can retry an unattainable floor with no boost.
        if orbit_minimum is not None:
            cap = min(cap, 1.0)
        feasible = required <= cap + 1e-9
        scale = min(max(1.0, required), cap) if feasible else 0.0
        effective = Motion(motion.forward * scale / normalizer,
                           motion.strafe * scale / normalizer,
                           motion.yaw * scale / normalizer)
        return {'wheels': {name: clamp(value * scale, -wheel_limit, wheel_limit)
                           for name, value in wheels.items()},
                'feasible': feasible, 'scale': scale, 'required_scale': required,
                'cap_scale': cap, 'normalizer': normalizer, 'effective_body': effective,
                'minimum_active': feasible and required > 1.0 + 1e-9}

    def _reversal_remaining(self, wheels, now):
        remaining = 0.0
        neutral = self.cfg.get('reversal_neutral_s', .15)
        for name, value in wheels.items():
            if value and self._last_sign[name] and (1 if value > 0 else -1) != self._last_sign[name]:
                since = self._zero_since[name]
                remaining = max(remaining, neutral if since is None else neutral - (now - since))
        return max(0.0, remaining)

    @staticmethod
    def _restricted(motion, callback):
        restricted = callback(motion) if callback is not None else motion
        if (not isinstance(restricted, Motion) or
                not all(isfinite(v) for v in (restricted.forward, restricted.strafe, restricted.yaw))):
            raise ValueError('Motion restriction must return a finite Motion')
        for before, after in zip((motion.forward, motion.strafe, motion.yaw),
                                 (restricted.forward, restricted.strafe, restricted.yaw)):
            if abs(after) > abs(before) + 1e-9 or before * after < 0:
                raise ValueError('Motion restriction may only reduce existing axes')
        return restricted

    def _forward_candidate(self, target, now, body_limits, stop_at):
        """Slew nominal longitudinal PWM only; sideways/yaw stay direct."""
        period = 1.0/max(1.0, self.cfg.get('loop_hz', 20.0))
        dt = period if self.last_update is None else max(0.0, now-self.last_update)
        current = self.last.forward
        goal = target.forward
        resumed = self._forward_resume
        if resumed is not None and goal*resumed.forward > 0:
            # A wheel-direction neutral pause must not restart the same mixed
            # crossing forever. Resume this fixed intermediate, never accrue
            # ramp progress while its wheels are held at zero.
            value = (1 if goal > 0 else -1)*min(abs(resumed.forward), abs(goal))
        else:
            self._forward_resume = None
            # Brake to zero before requesting power in the opposite direction.
            step_goal = 0.0 if current*goal < 0 else goal
            accelerating = abs(step_goal) > abs(current)
            rate = self.cfg.get('forward_accel_per_s', 2.0) if accelerating else self.cfg.get('forward_decel_per_s', 3.0)
            step = rate*dt
            value = current+clamp(step_goal-current, -step, step)
            if abs(value) < 1e-10:
                value = 0.0
        positive = self.cfg['max_forward']
        negative = self.cfg['max_backward']
        if body_limits is not None:
            positive = min(positive, body_limits.forward)
            negative = min(negative, body_limits.forward)
        value = clamp(value, -negative, positive)
        if stop_at is not None:
            # Plan braking before a known end, rather than coasting beyond a
            # contact/recovery deadline. A late loop may require an immediate
            # extra reduction to respect that deadline.
            cap = self.cfg.get('forward_decel_per_s', 3.0)*max(0.0, stop_at-now)
            value = clamp(value, -cap, cap)
        return Motion(value, target.strafe, target.yaw)

    def command(self, request: Motion, now=None, extra_minimum=0.0, immediate=False,
                restrict_motion=None, wheel_limit=1.0, orbit_minimum=None,
                body_limits=None, smooth_forward_stop=False, forward_stop_at=None,
                restrict_ramped_motion=None):
        if not (0 <= wheel_limit <= 1 and extra_minimum >= 0 and all(isfinite(value) for value in
                (request.forward, request.strafe, request.yaw, extra_minimum))):
            self.stop()
            raise ValueError("Drive requires finite motion and a wheel limit in [0,1]")
        if forward_stop_at is not None and (type(forward_stop_at) not in (int, float) or not isfinite(forward_stop_at)):
            self.stop()
            raise ValueError('Forward stop deadline must be a finite monotonic timestamp')
        if orbit_minimum is not None and (not isfinite(orbit_minimum) or
                not 0 <= orbit_minimum <= 1):
            self.stop()
            raise ValueError('Orbit motor minimum must be finite and in [0,1]')
        if body_limits is not None and (not isinstance(body_limits, Motion) or
                not all(isfinite(v) and 0 <= v <= 1 for v in
                        (body_limits.forward, body_limits.strafe, body_limits.yaw))):
            self.stop()
            raise ValueError('Body speed limits must be a Motion with finite caps in [0,1]')
        wheel_limit = min(wheel_limit, self.max_wheel_throttle)
        now = time.monotonic() if now is None else now
        if not isfinite(now) or (self.last_update is not None and now < self.last_update):
            self.stop()
            raise ValueError('Drive timestamp must be finite and monotonic')
        ramp_enabled = (self.cfg.get('forward_ramp_enabled', True) and not immediate and orbit_minimum is None)
        self.diagnostics = {'status': 'planning', 'requested': self._body_dict(request),
                            'minimum_active': False, 'minimum_limited': False,
                            'fallback_axis': None, 'scale': 1.0,
                            'reversal_remaining_s': 0.0, 'wheel_limit': wheel_limit,
                            'saturated': False, 'orbit_motor_minimum': orbit_minimum,
                            'body_limits': (self._body_dict(body_limits)
                                            if body_limits is not None else None),
                            'startup_boost_enabled': bool(self.cfg.get('startup_boost_enabled', False)),
                            'forward_ramp_active': False, 'forward_stop_at': forward_stop_at}
        if self.last_update is not None and now-self.last_update > self.cfg['loop_fault_s']:
            self.stop(now, reason='loop_timeout')
            return dict(self.last_wheels)
        limited = limit_body(request, self.cfg)
        if body_limits is not None:
            limited = Motion(clamp(limited.forward, -body_limits.forward, body_limits.forward),
                             clamp(limited.strafe, -body_limits.strafe, body_limits.strafe),
                             clamp(limited.yaw, -body_limits.yaw, body_limits.yaw))
        if forward_stop_at is not None and now >= forward_stop_at:
            # The end of a bounded forward/reverse maneuver is hard even when
            # its optional ramp is disabled or a diagnostic bypass is used.
            limited = Motion(0.0, limited.strafe, limited.yaw)
            self._forward_resume = None
        self.diagnostics['limited'] = self._body_dict(limited)
        soft_stop = bool(ramp_enabled and smooth_forward_stop and limited == Motion() and self.last.forward and
                         (forward_stop_at is None or now < forward_stop_at))
        if (limited == Motion() or limited.magnitude() < self.cfg['command_deadzone']) and not soft_stop:
            self.stop(now, reason='zero_request' if limited == Motion() else 'request_deadzone')
            return dict(self.last_wheels)
        candidate = limited
        self.diagnostics['direct'] = self._body_dict(candidate)
        minimum_conflict = None
        try:
            if soft_stop:
                target = Motion()
                plan = self._wheel_plan(target, now, 0.0, wheel_limit, 0.0, body_limits, suppress_minimum=True)
            else:
                candidate = self._restricted(candidate, restrict_motion)
                if candidate == Motion():
                    self.stop(now, reason='restricted_stop')
                    return dict(self.last_wheels)
                if candidate.magnitude() < self.cfg['command_deadzone']:
                    self.stop(now, reason='restricted_deadzone')
                    return dict(self.last_wheels)
                plan = self._wheel_plan(candidate, now, extra_minimum, wheel_limit,
                                        orbit_minimum, body_limits)
                self.diagnostics.update(mixed_required_scale=plan['required_scale'],
                                        mixed_cap_scale=plan['cap_scale'], mixed_feasible=plan['feasible'])
                if not plan['feasible']:
                    minimum_conflict = ('orbit' if orbit_minimum is not None else 'drive',
                                        plan['required_scale'], plan['cap_scale'])
                    # A starting minimum estimates torque, not a hard lower
                    # PWM bound. Keep this exact restricted vector and all
                    # caps; do not boost it or substitute a different axis.
                    plan = self._wheel_plan(candidate, now, 0.0, wheel_limit,
                                            0.0, body_limits, suppress_minimum=True)
                    self.diagnostics['minimum_limited'] = True
                if not plan['feasible'] or candidate == Motion():
                    self.stop(now, reason='output_cap_stop')
                    return dict(self.last_wheels)
                target = plan['effective_body']
                # A minimum-compensated endpoint must itself remain permitted.
                # A request capped below motor minimum cannot buy extra output.
                if self._restricted(target, restrict_motion) != target:
                    self.stop(now, reason='safety_minimum_conflict')
                    return dict(self.last_wheels)
            self.diagnostics.update(scale=plan['scale'], required_scale=plan['required_scale'],
                                    cap_scale=plan['cap_scale'], minimum_active=plan['minimum_active'],
                                    normalizer=plan['normalizer'],
                                    saturated=plan['scale'] < 1.0 or plan['normalizer'] > 1.0,
                                    selected_body=self._body_dict(candidate),
                                    target_body=self._body_dict(target))
            forward_ramp = bool(ramp_enabled and (candidate.forward or soft_stop))
            if forward_ramp:
                ramped = self._forward_candidate(target, now, body_limits, forward_stop_at)
                self.diagnostics['forward_ramp_active'] = abs(ramped.forward-target.forward) > 1e-9
                # Do not apply the starting minimum again to this intermediate:
                # it would turn the smooth request into an immediate .50 jump.
                plan = self._wheel_plan(ramped, now, 0.0, wheel_limit, 0.0, body_limits, suppress_minimum=True)
                effective = plan['effective_body']
                allowed = self._restricted(effective, restrict_motion)
                if allowed != effective:
                    self._forward_resume = None
                    plan = self._wheel_plan(allowed, now, 0.0, wheel_limit, 0.0, body_limits, suppress_minimum=True)
                    effective = plan['effective_body']
                    if self._restricted(effective, restrict_motion) != effective:
                        self.stop(now, reason='restricted_stop')
                        return dict(self.last_wheels)
                # A maneuver's brake deadline can shorten during the safety
                # callback. Apply its latest cap only to the ramped output:
                # below-minimum braking is legal and must not be boosted back
                # to the motor-start floor during endpoint feasibility checks.
                braked = self._restricted(effective, restrict_ramped_motion)
                if braked != effective:
                    plan = self._wheel_plan(braked, now, 0.0, wheel_limit, 0.0, body_limits, suppress_minimum=True)
                    effective = plan['effective_body']
                    self.diagnostics['forward_ramp_active'] = True
                self.diagnostics['minimum_active'] = False
            else:
                # A new pure strafe/yaw/orbit must not inherit forward drift.
                self._forward_resume = None
                effective = target
            if not plan['feasible'] or not any(plan['wheels'].values()):
                self.stop(now, reason='forward_stop' if forward_ramp else 'output_cap_stop')
                return dict(self.last_wheels)
            throttle = plan['wheels']
            remaining = self._reversal_remaining(throttle, now)
            if remaining > 1e-9:
                pending = effective if forward_ramp and effective.forward else None
                self.stop(now, reason='reversal_wait')
                self._forward_resume = pending
                self.diagnostics['reversal_remaining_s'] = remaining
                return dict(self.last_wheels)
            for name, value in throttle.items():
                self._write_wheel(name, value)
        except Exception:
            self.stop(now, reason='drive_error')
            raise
        self._forward_resume = None
        self._remember_outputs(now)
        signature = self._motion_signature(candidate)
        if signature != self._shared_signature:
            self._shared_signature = signature
            self._shared_ready_since = None
        if self._shared_ready_since is None and minimum_conflict is None and all(abs(a-b) <= 1e-8 for a,b in zip(
                (effective.forward, effective.strafe, effective.yaw),
                (target.forward, target.strafe, target.yaw))):
            self._shared_ready_since = now
        self.diagnostics['shared_minimum_phase'] = 'running' if self._shared_running(candidate, now) else 'starting'
        self.last = effective
        self.last_update = now
        self.diagnostics.update(status='applied', effective_body=self._body_dict(effective),
                                wheel_pwm=dict(self.last_wheels))
        if minimum_conflict is not None:
            category, required, cap = minimum_conflict
            if category not in self._warned_minimum_conflicts:
                self._warned_minimum_conflicts.add(category)
                active_pwm = [abs(value) for value in self.last_wheels.values() if value]
                LOG.warning('%s motor minimum cannot fit (scale %.3f > cap %.3f); '
                            'applying capped request, wheel PWM %.3f..%.3f; '
                            'low wheels may stall',
                            category.capitalize(), required, cap,
                            min(active_pwm), max(active_pwm))
        return dict(self.last_wheels)

    def test_one_wheel(self, name, throttle, duration, permission_check=None):
        if not self.armed:
            raise RuntimeError("Drive not armed")
        if name not in self.mapping:
            raise ValueError(f"Invalid wheel {name}")
        if not (isfinite(throttle) and abs(throttle) <= min(self.max_wheel_throttle, self.cfg['max_test_throttle'])
                and isfinite(duration) and 0 < duration <= 2):
            raise ValueError('Wheel test requires a finite throttle within its cap and duration <=2 seconds')
        self.stop()
        try:
            if permission_check is not None and not permission_check():
                raise RuntimeError("Run enable is OFF; wheel test refused")
            value = float(throttle) * (-1 if self.mapping[name]["invert"] else 1)
            wheels = {key: value if key == name else 0.0 for key in self.mapping}
            while self._reversal_remaining(wheels, time.monotonic()) > 0:
                if permission_check is not None and not permission_check():
                    raise RuntimeError('Run enable switched OFF during reversal wait')
                time.sleep(.01)
            self._write_wheel(name, value)
            self._remember_outputs(time.monotonic())
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                if permission_check is not None and not permission_check():
                    raise RuntimeError("Run enable switched OFF during wheel test")
                time.sleep(min(0.02, max(0.0, deadline - time.monotonic())))
        finally:
            self.stop()

    def close(self):
        self.stop(force=True)
