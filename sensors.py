from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from math import isfinite
from numbers import Real
from statistics import median
import logging
import time


LOG = logging.getLogger(__name__)


@dataclass
class SensorSnapshot:
    timestamp: float
    boundaries: dict[str, bool] = field(default_factory=dict)
    sled_limit: bool = False
    return_limit: bool = False
    team: str = "TEAM_0"
    tof_cm: float | None = None
    tof_age_s: float = float("inf")
    run_enabled: bool = False  # fail closed until explicitly enabled
    reset_requested: bool = False
    penalty_mode: bool = False  # physical selector; game snapshots it while enable is OFF
    healthy: bool = True
    fault: str = ""
    tof_latest_cm: float | None = None  # freshest valid sample, before median filtering
    tof_timestamp: float | None = None  # monotonic poll time of last valid hardware sample

    tof_raw_cm: float | None = None  # includes numeric below-minimum returns; diagnostic only
    tof_raw_timestamp: float | None = None
    tof_last_valid_cm: float | None = None
    tof_last_valid_timestamp: float | None = None
    tof_status: str = 'unknown'

    def expire_range(self, now, max_age):
        """A range may age out while the control loop processes the two images."""
        if self.tof_age_s + max(0.0, now - self.timestamp) > max_age:
            self.tof_cm = None
            self.tof_latest_cm = None
            self.tof_timestamp = None


class DebouncedSignal:
    """Activate safety input immediately, debounce only deactivation."""
    def __init__(self, release_debounce_s):
        self.delay = release_debounce_s
        self.active = False
        self.release_since = None

    def update(self, asserted, now):
        if asserted:
            self.active = True
            self.release_since = None
        elif self.active:
            if self.release_since is None:
                self.release_since = now
            elif now - self.release_since >= self.delay:
                self.active = False
                self.release_since = None
        return self.active


class DebouncedEnable:
    """Require sustained ON before enabling; OFF disables immediately."""
    def __init__(self, enable_debounce_s):
        self.delay = enable_debounce_s
        self.since = None
        self.enabled = False

    def update(self, request_enable, now):
        if not request_enable:
            self.since = None
            self.enabled = False
        elif self.since is None:
            self.since = now
            self.enabled = (self.delay == 0)
        elif now - self.since >= self.delay:
            self.enabled = True
        return self.enabled


class GPIOInputs:
    def __init__(self, pin_config, digital_config):
        import lgpio
        if pin_config.get("run_enable") is None:
            raise RuntimeError("Run-enable GPIO must be configured; refusing to start")
        self.lgpio = lgpio
        self.cfg = digital_config
        self.chip = None
        self.pin_config = pin_config
        self.run_enable = DebouncedEnable(digital_config["run_enable_debounce_s"])
        self.reset_signal = DebouncedSignal(digital_config["release_debounce_s"])
        self.reset_requested = False
        self.penalty_mode = False
        self.signals = {
            name: DebouncedSignal(digital_config["release_debounce_s"])
            for name in ("ir_front_left", "ir_front_right", "ir_rear_left", "ir_rear_right",
                         "sled_limit", "return_limit")
        }
        try:
            self.chip = lgpio.gpiochip_open(0)  # Pi 4 gpiochip0
            for name, pin in pin_config.items():
                if pin is None:
                    continue
                pull_name = ("ir_pull_up" if name.startswith("ir_") else
                             "limit_pull_up" if name.endswith("_limit") else
                             "team_pull_up" if name == "team_switch" else
                             "field_reset_pull_up" if name == "field_reset" else
                             "penalty_mode_pull_up" if name == "penalty_mode" else "run_enable_pull_up")
                flags = lgpio.SET_PULL_UP if digital_config[pull_name] else lgpio.SET_PULL_DOWN
                lgpio.gpio_claim_input(self.chip, pin, flags)
        except BaseException:
            # Also release claimed GPIOs when startup is interrupted.
            try:
                self.close()
            except Exception:
                LOG.exception("Could not close GPIO inputs after initialization failure")
            raise

    def _raw(self, name):
        pin = self.pin_config[name]
        if pin is None:
            raise RuntimeError(f"GPIO {name} is not configured")
        val = self.lgpio.gpio_read(self.chip, pin)
        if val not in (0, 1):
            raise OSError(f"Bad GPIO level {name}={val}")
        return val

    def read(self, now):
        d = self.cfg
        boundaries = {}
        for name in ("ir_front_left", "ir_front_right", "ir_rear_left", "ir_rear_right"):
            asserted = (self._raw(name) == (0 if d["ir_active_low"] else 1))
            boundaries[name] = self.signals[name].update(asserted, now)
        # The front limit was removed in V3.14. Keep the snapshot field for
        # compatibility, but do not read or claim a missing GPIO.
        sled = (self.signals["sled_limit"].update(
            self._raw("sled_limit") == (0 if d["limit_active_low"] else 1), now)
            if self.pin_config.get("sled_limit") is not None else False)
        ret = self.signals["return_limit"].update(
            self._raw("return_limit") == (0 if d["limit_active_low"] else 1), now)
        team_pin = self._raw("team_switch")
        team = d["team_low_selects"] if team_pin == 0 else d["team_high_selects"]
        raw = self._raw("run_enable")
        requested = (raw == 0) if d["run_enable_active_low"] else (raw == 1)
        enabled = self.run_enable.update(requested, now)
        penalty_pin = self.pin_config.get("penalty_mode")
        self.penalty_mode = (
            self._raw("penalty_mode") == (0 if d["penalty_mode_active_low"] else 1)
            if penalty_pin is not None else False)
        reset_pin = self.pin_config.get("field_reset")
        self.reset_requested = (self.reset_signal.update(
            self._raw("field_reset") == (0 if d["field_reset_active_low"] else 1),now)
            if reset_pin is not None else False)
        return boundaries, sled, ret, team, enabled

    def close(self):
        if self.chip is not None:
            self.lgpio.gpiochip_close(self.chip)
            self.chip = None


class ToFSensor:
    def __init__(self, cfg):
        import board
        import adafruit_vl53l1x
        self.cfg = cfg
        # Validate the filter allocation before starting any hardware.
        filter_size = cfg['median_filter_size']
        if isinstance(filter_size, bool) or not isinstance(filter_size, int) or filter_size < 1:
            raise ValueError('TOF.median_filter_size must be a positive integer')
        self.samples = deque(maxlen=filter_size)
        attempts = cfg.get('startup_attempts', 3)
        retry_s = cfg.get('startup_retry_s', .20)
        timeout_s = cfg.get('startup_timeout_s', 1.0)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            raise ValueError('TOF.startup_attempts must be a positive integer')
        for name, value in (('startup_retry_s', retry_s), ('startup_timeout_s', timeout_s)):
            if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
                    or value < 0 or (name == 'startup_timeout_s' and value == 0)):
                raise ValueError(f'TOF.{name} must be finite and nonnegative (timeout must be positive)')
        if attempts > 5 or retry_s > 1 or not .05 <= timeout_s <= 5:
            from config_validation import warn_tuning
            warn_tuning('Unusual ToF startup retry settings; startup may take longer or time out sooner')

        class StartupLimitedVL53L1X(adafruit_vl53l1x.VL53L1X):
            """Keep the driver's ID check; bound its initial data-ready wait.

            The Adafruit constructor waits for its first measurement without a
            timeout. This deadline covers that polling loop, not an OS-level
            I2C transaction that itself blocks. The shared bus is not deinitialized.
            """
            def __init__(self, i2c, address):
                self._startup_deadline = time.monotonic() + timeout_s
                self._startup_ranging = False
                self._startup_model_info = None
                try:
                    super().__init__(i2c, address=address)
                except BaseException as exc:
                    if self._startup_ranging:
                        try:
                            self.stop_ranging()
                        except Exception:
                            pass  # Preserve the original startup failure.
                    if isinstance(exc, RuntimeError) and 'Wrong sensor ID or type' in str(exc):
                        observed = self._startup_model_info
                        identity = (' '.join(f'{part:02X}' for part in observed)
                                    if observed is not None else 'unavailable')
                        raise RuntimeError('Wrong sensor ID or type: '
                                           f'read {identity}; expected VL53L1X EA CC 10') from exc
                    raise
                finally:
                    self._startup_deadline = None

            @property
            def model_info(self):
                info = super().model_info
                self._startup_model_info = info
                return info

            @property
            def data_ready(self):
                if self._startup_deadline is not None and time.monotonic() >= self._startup_deadline:
                    raise TimeoutError(f'VL53L1X startup did not produce data within {timeout_s:.2f}s')
                return super().data_ready

            def start_ranging(self):
                self._startup_ranging = True
                return super().start_ranging()

        self.dev = None
        address = cfg['i2c_address']
        for attempt in range(1, attempts + 1):
            device = None
            try:
                device = StartupLimitedVL53L1X(board.I2C(), address=address)
                device.distance_mode = cfg['distance_mode']
                device.timing_budget = cfg['timing_budget_ms']
                device.start_ranging()
                self.dev = device
                break
            except BaseException as exc:
                if device is not None:
                    try:
                        device.stop_ranging()
                    except Exception:
                        pass
                # Configuration/programming errors and operator interrupts do
                # not become hardware retries. Persistent hardware failures
                # still prevent the controller from starting.
                if not isinstance(exc, (OSError, RuntimeError)):
                    raise
                if attempt == attempts:
                    raise RuntimeError(
                        f'ToF initialization failed at I2C 0x{address:02X} after {attempts} attempt(s): {exc}. '
                        'Verify the sensor model, address, power and SDA/SCL wiring; '
                        'a missing or mismatched sensor cannot be used for driving.') from exc
                LOG.warning('ToF startup attempt %d/%d failed at 0x%02X: %s; retrying in %.2fs',
                            attempt, attempts, address, exc, retry_s)
                time.sleep(retry_s)
        self.last_good_t = None
        self.last_error = None
        self.raw_cm = self.raw_timestamp = None
        self.last_valid_cm = self.last_valid_timestamp = None
        self.status = 'unknown'

    @property
    def latest_cm(self):
        # The history survives an invalid sample, but is never advertised as a
        # current measurement.  Only a newly valid return can restore it.
        return self.samples[-1][1] if self.status == 'valid' and self.samples else None

    def update(self, now):
        max_age = self.cfg["max_sample_age_s"]
        while self.samples and now - self.samples[0][0] > max_age:
            self.samples.popleft()
        try:
            if self.dev.data_ready:
                distance = self.dev.distance  # centimeters or None
                self.dev.clear_interrupt()
                self.raw_cm = distance
                self.raw_timestamp = now
                previous_status = self.status
                numeric = isinstance(distance, Real) and not isinstance(distance, bool) and isfinite(distance)
                if numeric and self.cfg["min_valid_cm"] <= distance <= self.cfg["max_valid_cm"]:
                    if previous_status != 'valid':
                        # A new measurement after a dropout starts a new filter
                        # segment.  A pre-dropout far median must not mask a
                        # newly measured close object (or the opposite).
                        self.samples.clear()
                    self.samples.append((now, float(distance)))
                    self.last_good_t = now
                    self.last_valid_cm, self.last_valid_timestamp = float(distance), now
                    self.status = 'valid'
                else:
                    # None/non-finite returns can mean too near OR too far.
                    # Keep genuine last-valid evidence and its original age,
                    # but expose no current range until the hardware measures
                    # one again.  Explicit numeric near/far reports remain
                    # distinguishable from this ambiguous missing return.
                    self.status = ('below_minimum' if numeric and 0 < distance < self.cfg['min_valid_cm']
                                   else 'above_maximum' if numeric and distance > self.cfg['max_valid_cm']
                                   else 'invalid')
                # A successful status poll alone cannot clear a preceding
                # communication fault: require a complete new range transaction.
                # A real None range still proves communication, never clearance.
                self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)
            self.status = 'communication_error'
            self.samples.clear()
        if self.last_good_t is None:
            return None, float("inf")
        age = max(0.0, now - self.last_good_t)
        if self.status == 'valid' and age > max_age:
            self.status = 'stale'
        filtered = (median(distance for _, distance in self.samples)
                    if self.status == 'valid' and self.samples and age <= max_age else None)
        return filtered, age

    def close(self):
        if self.dev is not None:
            device, self.dev = self.dev, None
            device.stop_ranging()


class Sensors:
    def __init__(self, gpio_cfg, digital_cfg, tof_cfg, *, use_tof=True):
        """Required game sensors, or explicit GPIO-only mechanism diagnostics.

        Only the standalone kicker diagnostic opts out of ToF. Such snapshots
        carry no range evidence; normal construction always requires the ToF.
        """
        self.inputs = GPIOInputs(gpio_cfg, digital_cfg)
        self.tof = None
        try:
            if use_tof:
                self.tof = ToFSensor(tof_cfg)
        except BaseException:
            try:
                self.inputs.close()
            except Exception:
                LOG.exception("Could not close GPIO inputs after ToF initialization failure")
            raise

    def update(self, now=None):
        now = time.monotonic() if now is None else now
        try:
            boundaries, sled, ret, team, run_enabled = self.inputs.read(now)
        except Exception as exc:
            # No movement if any required digital sensor becomes unreadable.
            return SensorSnapshot(timestamp=now, healthy=False, run_enabled=False,
                                  fault=f"GPIO read failure: {exc}")
        distance, age = self.tof.update(now) if self.tof is not None else (None, float('inf'))
        # Missing/invalid range is usable navigation context, not a hardware
        # fault.  A real I2C failure still makes the snapshot unhealthy and
        # reaches the existing run interlock; preserve its diagnostic status.
        tof_error = self.tof.last_error if self.tof is not None else None
        return SensorSnapshot(timestamp=now, boundaries=boundaries, sled_limit=sled,
                              return_limit=ret, team=team, tof_cm=distance,
                              tof_age_s=age, run_enabled=run_enabled,
                              healthy=tof_error is None,
                              fault=f"ToF I2C error: {tof_error}" if tof_error is not None else "",
                              reset_requested=self.inputs.reset_requested,
                              penalty_mode=self.inputs.penalty_mode,
                              tof_latest_cm=self.tof.latest_cm if self.tof is not None else None,
                              tof_timestamp=(getattr(self.tof, 'last_good_t', None)
                                             if distance is not None else None),
                              tof_raw_cm=getattr(self.tof, 'raw_cm', None),
                              tof_raw_timestamp=getattr(self.tof, 'raw_timestamp', None),
                              tof_last_valid_cm=getattr(self.tof, 'last_valid_cm', None),
                              tof_last_valid_timestamp=getattr(self.tof, 'last_valid_timestamp', None),
                              tof_status=getattr(self.tof, 'status', 'disabled'))

    def refresh_inputs(self, snapshot, now=None):
        """Refresh fast stop inputs without polling I2C or renewing range age.

        The outer loop owns team/mode selection and round starts. An output
        check can only withdraw its enable permission, never enable a stopped
        plan, change its selected team, or clear a previously observed fault.
        """
        now = time.monotonic() if now is None else now
        try:
            boundaries, sled, ret, _team, enabled = self.inputs.read(now)
        except Exception as exc:
            snapshot.healthy = False
            snapshot.run_enabled = False
            snapshot.fault = f"GPIO read failure: {exc}"
            return snapshot
        snapshot.boundaries = boundaries
        snapshot.sled_limit = sled
        snapshot.return_limit = ret
        snapshot.run_enabled = snapshot.run_enabled and enabled
        snapshot.reset_requested = snapshot.reset_requested or self.inputs.reset_requested
        return snapshot

    def close(self):
        try:
            if self.tof is not None:
                self.tof.close()
        finally:
            self.inputs.close()
