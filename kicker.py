from __future__ import annotations
import time


class Kicker:
    def __init__(self, cfg, armed=False, *, reload_after_shot=False, preloaded_at_start=False):
        self.cfg = cfg
        self.armed = armed
        if type(reload_after_shot) is not bool:
            raise ValueError("reload_after_shot must be a boolean")
        self.reload_after_shot = reload_after_shot
        if type(preloaded_at_start) is not bool:
            raise ValueError("preloaded_at_start must be a boolean")
        self.preloaded_at_start = preloaded_at_start
        self.startup_checked = False
        self.may_be_loaded = False
        self.spool = None
        self.linkage = None
        self.state = "IDLE"
        self.state_since = None
        self.result = None
        self.fault = None
        self.return_was_released = False
        if armed:
            from rpi_hardware_pwm import HardwarePWM
            try:
                self.spool = HardwarePWM(pwm_channel=cfg["spool_pwm_channel"],
                                         hz=cfg["pwm_hz"], chip=cfg["pwm_chip"])
                self.linkage = HardwarePWM(pwm_channel=cfg["linkage_pwm_channel"],
                                           hz=cfg["pwm_hz"], chip=cfg["pwm_chip"])
                # Linkage gets no command on initialization; issuing
                # 'release' at startup could fire a preloaded mechanism.
                self.spool.start(0)
                self.linkage.start(0)
                self._spool("spool_stop_us")
            except BaseException:
                # Construction has not returned, so the caller cannot close
                # us. Stop every acquired PWM channel without releasing.
                for pwm in (self.spool, self.linkage):
                    if pwm is not None:
                        try:
                            pwm.stop()
                        except Exception:
                            pass
                raise

    def _pulse(self, pwm, microseconds):
        if self.armed:
            pwm.change_duty_cycle(microseconds * self.cfg["pwm_hz"] / 10000.0)

    def _spool(self, name):
        self._pulse(self.spool, self.cfg[name])

    def _linkage(self, name):
        self._pulse(self.linkage, self.cfg[name])

    def _stage(self, name, now):
        self.state = name
        self.state_since = now

    @property
    def active(self):
        return self.state not in ("IDLE", "READY", "DONE", "FAULT")

    def _begin_payout(self, sensor, now, *, reload=False):
        self.return_was_released = not sensor.return_limit
        self._stage("RELOAD_UNSPOOL" if reload else "UNSPOOL", now)
        self._linkage("linkage_release_us")
        self._spool("spool_unspool_us")

    def check_ready(self, sensor, now):
        # READY requires a completed reload or explicit confirmation of a
        # physically latched mechanism at startup, not just a switch signal.
        if self.state == "READY" and sensor.healthy and not sensor.return_limit:
            self.abort("Return limit cleared while loaded; inspect mechanism", now)

    def observe_startup(self, sensor, now):
        """Accept one explicitly confirmed preloaded startup, without firing.

        Check at the first healthy enabled observation. Never infer that a
        pressed switch by itself proves the linkage is mechanically latched.
        The flag is consumed at startup, not reusable after a later fault.
        """
        if not self.armed or not sensor.healthy or not sensor.run_enabled:
            return False
        if self.startup_checked:
            return self.state != "FAULT"
        self.startup_checked = True
        if sensor.return_limit:
            self.may_be_loaded = True
            if not self.preloaded_at_start:
                self.abort("Rear limit pressed at startup: verify the sled is retracted and securely latched, then use --kicker-preloaded; otherwise unload and clear the switch", now)
                return False
            self._spool("spool_stop_us")
            self._linkage("linkage_latch_us")
            self._stage("READY", now)
            return True
        if self.preloaded_at_start:
            # The operator says it may be loaded, even if the switch disagrees.
            self.may_be_loaded = True
            self.abort("--kicker-preloaded requires the rear return switch to be pressed at startup; inspect the mechanism or restart without that flag", now)
            return False
        return True

    def start_cycle(self, sensor, now):
        if not self.armed or self.state not in ("IDLE", "READY"):
            return False
        if not sensor.healthy or not sensor.run_enabled:
            return False
        if not self.observe_startup(sensor, now):
            return False
        self.result = None
        if self.state == "READY":
            self.check_ready(sensor, now)
            if self.state != "READY":
                return False
            # The caller has just stopped drive and checked the shot guard.
            # No payout or rewind is needed: release the preloaded linkage.
            self._spool("spool_stop_us")
            self._stage("RELEASE", now)
            self._linkage("linkage_release_us")
            return True
        if sensor.return_limit:
            # This was not the confirmed initial READY state. Do not
            # automatically release an unexpectedly retracted mechanism.
            self.may_be_loaded = True
            self.abort("Return limit unexpectedly asserted while IDLE; inspect and safely unload or confirm a preloaded startup on restart", now)
            return False
        self._begin_payout(sensor, now)
        return True

    def abort(self, reason, now=None):
        # Stop continuous servo, do NOT automatically release loaded linkage.
        self.state = "FAULT"
        self.fault = str(reason)
        self.result = False
        self.state_since = time.monotonic() if now is None else now
        self._spool("spool_stop_us")

    def tick(self, sensor, now, safe=True):
        if not self.armed or not self.active:
            return
        if not safe or not sensor.healthy or not sensor.run_enabled:
            self.abort("External safety interlock interrupted kicker", now)
            return
        elapsed = now - self.state_since
        reload = self.state.startswith("RELOAD_")
        phase = self.state.removeprefix("RELOAD_")
        prefix = "RELOAD_" if reload else ""
        if phase == "UNSPOOL":
            if not sensor.return_limit:
                self.return_was_released = True
            if elapsed >= self.cfg["unspool_duration_s"]:
                self._spool("spool_stop_us")
                if sensor.return_limit:
                    self.abort("Return limit still asserted after timed unspool", now)
                    return
                self.may_be_loaded = True
                self._linkage("linkage_latch_us")
                self._stage(prefix + "LATCH", now)
        elif phase == "LATCH":
            if elapsed >= self.cfg["linkage_move_s"]:
                if sensor.return_limit:
                    self.abort("Return limit asserted before rewind", now)
                    return
                self._spool("spool_rewind_us")
                self._stage(prefix + "REWIND", now)
        elif phase == "REWIND":
            if not sensor.return_limit:
                self.return_was_released = True
            if sensor.return_limit and self.return_was_released:
                self._spool("spool_stop_us")
                self._stage("RELOAD_SETTLE" if reload else "PRE_RELEASE", now)
            elif elapsed > self.cfg["rewind_timeout_s"]:
                self.abort("Timeout reaching return limit", now)
        elif self.state in ("PRE_RELEASE", "RELOAD_SETTLE"):
            if not sensor.return_limit:
                self.abort("Return limit cleared after rewind", now)
                return
            if elapsed >= self.cfg["finish_pause_s"]:
                if reload:
                    self._stage("READY", now)
                    self.result = True
                else:
                    self._linkage("linkage_release_us")
                    self._stage("RELEASE", now)
        elif self.state == "RELEASE":
            if elapsed >= self.cfg["linkage_move_s"]:
                self.may_be_loaded = False
                if self.reload_after_shot:
                    self._begin_payout(sensor, now, reload=True)
                else:
                    self._stage("DONE", now)
                    self.result = True

    def consume_result(self):
        if self.result is None:
            return None
        result = self.result
        self.result = None
        if self.state == "DONE":
            self.state = "IDLE"
        return result

    def close(self):
        if self.armed:
            if self.may_be_loaded:
                import logging
                logging.getLogger(__name__).warning(
                    "Kicker may remain mechanically loaded; unload safely before restarting or servicing")
            errors = []
            # Never issue a release command as part of shutdown. Independent
            # operations must all be attempted even if a PWM device fails.
            for name, action in (("spool neutral", lambda: self._spool("spool_stop_us")),
                                 ("spool PWM", lambda: self.spool.stop()),
                                 ("linkage PWM", lambda: self.linkage.stop())):
                try:
                    action()
                except Exception as exc:
                    errors.append((name, exc))
            if errors:
                raise OSError('Kicker shutdown failed: '+', '.join(name for name, _ in errors)) from errors[0][1]
