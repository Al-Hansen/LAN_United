#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path

import config as C
from control import Motion, AdaptiveMinimum, OpticalMotion
from drivetrain import Drivetrain
from navigation import Navigator, NavOutput
from pursuit import PursuitNavigator
from committed_push import STATES as COMMITTED_STATES
from world_model import WorldModel
from safety import SafetyFilter, SafetyResult, robot_in_path
from obstacle_context import HatObstacleContextBuilder
from proximity import clearance, required_views
from ball_contact import contact_entry_limit, contact_seat_timeout
from vision import VisionProcessor, Observation
from color_profiles import set_active_profile, active_profile_name, profile_path
from vision_runtime import VisionWorker, AdaptiveVisionPolicy
from loop_timing import LoopTiming, fresh_timestamp
from fresh_vision import FreshVisionGate
from display_runtime import DisplayWorker
from power_monitor import PowerMonitor
from motion_progress import MotionProgress, OrbitMotionProgress

LOG = logging.getLogger("soccer_robot")
SOFTWARE_VERSION = "6.0 Lite"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Autonomous soccer robot (dual camera or explicit front-only mode)")
    p.add_argument("--version", action="version", version=f"Soccer Robot V{SOFTWARE_VERSION}")
    p.add_argument("--mode", choices=("vision", "vision-perf", "sensors", "map", "wheel", "drive-test", "center", "ball", "game", "penalty", "kick"),
                   default="vision")
    p.add_argument("--front-only", action="store_true", help="Do not open rear camera; use front-only vision and navigation")
    p.add_argument("--arm-drive", action="store_true", help="Permit motor power if config allows")
    p.add_argument("--arm-kicker", action="store_true", help="Permit kicker if config allows")
    p.add_argument("--confirm-kick", action="store_true", help="Required for manual kicker test")
    p.add_argument("--kicker-preloaded", action="store_true",
                   help="Confirm the mechanism is already retracted and securely latched, with rear limit pressed; start READY")
    p.add_argument("--kick-repeat", action="store_true",
                   help="Interactive kick diagnostic: fire on each explicit command, reload to READY")
    p.add_argument("--wheel", choices=("FL", "FR", "RL", "RR"), default="FL")
    p.add_argument("--axis", choices=("forward", "backward", "strafe-left", "strafe-right",
                                      "yaw-left", "yaw-right"), default="forward")
    p.add_argument("--throttle", type=float, default=0.50)
    p.add_argument("--duration", type=float, default=0.5, help="Wheel test duration, <=2 seconds")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="Exit the entire session after N seconds, including enable-OFF time (0=no limit)")
    p.add_argument("--show", action="store_true", help="Show both annotated camera windows")
    p.add_argument("--show-map", action="store_true", help="Show top-down field map window")
    p.add_argument("--save-map", default=None, help="Periodically save live map+debug PNG")
    p.add_argument("--debug", action="store_true", help="Compact periodic status")
    p.add_argument("--debug-vision", action="store_true", help="Detailed ball, goal and hat diagnostics")
    p.add_argument("--debug-drive", action="store_true", help="Detailed motor mixing, PID and motion verification")
    p.add_argument("--debug-localization", action="store_true", help="Detailed pose/localization diagnostics")
    p.add_argument("--debug-perf", action="store_true", help="Detailed camera and loop performance")
    p.add_argument("--debug-all", action="store_true", help="Full legacy status and all detailed debug categories")
    p.add_argument("--log-json", action="store_true", help="Record detailed autonomous telemetry to DEBUG['log_path']")
    p.add_argument("--profile", help="Use a named lighting profile for this run only")
    p.add_argument('--disable-hats', action='store_true',
                   help='Disable both cameras\' hat detection for this run, in any mode')
    p.add_argument('--vision-scale', type=float, choices=(.5,.75,1.), default=None,
                   help='Runtime ball/hat resolution scale; full-size goal markers retained')
    p.add_argument('--perf-ball', action='store_true',
                   help='With vision-perf, benchmark BALL processing without goal/gray detection')
    p.add_argument('--score-method', choices=('kick','push','auto'), default=None,
                   help='Game/penalty scoring method; push/auto permit deliberate ball contact; verify kicker parked')
    return p.parse_args(argv)


def validate_arming(args):
    from config_validation import validate_config, validate_relative_shot_ready

    if getattr(args, 'front_only', False) and args.mode not in ('vision', 'vision-perf', 'center', 'ball', 'game', 'penalty', 'map'):
        LOG.warning('Ignoring --front-only in %s mode', args.mode)
        args.front_only = False
    if getattr(args, 'perf_ball', False) and args.mode != 'vision-perf':
        LOG.warning('Ignoring --perf-ball in %s mode', args.mode)
        args.perf_ball = False
    if getattr(args, 'kick_repeat', False) and args.mode != 'kick':
        LOG.warning('Ignoring --kick-repeat in %s mode', args.mode)
        args.kick_repeat = False
    if args.arm_kicker and args.mode not in ('game', 'penalty', 'kick'):
        LOG.warning('%s mode does not use the kicker; leaving it unarmed', args.mode)
        args.arm_kicker = False
    if args.arm_drive and args.mode not in ('center', 'ball', 'game', 'penalty', 'wheel', 'drive-test'):
        LOG.warning('%s mode does not use the drive; leaving it unarmed', args.mode)
        args.arm_drive = False
    method = getattr(args, 'score_method', None)
    if method is not None and args.mode not in ('game','penalty'):
        LOG.warning('Ignoring --score-method in %s mode', args.mode)
        args.score_method = method = None
    if args.arm_kicker and (args.mode == 'penalty' or
            (args.mode == 'game' and (method or C.WORLD_NAV.get('score_method','kick')) == 'push')):
        LOG.warning('Push-only scoring does not use the kicker; leaving it unarmed')
        args.arm_kicker = False
    if args.mode == 'game' and args.arm_kicker and not args.arm_drive:
        LOG.warning('Autonomous drive is unarmed; leaving autonomous kicker unarmed too')
        args.arm_kicker = False
    if getattr(args, 'kicker_preloaded', False) and not args.arm_kicker:
        LOG.warning('Ignoring --kicker-preloaded because the kicker is unarmed')
        args.kicker_preloaded = False
    args.disable_hats = bool(getattr(args, 'disable_hats', False) or
                             not C.VISION.get('hats_enabled', True))
    if not math.isfinite(args.seconds) or args.seconds < 0:
        raise ValueError("--seconds must be finite and nonnegative")
    if args.arm_drive and not C.ENABLE_DRIVE:
        raise RuntimeError("Drive interlock: set ENABLE_DRIVE=True in config.py after testing")
    if args.arm_kicker and not C.ENABLE_KICKER:
        raise RuntimeError("Kicker interlock: set ENABLE_KICKER=True in config.py after testing")
    if args.mode in ("wheel", "drive-test") and not args.arm_drive:
        raise RuntimeError("Drive tests need --arm-drive AND config.ENABLE_DRIVE=True")
    if args.mode == "kick" and (not args.arm_kicker or not args.confirm_kick):
        raise RuntimeError("Kicker test needs --arm-kicker --confirm-kick and config.ENABLE_KICKER=True")
    if args.mode in ("wheel", "drive-test"):
        if not (math.isfinite(args.throttle) and math.isfinite(args.duration) and args.duration > 0):
            raise ValueError('Drive diagnostic throttle and duration must be finite; duration must be positive')
        cap = min(C.DRIVE['max_test_throttle'], C.DRIVE.get('max_wheel_throttle', 1.0))
        if abs(args.throttle) > cap:
            LOG.warning('Diagnostic throttle %.3f exceeds the %.3f cap; using the cap', args.throttle, cap)
            args.throttle = math.copysign(cap, args.throttle)
        if args.duration > 2:
            LOG.warning('Diagnostic duration %.2fs exceeds the 2s wheel-test limit; using 2s', args.duration)
            args.duration = 2.0
    # Call the validator directly so an existing operator config.py can stay
    # in place. Validate the active mode once, then report optional readiness.
    active_config = dict(vars(C), VISION=dict(C.VISION, hats_enabled=not args.disable_hats))
    validate_config(active_config, game=args.mode in ('game', 'penalty'),
                    mode=args.mode, kicker=args.arm_kicker)
    if args.mode == 'game' and args.arm_kicker:
        validate_relative_shot_ready(vars(C), check_config=False)


def kick_phase_safe(phase, pre_release_shot_safe, post_release_inputs_safe):
    """Don't mistake the expected ball departure for a kicker hardware fault.

    Before physical release, require the full shot alignment/clearance guard.
    After release and during reload, keep checking run enable and sensor
    freshness, but do not require the departed ball still in front.
    """
    return (post_release_inputs_safe if phase == 'RELEASE' or phase.startswith('RELOAD_')
            else (pre_release_shot_safe and post_release_inputs_safe))


def setup_logger(debug=False):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    LOG.setLevel(logging.DEBUG if debug else logging.INFO)


def motion_text(motion):
    return f"F={motion.forward:+.2f} S={motion.strafe:+.2f} Y={motion.yaw:+.2f}"


def ball_text(obs):
    if getattr(obs, "camera_disabled", False):
        return "OFF"
    b = obs.ball
    if b is None:
        return "missing"
    return (f"x={b.x:+.2f} r={b.radius_px:.0f}px conf={b.confidence:.2f}"
            + (" partial" if b.partial else "")
            + (" close" if b.close_visible else ""))


def ir_text(snapshot):
    if snapshot is None:
        return "n/a"
    short = {'ir_front_left': 'FL', 'ir_front_right': 'FR',
             'ir_rear_left': 'RL', 'ir_rear_right': 'RR'}
    return ','.join(short.get(pin, pin) for pin, active in snapshot.boundaries.items()
                    if active) or 'clear'


def tof_text(snapshot):
    if snapshot is None:
        return "n/a"
    status = getattr(snapshot, 'tof_status', 'unknown')
    text = f"{snapshot.tof_cm:.1f}cm" if snapshot.tof_cm is not None else 'unknown'
    if status != 'valid' or snapshot.tof_cm is None:
        text += f" ({status})"
    latest = snapshot.tof_latest_cm
    raw = getattr(snapshot, 'tof_raw_cm', None)
    # Display conflicting samples on demand, not three readings every time.
    if latest is not None and snapshot.tof_cm is not None and abs(latest-snapshot.tof_cm) >= 5:
        text += f" latest={latest:.1f}cm"
    if raw is not None and (status != 'valid' or (latest is not None and abs(raw-latest) >= 5)):
        text += f" raw={raw:.1f}cm"
    return text


def goal_text(obs, snapshot):
    if getattr(obs, "camera_disabled", False):
        return "OFF"
    if snapshot is None:
        return ','.join('-'.join(g.order) + f" x={g.x:+.2f}" for g in obs.goals) or 'missing'
    goal = obs.goal_for(C.TEAMS[snapshot.team]['attack_goal_order'])
    if goal is None:
        return 'missing'
    return f"x={goal.x:+.2f}" + (f" delta={obs.ball.x-goal.x:+.2f}" if obs.ball else '')


def navigation_drive_limits(planned, use_world, auto_cfg, world_cfg):
    """Carry the current controller's speed ceilings through motor mixing."""
    state = planned.state
    cfg = world_cfg if use_world else auto_cfg
    if state.startswith('RECOVERY_'):
        speed = cfg['edge_recovery_speed']
        if state == 'RECOVERY_CENTER':
            return Motion(yaw=cfg.get('edge_relocate_yaw', cfg.get('max_final_yaw', .50)))
        if state in ('RECOVERY_APPROACH', 'RECOVERY_PUSH'):
            return Motion(forward=cfg.get('push_forward', cfg.get('approach_limit', speed)))
        if use_world and state == 'RECOVERY_ESCAPE':
            # Keep the slower selected escape command from being boosted
            # by a preferred wheel minimum. Ball advances use their own cap.
            return Motion(forward=min(speed, abs(planned.motion.forward)),
                          strafe=min(speed, abs(planned.motion.strafe)))
        return Motion(forward=speed, strafe=speed)
    if not use_world:
        forward = (cfg['ball_recovery_speed'] if planned.motion.forward < 0
                   else cfg['approach_limit'])
        yaw = (cfg['search_yaw'] if state == 'SEARCH' else
               cfg['rear_turn_yaw'] if state == 'TURN_FROM_REAR' else cfg['yaw_limit'])
        return Motion(forward, cfg['strafe_limit'], yaw)
    if state == 'ROUTE_BEHIND_BALL':
        return Motion(cfg['max_path_forward'], cfg['max_path_strafe'], cfg['max_path_yaw'])
    if state == 'BALL_CLEARANCE':
        return Motion(cfg['max_clearance_speed'], cfg['max_clearance_speed'])
    if state in ('REL_ORBIT_STRAFE', 'REL_ORBIT_CENTER', 'REL_ORBIT_UNSTICK'):
        yaw = cfg['relative_orbit_yaw']
        if state == 'REL_ORBIT_CENTER':
            yaw = min(yaw, abs(planned.motion.yaw))
        return Motion(strafe=cfg['relative_orbit_strafe'], yaw=yaw)
    if state == 'REL_ORBIT_BACKOFF':
        return Motion(forward=cfg['relative_orbit_backoff_forward'])
    if state in ('REL_ORBIT_APPROACH', 'REL_ORBIT_VISUAL_APPROACH'):
        limit = cfg['relative_orbit_approach_forward']
        if state == 'REL_ORBIT_APPROACH':
            limit = min(limit, abs(planned.motion.forward))
        return Motion(forward=limit)
    if state in COMMITTED_STATES:
        return Motion(forward=max(0., planned.motion.forward))
    if state in ('APPROACH', 'POSITION', 'VISUAL_APPROACH'):
        return Motion(abs(planned.motion.forward), abs(planned.motion.strafe), abs(planned.motion.yaw))
    if state in ('CONTACT_SEAT', 'PUSH_CONTACT'):
        return Motion(forward=cfg['contact_forward'])
    if state in ('PUSH_APPROACH', 'PUSH_BALL', 'PUSH_CONTACT_DROPOUT'):
        return Motion(forward=cfg['push_forward'])
    if state in ('REL_SEARCH', 'REL_TURN_FROM_REAR', 'REL_SCAN_GOAL', 'SEARCH_BALL'):
        return Motion(yaw=cfg['search_yaw'])
    if state in ('REL_ALIGN', 'FINAL_ALIGN'):
        # Preserve explicit precision/crawl requests through the mixer, even
        # when a higher preferred wheel floor would otherwise boost them.
        pulse = planned.reason.startswith('Final aim:')
        return Motion(min(cfg['max_final_forward'], abs(planned.motion.forward)),
                      min(cfg['max_final_strafe'], abs(planned.motion.strafe)) if pulse else cfg['max_final_strafe'],
                      min(cfg['max_final_yaw'], abs(planned.motion.yaw)) if pulse else cfg['max_final_yaw'])
    return Motion(cfg['max_final_forward'], cfg['max_final_strafe'], cfg['max_final_yaw'])


def navigation_forward_deadline(planned, navigator, use_world, auto_cfg, world_cfg, world=None, *, now=None):
    """Brake before known maneuver deadlines; never extend their permission."""
    if not planned.motion.forward:
        return None
    state = planned.state
    if use_world and state in COMMITTED_STATES:
        return navigator.committed_push.deadline(time.monotonic() if now is None else now)
    if use_world and state in ('PUSH_APPROACH', 'PUSH_BALL', 'PUSH_CONTACT', 'PUSH_CONTACT_DROPOUT'):
        started = navigator._push_started
        return None if started is None else started+world_cfg.get('push_max_s', 4.)
    if use_world and state == 'REL_ORBIT_BACKOFF':
        return navigator.orbit_backoff_deadline()
    if not use_world and state == 'BALL_BACKOFF':
        started = navigator._close_backoff_started
        return None if started is None else started+auto_cfg.get('ball_recovery_s', .60)
    if use_world and state == 'CONTACT_SEAT' and world is not None:
        started = world.ball_contact._seat_start
        return None if started is None else started+contact_seat_timeout(world_cfg)
    edge = getattr(navigator, 'edge_ball', None)
    if edge is not None and state.startswith('RECOVERY_'):
        return edge.forward_deadline(time.monotonic() if now is None else now)
    return None


def applied_drive_motion(drive):
    """Nominal body output after wheel limits; never a measured velocity."""
    if not drive.armed or not any(drive.last_wheels.values()):
        return Motion()
    return Motion(**drive.diagnostics.get('effective_body', vars(Motion())))


def log_compact_status(planned, snapshot, f_obs, r_obs, actual_motion, drive,
                       armed_drive, armed_kicker, kicker, guard_reason, safety_reasons,
                       tracking, motion_progress, pose_status, score_method, hats_enabled):
    team = C.TEAMS[snapshot.team]['name']
    effective = applied_drive_motion(drive)
    drive_state = drive.diagnostics.get('status', 'unknown')
    lines = [f"{planned.state} | {team} | ToF: {tof_text(snapshot)} | IR: {ir_text(snapshot)}"
             f" | Enable: {'ON' if snapshot.run_enabled else 'OFF'} | Drive: {'armed' if armed_drive else 'unarmed'}",
             f"  Ball: F {ball_text(f_obs)}; R {ball_text(r_obs)} | Goal: {goal_text(f_obs, snapshot)}"
             f" | Hats: {len(f_obs.robots)}/{len(r_obs.robots)}" + ('' if hats_enabled else ' (disabled)'),
             f"  Requested: {motion_text(planned.motion)} | Effective: {motion_text(effective)}"
             f" | {drive_state}"]
    if drive_state == 'orbit_speed_conflict':
        lines.append('  Orbit throttle conflict: requested wheel mix cannot fit its minimum and ceiling')
    elif drive.diagnostics.get('fallback_axis'):
        lines.append(f"  Motor limits: {drive.diagnostics['fallback_axis']} only; combined request cannot fit")
    if actual_motion != planned.motion:
        lines.append(f"  Safety allowed: {motion_text(actual_motion)}")
    orbit = tracking.get('orbit', {})
    if orbit.get('active') or planned.state.startswith('REL_ORBIT'):
        elapsed = orbit.get('elapsed_s')
        elapsed_text = f"{elapsed:.1f}s" if elapsed is not None else '-'
        lines.append(f"  Orbit: {'right' if orbit.get('side', 1) > 0 else 'left'}"
                     f" step={orbit.get('completed_steps', 0)} elapsed={elapsed_text}"
                     f" aim={'yes' if orbit.get('final_aim') else 'no'}")
    edge = tracking.get('recovery', {})
    if edge.get('phase'):
        lines.append(f"  Recovery: {edge['phase']}")
    if pose_status != 'n/a':
        lines.append(f"  Localization: {pose_status}")
    if motion_progress.get('status') not in (None, 'disabled', 'idle'):
        lines.append(f"  Motion check: {motion_progress.get('status')}"
                     + (f" ({motion_progress.get('axis')})" if motion_progress.get('axis') else ''))
    if score_method is not None:
        lines.append(f"  Score ({score_method}): {guard_reason} | fire requested={planned.fire}"
                     f" | Kicker: {'armed' if armed_kicker else 'unarmed'} {kicker.state}"
                     f" rear={'pressed' if snapshot.return_limit else 'clear'}"
                     + (f" fault={kicker.fault}" if kicker.fault else ''))
    if safety_reasons:
        lines.append('  Safety: ' + '; '.join(safety_reasons))
    lines.append('  Reason: ' + planned.reason)
    LOG.info('\n'.join(lines))


def start_cameras(front_only=False):
    from cameras import CameraStream
    front = rear = None
    try:
        front = CameraStream("front", C.CAMERAS["front"])
        if not front_only:
            rear = CameraStream("rear", C.CAMERAS["rear"])
        streams = [stream for stream in (front, rear) if stream is not None]
        for stream in streams:
            stream.start()
        start = time.monotonic()
        while time.monotonic() - start < 5:
            if all(stream.latest()[1] is not None for stream in streams):
                return front, rear
            time.sleep(0.05)
        errors = {stream.name: stream.latest()[2] for stream in streams}
        raise RuntimeError(f"Required cameras must produce frames; check connections/indexes: {errors}")
    except BaseException:
        for stream in (front, rear):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    LOG.exception('Closing %s camera after startup failure', stream.name)
        raise


def camera_packet(stream):
    frame, stamp, error = stream.latest()
    if error:
        LOG.debug("Camera %s: %s", stream.name, error)
    return frame, stamp


def frame_age(stamp, now):
    return now - stamp if stamp is not None and stamp <= now else float("inf")


class RunInterlock:
    """Keep real faults latched; optionally run repeated enabled game rounds."""
    def __init__(self, *, continuous=False, force_penalty=False,
                 game_round_s=0., penalty_round_s=15.):
        self.team = None
        self.fault = None
        self.fault_details = {}
        self._ignored_team = None
        self.continuous = continuous
        self.force_penalty = force_penalty
        self.game_round_s = game_round_s
        self.penalty_round_s = penalty_round_s
        self.penalty_mode = None
        self._enabled = False
        self._ignored_selection = None
        self.selection_changed = False
        self.round_event = None
        self.round_number = 0
        self.round_started_at = None
        self.round_deadline = None
        self.round_finished = False

    def latch(self, cause):
        if self.fault is None:
            self.fault = cause
            LOG.error("%s: STOP LATCHED until restart", cause)

    def check_interval(self, elapsed, limit, *, stage=None, stages_ms=None):
        # A setup-period delay cannot leave powered movement running. The
        # control timing guard becomes strict again when enable is asserted.
        if self.continuous and (not self._enabled or self.round_finished):
            return
        if elapsed > limit:
            if self.fault is None:
                stages = dict(stages_ms or {})
                self.fault_details = {'elapsed_ms': round(elapsed*1000, 1),
                                      'limit_ms': round(limit*1000, 1),
                                      'checkpoint': stage,
                                      'slowest_stage': max(stages, key=stages.get, default=None),
                                      'stages_ms': stages}
            detail = f"; checkpoint={stage}" if stage else ''
            self.latch(f"Main control loop timed out ({elapsed:.3f}s > {limit:.3f}s){detail}")
            if self.fault_details and not getattr(self, '_timing_reported', False):
                LOG.error('LOOP TIMEOUT details=%s', self.fault_details)
                self._timing_reported = True

    def observe(self, sensor, now=None):
        self.round_event = None
        self.selection_changed = False
        if not sensor.healthy:
            self.latch(f"Sensor fault: {sensor.fault}")
            if self.team is not None:
                sensor.team = self.team
            if self.penalty_mode is not None:
                sensor.penalty_mode = self.penalty_mode
            return
        if self.continuous:
            now = sensor.timestamp if now is None else now
            selected = (sensor.team, self.force_penalty or bool(sensor.penalty_mode))
            if not sensor.run_enabled or self.team is None:
                # Only setup samples may change a known selection. The first
                # startup sample also supplies a selection if already enabled.
                self.selection_changed = selected != (self.team, self.penalty_mode)
                self.team, self.penalty_mode = selected
                self._ignored_selection = None
            elif selected != (self.team, self.penalty_mode):
                if selected != self._ignored_selection:
                    LOG.warning('Ignoring team/mode selector change while enabled; keeping %s %s',
                                self.team, 'PENALTY' if self.penalty_mode else 'GAME')
                    self._ignored_selection = selected
            else:
                self._ignored_selection = None
            sensor.team, sensor.penalty_mode = self.team, self.penalty_mode
            if not sensor.run_enabled:
                if self._enabled:
                    self.round_event = 'stopped'
                self._enabled = False
                self.round_started_at = self.round_deadline = None
                self.round_finished = False
            elif not self._enabled:
                self._enabled = True
                if self.fault is None:
                    self.round_event = 'started'
                    self.round_number += 1
                    self.round_started_at = now
                    duration = self.penalty_round_s if self.penalty_mode else self.game_round_s
                    self.round_deadline = now+duration if duration > 0 else None
                    self.round_finished = False
            return
        if self.team is None:
            # Before the first enable, the physical selector is free to change.
            if sensor.run_enabled:
                self.team = sensor.team
            return
        if not sensor.run_enabled:
            # Non-game diagnostics retain their original stop/restart policy.
            self.latch("Run-enable switched OFF")
            self.team = sensor.team
            self._ignored_team = None
            return
        if sensor.team != self.team:
            if self._ignored_team != sensor.team:
                LOG.warning("Ignoring team switch %s while enabled; keeping %s",
                            sensor.team, self.team)
                self._ignored_team = sensor.team
            # All downstream navigation, shot guards and displays use the lock.
            sensor.team = self.team
        else:
            self._ignored_team = None

    def check_round(self, now):
        """Return True once when an enabled round's time allowance expires."""
        if (self.continuous and self._enabled and not self.round_finished and
                self.round_deadline is not None and now >= self.round_deadline):
            self.round_finished = True
            LOG.info('ROUND %d ended: %s time limit; waiting for enable OFF then ON',
                     self.round_number, 'PENALTY' if self.penalty_mode else 'GAME')
            return True
        return False

    def round_status(self, now):
        return {'number': self.round_number,
                'mode': 'penalty' if self.penalty_mode else 'game',
                'enabled': self._enabled, 'finished': self.round_finished,
                'remaining_s': (round(max(0., self.round_deadline-now), 2)
                                if self.round_deadline is not None else None)}

    def hold_state(self, fallback):
        if self.fault:
            return 'FAULT'
        if self.continuous:
            if not self._enabled:
                return 'ROUND_SETUP'
            if self.round_finished:
                return 'ROUND_DONE'
        return fallback

    def hold_reason(self, sensor):
        if self.fault:
            return self.fault + " (latched until restart)"
        if not sensor.run_enabled:
            return ("Enable OFF: select team and GAME/PENALTY for the next round"
                    if self.continuous else "Waiting for run-enable switch")
        if self.continuous and self.round_finished:
            return 'Round time ended: switch enable OFF, then ON for another round'
        if sensor.reset_requested:
            return "Field-reset input held"
        return None


def warmup_control_pipeline(workers, visions, world, sensors, drive, args,
                            show, show_map, cv2, render_map, *, save_map=True):
    """Perform first-use camera/map/GUI work with all wheels stopped.

    No navigator step or kicker cycle runs here. A complete, timely warmup
    pass must finish with fresh inputs before the strict active loop starts.
    The active loop immediately reads those inputs again before any motion.
    """
    started = time.monotonic()
    timeout = float(getattr(C, 'VISION_RUNTIME', {}).get('startup_timeout_s', 8.0))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('startup_timeout_s must be finite and positive')
    if timeout <= C.DRIVE['loop_fault_s']:
        LOG.warning('Startup timeout %.2fs is shorter than the control-loop allowance; startup may time out', timeout)
    largest_stages = {}
    last_details = {}
    LOG.info('STARTUP: warming cameras, localization and selected displays; motors stopped')
    try:
        while time.monotonic()-started < timeout:
            drive.stop()
            timer = LoopTiming()
            results = {name: worker.latest() for name, worker in workers.items()}
            timer.mark('vision_results')
            snapshot = sensors.update()
            timer.mark('sensors')
            if not snapshot.healthy:
                raise RuntimeError('Startup sensor fault: '+str(snapshot.fault))
            now = time.monotonic()
            if world is not None:
                for name, result in sorted(results.items(), key=lambda item: item[1].stamp or 0.0):
                    if (result.observation is not None and not result.error and
                            fresh_timestamp(result.stamp, now, C.CAMERAS['max_frame_age_s'])):
                        world.update(name, result.observation, result.stamp)
                world.prune(time.monotonic())
            timer.mark('world_update')
            if show:
                for name, result in results.items():
                    if result.frame is not None and result.observation is not None and not result.error:
                        image = (visions[name].annotated(result.frame, result.observation, name.upper())
                                 if C.DEBUG['show_detections'] else result.frame)
                        cv2.imshow('Soccer '+name.upper(), image)
            timer.mark('camera_preview')
            if world is not None and (show_map or (save_map and args.save_map)):
                debug = {'mode': args.mode, 'state': 'STARTUP',
                         'reason': 'Warming displays with motors stopped',
                         'lighting_profile': active_profile_name(),
                         'front': results['front'].observation,
                         'rear': results['rear'].observation if 'rear' in results else Observation(camera_disabled=True),
                         'sensor': snapshot, 'drive_armed': False,
                         'applied': Motion(), 'requested': Motion()}
                rendered = render_map(world, now=time.monotonic(), team=snapshot.team,
                                      debug=debug if C.DEBUG.get('map_debug_panel', True) else None)
                timer.mark('map_render')
                if show_map:
                    cv2.imshow('Soccer field map', rendered)
                timer.mark('map_display')
                if save_map and args.save_map and not cv2.imwrite(args.save_map, rendered):
                    LOG.warning('Could not save map image to %s', args.save_map)
                timer.mark('map_save')
            if show or show_map:
                if cv2.waitKey(1)&0xff == ord('q'):
                    raise KeyboardInterrupt
            now = timer.mark('gui_events')
            for stage, elapsed_ms in timer.snapshot().items():
                largest_stages[stage] = max(largest_stages.get(stage, 0.), elapsed_ms)
            last_details = timer.snapshot()
            fresh = (all(result.observation is not None and result.frame is not None
                         and not result.error
                         and fresh_timestamp(result.stamp, now, C.CAMERAS['max_frame_age_s'])
                         for result in results.values())
                     and fresh_timestamp(snapshot.timestamp, now, C.TOF['max_sample_age_s']))
            # A slow first-use operation is permitted ONLY in this stopped
            # startup phase. Never carry a startup allowance into live control.
            if (fresh and timer.elapsed(now) <= C.DRIVE['loop_fault_s']
                    and now-started <= timeout):
                elapsed_ms = round((now-started)*1000., 1)
                LOG.info('STARTUP ready in %.1fms; maximum stage times=%s', elapsed_ms, largest_stages)
                return {'elapsed_ms': elapsed_ms, 'stages_ms': largest_stages}
            time.sleep(.02)
        raise RuntimeError('Startup did not obtain a timely cycle with fresh camera and sensor inputs '
                           f'within {timeout:.1f}s; motors remain stopped; stages_ms={last_details}')
    finally:
        drive.stop()


def sensor_diagnostic(args):
    from sensors import Sensors
    sensors = Sensors(C.GPIO, C.DIGITAL, C.TOF)
    start = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if args.seconds and now-start >= args.seconds:
                break
            s = sensors.update(now)
            print(f"run_enabled={int(s.run_enabled)} team={s.team} penalty={int(s.penalty_mode)} reset={s.reset_requested} IR={s.boundaries} "
                  f"unspool={C.KICKER['unspool_duration_s']:.2f}s(timed) "
                  f"back_limit(GPIO{C.GPIO['return_limit']})={int(s.return_limit)} "
                  f"ToF={s.tof_cm}cm latest={s.tof_latest_cm}cm raw={s.tof_raw_cm} status={s.tof_status} "
                  f"age={s.tof_age_s:.2f}s healthy={s.healthy} fault={s.fault}")
            time.sleep(0.20)
    finally:
        sensors.close()


def make_test_enable_check(inputs):
    """Fail closed. Diagnostic modes may bypass navigation, never run-enable."""
    def check():
        return bool(inputs.read(time.monotonic())[-1])
    deadline = time.monotonic() + 0.40
    while time.monotonic() < deadline:
        if check():
            return check
        time.sleep(0.02)
    raise RuntimeError("Run-enable switch is OFF or unreadable; test blocked")


def wheel_diagnostic(args):
    # Raised-chassis test; run-enable is STILL mandatory and polled every 20ms.
    from sensors import GPIOInputs
    inputs = GPIOInputs(C.GPIO, C.DIGITAL)
    drive = None
    try:
        permission = make_test_enable_check(inputs)
        drive = Drivetrain(C.MOTORS, C.DRIVE, C.MOTOR_HAT_I2C_ADDRESS, armed=True)
        LOG.warning("RAISED CHASSIS ONLY. Driving %s at %.2f for %.2f s",
                    args.wheel, args.throttle, args.duration)
        drive.test_one_wheel(args.wheel, args.throttle, args.duration,
                             permission_check=permission)
    finally:
        try:
            if drive: drive.close()
        finally:
            inputs.close()


def drive_diagnostic(args):
    # Raised-chassis direction test only; no bumper/boundary checking here.
    commands = {
        "forward": Motion(forward=1), "backward": Motion(forward=-1),
        "strafe-left": Motion(strafe=-1), "strafe-right": Motion(strafe=1),
        "yaw-left": Motion(yaw=-1), "yaw-right": Motion(yaw=1),
    }
    base = commands[args.axis]
    v = abs(args.throttle)
    request = Motion(v*base.forward, v*base.strafe, v*base.yaw)
    from sensors import GPIOInputs
    inputs = GPIOInputs(C.GPIO, C.DIGITAL)
    drive = None
    try:
        permission = make_test_enable_check(inputs)
        # A throttle diagnostic must not silently turn 0.30 into the normal
        # 0.50 running floor. Preserve trims and ceilings, but omit boosts.
        diagnostic_motors = {name: dict(settings, min_forward=0., min_reverse=0.)
                             for name, settings in C.MOTORS.items()}
        diagnostic_drive = dict(C.DRIVE, startup_boost_enabled=False, command_deadzone=0.,
                                translation_start_minimum=None, translation_running_minimum=None,
                                forward_start_minimum=None, forward_running_minimum=None,
                                strafe_start_minimum=None, strafe_running_minimum=None,
                                rotation_start_minimum=None, rotation_running_minimum=None)
        drive = Drivetrain(diagnostic_motors, diagnostic_drive, C.MOTOR_HAT_I2C_ADDRESS, armed=True)
        LOG.warning("RAISED CHASSIS ONLY. Direction %s, throttle=%.2f, duration=%.2fs",
                    args.axis, v, args.duration)
        if not permission():
            raise RuntimeError("Run-enable switch is OFF; direction test blocked")
        drive.command(request, immediate=True, wheel_limit=min(v, C.DRIVE["max_test_throttle"]),
                      body_limits=Motion(v, v, v))
        LOG.info("Wheel commands (PWM) %s", drive.last_wheels)
        deadline = time.monotonic() + args.duration
        while time.monotonic() < deadline:
            if not permission():
                raise RuntimeError("Run-enable switch turned OFF; direction test stopped")
            time.sleep(min(0.02, max(0., deadline - time.monotonic())))
    finally:
        try:
            if drive: drive.close()
        finally:
            inputs.close()


def manual_kicker_diagnostic(args):
    from sensors import Sensors
    from kicker import Kicker
    import select
    repeat = getattr(args, 'kick_repeat', False)
    reload_after_shot = True if repeat else C.KICKER.get('reload_after_shot', False)
    preloaded = getattr(args, 'kicker_preloaded', False)
    if repeat and not sys.stdin.isatty():
        raise RuntimeError('--kick-repeat requires an interactive terminal')
    # This stationary mechanism test needs enable and limit inputs, not ToF.
    # Game mode still requires the range sensor and its normal health checks.
    sensors = Sensors(C.GPIO, C.DIGITAL, C.TOF, use_tof=False)
    kicker = None
    start = time.monotonic()
    try:
        # Wait for stable physical enable with the servos unconstructed.
        # IR readings are deliberately not an interlock for this stationary test.
        deadline = start + max(.5, C.DIGITAL.get('run_enable_debounce_s', .080) + .1)
        while True:
            sensor = sensors.update()
            if not sensor.healthy:
                raise RuntimeError("Kicker test blocked: " + (sensor.fault or "sensor fault"))
            if sensor.run_enabled:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Kicker test blocked: run-enable did not become stably ON")
            time.sleep(.02)
        kicker = Kicker(C.KICKER, armed=True, reload_after_shot=reload_after_shot,
                        preloaded_at_start=preloaded)
        # Read again after PWM construction before adopting the startup state.
        sensor = sensors.update()
        if not kicker.observe_startup(sensor, time.monotonic()):
            raise RuntimeError(kicker.fault or sensor.fault or "Kicker startup not enabled")
        last_kicker_status = None
        cycle_deadline = None
        session_start = time.monotonic()

        def fire_once():
            nonlocal cycle_deadline
            # Use a current input snapshot, not the one before operator input.
            current = sensors.update()
            now = time.monotonic()
            if not current.healthy or not current.run_enabled:
                LOG.warning('Fire ignored: enable OFF or sensor fault')
                if not current.healthy:
                    raise RuntimeError(current.fault or 'Sensor fault')
                return False
            was_ready = kicker.state == 'READY'
            if not kicker.start_cycle(current, now):
                if kicker.fault:
                    raise RuntimeError(kicker.fault)
                LOG.warning('Fire ignored: kicker not ready (%s)', kicker.state)
                return False
            cfg = C.KICKER
            prep = (cfg['unspool_duration_s'] + cfg['linkage_move_s'] +
                    cfg['rewind_timeout_s'] + cfg['finish_pause_s'])
            # Allow both preparation and reload when the first shot is not
            # preloaded. Each individual phase still has its own timeout.
            cycle_deadline = now + prep * (int(not was_ready) + int(reload_after_shot)) + cfg['linkage_move_s'] + 1.0
            LOG.info('Manual kick started (preloaded=%s, reload=%s)', was_ready, reload_after_shot)
            return True

        if repeat:
            LOG.info('KICKER repeat diagnostic: f + Enter fires one shot; q + Enter exits. No automatic firing.')
            LOG.info('KICKER initial state=%s; enable must be ON for a shot', kicker.state)
        elif not fire_once():
            raise RuntimeError('Kicker rejected start; inspect switch readings')
        while True:
            busy_at_poll = kicker.active
            sensor = sensors.update()
            now = time.monotonic()
            if not sensor.healthy:
                kicker.abort(sensor.fault or 'Sensor fault during kicker test', now)
            kicker.check_ready(sensor, now)
            if kicker.active:
                if cycle_deadline is not None and now >= cycle_deadline:
                    kicker.abort('Global kick cycle timeout', now)
                else:
                    kicker.tick(sensor, now, safe=sensor.healthy and sensor.run_enabled)
            status = (kicker.state, sensor.return_limit)
            if status != last_kicker_status:
                LOG.info('KICKER state=%s rear_limit=%s', kicker.state,
                         'pressed' if sensor.return_limit else 'clear')
                last_kicker_status = status
            if kicker.result is not None:
                result = kicker.consume_result()
                cycle_deadline = None
                LOG.info('Kicker result: %s, fault=%s', result, kicker.fault)
                if not result:
                    raise RuntimeError(kicker.fault or 'Kicker test failed')
                if not repeat:
                    break
                LOG.info('READY: enter f for the next shot, or q to exit')
            if getattr(args, 'seconds', 0) and now-session_start >= args.seconds:
                break
            if repeat and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip().lower() in ('q', 'quit', 'exit'):
                    break
                if line.strip().lower() in ('f', 'fire'):
                    if busy_at_poll or kicker.active:
                        LOG.info('Fire ignored during cycle; enter f again when READY')
                    else:
                        fire_once()
                else:
                    LOG.info('Enter f to fire or q to exit')
            time.sleep(.02)
    finally:
        try:
            if kicker:
                try:
                    if kicker.active:
                        kicker.abort('Test interrupted')
                finally:
                    kicker.close()
        finally:
            sensors.close()


def run_vision_or_auto(args):
    """Continuous cameras + sensor polling + fail-closed state-machine control."""
    from sensors import Sensors
    from kicker import Kicker
    from world_model import WorldModel
    from pursuit import PursuitNavigator
    from map_view import render_map
    import cv2

    show = args.show or C.DEBUG["show_cameras"]
    show_map = args.show_map or C.DEBUG.get("show_map",False)
    front_only = bool(getattr(args, 'front_only', False))
    active_cameras = ('front',) if front_only else ('front', 'rear')
    if front_only:
        LOG.warning('FRONT ONLY: rear camera OFF; no rear ball/goal/obstacle detection. Reverse with care.')
    auto = args.mode in ("center","ball","game","penalty")
    continuous_game = args.mode in ('game', 'penalty')
    use_world = args.mode in ("game","penalty","map")
    display_world = use_world or show_map or bool(args.save_map)
    needs_sensors = auto or use_world
    armed_drive = auto and args.arm_drive
    armed_kicker = args.mode in ("game","penalty") and args.arm_kicker
    hats_enabled = bool(C.VISION.get('hats_enabled', True) and
                        not getattr(args, 'disable_hats', False))
    sensor_hw = drive = kicker = front_stream = rear_stream = None
    front_flow = rear_flow = None
    telemetry_file = None
    workers = {}
    display = power = None
    runtime = getattr(C, 'VISION_RUNTIME', {})
    cv2.setNumThreads(max(1, int(runtime.get('cv_threads', 1))))
    # Non-threaded mode is the deterministic diagnostic/test path. Do not
    # spawn GUI processes in that path; keep its strict synchronous timing.
    async_display = bool(runtime.get('threaded', True) and runtime.get('display_process', True)
                         and (show or show_map or args.save_map))
    freshness = FreshVisionGate(runtime.get('fresh_resume_frames',3), runtime.get('fresh_resume_s',.15), active_cameras)
    age_limits = {'front': min(C.CAMERAS['max_frame_age_s'], C.AUTO['ball_max_frame_age_s'])
                           if args.mode in ('ball','center') else C.CAMERAS['max_frame_age_s'],
                  'rear': C.CAMERAS['max_frame_age_s']}
    last_frame_stamp = {"front":None,"rear":None}
    last_obs = {"front":Observation(),"rear":Observation(camera_disabled=front_only, diagnostics={"camera_disabled": front_only})}
    last_world_stamp = {"front":None,"rear":None}
    world = WorldModel(C.FIELD,C.LOCALIZATION,C.CAMERAS) if display_world else None
    obstacle_builder = HatObstacleContextBuilder(
        C.HAT_AVOIDANCE if hats_enabled else {'enabled': False}, C.CAMERAS, C.FIELD, C.TOF)
    auto_cfg = dict(C.AUTO)
    world_cfg = dict(C.WORLD_NAV)
    if front_only:
        world_cfg['rear_goal_scoring_enabled'] = False
    # Orbit uses the same camera lifetime as the live game safety layer.
    # Range remains independently limited by the ToF sample lifetime.
    world_cfg['relative_orbit_frame_max_age_s'] = min(
        C.CAMERAS['max_frame_age_s'], world_cfg.get('relative_orbit_frame_max_age_s', C.CAMERAS['max_frame_age_s']))
    world_cfg['relative_orbit_tof_max_age_s'] = min(
        C.TOF['max_sample_age_s'], world_cfg.get('relative_orbit_tof_max_age_s', C.TOF['max_sample_age_s']))
    if args.mode in ('game', 'penalty'):
        for key in ('robot_clearance_corridor_fraction', 'robot_exclusion_padding_fraction',
                    'avoid_stop_hat_area_fraction', 'hat_lateral_min_area_fraction', 'hat_release_s'):
            if key in world_cfg:
                auto_cfg[key] = world_cfg[key]
    if getattr(args,'score_method',None):
        world_cfg['score_method'] = args.score_method
    motion_model = None
    if args.mode == 'game':
        from motion_model import load_model
        motion_model = load_model(getattr(C, 'MOTION_MODEL', {}), C.DRIVE, C.MOTORS,
                                  C.CAMERAS['front'].get('nominal_horizontal_fov_deg'))
        LOG.info('Precision tuning: yaw %.2f strafe %.2f orbit turn %.2f near approach %.2f',
                 world_cfg['final_align_yaw_speed'], world_cfg['final_align_strafe_speed'],
                 world_cfg['relative_orbit_center_yaw'], world_cfg['near_approach_forward'])
    navigator = (PursuitNavigator(C.PID,world_cfg,C.PLANNER,world.field,C.TEAMS, motion_model=motion_model)
                 if args.mode in ('game','penalty') else
                 Navigator(C.PID,auto_cfg,C.TEAMS,args.mode) if auto else None)
    safety = SafetyFilter(dict(C.TOF, push_target_cm=world_cfg['shoot_tof_cm'],
        shoot_distance_tolerance_cm=world_cfg['shoot_distance_tolerance_cm'],
        **{key:world_cfg[key] for key in ('ball_image_tolerance','goal_image_tolerance','ball_goal_alignment_tolerance')}),
        auto_cfg,C.CAMERAS["max_frame_age_s"],mode=args.mode, rear_enabled=not front_only)
    adapter = AdaptiveMinimum(C.OPTICAL_FLOW)
    progress_cfg = getattr(C, 'MOTION_PROGRESS', {})
    movement = (MotionProgress(progress_cfg) if armed_drive and args.mode in ('game', 'penalty')
                and progress_cfg.get('enabled', False) else None)
    orbit_movement = OrbitMotionProgress(movement) if movement is not None else None
    motion_progress = {'status': 'disabled', 'stalled': False}
    if C.ENABLE_ADAPTIVE_MIN and armed_drive and hats_enabled:
        front_flow = OpticalMotion(C.OPTICAL_FLOW)
        rear_flow = OpticalMotion(C.OPTICAL_FLOW)
    start = time.monotonic()
    last_tick = None
    last_status = float("-inf")
    last_map_save = float("-inf")
    last_map_display = float("-inf")
    last_preview = float("-inf")
    last_perf = float("-inf")
    last_hat_status = float("-inf")
    debug_all = getattr(args, 'debug_all', False)
    debug_vision = debug_all or getattr(args, 'debug_vision', False)
    debug_drive = debug_all or getattr(args, 'debug_drive', False)
    debug_localization = debug_all or getattr(args, 'debug_localization', False)
    debug_perf = debug_all or getattr(args, 'debug_perf', False) or args.mode == 'vision-perf'
    debug_status = (args.debug or debug_all or debug_vision or debug_drive or
                    debug_localization or getattr(args, 'debug_perf', False))
    last_reported_safety = ()
    last_reported_hold = None
    last_kicker_status = None
    loop_ms = 0.0
    loop_hz = 0.0
    loop_stages_ms = {}
    loop_slowest_stage = None
    startup = {'elapsed_ms': 0., 'stages_ms': {}}
    performance = {}
    interlock = RunInterlock(continuous=continuous_game, force_penalty=args.mode == 'penalty',
                            game_round_s=world_cfg['game_round_s'],
                            penalty_round_s=world_cfg['penalty_round_s'])
    prev_reset = False
    last_nav = NavOutput()
    last_applied = Motion()
    last_safety = ()
    last_guard = 'not checked'
    last_nav_state = None
    last_nav_mode = None

    def reset_round_state(now):
        """Forget gameplay history; never reset physical kicker state."""
        nonlocal last_applied, last_nav, last_safety, last_guard, last_status
        nonlocal adapter, front_flow, rear_flow, motion_progress
        drive.stop(now=now, reason='round setup')
        world.reset()
        navigator.reset()
        safety.invalidate_visual_clear()
        last_world_stamp.update(front=None, rear=None)
        if orbit_movement is not None:
            orbit_movement.reset()
        elif movement is not None:
            movement.reset()
        adapter = AdaptiveMinimum(C.OPTICAL_FLOW)
        if front_flow is not None:
            front_flow, rear_flow = OpticalMotion(C.OPTICAL_FLOW), OpticalMotion(C.OPTICAL_FLOW)
        motion_progress = {'status': 'round reset', 'stalled': False}
        last_applied, last_nav = Motion(), NavOutput(state='ROUND_SETUP')
        last_safety, last_guard = (), 'New round: waiting for fresh observations'
        last_status = float('-inf')

    def stop_expired_round(now):
        """Enforce a round deadline without exiting the camera/control session."""
        nonlocal last_applied, last_nav
        expired = interlock.check_round(now)
        if continuous_game and interlock.round_finished:
            drive.stop(now=now, reason='round time ended')
            last_applied = Motion()
            if kicker.active:
                kicker.abort('Round time ended during kicker cycle', now)
            if expired:
                world.ball_contact.reset('Round time ended')
            last_nav = NavOutput(state='ROUND_DONE', reason='Round time ended; waiting for enable OFF')
            return True
        return False

    visions = {name: VisionProcessor.for_camera(name, hats_enabled=hats_enabled) for name in active_cameras}
    object_scale = getattr(args, 'vision_scale', None) or runtime.get('object_scale', .5)
    adaptive = bool(auto and runtime.get('adaptive_processing', True))
    metric_hats = bool(hats_enabled and C.HAT_AVOIDANCE.get('enabled',True) and C.HAT_AVOIDANCE.get('dimensions_verified',False))
    if (armed_kicker and not adaptive) or metric_hats:
        # Metric permissions were validated against native pixel measurements.
        # No clearance exemption based on downsampled width estimates.
        if object_scale != 1.:
            LOG.info('Armed kicker or verified metric hat avoidance: using native object resolution')
        object_scale = 1.
    policy = AdaptiveVisionPolicy(runtime, object_scale, armed_kicker=armed_kicker,
                                  metric_hats=metric_hats,
                                  front_fps=C.CAMERAS['front']['fps'], rear_fps=C.CAMERAS['rear']['fps'],
                                  max_age=C.CAMERAS['max_frame_age_s']) if adaptive else None
    if policy and armed_kicker:
        # Navigator and all final firing guards use the same requirement.
        world_cfg['require_native_shot'] = True
        navigator.cfg['require_native_shot'] = True
    LOG.info('VISION runtime adaptive=%s object_scale=%s rear background=%s Hz active=%s Hz',
             adaptive, object_scale, runtime.get('rear_max_vision_hz',10.), runtime.get('rear_active_vision_hz',20.))
    LOG.info('Control loop target %.1f Hz; shared translation start/run=%s/%s rotation=%s/%s',
             C.DRIVE['loop_hz'], C.DRIVE.get('translation_start_minimum'), C.DRIVE.get('translation_running_minimum'),
             C.DRIVE.get('rotation_start_minimum'), C.DRIVE.get('rotation_running_minimum'))
    LOG.info('Axis minimums: forward=%s/%s strafe=%s/%s (None inherits translation)',
             C.DRIVE.get('forward_start_minimum'), C.DRIVE.get('forward_running_minimum'),
             C.DRIVE.get('strafe_start_minimum'), C.DRIVE.get('strafe_running_minimum'))
    LOG.info('Config revision=%s; tuning=config.py hardware=robot_hardware.py',
             getattr(C, 'CONFIG_REVISION', 'original'))
    for vision in visions.values():
        # Keep offline/calibration callers full resolution. This setting only
        # changes the live runtime; lens and HSV files retain their meaning.
        vision.set_runtime_scale(object_scale)
        vision.hats_enabled = hats_enabled
        vision.retain_oversized_hats = args.mode not in ('ball', 'center', 'vision', 'vision-perf')
    if not hats_enabled:
        LOG.info('Hat detection OFF for both cameras')
    if auto:
        LOG.info('Close approach: ball %.1f cm, obstacle %.1f cm, estimated margin %.1f cm, cap %.2f; score=%s',
                 auto_cfg['ball_only_target_cm'], C.TOF['obstacle_stop_cm'], C.TOF['stop_margin_cm'],
                 C.TOF['ball_near_max_forward'], world_cfg.get('score_method') if use_world else 'diagnostic')
    if args.mode in ('game', 'penalty'):
        LOG.info('Continuous session: enable OFF selects team/%s; enable ON starts a fresh round',
                 'fixed PENALTY mode' if args.mode == 'penalty' else 'GAME or PENALTY')
        LOG.info('Game tuning: orbit %.1f..%.1f cm; strafe %.2f backoff %.2f approach %.2f; '
                 'camera %.2fs range %.2fs; motion verification=%s',
                 *navigator.orbit_limits(), world_cfg['relative_orbit_strafe'],
                 world_cfg['relative_orbit_backoff_forward'], world_cfg['relative_orbit_approach_forward'],
                 world_cfg['relative_orbit_frame_max_age_s'], world_cfg['relative_orbit_tof_max_age_s'],
                 movement is not None)
    try:
        if auto:
            # An armed MotorHAT may retain the previous process's setpoints.
            # Constructor writes zero before sensor/camera initialization waits.
            drive_cfg = dict(C.DRIVE)
            if args.mode in ('ball', 'center'):
                drive_cfg['pure_yaw_minimum'] = auto_cfg.get('ball_yaw_motor_minimum')
            drive = Drivetrain(C.MOTORS,drive_cfg,C.MOTOR_HAT_I2C_ADDRESS,armed=armed_drive)
        if C.DEBUG["log_to_file"] or getattr(args, "log_json", False):
            telemetry_file = open(C.DEBUG["log_path"],"a",buffering=1,encoding="utf-8")
        if needs_sensors:
            sensor_hw = Sensors(C.GPIO,C.DIGITAL,C.TOF)
        front_stream,rear_stream = start_cameras(front_only)
        for name, stream in (('front', front_stream), ('rear', rear_stream)):
            if stream is None:
                continue
            workers[name] = VisionWorker(name, stream, visions[name],
                include_landmarks=args.mode not in ('ball', 'center') and not getattr(args,'perf_ball',False),
                max_frame_age_s=C.CAMERAS['max_frame_age_s'],
                threaded=runtime.get('threaded', True),
                poll_s=runtime.get('worker_poll_s', .002),
                max_hz=runtime.get('rear_max_vision_hz', 10.) if name == 'rear' else None).start()
        if auto:
            kicker = Kicker(C.KICKER, armed=armed_kicker,
                            reload_after_shot=C.KICKER.get("reload_after_shot", False),
                            preloaded_at_start=getattr(args, 'kicker_preloaded', False))
            startup = warmup_control_pipeline(workers, visions, world, sensor_hw, drive,
                                               args, show and not async_display,
                                               show_map and not async_display, cv2, render_map, save_map=not async_display)
        if runtime.get('threaded', True):
            power = PowerMonitor(runtime.get('power_monitor_s',2.)).start()
        if async_display:
            display = DisplayWorker(show=show, show_map=show_map, save_path=args.save_map,
                                    show_detections=C.DEBUG['show_detections'],
                                    retain_oversized=visions['front'].retain_oversized_hats).start()
        # --seconds measures the requested run, after hardware and stopped
        # first-use warmup. Runtime timing never receives a startup grace period.
        start = time.monotonic()
        LOG.info("Mode=%s drive_armed=%s kicker_armed=%s map=%s front_calibrated=%s rear_calibrated=%s",
                 args.mode,armed_drive,armed_kicker,use_world,
                 world.cameras['front'].valid if world else None,
                 world.cameras['rear'].valid if world and not front_only else None)
        period = 1.0/C.DRIVE["loop_hz"]
        while True:
            tick_start = time.monotonic()
            if display is not None and display.should_stop():
                LOG.warning("Display stopped or requested quit; stopping robot")
                break
            if args.seconds and tick_start-start >= args.seconds:
                break
            if auto and last_tick is not None:
                interlock.check_interval(tick_start-last_tick, C.DRIVE["loop_fault_s"],
                                         stage='between_iterations', stages_ms=loop_stages_ms)
                if interlock.fault:
                    drive.stop()
                    if use_world:
                        world.ball_contact.reset('Main loop timing fault')
                    if kicker.active:
                        kicker.abort(interlock.fault, tick_start)
            if last_tick is not None and tick_start > last_tick:
                hz = 1.0/(tick_start-last_tick)
                loop_hz = hz if not loop_hz else .9*loop_hz+.1*hz
            last_tick=tick_start
            timer = LoopTiming(tick_start)
            def check_after_work(stage, now=None):
                """Stop as soon as a completed non-control operation overruns."""
                nonlocal last_applied, last_nav
                if not auto:
                    return
                now = time.monotonic() if now is None else now
                interlock.check_interval(now-tick_start, C.DRIVE['loop_fault_s'],
                                         stage=stage, stages_ms=timer.snapshot())
                stop_expired_round(now)
                if interlock.fault:
                    drive.stop()
                    last_applied = Motion()
                    if use_world:
                        world.ball_contact.reset('Post-output timing fault')
                    if kicker.active:
                        kicker.abort(interlock.fault, now)
                    last_nav = NavOutput(state=navigator.state, reason=interlock.hold_reason(snapshot))
            results = {name: worker.latest() for name, worker in workers.items()}
            timer.mark('vision_results')
            f_frame, f_stamp = results['front'].frame, results['front'].stamp
            r_frame, r_stamp = (results['rear'].frame, results['rear'].stamp) if 'rear' in results else (None, None)
            world_period = 1.0/max(.1, float(runtime.get('world_update_hz', 5.0)))
            for name, result in sorted(results.items(), key=lambda item: item[1].stamp or 0.0):
                # Empty/error results revoke observations immediately. Capture age
                # remains the source of freshness; never relabel an old result.
                last_obs[name] = result.observation or Observation()
                last_frame_stamp[name] = result.stamp if not result.error else None
                stamp = last_frame_stamp[name]
                previous = last_world_stamp[name]
                # Passive camera modes still feed a requested map. BALL/CENTER
                # omit landmark work and keep their active control loop light.
                if ((use_world or not auto) and world is not None and stamp is not None and
                        (not continuous_game or interlock.round_started_at is None or
                         stamp > interlock.round_started_at) and
                        frame_age(stamp, time.monotonic()) <= C.CAMERAS['max_frame_age_s'] and
                        (previous is None or stamp-previous >= world_period)):
                    world.update(name, last_obs[name], stamp)
                    last_world_stamp[name] = stamp
            timer.mark('world_update')
            f_obs,r_obs=last_obs['front'],last_obs['rear']
            snapshot=sensor_hw.update() if needs_sensors else None
            now=timer.mark('sensors')
            f_age=frame_age(last_frame_stamp["front"],now)
            r_age=frame_age(last_frame_stamp["rear"],now)
            if world is not None:
                world.prune(now)

            if needs_sensors and snapshot is not None:
                if auto:
                    kicker.check_ready(snapshot, now)
                    if kicker.state == "FAULT" and kicker.result is not None:
                        interlock.latch(f"Mechanism fault: {kicker.fault}")
                        drive.stop(now=now, reason="kicker fault")
                    # Apply both selector locks before any control consumer.
                    interlock.observe(snapshot, now)
                    if (armed_kicker and not kicker.startup_checked and snapshot.healthy
                            and snapshot.run_enabled and interlock.fault is None):
                        # Adoption never fires or spools. Confirm against fresh
                        # digital inputs before issuing even the latch command.
                        sensor_hw.refresh_inputs(snapshot)
                        now = time.monotonic()
                        if snapshot.healthy and snapshot.run_enabled:
                            kicker.observe_startup(snapshot, now)
                            if kicker.state == 'READY':
                                LOG.info('KICKER preloaded startup confirmed: READY')
                            elif kicker.fault:
                                interlock.latch(f'Mechanism fault: {kicker.fault}')
                                drive.stop(now=now, reason='kicker startup fault')
                        else:
                            interlock.observe(snapshot, now)
                            drive.stop(now=now, reason='kicker startup input stop')
                    if continuous_game:
                        if not snapshot.run_enabled:
                            # Stop before any further geometry or planning.
                            drive.stop(now=now, reason='enable OFF')
                            if kicker.active:
                                kicker.abort('Enable switched OFF during kicker cycle', now)
                        if interlock.round_event in ('stopped', 'started'):
                            reset_round_state(now)
                        if interlock.round_event == 'started':
                            freshness.restart(after=interlock.round_started_at)
                            safety.mode = 'penalty' if snapshot.penalty_mode else 'game'
                            duration = (world_cfg['penalty_round_s'] if snapshot.penalty_mode
                                        else world_cfg['game_round_s'])
                            LOG.info('ROUND %d START: %s, %s, limit=%s', interlock.round_number,
                                     C.TEAMS[snapshot.team]['name'], safety.mode.upper(),
                                     f'{duration:g}s' if duration else 'until enable OFF')
                        elif interlock.round_event == 'stopped':
                            LOG.info('ROUND %d stopped: enable OFF; ready for setup', interlock.round_number)
                        if interlock.selection_changed and not snapshot.run_enabled:
                            LOG.info('SETUP: %s, %s selected', C.TEAMS[snapshot.team]['name'],
                                     'PENALTY' if snapshot.penalty_mode else 'GAME')
                        stop_expired_round(now)
                if snapshot.reset_requested and not prev_reset:
                    if world is not None:
                        world.reset()
                    if navigator is not None:
                        navigator.reset() if hasattr(navigator,'reset') else None
                    LOG.warning("Field-reset input pressed: map and navigation reset")
                prev_reset=snapshot.reset_requested
            timer.mark('input_checks')
            def update_vision_policy(state):
                if policy is None:
                    return
                front_goal = args.mode in ('ball', 'center')  # these modes do not need a goal
                if not front_goal and snapshot is not None and snapshot.team in C.TEAMS:
                    order = tuple(C.TEAMS[snapshot.team]['attack_goal_order'])
                    front_goal = any(tuple(g.order) == order and not g.localization_only for g in f_obs.goals)
                decision = policy.choose(state, f_obs, r_obs, time.monotonic(), motion=last_applied,
                    near_range=clearance(snapshot) if snapshot is not None else None,
                    kicker_active=bool(kicker and kicker.active),
                    penalty=bool(snapshot and snapshot.penalty_mode), front_goal=front_goal)
                for name, (hz, scale) in decision.items():
                    if name in workers:
                        workers[name].set_policy(max_hz=hz, object_scale=scale)
            update_vision_policy(last_nav.state if auto else '')
            obstacle_context = obstacle_builder.build(
                f_obs, r_obs, snapshot, time.monotonic(), world=world)
            # Keep raw worker observations for display and every public call.
            # The context restores raw hats whenever its evidence expires.
            obstacle_context.views(time.monotonic())
            now = timer.mark('hat_context')

            def check_vision(at):
                was_blocked = freshness.blocked
                ok = freshness.check(last_frame_stamp, at, age_limits)
                if not ok and not was_blocked:
                    safety.invalidate_visual_clear()
                    navigator.invalidate_visual_evidence()
                if auto and use_world:
                    # Accumulate the orbit recovery evidence while the global
                    # gate is stopped, so the two recovery intervals overlap.
                    # This updates evidence only; it does not request movement.
                    navigator.orbit_inputs_fresh(f_obs, r_obs, snapshot, at)
                return ok

            def refresh_control_inputs():
                """Re-poll GPIO at output without waiting for another ToF read."""
                sensor_hw.refresh_inputs(snapshot)
                at = time.monotonic()
                interlock.check_interval(at-tick_start, C.DRIVE['loop_fault_s'],
                                         stage='output_inputs', stages_ms=timer.snapshot())
                stop_expired_round(at)
                if not snapshot.healthy or not snapshot.run_enabled:
                    # Consume a seen OFF transition now, even if ON returns
                    # before the next outer-loop poll. Selection stays locked
                    # until that full poll; this plan can only be cancelled.
                    was_enabled = interlock._enabled
                    interlock.observe(snapshot, at)
                    drive.stop(now=at, reason='output input stop')
                    if kicker.active:
                        kicker.abort(snapshot.fault or 'Enable switched OFF during kicker cycle', at)
                    if continuous_game and was_enabled and snapshot.healthy and not snapshot.run_enabled:
                        reset_round_state(at)
                        LOG.info('ROUND %d stopped: enable OFF; ready for setup', interlock.round_number)
                return interlock.hold_reason(snapshot) is None

            if auto:
                interlock.check_interval(time.monotonic()-tick_start, C.DRIVE["loop_fault_s"],
                                         stage='before_planning', stages_ms=timer.snapshot())
                stop_expired_round(time.monotonic())
                vision_ok = check_vision(time.monotonic())
                hold = interlock.hold_reason(snapshot) or (None if vision_ok else freshness.reason)
                if use_world and armed_kicker and not snapshot.penalty_mode and world_cfg['score_method'] != 'push':
                    contact_front, contact_rear = obstacle_context.views_for(f_obs, r_obs, now)
                    world.update_ball_contact(contact_front, contact_rear, snapshot, now,
                                              world_cfg, C.TEAMS, permitted=not bool(hold) and (kicker.active or (f_obs.ball is not None and abs(f_obs.ball.x) <= .35 and
                                               (clearance(snapshot) is None or clearance(snapshot) <= 35.))) and
                                              (not world_cfg.get('require_native_shot', False) or snapshot.penalty_mode or
                                               all(o.diagnostics.get('native_objects', False) for o in required_views(f_obs, r_obs).values())))
                if not hold:
                    if use_world:
                        planned=navigator.step(world,f_obs,r_obs,snapshot,now,allow_shot=armed_kicker,
                                               obstacle_context=obstacle_context)
                    else:
                        planned=navigator.step(f_obs,r_obs,snapshot,now,
                                               obstacle_context=obstacle_context)
                else:
                    planned=NavOutput(state=interlock.hold_state(navigator.state if vision_ok else "WAIT_FRAME"),reason=hold)
                # Planning and I2C still share this thread. Recheck elapsed time
                # and the capture timestamps actually consumed before output.
                now = timer.mark('planning')
                interlock.check_interval(now-tick_start, C.DRIVE["loop_fault_s"],
                                         stage='after_planning', stages_ms=timer.snapshot())
                stop_expired_round(now)
                vision_ok = check_vision(now)
                hold = interlock.hold_reason(snapshot) or (None if vision_ok else freshness.reason)
                permitted = hold is None
                if hold:
                    planned = NavOutput(state=interlock.hold_state(navigator.state if vision_ok else "WAIT_FRAME"),reason=hold)
                if args.seconds and now-start >= args.seconds:
                    break
                f_age = frame_age(last_frame_stamp["front"],now)
                r_age = frame_age(last_frame_stamp["rear"],now)
                snapshot.expire_range(now, C.TOF["max_sample_age_s"])
                # A dropout may continue real previous PWM only. A planned
                # push that was blocked by a boundary, reversal wait or wheel
                # limit is not a physical contact-motion authorization.
                previous_push_power = (last_nav.state in ('PUSH_BALL','PUSH_CONTACT_DROPOUT') and
                                       last_applied.forward > 0 and any(drive.last_wheels.values()))
                last_nav=planned
                update_vision_policy(planned.state)
                if (planned.state!=last_nav_state or getattr(navigator,'nav_mode',None)!=last_nav_mode):
                    LOG.info('Navigation transition: %s -> %s; mode=%s; %s',
                             last_nav_state,planned.state,getattr(navigator,'nav_mode','BALL'),planned.reason)
                    last_nav_state=planned.state
                    last_nav_mode=getattr(navigator,'nav_mode',None)
                def filter_motion(motion):
                    approach_target = None
                    push_order = None
                    hat_approach = False
                    if motion.forward > 0 and not motion.strafe and not motion.yaw:
                        if args.mode == 'ball' and planned.state == 'APPROACH_BALL':
                            approach_target = auto_cfg['ball_only_target_cm']
                            hat_approach = True
                        elif use_world and planned.state in ('REL_ALIGN','FINAL_ALIGN','PUSH_APPROACH'):
                            approach_target = world_cfg['shoot_tof_cm']
                            hat_approach = planned.state in ('REL_ALIGN', 'FINAL_ALIGN')
                        elif use_world and planned.state in ('REL_ORBIT_VISUAL_APPROACH', 'VISUAL_APPROACH'):
                            approach_target = world_cfg['shoot_tof_cm']
                        elif use_world and planned.state in ('PUSH_BALL','PUSH_CONTACT_DROPOUT','PUSH_CONTACT'):
                            push_order = C.TEAMS[snapshot.team]['attack_goal_order']
                    inputs_ok = refresh_control_inputs()
                    checked_at = time.monotonic()
                    interlock.check_round(checked_at)
                    if continuous_game and interlock.round_finished:
                        return SafetyResult(Motion(), ('Round time ended',), True)
                    if not inputs_ok:
                        return SafetyResult(Motion(), (interlock.hold_reason(snapshot) or 'Output input stop',), True)
                    snapshot.expire_range(checked_at, C.TOF['max_sample_age_s'])
                    if use_world and snapshot.penalty_mode and (any(snapshot.boundaries.values()) or
                            motion.forward < 0 or motion.strafe or motion.yaw):
                        navigator._penalty_finished = True
                        return SafetyResult(Motion(), ('PK: boundary or non-forward motion blocked',), True)
                    if not check_vision(checked_at):
                        if (use_world and snapshot.penalty_mode and
                                navigator._penalty_contact_started):
                            navigator._penalty_finished = True
                        # Continue evaluating hazards while stopped, without
                        # distance-based exemptions or push authorizations.
                        # Newly seen hats during reacquisition must not be lost.
                        fa = frame_age(last_frame_stamp['front'], checked_at)
                        ra = frame_age(last_frame_stamp['rear'], checked_at)
                        blocked = safety.apply(Motion(), snapshot, f_obs, r_obs, fa, ra, now=checked_at)
                        if fa > age_limits['front'] or (not front_only and ra > age_limits['rear']):
                            safety.invalidate_visual_clear()
                        return SafetyResult(Motion(), (freshness.reason,) + blocked.reasons, True)
                    shot_order = None
                    shot_range_verified = False
                    shot_entry_cutoff = None
                    scoring_states = ('REL_ALIGN', 'FINAL_ALIGN', 'PUSH_APPROACH',
                                      'PUSH_BALL', 'PUSH_CONTACT_DROPOUT', 'CONTACT_SEAT', 'PUSH_CONTACT')
                    current_aim = (world.scoring_aim(snapshot.team, f_obs, r_obs,
                                   snapshot, checked_at, world_cfg, C.TEAMS)
                                   if use_world and planned.state in scoring_states else None)
                    if (current_aim is not None and motion != Motion() and
                            not getattr(current_aim, 'navigation_allowed', True)):
                        return SafetyResult(Motion(),
                            ('Scoring: remembered goal permits a stationary hold only',), False)
                    if (use_world and planned.state in ('REL_ALIGN', 'FINAL_ALIGN', 'PUSH_APPROACH') and
                            motion.forward > 0 and not motion.strafe and not motion.yaw):
                        shot_order = C.TEAMS[snapshot.team]['attack_goal_order']
                        shot_range_verified = world.scoring_range_verified(
                            f_obs, current_aim, snapshot, checked_at, world_cfg)
                        if world_cfg.get('contact_mode', 'auto') == 'blind':
                            shot_entry_cutoff = contact_entry_limit(world_cfg)
                    contact_evidence = (world.ball_contact_evidence(f_obs, r_obs, snapshot,
                                        checked_at, world_cfg, aim=current_aim)
                                        if use_world and planned.state in ('CONTACT_SEAT', 'PUSH_CONTACT') else None)
                    if (use_world and planned.state in ('CONTACT_SEAT', 'PUSH_CONTACT') and
                            contact_evidence is None):
                        if snapshot.penalty_mode and navigator._penalty_contact_started:
                            navigator._penalty_finished = True
                        return SafetyResult(Motion(), ('Ball contact evidence expired before output',), False)
                    result = safety.apply(motion,snapshot,f_obs,r_obs,
                                        frame_age(last_frame_stamp['front'], checked_at),
                                        frame_age(last_frame_stamp['rear'], checked_at),
                                        ball_target_cm=approach_target,push_goal_order=push_order,
                                        push_dropout=(planned.state=='PUSH_CONTACT_DROPOUT' and previous_push_power),
                                        now=checked_at, obstacle_context=obstacle_context,
                                        hat_approach=hat_approach,
                                        recovery=(navigator.edge_ball if planned.state == 'RECOVERY_PUSH' else None),
                                        visual_approach=(approach_target is not None),
                                        shot_approach_goal_order=shot_order,
                                        shot_range_verified=shot_range_verified,
                                        shot_approach_cutoff_cm=shot_entry_cutoff,
                                        scoring_aim=current_aim,
                                        contact_evidence=contact_evidence,
                                        committed_push=(navigator.committed_push if use_world and
                                                        planned.state in COMMITTED_STATES else None))
                    if (use_world and planned.state in scoring_states and
                            motion != Motion() and current_aim is None and
                            not (planned.state == 'FINAL_ALIGN' and
                                 getattr(navigator, 'scoring_source', 'none') == 'none' and
                                 not motion.forward and not motion.strafe)):
                        # A mapped final-stage yaw planned without a reference
                        # is an intentional reacquisition scan. An aim that
                        # expired after planning must still stop its correction.
                        return SafetyResult(Motion(), result.reasons +
                            ('Scoring: fresh aiming evidence unavailable at output',), False)
                    edge_front, edge_rear = f_obs, r_obs
                    if use_world and planned.state.startswith('RECOVERY_') and obstacle_context is not None:
                        edge_front, edge_rear = obstacle_context.views_for(f_obs, r_obs, checked_at)
                    if (planned.state.startswith('RECOVERY_') and
                            not navigator.edge_ball.motion_allowed(planned.state, motion, edge_front, edge_rear,
                                                                   snapshot, checked_at)):
                        return SafetyResult(Motion(), result.reasons + ('RECOVERY: evidence, direction or deadline changed',), True)
                    if (use_world and planned.state in ('REL_ALIGN', 'FINAL_ALIGN') and
                            not navigator.final_alignment_motion_allowed(
                                planned.state, motion, f_obs, r_obs, checked_at)):
                        return SafetyResult(Motion(), result.reasons +
                            ('Final alignment: pulse ended or fresh observation required',), False)
                    if (use_world and planned.state.startswith('REL_ORBIT_') and
                            not navigator.orbit_motion_allowed(planned.state, motion, f_obs, r_obs,
                                                               snapshot, checked_at)):
                        return SafetyResult(Motion(), result.reasons + ('ORBIT: evidence or motion changed',), True)
                    return result

                allowed=filter_motion(planned.motion)
                timer.mark('safety')
                last_safety=allowed.reasons
                raw_safe=(permitted and not allowed.hard_stop and
                          not any(snapshot.boundaries.values()) and
                          f_age<=C.CAMERAS['max_frame_age_s'] and
                          (front_only or r_age <= C.CAMERAS['max_frame_age_s']) and
                          (use_world or snapshot.tof_cm is not None))
                if use_world and armed_kicker and (planned.fire or (kicker.active and kicker.state != 'RELEASE' and not kicker.state.startswith('RELOAD_'))):
                    shot_safe,guard_reason=world.shot_clear(
                        snapshot.team,f_obs,r_obs,snapshot,now,world_cfg,C.TEAMS,
                        require_pose=getattr(navigator,'nav_mode','MAPPED')=='MAPPED',
                        obstacle_context=obstacle_context)
                    safe_kick=raw_safe and shot_safe
                elif use_world:
                    safe_kick=False
                    guard_reason=planned.reason
                else:
                    safe_kick=raw_safe
                    guard_reason=('center-only (no shooting)' if args.mode == 'center'
                                  else 'ball-only (no shooting)')
                # The shot guard can include geometry work. Recheck timing
                # and input age before starting OR advancing a kicker phase.
                now = timer.mark('shot_guard')
                interlock.check_interval(now-tick_start, C.DRIVE['loop_fault_s'],
                                         stage='before_kicker', stages_ms=timer.snapshot())
                stop_expired_round(now)
                f_age = frame_age(last_frame_stamp['front'], now)
                r_age = frame_age(last_frame_stamp['rear'], now)
                snapshot.expire_range(now, C.TOF['max_sample_age_s'])
                permitted = (permitted and interlock.hold_reason(snapshot) is None and
                             check_vision(now))
                safe_kick = (safe_kick and permitted and (use_world or snapshot.tof_cm is not None)
                             and f_age <= C.CAMERAS['max_frame_age_s']
                             and (front_only or r_age <= C.CAMERAS['max_frame_age_s']))
                if use_world and safe_kick:
                    # Recheck both aim and measured/inferred ball evidence at
                    # actuation. Expiring range cannot bypass the shot guard.
                    safe_kick, guard_reason = world.shot_clear(
                        snapshot.team, f_obs, r_obs, snapshot, now, world_cfg, C.TEAMS,
                        require_pose=getattr(navigator, 'nav_mode', 'MAPPED') == 'MAPPED',
                        obstacle_context=obstacle_context)
                if use_world and safe_kick:
                    # A field-rejection allowance may expire during the shot
                    # guard. Restore its raw hat before authorizing a phase.
                    kick_front, _ = obstacle_context.views_for(f_obs, r_obs, now)
                    if robot_in_path(kick_front, world_cfg['shot_front_image_corridor_fraction'],
                                     world_cfg['shot_front_hat_padding_fraction']):
                        safe_kick = False
                        guard_reason = 'front hat in firing corridor at actuation check'
                if planned.fire:
                    if armed_kicker and safe_kick:
                        # Seating must finish before payout starts. Report the
                        # real stop rather than assuming the plan stopped it.
                        drive.stop()
                        # The stop writes can outlive range/vision permission.
                        # Obtain fast inputs and re-evaluate shot evidence at
                        # the actual servo-start boundary, after wheels stop.
                        inputs_ok = refresh_control_inputs()
                        now = time.monotonic()
                        interlock.check_interval(now-tick_start, C.DRIVE['loop_fault_s'],
                                                 stage='kicker_start', stages_ms=timer.snapshot())
                        stop_expired_round(now)
                        snapshot.expire_range(now, C.TOF['max_sample_age_s'])
                        f_age = frame_age(last_frame_stamp['front'], now)
                        r_age = frame_age(last_frame_stamp['rear'], now)
                        permitted = (permitted and inputs_ok and
                                     interlock.hold_reason(snapshot) is None and check_vision(now))
                        safe_kick = (permitted and snapshot.healthy and
                                     not any(snapshot.boundaries.values()) and
                                     f_age <= C.CAMERAS['max_frame_age_s'] and
                                     (front_only or r_age <= C.CAMERAS['max_frame_age_s']))
                        if not permitted:
                            guard_reason = interlock.hold_reason(snapshot) or freshness.reason or guard_reason
                        if use_world:
                            world.on_motion_applied(Motion(), now)
                            world.ball_contact.on_motion_applied(Motion(), now)
                            if safe_kick:
                                safe_kick, guard_reason = world.shot_clear(
                                    snapshot.team, f_obs, r_obs, snapshot, now, world_cfg, C.TEAMS,
                                    require_pose=getattr(navigator, 'nav_mode', 'MAPPED') == 'MAPPED',
                                    obstacle_context=obstacle_context)
                            if safe_kick:
                                kick_front, _ = obstacle_context.views_for(f_obs, r_obs, now)
                                if robot_in_path(kick_front, world_cfg['shot_front_image_corridor_fraction'],
                                                 world_cfg['shot_front_hat_padding_fraction']):
                                    safe_kick = False
                                    guard_reason = 'front hat in firing corridor after motor stop'
                        else:
                            safe_kick = safe_kick and snapshot.tof_cm is not None
                        navigator.on_motion_applied(planned.motion, Motion(), now=now)
                    if armed_kicker and safe_kick and kicker.start_cycle(snapshot,now):
                        if use_world:
                            # Fixed worst-case preparation allowance from the
                            # configured mechanism, including phase-loop delay.
                            budget = (C.KICKER['unspool_duration_s'] + C.KICKER['linkage_move_s'] +
                                      C.KICKER['rewind_timeout_s'] + C.KICKER['finish_pause_s'] +
                                      4*C.DRIVE['loop_fault_s'])
                            world.ball_contact.begin_kick(now, budget,
                                                          measured=clearance(snapshot) is not None)
                        if hasattr(navigator,'on_kick_started'):
                            navigator.on_kick_started(now)
                        LOG.warning("KICK CYCLE STARTED; camera and safety checked continuously")
                    else:
                        LOG.warning("Kick request DENIED: %s",guard_reason)
                        navigator.on_kick_denied(now)
                if kicker.active:
                    inputs_ok = refresh_control_inputs()
                    now = time.monotonic()
                    interlock.check_interval(now-tick_start, C.DRIVE['loop_fault_s'],
                                             stage='kicker_phase', stages_ms=timer.snapshot())
                    stop_expired_round(now)
                    snapshot.expire_range(now, C.TOF['max_sample_age_s'])
                    permitted = (permitted and inputs_ok and
                                 interlock.hold_reason(snapshot) is None and check_vision(now))
                    safe_kick = (safe_kick and permitted and snapshot.healthy and
                                 not any(snapshot.boundaries.values()))
                    if not permitted:
                        guard_reason = interlock.hold_reason(snapshot) or freshness.reason or guard_reason
                    f_age = frame_age(last_frame_stamp['front'], now)
                    r_age = frame_age(last_frame_stamp['rear'], now)
                    if use_world and safe_kick:
                        safe_kick, guard_reason = world.shot_clear(
                            snapshot.team, f_obs, r_obs, snapshot, now, world_cfg, C.TEAMS,
                            require_pose=getattr(navigator, 'nav_mode', 'MAPPED') == 'MAPPED',
                            obstacle_context=obstacle_context)
                if kicker.active:
                    # Once the linkage has ALREADY been commanded to release,
                    # the ball is expected to move/disappear. Losing its ToF
                    # or image alignment at that point is NOT a new fault.
                    # Physical enable, sensor health, boundaries, and fresh
                    # camera frames still have to remain valid.
                    post_release_ok=(permitted and snapshot.healthy and
                                     not any(snapshot.boundaries.values()) and
                                     f_age<=C.CAMERAS['max_frame_age_s'] and
                                     (front_only or r_age <= C.CAMERAS['max_frame_age_s']))
                    kicker.tick(snapshot,now,safe=kick_phase_safe(
                        kicker.state,safe_kick,post_release_ok))
                if kicker.result is not None:
                    completed=kicker.consume_result()
                    if use_world:
                        world.ball_contact.reset('Kicker cycle ended', blocked=True)
                    navigator.on_kick_result(completed,now)
                    LOG.warning("Kicker done=%s fault=%s",completed,kicker.fault)
                    if not completed:
                        interlock.latch(f"Mechanism fault: {kicker.fault}")
                        permitted=False
                        planned=NavOutput(state=navigator.state, reason=interlock.hold_reason(snapshot))
                        last_nav=planned
                timer.mark('kicker')
                if kicker.active or not permitted or allowed.hard_stop:
                    drive.stop()
                    actual_motion=Motion()
                else:
                    actual_motion=allowed.motion
                    boost=0.0
                    if front_flow is not None:
                        def excluded(o):
                            boxes=[d.bbox for d in o.robots]
                            if o.ball: boxes.append(o.ball.bbox)
                            boxes.extend(g.bbox for g in o.goals)
                            return boxes
                        fo=front_flow.update(f_frame,f_stamp,excluded(f_obs)) if f_stamp else None
                        ro=rear_flow.update(r_frame,r_stamp,excluded(r_obs)) if r_stamp else None
                        clear=(not f_obs.robots and not r_obs.robots and
                               not any(snapshot.boundaries.values()) and
                               snapshot.tof_cm is not None and
                               snapshot.tof_cm>C.OPTICAL_FLOW['minimum_clear_tof_cm'] and
                               not allowed.reasons)
                        changed=adapter.observe(actual_motion,(fo,ro),clear,now)
                        if changed:
                            LOG.warning("Adaptive minimum: %s +%.3f",*changed)
                        boost=adapter.for_motion(actual_motion)
                    def restrict_output(motion):
                        nonlocal last_safety
                        output_limit = filter_motion(motion)
                        if output_limit.motion != motion:
                            last_safety = tuple(dict.fromkeys(last_safety + output_limit.reasons))
                        return output_limit.motion

                    def restrict_recovery_braking(motion):
                        # Normal safety has already checked this output. Use
                        # the latest deadline after those checks, without
                        # another GPIO read or a motor-minimum compensation.
                        if not planned.state.startswith('RECOVERY_') or not motion.forward:
                            return motion
                        checked_at = time.monotonic()
                        deadline = navigator.edge_ball.forward_deadline(checked_at)
                        if deadline is None:
                            return motion
                        cap = C.DRIVE['forward_decel_per_s']*max(0., deadline-checked_at)
                        return Motion(math.copysign(min(abs(motion.forward), cap), motion.forward),
                                      motion.strafe, motion.yaw)

                    output_time = timer.mark('drive_prepare')
                    interlock.check_interval(output_time-tick_start, C.DRIVE["loop_fault_s"],
                                             stage='before_drive', stages_ms=timer.snapshot())
                    stop_expired_round(output_time)
                    if args.seconds and output_time-start >= args.seconds:
                        break
                    if interlock.hold_reason(snapshot):
                        drive.stop()
                        actual_motion = Motion()
                        planned = NavOutput(state=interlock.hold_state(navigator.state),reason=interlock.hold_reason(snapshot))
                        last_nav = planned
                    else:
                        f_age = frame_age(last_frame_stamp["front"],output_time)
                        r_age = frame_age(last_frame_stamp["rear"],output_time)
                        snapshot.expire_range(output_time, C.TOF["max_sample_age_s"])
                        drive.command(actual_motion,now=output_time,extra_minimum=boost,
                                      restrict_motion=restrict_output,
                                      restrict_ramped_motion=restrict_recovery_braking,
                                      smooth_forward_stop=(planned.motion == Motion() and
                                                           planned.state in ('ROUTE_BEHIND_BALL', 'BALL_CLEARANCE')),
                                      forward_stop_at=navigation_forward_deadline(
                                          planned, navigator, use_world, auto_cfg, world_cfg, world, now=output_time),
                                      body_limits=navigation_drive_limits(planned, use_world, auto_cfg, world_cfg),
                                      orbit_minimum=(world_cfg['relative_orbit_motor_minimum']
                                                     if use_world and planned.state in (
                                                         'REL_ORBIT_STRAFE', 'REL_ORBIT_CENTER', 'REL_ORBIT_UNSTICK') else None),
                                      wheel_limit=(C.TOF['ball_near_max_forward']
                                                   if actual_motion.forward > 0 and (planned.state in ('CONTACT_SEAT', 'PUSH_CONTACT', 'PUSH_CONTACT_DROPOUT', 'COMMITTED_PUSH') or
                                                   (clearance(snapshot) is not None and clearance(snapshot) <= C.TOF['near_speed_distance_cm'])) else 1.0))
                output_finished = timer.mark('drive_output')
                interlock.check_interval(output_finished-tick_start, C.DRIVE['loop_fault_s'],
                                         stage='after_drive', stages_ms=timer.snapshot())
                if interlock.fault:
                    drive.stop()
                    actual_motion = Motion()
                    if kicker.active:
                        kicker.abort(interlock.fault, output_finished)
                    planned = NavOutput(state=navigator.state, reason=interlock.hold_reason(snapshot))
                    last_nav = planned
                last_applied=applied_drive_motion(drive)
                if use_world:
                    if interlock.fault:
                        world.ball_contact.reset('Drive output fault')
                    world.on_motion_applied(last_applied, output_finished)
                    world.ball_contact.on_motion_applied(last_applied, output_finished)
                if hasattr(navigator, 'on_motion_applied'):
                    # Report real output to recovery/settling accounting in
                    # both modes. It is nominal wheel output, not velocity.
                    navigator.on_motion_applied(planned.motion, last_applied, now=output_finished)
                if movement is not None:
                    def background_exclusions(observation):
                        boxes = [d.bbox for d in observation.robots]
                        if observation.ball is not None:
                            boxes.append(observation.ball.bbox)
                        return boxes
                    effective = last_applied
                    views = {
                        'front': (f_frame, last_frame_stamp['front'], background_exclusions(f_obs)),
                        'rear': (r_frame, last_frame_stamp['rear'], background_exclusions(r_obs)),
                    }
                    if (use_world and navigator._orbit_active and not navigator.edge_ball.active and
                            permitted and not interlock.fault):
                        report = orbit_movement.observe(effective, views, output_finished, navigator._orbit_side)
                    else:
                        if orbit_movement.active:
                            orbit_movement.reset()
                        report = movement.observe(effective, views, output_finished)
                    motion_progress = report.as_dict()
                    if use_world:
                        navigator.note_visual_progress(report,output_finished)
                    if use_world and navigator.edge_ball.active:
                        navigator.edge_ball.note_visual_progress(report, effective)
                    check_after_work('after_motion_progress', timer.mark('motion_progress'))
                    if report.stalled and permitted and snapshot.penalty_mode:
                        navigator._penalty_finished = True
                        drive.stop(now=output_finished, reason='PK motion stalled')
                        last_applied = Motion()
                        world.on_motion_applied(last_applied, output_finished)
                        world.ball_contact.on_motion_applied(last_applied, output_finished)
                        navigator.on_motion_applied(planned.motion, last_applied, now=output_finished)
                    if (report.stalled and use_world and permitted and not interlock.fault and
                            not snapshot.penalty_mode and navigator.edge_ball.active and
                            navigator.edge_ball.note_stall(output_finished)):
                        drive.stop(now=output_finished, reason='Edge recovery stalled')
                        last_applied = Motion()
                        world.on_motion_applied(last_applied, output_finished)
                        world.ball_contact.on_motion_applied(last_applied, output_finished)
                        navigator.on_motion_applied(planned.motion, last_applied, now=output_finished)
                    if (report.stalled and not interlock.fault and permitted and
                            not snapshot.penalty_mode and not planned.state.startswith('RECOVERY_') and not navigator.edge_ball.active and
                            navigator.request_motion_recovery(output_finished)):
                        drive.stop(now=output_finished, reason='Visual stall recovery')
                        last_applied = Motion()
                        world.on_motion_applied(last_applied, output_finished)
                        world.ball_contact.on_motion_applied(last_applied, output_finished)
                        navigator.on_motion_applied(planned.motion, last_applied, now=output_finished)
                        LOG.warning('MOTION RECOVERY: sustained wheel output without background movement; '
                                    'trying another position; %s', motion_progress)
                if armed_kicker:
                    kicker_status = (kicker.state, snapshot.return_limit)
                    if kicker_status != last_kicker_status:
                        LOG.info('KICKER state=%s rear_limit=%s%s', kicker.state,
                                 'pressed' if snapshot.return_limit else 'clear',
                                 f" fault={kicker.fault}" if kicker.fault else '')
                        last_kicker_status = kicker_status
                # The strict shot guard is diagnostic only during a committed push.
                if use_world and planned.state in COMMITTED_STATES:
                    guard_reason = planned.reason
                last_guard=guard_reason
                if now-last_status>=C.DEBUG['status_interval_s']:
                    tracking = dict(getattr(navigator, 'debug', {}))
                    def ball_geometry(obs):
                        b = obs.ball
                        return None if b is None else {'x':round(b.x,3),'y':round(b.y,3),
                            'bbox':b.bbox,'radius_px':round(b.radius_px,1), 'area_px':round(b.area),
                            'confidence':round(b.confidence,2),'partial':b.partial,
                            'radius_reliable':b.radius_reliable,'close_visible':b.close_visible}
                    tracking['front_ball_geometry'] = ball_geometry(f_obs)
                    tracking['rear_ball_geometry'] = ball_geometry(r_obs)
                    if use_world:
                        g = f_obs.goal_for(C.TEAMS[snapshot.team]['attack_goal_order'])
                        tracking['goal_x'] = round(g.x,3) if g is not None else None
                        tracking['expected_ball_tof_cm'] = world.front_ball_expected_tof_cm(f_obs, world_cfg)
                    if use_world:
                        tracking['orbit'] = navigator.orbit_progress(output_finished)
                        tracking['contact'] = world.ball_contact.status(output_finished)
                        tracking['round'] = interlock.round_status(output_finished)
                    tracking['recovery'] = {'phase': navigator.edge_ball.phase,
                                            'push_attempted': navigator.edge_ball.push_used,
                                            'relocation_pending': navigator.edge_ball.relocation_pending,
                                            'relocation_active': navigator.edge_ball.relocation_active}
                    pose=world.pose(now) if world else None
                    ball=world.active_ball(now) if world else None
                    pose_status=world.localization_status(now)[0] if world else 'n/a'
                    if debug_all:
                        LOG.info("state=%s nav=%s team=%s run=%s pose=%s:%s ball_world=%s ToF=%s ToF_latest=%s "
                                 "ToF_raw=%s ToF_status=%s IR=%s front_ball=%s rear_ball=%s front_hats=%d rear_hats=%d "
                                 "front_close=%s rear_close=%s hats_enabled=%s oversized=%s hat_area_px=%s "
                                 "commanded=%s safety_allowed=%s applied=%s "
                                 "drive_armed=%s wheel_pwm=%s shot_guard=%s safety=%s reason=%s "
                                 "tracking=%s drive_status=%s motion_progress=%s",
                                 planned.state,getattr(navigator,'nav_mode','BALL'),
                                 snapshot.team,snapshot.run_enabled,pose_status,
                                 (round(pose.x,2),round(pose.y,2),round(pose.yaw_deg)) if pose else None,
                                 (round(ball.x,2),round(ball.y,2)) if ball else None,
                                 snapshot.tof_cm,snapshot.tof_latest_cm,getattr(snapshot,"tof_raw_cm",None),getattr(snapshot,"tof_status","unknown"),snapshot.boundaries,
                                 bool(f_obs.ball),bool(r_obs.ball),len(f_obs.robots),len(r_obs.robots),
                                 bool(f_obs.ball and f_obs.ball.close_visible), bool(r_obs.ball and r_obs.ball.close_visible),
                                 hats_enabled,
                                 (f_obs.diagnostics.get('hat_area_rejected', 0), r_obs.diagnostics.get('hat_area_rejected', 0)),
                                 (f_obs.diagnostics.get('hat_areas_px', []), r_obs.diagnostics.get('hat_areas_px', [])),
                                 planned.motion,actual_motion,last_applied,
                                 armed_drive,{k:round(v,3) for k,v in drive.last_wheels.items()},
                                 guard_reason,last_safety,planned.reason,
                                 tracking, getattr(drive, 'diagnostics', {}), motion_progress)
                    elif debug_status:
                        log_compact_status(planned, snapshot, f_obs, r_obs, actual_motion, drive,
                            armed_drive, armed_kicker, kicker, guard_reason, last_safety, tracking,
                            motion_progress, pose_status, ('PK push' if snapshot.penalty_mode else world_cfg['score_method']) if use_world else None,
                            hats_enabled)
                    else:
                        # Normal runs retain sampled safety/hold changes without dumping status.
                        if last_safety != last_reported_safety:
                            if last_safety:
                                LOG.warning('Safety: %s', '; '.join(last_safety))
                            elif last_reported_safety:
                                LOG.info('Safety restrictions cleared')
                            last_reported_safety = last_safety
                        hold_reason = interlock.hold_reason(snapshot) or (None if permitted else planned.reason)
                        if hold_reason != last_reported_hold:
                            if hold_reason and not interlock.fault:
                                LOG.info('Motion held: %s', hold_reason)
                            elif not hold_reason and last_reported_hold:
                                LOG.info('Motion hold cleared')
                            last_reported_hold = hold_reason
                    if debug_drive and not debug_all:
                        LOG.info('DRIVE requested=%s safety_allowed=%s effective=%s wheels=%s mixer=%s tracking=%s motion_progress=%s',
                                 planned.motion, actual_motion, drive.diagnostics.get('effective_body', {}),
                                 drive.last_wheels, drive.diagnostics, tracking, motion_progress)
                    if debug_localization and world is not None:
                        for view, info in world.last_pose_diagnostics.items():
                            LOG.info('Localization %s: %s', view, info)
                    if telemetry_file:
                        payload={'t':round(now-start,2),'state':planned.state,
                                 'nav_mode':getattr(navigator,'nav_mode','BALL'),
                                 'reason':planned.reason,
                                 'localization':world.last_pose_diagnostics if world else {},
                                 'team':snapshot.team,'run':snapshot.run_enabled,
                                 'reset':snapshot.reset_requested,
                                 'pose':vars(pose) if pose else None,
                                 'ball':vars(ball) if ball else None,
                                 'tof_cm':snapshot.tof_cm,'tof_latest_cm':snapshot.tof_latest_cm,
                                 'tof_raw_cm':getattr(snapshot,'tof_raw_cm',None),
                                 'tof_status':getattr(snapshot,'tof_status','unknown'),
                                 'tof_last_valid_cm':getattr(snapshot,'tof_last_valid_cm',None),
                                 'tof_last_valid_age_s':(None if snapshot.tof_last_valid_timestamp is None else
                                                        max(0., now-snapshot.tof_last_valid_timestamp)),
                                 'score_method':('PK push' if snapshot.penalty_mode else world_cfg['score_method']) if use_world else None,
                                 'ir':snapshot.boundaries,
                                 'front_goal':[g.order for g in f_obs.goals],
                                 'rear_goal':[g.order for g in r_obs.goals],
                                 'hat_count':len(f_obs.robots)+len(r_obs.robots),
                                 'front_ball':bool(f_obs.ball),'rear_ball':bool(r_obs.ball),
                                 'front_hats':len(f_obs.robots),'rear_hats':len(r_obs.robots),
                                 'front_close':bool(f_obs.ball and f_obs.ball.close_visible),
                                 'rear_close':bool(r_obs.ball and r_obs.ball.close_visible),
                                 'hats_enabled':hats_enabled,
                                 'hat_area_rejected':{n:o.diagnostics.get('hat_area_rejected',0) for n,o in [('front',f_obs),('rear',r_obs)]},
                                 'hat_areas_px':{n:o.diagnostics.get('hat_areas_px',[]) for n,o in [('front',f_obs),('rear',r_obs)]},
                                 'hat_height':{n:{'rejected':o.diagnostics.get('hat_extent_rejected',0),
                                                  'uncertain':o.diagnostics.get('hat_extent_uncertain',0),
                                                  'components':o.diagnostics.get('hat_extent_components',[])}
                                               for n,o in [('front',f_obs),('rear',r_obs)]},
                                 'hat_context':obstacle_context.diagnostics,
                                 'motion':vars(actual_motion),
                                 'requested':vars(planned.motion),'applied':vars(last_applied),
                                 'drive_armed':armed_drive,
                                 'wheels':drive.last_wheels,
                                 'tracking':{**tracking, 'vision_resume':freshness.reason},
                                 'drive_status':getattr(drive, 'diagnostics', {}),
                                 'motion_progress':motion_progress,
                                 'performance':{name: worker.metrics(now) for name,worker in workers.items()},
                                 'loop_work_ms':round(loop_ms, 1), 'loop_hz':round(loop_hz, 1),
                                 'display_performance':display.metrics() if display else {},
                                 'power':dict(power.latest) if power else {},
                                 'loop_stages_ms':loop_stages_ms, 'loop_slowest_stage':loop_slowest_stage,
                                 'startup_ms':startup['elapsed_ms'], 'loop_fault_details':interlock.fault_details,
                                 'fault':bool(interlock.fault),'fault_reason':interlock.fault,
                                 'safety_reasons':last_safety,
                                 'firing_guard':guard_reason,
                                 'fire_requested':planned.fire,
                                 'kicker':{'state':kicker.state,'armed':armed_kicker,
                                           'return_limit':snapshot.return_limit,'fault':kicker.fault},
                                 'goal_diagnostics':{name:{'markers':obs.diagnostics.get('goal_markers',{}),
                                                           'pair':obs.diagnostics.get('goal_pair',{})}
                                                     for name,obs in [('front',f_obs),('rear',r_obs)]}}
                        telemetry_file.write(json.dumps(payload)+'\n')
                    last_status=now
            elif now-last_status>=C.DEBUG['status_interval_s']:
                pose=world.pose(now) if world else None
                if debug_all:
                    LOG.info('front ball=%s hats=%d markers=%s rear ball=%s hats=%d '
                             'markers=%s position=%s localization=%s',bool(f_obs.ball),len(f_obs.robots),
                             [len(g.marker_centers) for g in f_obs.goals],
                             bool(r_obs.ball),len(r_obs.robots),
                             [len(g.marker_centers) for g in r_obs.goals],
                             (pose.x,pose.y,pose.yaw_deg) if pose else None,
                             world.last_pose_diagnostics if world else {})
                elif debug_status:
                    LOG.info('VISION | Front ball: %s | Rear ball: %s | Goal F: %s | Goal R: %s | Hats: %d/%d | ToF: %s | IR: %s',
                             ball_text(f_obs), ball_text(r_obs), goal_text(f_obs, snapshot),
                             goal_text(r_obs, snapshot), len(f_obs.robots), len(r_obs.robots),
                             tof_text(snapshot), ir_text(snapshot))
                if debug_localization and not debug_all and world is not None:
                    for view, info in world.last_pose_diagnostics.items():
                        LOG.info('Localization %s: %s', view, info)
                last_status=now
            if debug_vision and now-last_hat_status >= C.DEBUG['status_interval_s']:
                heights = {name:{'rejected':obs.diagnostics.get('hat_extent_rejected',0),
                                 'uncertain':obs.diagnostics.get('hat_extent_uncertain',0),
                                 'shape_rejected':obs.diagnostics.get('hat_shape_rejected',0),
                                 'pending':obs.diagnostics.get('hat_pending',0),
                                 'rejections':obs.diagnostics.get('hat_rejections',[])}
                           for name,obs in [('front',f_obs),('rear',r_obs)]}
                if not debug_all:
                    LOG.info('BALLS front=%s rear=%s', f_obs.ball, r_obs.ball)
                LOG.info('HATS height=%s metric=%s', heights, obstacle_context.diagnostics)
                LOG.info('GOALS %s', {name: {'markers': obs.diagnostics.get('goal_markers', {}),
                    'pair': obs.diagnostics.get('goal_pair', {}),
                    'landmarks_processed': obs.diagnostics.get('landmarks_processed', False)}
                    for name, obs in [('front', f_obs), ('rear', r_obs)]})
                last_hat_status = now
            check_after_work('after_status_log', timer.mark('status_log'))
            if now-last_perf >= C.DEBUG['status_interval_s']:
                performance = {name: worker.metrics(now) for name, worker in workers.items()}
                if debug_perf:
                    LOG.info('PERF loop_hz=%.1f loop_work_ms=%.1f slowest=%s stages_ms=%s front=%s rear=%s display=%s power=%s',
                             loop_hz, loop_ms, loop_slowest_stage, loop_stages_ms,
                             performance['front'], performance.get('rear', {'disabled': True}),
                             display.metrics() if display else {}, power.latest if power else {})
                last_perf = now
            check_after_work('after_performance_log', timer.mark('performance_log'))
            preview_due = show and now-last_preview >= 1.0/max(.1, float(runtime.get('preview_hz', 5.0)))
            if preview_due and not async_display:
                if f_frame is not None:
                    cv2.imshow('Soccer FRONT',visions['front'].annotated(f_frame,f_obs,'FRONT',
                               hat_context=obstacle_context.diagnostics)
                               if C.DEBUG['show_detections'] else f_frame)
                if r_frame is not None:
                    cv2.imshow('Soccer REAR',visions['rear'].annotated(r_frame,r_obs,'REAR',
                               hat_context=obstacle_context.diagnostics)
                               if C.DEBUG['show_detections'] else r_frame)
                last_preview = now
            check_after_work('after_camera_preview', timer.mark('camera_preview'))
            save_due = bool(args.save_map and now-last_map_save>=1.0)
            display_due = show_map and now-last_map_display >= 1.0/max(.1,float(runtime.get('map_display_hz',5.)))
            if (world is not None and (display_due or save_due)) or (async_display and preview_due):
                show_debug = C.DEBUG.get('map_debug_panel',True)
                debug_data = ({'mode':args.mode,
                               'lighting_profile':active_profile_name(),
                               'color_correction': {
                                   'front': getattr(front_stream, 'correction_active', False) is True,
                                   'rear': getattr(rear_stream, 'correction_active', False) is True},
                               'nav_mode':getattr(navigator,'nav_mode','MAP') if navigator else 'MAP',
                               'state':last_nav.state if auto else 'MAP (no motor power)',
                               'reason':last_nav.reason if auto else 'Passive localization / sensor view',
                               'requested':last_nav.motion if auto else Motion(),
                               'applied':last_applied,
                               'drive_armed':armed_drive,
                               'wheel_throttles':drive.last_wheels if drive else None,
                               'drive_status':getattr(drive, 'diagnostics', {}) if drive else {},
                               'tracking':({**getattr(navigator, 'debug', {}), 'vision_resume':freshness.reason} if navigator else {}),
                               'performance':performance,
                               'display_performance':display.metrics() if display else {},
                               'power':dict(power.latest) if power else {},
                               'hat_context':obstacle_context.diagnostics,
                               'loop_work_ms':loop_ms, 'loop_hz':loop_hz,
                               'loop_stages_ms':loop_stages_ms, 'loop_slowest_stage':loop_slowest_stage,
                               'startup_ms':startup['elapsed_ms'], 'loop_fault_details':interlock.fault_details,
                               'guard_reason':last_guard,
                               'safety_reasons':last_safety,
                               'front':f_obs,'rear':r_obs,
                               'front_age':f_age,'rear_age':r_age,
                               'goal_order':C.TEAMS[snapshot.team]['attack_goal_order'] if snapshot else None,
                               'sensor':snapshot,
                               'kicker_armed':armed_kicker,
                               'kicker_state':kicker.state if kicker else 'IDLE'} if show_debug else None)
                if async_display:
                    display.offer({'front':(f_frame,f_obs),'rear':(r_frame,r_obs)} if preview_due else {},
                                  world,navigator if use_world and auto else None, now,
                                  snapshot.team if snapshot else None,debug_data,
                                  obstacle_context.diagnostics,preview_due,display_due)
                    if preview_due: last_preview=now
                    if display_due: last_map_display=now
                    if save_due: last_map_save=now
                    timer.mark('display_enqueue')
                else:
                    rendered=render_map(world,navigator if use_world and auto else None,
                                    now,snapshot.team if snapshot else None,
                                    debug=debug_data)
                    check_after_work('after_map_render', timer.mark('map_render'))
                    if display_due:
                        cv2.imshow('Soccer field map',rendered)
                        last_map_display=now
                    check_after_work('after_map_display', timer.mark('map_display'))
                    if save_due:
                        if not cv2.imwrite(args.save_map,rendered):
                            LOG.warning('Could not save map image to %s',args.save_map)
                        last_map_save=now
                    check_after_work('after_map_save', timer.mark('map_save'))
            if (show or show_map) and not async_display:
                if cv2.waitKey(1)&0xff==ord('q'):
                    break
            finished = timer.mark('gui_events')
            elapsed=finished-tick_start
            check_after_work('after_displays', finished)
            loop_ms = elapsed*1000.0
            loop_stages_ms = timer.snapshot()
            loop_slowest_stage = timer.slowest
            if elapsed<period:
                time.sleep(period-elapsed)
    finally:
        # Stop actuators before closing GPIO/I2C and camera resources.
        if drive is not None:
            try: drive.close()
            except Exception: LOG.exception('Failed to stop motors on exit')
        if kicker is not None:
            try:
                try:
                    if kicker.active: kicker.abort('Robot main loop exited')
                finally:
                    kicker.close()
            except Exception: LOG.exception('Failed to stop kicker on exit')
        for worker in workers.values():
            try: worker.close()
            except Exception: LOG.exception('Closing vision worker failed')
        for stream in (front_stream,rear_stream):
            if stream is not None:
                try: stream.close()
                except Exception: LOG.exception('Closing camera failed')
        if sensor_hw is not None:
            try: sensor_hw.close()
            except Exception: LOG.exception('Closing sensors failed')
        if telemetry_file:
            telemetry_file.close()
        if display is not None:
            display.close()
        if power is not None:
            power.close()
        if (show or show_map) and not async_display:
            cv2.destroyAllWindows()


def main():
    args = parse_args()
    setup_logger(getattr(args, 'debug_all', False))
    LOG.info('Soccer Robot V%s', SOFTWARE_VERSION)
    validate_arming(args)
    if args.mode in ("vision", "vision-perf", "center", "ball", "game", "penalty", "map"):
        selected = set_active_profile(args.profile or active_profile_name())
        LOG.info('Lighting profile: %s (%s)', selected, profile_path(selected))
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt))
    if args.mode == "sensors":
        sensor_diagnostic(args)
    elif args.mode == "wheel":
        wheel_diagnostic(args)
    elif args.mode == "drive-test":
        drive_diagnostic(args)
    elif args.mode == "kick":
        manual_kicker_diagnostic(args)
    else:
        run_vision_or_auto(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped by operator")
    except Exception:
        LOG.exception("Robot stopped due to error")
        sys.exit(1)
