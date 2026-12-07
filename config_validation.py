import logging
import math

LOG = logging.getLogger(__name__)
_WARNED = set()


def warn_tuning(message):
    """Log each advisory once per process, including configuration import time."""
    if message not in _WARNED:
        _WARNED.add(message)
        LOG.warning(message)


def _number(value, label, *, minimum=None, maximum=None, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    if positive and value <= 0:
        raise ValueError(f'{label} must be positive')
    if minimum is not None and value < minimum:
        raise ValueError(f'{label} must be at least {minimum}')
    if maximum is not None and value > maximum:
        raise ValueError(f'{label} must be no greater than {maximum}')
    return value


def _boolean(value, label):
    if type(value) is not bool:
        raise ValueError(f'{label} must be boolean')


def _integer(value, label, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{label} must be an integer of at least {minimum}')


def _recommended_max(value, label, maximum, *, positive=True):
    _number(value, label, minimum=0, positive=positive)
    if value > maximum:
        warn_tuning(f'{label}={value} exceeds the usual tuning range ({maximum}); continuing with the configured value')


def validate_config(config, game: bool = False, *, mode=None, kicker=None) -> None:
    """Check relevant components; legacy callers retain comprehensive checks.

    ``game`` preserves the old API. ``mode`` lets diagnostics avoid unrelated
    gameplay requirements. ``kicker`` describes actual arming, not just the
    saved ENABLE_KICKER setting.
    """
    comprehensive = mode is None
    drive_mode = comprehensive or mode in ('wheel', 'drive-test', 'center', 'ball', 'game', 'penalty')
    input_mode = comprehensive or mode in ('sensors', 'kick', 'wheel', 'drive-test', 'center', 'ball', 'game', 'penalty', 'map')
    vision_mode = comprehensive or mode in ('vision', 'vision-perf', 'center', 'ball', 'game', 'penalty', 'map')
    auto_mode = comprehensive or mode in ('center', 'ball', 'game', 'penalty')
    world_mode = comprehensive or mode in ('game', 'penalty', 'map')
    orbit_mode = world_mode and mode != 'penalty'
    kicker_mode = (comprehensive if kicker is None else bool(kicker)) or mode == 'kick'
    tof_mode = comprehensive or mode in ('sensors', 'center', 'ball', 'game', 'penalty', 'map')
    game_checks = (game or mode in ('game', 'penalty')) and mode != 'penalty'
    hats_enabled = config['VISION'].get('hats_enabled', True)

    if input_mode:
        gpio = config['GPIO']
        if gpio.get('run_enable') is None:
            raise ValueError('BCM run_enable GPIO is mandatory for input/actuator modes')
        # DigitalInputs reads this input even with the kicker unarmed.
        if gpio.get('return_limit') is None:
            raise ValueError('Rear return-limit GPIO is mandatory for the configured input reader')
        assigned = [pin for pin in gpio.values() if pin is not None]
        if any(type(pin) is not int or pin < 0 for pin in assigned):
            raise ValueError('GPIO assignments must be nonnegative BCM integers or None')
        if len(assigned) != len(set(assigned)):
            raise ValueError('Duplicate GPIO assignment in robot_hardware.py')

    floor = 0.0
    if drive_mode:
        motors, drive_cfg = config['MOTORS'], config['DRIVE']
        if set(motors) != {'FL', 'FR', 'RL', 'RR'}:
            raise ValueError('Mecanum mapping requires FL, FR, RL and RR')
        channels = [settings['channel'] for settings in motors.values()]
        if any(type(channel) is not int for channel in channels) or sorted(channels) != [1, 2, 3, 4]:
            raise ValueError('Each of four wheels must map to one of channels 1..4')
        ceiling = _number(drive_cfg.get('max_wheel_throttle', 1.0), 'DRIVE.max_wheel_throttle', minimum=0, maximum=1)
        for key in ('max_forward', 'max_backward', 'max_strafe_left', 'max_strafe_right', 'max_yaw_cw', 'max_yaw_ccw'):
            _number(drive_cfg[key], f'DRIVE.{key}', minimum=0, maximum=1)
        above_ceiling = []
        for name, settings in motors.items():
            _number(settings['trim'], f'MOTORS.{name}.trim', positive=True)
            _boolean(settings['invert'], f'MOTORS.{name}.invert')
            for direction in ('forward', 'reverse'):
                minimum = _number(settings['min_' + direction], f'MOTORS.{name}.min_{direction}', minimum=0, maximum=1)
                if minimum > ceiling:
                    above_ceiling.append(f'{name}/{direction}')
        if above_ceiling:
            warn_tuning(f'Preferred motor minima exceed the {ceiling:.3f} wheel ceiling for {", ".join(above_ceiling)}; the ceiling takes priority')
        floor = drive_cfg.get('forward_start_minimum')
        if floor is None:
            floor = drive_cfg.get('translation_start_minimum')
        if floor is None:
            floor = max(settings['min_reverse' if settings['invert'] else 'min_forward'] for settings in motors.values())
        _boolean(drive_cfg.get('forward_ramp_enabled', True), 'DRIVE.forward_ramp_enabled')
        for key, default in (('forward_accel_per_s', 2.0), ('forward_decel_per_s', 3.0)):
            _number(drive_cfg.get(key, default), f'DRIVE.{key}', positive=True)

    if kicker_mode:
        for key in ('unspool_duration_s', 'rewind_timeout_s'):
            _number(config['KICKER'][key], f'KICKER.{key}', positive=True)

    if vision_mode:
        _boolean(hats_enabled, 'VISION.hats_enabled')
    if vision_mode and hats_enabled:
        from obstacle_context import validate_hat_avoidance_config
        validate_hat_avoidance_config(config['HAT_AVOIDANCE'])
        hat_min = _number(config['VISION']['hat_min_area_px'], 'VISION.hat_min_area_px', positive=True)
        hat_max = config['VISION'].get('hat_max_area_px')
        if hat_max is not None:
            # VisionProcessor requires this ordering. Shared settings are
            # normalized earlier; malformed expert overrides still need fixing.
            _number(hat_max, 'VISION.hat_max_area_px', minimum=hat_min)

    if auto_mode:
        auto = config['AUTO']
        for key in ('approach_limit', 'strafe_limit', 'yaw_limit', 'search_yaw', 'rear_turn_yaw',
                    'avoid_yaw', 'ball_forward_min', 'edge_recovery_speed', 'push_forward'):
            _number(auto[key], f'AUTO.{key}', minimum=0, maximum=1)
        if type(auto.get('search_direction', 1)) is not int or auto.get('search_direction', 1) not in (-1, 1):
            raise ValueError('AUTO.search_direction must be -1 or 1')
        if comprehensive or mode in ('ball', 'center'):
            yaw_min = auto.get('ball_yaw_motor_minimum')
            if yaw_min is not None:
                _number(yaw_min, 'AUTO.ball_yaw_motor_minimum', minimum=0, maximum=1)
                yaw_cap = min(auto['yaw_limit'], config['DRIVE']['max_yaw_cw'], config['DRIVE']['max_yaw_ccw'], config['DRIVE'].get('max_wheel_throttle', 1.0))
                if yaw_min > yaw_cap:
                    warn_tuning('BALL/CENTER yaw minimum exceeds its output cap; the cap takes priority and yaw may be too weak')
            _boolean(auto.get('ball_yaw_pulse_enabled', False), 'AUTO.ball_yaw_pulse_enabled')
            pulse_min, pulse_max, pause, predict = (auto.get(key, default) for key, default in (
                ('ball_yaw_pulse_min_s', .08), ('ball_yaw_pulse_max_s', .15),
                ('ball_yaw_pause_s', .18), ('ball_yaw_predict_s', .10)))
            for key, value in (('ball_yaw_pulse_min_s', pulse_min), ('ball_yaw_pulse_max_s', pulse_max)):
                _number(value, f'AUTO.{key}', positive=True)
            for key, value in (('ball_yaw_pause_s', pause), ('ball_yaw_predict_s', predict)):
                _number(value, f'AUTO.{key}', minimum=0)
            if not (pulse_min <= pulse_max <= .30 and .15 <= pause <= 1 and predict <= .30):
                warn_tuning('BALL/CENTER yaw pulse timing is outside the usual tuning range; turn overshoot or frequent corrections are possible')

    if tof_mode:
        tof = config['TOF']
        attempts = tof.get('startup_attempts', 3)
        _integer(attempts, 'TOF.startup_attempts')
        if attempts > 5:
            warn_tuning('TOF.startup_attempts exceeds 5; hardware initialization may take longer')
        retry, timeout = tof.get('startup_retry_s', .20), tof.get('startup_timeout_s', 1.0)
        _number(retry, 'TOF.startup_retry_s', minimum=0)
        _number(timeout, 'TOF.startup_timeout_s', positive=True)
        if retry > 1:
            warn_tuning('TOF.startup_retry_s exceeds 1 second; hardware initialization may take longer')
        if not .05 <= timeout <= 5:
            warn_tuning('TOF.startup_timeout_s is outside the usual 0.05..5 second range; initialization may time out early or take longer')
        minimum, maximum, emergency = (tof[key] for key in ('min_valid_cm', 'max_valid_cm', 'emergency_stop_cm'))
        for key, value in (('min_valid_cm', minimum), ('max_valid_cm', maximum), ('emergency_stop_cm', emergency)):
            _number(value, f'TOF.{key}', positive=True)
        if minimum > maximum or emergency > maximum:
            warn_tuning('ToF valid-range/emergency thresholds overlap incorrectly; range-dependent movement may remain blocked')

    if auto_mode or world_mode:
        tof = config['TOF']
        if not tof_mode:
            for key in ('min_valid_cm', 'max_valid_cm', 'emergency_stop_cm'):
                _number(tof[key], f'TOF.{key}', positive=True)
        margin = _number(tof['stop_margin_cm'], 'TOF.stop_margin_cm', minimum=0)
        cap = _number(tof['ball_near_max_forward'], 'TOF.ball_near_max_forward', minimum=0, maximum=1)
        obstacle = _number(tof['obstacle_stop_cm'], 'TOF.obstacle_stop_cm', positive=True)
        near = _number(tof['near_speed_distance_cm'], 'TOF.near_speed_distance_cm', positive=True)
        if obstacle + margin >= near:
            warn_tuning('Ordinary obstacle clearance plus stop margin reaches the near-speed distance; approach may stop before entering the slow zone')
        if drive_mode and not floor <= cap <= config['DRIVE']['max_forward']:
            warn_tuning('Near-ball forward cap conflicts with a motor minimum or directional cap; output ceilings take priority and close movement may be weak')
        targets = [('AUTO', 'ball_only_target_cm')]
        if world_mode:
            targets.append(('WORLD_NAV', 'shoot_tof_cm'))
        for section, key in targets:
            target = _number(config[section][key], f'{section}.{key}', positive=True)
            if not max(tof['min_valid_cm'], tof['emergency_stop_cm']) <= target <= tof['max_valid_cm']:
                warn_tuning(f'{section}.{key} is outside the usable ToF target range; numeric target confirmation may be unavailable')

    if not world_mode:
        return

    world = config['WORLD_NAV']
    if world['score_method'] not in ('kick', 'push', 'auto'):
        raise ValueError('WORLD_NAV.score_method must be kick, push or auto')
    if type(world.get('search_direction', 1)) is not int or world.get('search_direction', 1) not in (-1, 1):
        raise ValueError('WORLD_NAV.search_direction must be -1 or 1')
    _number(world['push_forward'], 'WORLD_NAV.push_forward', minimum=0, maximum=1)
    for key in ('push_ball_tolerance', 'push_goal_tolerance', 'push_line_tolerance', 'push_near_forward'):
        _number(world[key], f'WORLD_NAV.{key}', minimum=0, maximum=1)
    for key in ('push_goal_loss_s', 'push_dropout_allowance_s'):
        _number(world[key], f'WORLD_NAV.{key}', minimum=0)
    for key in ('push_max_s', 'push_retry_pause_s', 'push_approach_max_s'):
        _number(world[key], f'WORLD_NAV.{key}', positive=True)
    if not floor <= world['push_forward'] <= cap:
        warn_tuning('Push throttle conflicts with a motor minimum or near-ball cap; the output cap takes priority and pushing may be weak')
    _number(world['game_round_s'], 'WORLD_NAV.game_round_s', minimum=0)
    _number(world['penalty_round_s'], 'WORLD_NAV.penalty_round_s', positive=True)

    _boolean(world['contact_enabled'], 'WORLD_NAV.contact_enabled')
    if world['contact_mode'] not in ('auto', 'blind'):
        raise ValueError('WORLD_NAV.contact_mode must be auto or blind')
    for key in ('contact_entry_cm', 'contact_range_slack_cm', 'contact_seat_s', 'contact_seat_timeout_s',
                'contact_min_approach_s', 'contact_attempt_s', 'contact_frame_max_age_s',
                'contact_reacquire_cm', 'contact_motion_gap_s'):
        _number(world[key], f'WORLD_NAV.{key}', positive=True)
    _number(world['contact_forward'], 'WORLD_NAV.contact_forward', minimum=0, maximum=1)
    if orbit_mode:
        _number(world['relative_orbit_max_cm'], 'WORLD_NAV.relative_orbit_max_cm', positive=True)
    if world['contact_entry_cm'] < config['TOF']['min_valid_cm']:
        warn_tuning('Contact entry is below the valid ToF minimum; numeric contact entry may be unavailable')
    elif orbit_mode and world['contact_entry_cm'] >= world['relative_orbit_max_cm']:
        warn_tuning('Contact entry reaches the orbit outer distance; contact and orbit transitions may overlap')
    if world['contact_reacquire_cm'] <= world['contact_entry_cm'] + world['contact_range_slack_cm']:
        warn_tuning('Contact reacquisition range overlaps the entry window; contact may be repeatedly acquired and lost')
    if not (world['contact_min_approach_s'] <= world['contact_seat_s'] <= world['contact_seat_timeout_s'] < world['contact_attempt_s']):
        warn_tuning('Contact timing windows overlap; the earliest live timeout still ends seating or the contact attempt')
    camera_age = _number(config['CAMERAS']['max_frame_age_s'], 'CAMERAS.max_frame_age_s', positive=True)
    if world['contact_frame_max_age_s'] > camera_age:
        warn_tuning('Contact frame age exceeds the camera age limit; the stricter live camera limit still applies')
    _integer(world['contact_confirm_frames'], 'WORLD_NAV.contact_confirm_frames')
    if world['contact_confirm_frames'] < 2:
        warn_tuning('Contact confirmation uses fewer than two frames; single-frame false detections are easier to accept')
    if not floor <= world['contact_forward'] <= cap:
        warn_tuning('Contact forward throttle conflicts with a motor minimum or near-ball cap; output ceilings take priority')

    # PK uses forward contact only. It does not need orbit, final corrections,
    # edge relocation or goal-pose feature readiness to start its attempt.
    if not orbit_mode:
        return

    for key, default, maximum in (
            ('goal_memory_max_age_s', .50, 1.0), ('goal_memory_settle_s', .12, .50),
            ('goal_memory_ball_shift_x', .08, .20), ('edge_relocate_max_s', 10.0, 15.0),
            ('edge_relocate_approach_s', .60, 2.0), ('edge_relocate_cooldown_s', 6.0, 60.0),
            ('edge_relocate_yaw_pulse_s', .08, .20)):
        _recommended_max(world.get(key, default), f'WORLD_NAV.{key}', maximum)
    if world.get('goal_memory_settle_s', .12) >= world.get('goal_memory_max_age_s', .50):
        warn_tuning('Goal memory expires before its settling period finishes; stationary goal-memory use may remain unavailable')
    _boolean(world.get('edge_relocate_enabled', True), 'WORLD_NAV.edge_relocate_enabled')
    if world.get('edge_relocate_approach_s', .60) >= world.get('edge_relocate_max_s', 10.0):
        warn_tuning('Edge approach duration reaches the total relocation deadline; the total deadline takes priority')
    _number(world.get('edge_relocate_yaw', world['max_final_yaw']), 'WORLD_NAV.edge_relocate_yaw', minimum=0, maximum=1)
    loc = config['LOCALIZATION']
    _boolean(loc.get('partial_goal_enabled', True), 'LOCALIZATION.partial_goal_enabled')
    for key, default, maximum in (
            ('partial_goal_seed_max_age_s', .8, 1.0), ('partial_goal_max_chain_s', 2.0, 3.0),
            ('partial_goal_max_position_jump_m', .20, .50), ('partial_goal_max_yaw_jump_deg', 12., 20.),
            ('partial_goal_max_reprojection_error_px', 2., 4.)):
        _recommended_max(loc.get(key, default), f'LOCALIZATION.{key}', maximum)
    if loc.get('partial_goal_seed_max_age_s', .8) > loc.get('partial_goal_max_chain_s', 2.):
        warn_tuning('Partial-goal seed age exceeds its total continuation lifetime; the lifetime still limits reuse')
    for key, default in (('final_align_pulse_min_s', .08), ('final_align_pulse_max_s', .16),
                         ('final_align_pause_s', .12), ('final_align_pulse_wall_s', .60),
                         ('final_align_no_progress_s', 2.5), ('final_align_progress_x', .03)):
        _number(world.get(key, default), f'WORLD_NAV.{key}', positive=True)
    if not (world.get('final_align_pulse_min_s', .08) <= world.get('final_align_pulse_max_s', .16) <=
            world.get('final_align_pulse_wall_s', .60) < world.get('final_align_no_progress_s', 2.5)):
        warn_tuning('Final alignment timing windows overlap; corrections may end early or repeat')
    if world.get('final_align_progress_x', .03) > 1:
        warn_tuning('Final alignment progress threshold exceeds normalized image width; progress may never be recognized')

    _boolean(world['rear_goal_scoring_enabled'], 'WORLD_NAV.rear_goal_scoring_enabled')
    for key in ('rear_goal_max_age_s', 'rear_goal_pose_max_age_s'):
        _number(world[key], f'WORLD_NAV.{key}', positive=True)
    goal_width = _number(config['FIELD']['goal_width_m'], 'FIELD.goal_width_m', positive=True)
    diameter = _number(config['FIELD']['ball_diameter_m'], 'FIELD.ball_diameter_m', positive=True)
    shot_margin = _number(world['rear_goal_shot_margin_m'], 'WORLD_NAV.rear_goal_shot_margin_m', minimum=0)
    partial_margin = _number(world.get('partial_goal_shot_margin_m', .12), 'WORLD_NAV.partial_goal_shot_margin_m', minimum=0)
    if goal_width <= diameter or shot_margin >= (goal_width - diameter) / 2:
        warn_tuning('Rear-goal dimensions/margin leave no scoring opening; rear-goal shot geometry cannot authorize a shot')
    if shot_margin + partial_margin >= (goal_width - diameter) / 2:
        warn_tuning('Partial-goal margins leave no scoring opening; partial-goal scoring may remain unavailable')
    _recommended_max(world['rear_goal_max_heading_error_deg'], 'WORLD_NAV.rear_goal_max_heading_error_deg', 20)
    _number(world['tof_mount_forward_m'], 'WORLD_NAV.tof_mount_forward_m')
    height = _number(world['tof_mount_height_m'], 'WORLD_NAV.tof_mount_height_m')
    if not 0 < height < diameter:
        warn_tuning('Horizontal ToF height misses the configured ball cross-section; metric ball-range verification may be unavailable')
    for key in ('search_yaw', 'max_path_forward', 'max_path_strafe', 'max_path_yaw',
                'max_final_forward', 'max_final_strafe', 'max_final_yaw',
                'relative_orbit_strafe', 'relative_orbit_yaw', 'relative_orbit_approach_forward',
                'relative_orbit_backoff_forward', 'edge_recovery_speed', 'max_clearance_speed'):
        _number(world[key], f'WORLD_NAV.{key}', minimum=0, maximum=1)
    ratio = world.get('relative_orbit_arc_ratio', .30)
    _recommended_max(ratio, 'WORLD_NAV.relative_orbit_arc_ratio', .50, positive=False)
    _boolean(world.get('relative_orbit_feedback_enabled', True), 'WORLD_NAV.relative_orbit_feedback_enabled')
    for key, default, maximum in (
            ('relative_orbit_feedback_deadband', .08, .60), ('relative_orbit_feedback_gain', .25, 1.0),
            ('relative_orbit_feedback_max_ratio', .10, .50)):
        _recommended_max(world.get(key, default), f'WORLD_NAV.{key}', maximum, positive=False)
    _number(world.get('relative_orbit_feedback_yaw_limit', 1.0), 'WORLD_NAV.relative_orbit_feedback_yaw_limit', minimum=0, maximum=1)
    wheel_ceiling = _number(config['DRIVE'].get('max_wheel_throttle', 1.0), 'DRIVE.max_wheel_throttle', minimum=0, maximum=1)
    orbit_floor = _number(world.get('relative_orbit_motor_minimum', .35), 'WORLD_NAV.relative_orbit_motor_minimum', minimum=0, maximum=1)
    if orbit_floor > wheel_ceiling:
        warn_tuning('Orbit preferred motor minimum exceeds the global wheel ceiling; the ceiling takes priority')

    if game_checks:
        from control import Motion
        from drivetrain import Drivetrain, limit_body
        drive = Drivetrain(config['MOTORS'], config['DRIVE'], config['MOTOR_HAT_I2C_ADDRESS'], armed=False)
        speed, yaw_limit = world['relative_orbit_strafe'], world['relative_orbit_yaw']
        yaw = min(yaw_limit, speed * ratio)

        def check_motion(request, limits, label, preferred_minimum=None):
            limited = limit_body(request, drive.cfg)
            plan = drive._wheel_plan(limited, 0., 0., wheel_ceiling, preferred_minimum, limits)
            if request == Motion() or limited != request or plan['required_scale'] > plan['cap_scale'] + 1e-9:
                warn_tuning(f'{label}: requested throttle/trim cannot meet every preferred motor minimum within the output caps; capped motion remains allowed, but a wheel may be too weak')

        limits = Motion(strafe=speed, yaw=yaw_limit)
        for side in (-1, 1):
            for request in (Motion(strafe=side * speed), Motion(strafe=side * speed, yaw=-side * yaw), Motion(yaw=side * yaw_limit)):
                check_motion(request, limits, 'Orbit tuning', orbit_floor)
        limits = Motion(strafe=world['max_final_strafe'], yaw=world['max_final_yaw'])
        for side in (-1, 1):
            for request in (Motion(strafe=side * limits.strafe), Motion(yaw=side * limits.yaw)):
                check_motion(request, limits, 'Final alignment tuning')
        if world.get('edge_relocate_enabled', True):
            limits = Motion(yaw=world.get('edge_relocate_yaw', world['max_final_yaw']))
            for side in (-1, 1):
                check_motion(Motion(yaw=side * limits.yaw), limits, 'Recovery centering tuning')

    hard, low, high = (world[key] for key in ('relative_orbit_hard_min_cm', 'relative_orbit_min_cm', 'relative_orbit_max_cm'))
    for key, value in (('relative_orbit_hard_min_cm', hard), ('relative_orbit_min_cm', low), ('relative_orbit_max_cm', high)):
        _number(value, f'WORLD_NAV.{key}', positive=True)
    if not max(config['TOF']['min_valid_cm'], config['TOF']['emergency_stop_cm']) <= hard < low < high:
        warn_tuning('Orbit distance thresholds overlap or conflict with ToF limits; orbit may reverse, wait or retry instead of circling')
    enter, leave = (world[key] for key in ('relative_orbit_center_enter', 'relative_orbit_center_exit'))
    for key, value in (('relative_orbit_center_enter', enter), ('relative_orbit_center_exit', leave)):
        _number(value, f'WORLD_NAV.{key}', positive=True, maximum=1)
    if leave >= enter:
        warn_tuning('Orbit centering exit tolerance is not smaller than entry tolerance; centering may switch states repeatedly')
    for key in ('relative_orbit_backoff_s', 'relative_orbit_retry_pause_s', 'relative_orbit_unstick_s',
                'relative_orbit_frame_max_age_s', 'relative_orbit_tof_max_age_s'):
        _number(world[key], f'WORLD_NAV.{key}', positive=True)
    frames = world['relative_orbit_recovery_frames']
    _integer(frames, 'WORLD_NAV.relative_orbit_recovery_frames')
    if frames < 2:
        warn_tuning('Orbit resumes with fewer than two fresh frames per camera; one transient frame may resume motion')
    _number(world['relative_orbit_recovery_s'], 'WORLD_NAV.relative_orbit_recovery_s', minimum=0)
    for key in ('robot_clearance_corridor_fraction', 'robot_exclusion_padding_fraction',
                'avoid_stop_hat_area_fraction', 'hat_lateral_min_area_fraction'):
        _number(world[key], f'WORLD_NAV.{key}', minimum=0, maximum=1)
    if game_checks:
        if any(color not in config['HSV_RANGES'] for color in config['GOAL_MARKER_COLORS'].values()):
            raise ValueError('GOAL_MARKER_COLORS must refer to defined HSV color names')
        if config['GOAL_MARKER_COLORS']['A'] == config['GOAL_MARKER_COLORS']['B']:
            warn_tuning('Goal marker colors are identical; goal order cannot be distinguished reliably')
        if hats_enabled and any(team['hat_color'] not in config['HSV_RANGES'] for team in config['TEAMS'].values()):
            raise ValueError('TEAMS hat colors must refer to defined HSV color names')
        if hats_enabled and config['TEAMS']['TEAM_0']['hat_color'] == config['TEAMS']['TEAM_1']['hat_color']:
            warn_tuning('Team hat colors are identical; opponent classification may be ambiguous')


def validate_relative_shot_ready(config, *, check_config=True) -> None:
    """Report camera readiness; live shot checks still require usable geometry."""
    if check_config:
        validate_config(config, game=True)
    if not config['CAMERAS']['front']['mount_verified']:
        warn_tuning('Front camera mount is unverified; autonomous shot geometry may remain unavailable')
    from localization import CameraGeometry
    camera = CameraGeometry.from_config('front', config['CAMERAS']['front'])
    if not camera.valid:
        warn_tuning('Front lens calibration is unavailable; live geometry checks can prevent autonomous kicking')


def validate_world_ready(config, *, check_config=True) -> None:
    """Report mapping prerequisites without blocking relative operation."""
    if check_config:
        validate_config(config, game=True)
    if not config['FIELD']['marker_geometry_verified']:
        warn_tuning('Field marker geometry is unverified; trusted mapped navigation may remain unavailable')
    from localization import CameraGeometry
    for name in ('front', 'rear'):
        camera = config['CAMERAS'][name]
        if not camera['mount_verified']:
            warn_tuning(f'{name.capitalize()} camera mount is unverified; its trusted metric geometry may remain unavailable')
        geometry = CameraGeometry.from_config(name, camera)
        if not geometry.valid:
            warn_tuning(f'{name.capitalize()} camera calibration is unavailable; its mapped geometry remains unavailable')
