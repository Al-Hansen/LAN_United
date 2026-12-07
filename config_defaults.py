from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import math
from config_validation import warn_tuning


# Algorithm-specific constants, retained at their tested V3.2 values.
# Parameters derived from user controls are deliberately absent here.
_DEFAULTS = {'MOTION_MODEL': {'enabled': False,
                              'file': 'calibration/motion_profile.json',
                              'current_voltage': None,
                              'voltage_compensation': False,
                              'response_delay_s': .12,
                              'orbit_radius_m': None},
 'DRIVE': {'pwm_frequency': 100,
           'decay_mode': 'slow',
           'command_deadzone': 0.025,
           'loop_hz': 30,
           'translation_start_minimum': None,
           'translation_running_minimum': None,
           'forward_start_minimum': None,
           'forward_running_minimum': None,
           'strafe_start_minimum': None,
           'strafe_running_minimum': None,
           'rotation_start_minimum': None,
           'rotation_running_minimum': None,
           'loop_fault_s': 0.35,
           'cache_motor_writes': True,
           'forward_ramp_enabled': True,
           'forward_accel_per_s': 2.0,
           'forward_decel_per_s': 3.0,
           'reversal_neutral_s': 0.15,
           'minimum_compensation': 'uniform',
           'infeasible_mix': 'preserve',
           'startup_boost_enabled': False,
           'startup_boost_s': 0.15},
 'TOF': {'recent_low_hold_s': 0.6,
         'startup_attempts': 3,
         'startup_retry_s': 0.20,
         'startup_timeout_s': 1.0,
         'push_contact_dropout_s': 0.5,
         'ball_center_tof_gate': 0.15,
         'min_ball_radius_for_close_tof_px': 25},
 'HSV_RANGES': {'red': [((0, 105, 75), (10, 255, 255)), ((170, 105, 75), (179, 255, 255))],
                'blue': [((90, 85, 60), (132, 255, 255))],
                'yellow': [((19, 90, 85), (36, 255, 255))],
                'green': [((37, 70, 50), (86, 255, 255))],
                'orange': [((5, 110, 85), (21, 255, 255))],
                'purple': [((130, 65, 45), (165, 255, 255))],
                'goal_gray': [((0, 0, 75), (179, 75, 195))],
                'boundary_white': [((0, 0, 170), (179, 85, 255))]},
 'VISION': {'ball_color': 'red',
            'ball_min_area_px': 110,
            'ball_min_radius_px': 7,
            'ball_min_circularity': 0.55,
            'ball_partial_enabled': True,
            'ball_partial_min_circularity': 0.3,
            'ball_partial_min_solidity': 0.72,
            'ball_partial_min_aspect': 0.3,
            'ball_partial_min_fill': 0.2,
            'ball_full_min_circularity': 0.72,
            'ball_full_min_fill': 0.76,
            'ball_full_min_aspect': 0.72,
            'ball_open_kernel': 3,
            'ball_close_kernel': 5,
            'ball_track_gate_fraction': 0.2,
            'ball_track_max_gap_s': 0.4,
            'ball_track_area_ratio_limit': 5.0,
            'ball_close_enabled': True,
            'ball_close_min_width_fraction': 0.3,
            'ball_contact_sliver_enabled': True,
            'ball_contact_sliver_min_width_fraction': 0.16,
            'ball_contact_sliver_sv_scale': 0.65,
            'ball_close_min_height_fraction': 0.1,
            'ball_close_min_area_fraction': 0.045,
            'ball_close_min_solidity': 0.68,
            'ball_close_min_fill': 0.4,
            'ball_close_bottom_margin_px': 3,
            'hat_min_area_px': 180,
            'hat_min_aspect': 0.70,
            'hat_max_aspect': 5.5,
            'hat_min_fill': 0.55,
            'hat_min_solidity': 0.78,
            'hat_confirm_area_fraction': 0.012,
            'hat_confirm_max_gap_s': 0.40,
            'hat_confirm_frames': 2,
            'hat_merge_gap_px': 10.0,
            'hat_max_y_fraction': 0.88,
            'object_bands': {'enabled': True,
                             'max_abs_pitch_deg': 3.0,
                             'hat_center': [0.3, 0.58],
                             'ball_center': [0.48, 1.0],
                             'hat_extent_check_enabled': True,
                             'hat_extent_y_min': 0.2,
                             'hat_extent_y_max': 0.65,
                             'hat_max_outside_fraction': 0.15,
                             'hat_extent_margin_px': 3,
                             'hat_extent_near_min_width_fraction': 0.3,
                             'hat_extent_near_min_aspect': 1.5,
                             'hat_extent_near_min_area_fraction': 0.035,
                             'show': True},
            'ball_hat_exclusion_scale': 1.1,
            'ball_hat_exclusion_padding_px': 6,
            'marker_min_area_px': 100,
            'marker_morph_kernel': 5,
            'marker_top_fraction': 0.98,
            'marker_min_aspect': 0.6,
            'marker_max_aspect': 1.6,
            'marker_y_tolerance': 0.14,
            'marker_min_horizontal_separation': 0.08,
            'marker_vertical_separation_fraction': 0.065,
            'marker_column_x_tolerance_fraction': 0.1,
            'marker_max_size_ratio': 6.0,
            'morph_kernel': 5,
            'goal_box_min_area_px': 450,
            'goal_box_min_bottom_fraction': 0.34,
            'goal_box_min_aspect': 0.3,
            'goal_box_max_aspect': 10.0,
            'goal_box_max_area_fraction': 0.78,
            'goal_box_min_contrast_v': 7,
            'goal_box_assoc_x_tolerance': 0.34,
            'goal_box_assoc_y_tolerance': 0.2,
            'goal_box_max_candidates': 2},
 'VISION_RUNTIME': {'threaded': True,
                    'adaptive_processing': True,
                    'rear_active_vision_hz': 20.0,
                    'native_hold_s': .60,
                    'cv_threads': 1,
                    'world_update_hz': 5.0,
                    'preview_hz': 5.0,
                    'map_display_hz': 5.0,
                    'display_process': True,
                    'power_monitor_s': 2.0,
                    'worker_poll_s': 0.002,
                    'startup_timeout_s': 8.0},
 'AUTO': {'search_yaw': 0.3,
          'rear_turn_yaw': 0.45,
          'approach_limit': 0.85,
          'strafe_limit': 0.7,
          'yaw_limit': 0.9,
          'goal_search_strafe': 0.24,
          'goal_search_switch_s': 1.2,
          'goal_search_timeout_s': 5.0,
          'ball_lost_timeout_s': 0.5,
          'target_standoff_cm': 10.0,
          'shoot_distance_tolerance_cm': 1.0,
          'ball_center_tolerance': 0.08,
          'ball_goal_tolerance': 0.08,
          'goal_center_tolerance': 0.09,
          'ready_hold_s': 0.5,
          'ball_confirm_s': 0.15,
          'ball_confirm_frames': 3,
          'ball_reacquire_s': 0.4,
          'ball_close_release_cm': 12.0,
          'ball_align_enter': 0.1,
          'ball_align_exit': 0.2,
          'ball_settle_s': 0.15,
          'ball_distance_confirm_s': 0.25,
          'ball_distance_samples': 3,
          'ball_max_frame_age_s': 0.25,
          'ball_yaw_kd': 0.0,
          'ball_yaw_motor_minimum': None,
          'ball_yaw_pulse_enabled': False,
          'ball_yaw_pulse_min_s': 0.08,
          'ball_yaw_pulse_max_s': 0.15,
          'ball_yaw_pause_s': 0.18,
          'ball_yaw_predict_s': 0.10,
          'ball_forward_kd': 0.0,
          'ball_range_jump_cm': 12.0,
          'ball_distance_tolerance_cm': 0.0,
          'ball_distance_release_cm': 4.0,
          'ball_arrival_undershoot_cm': 10.0,
          'ball_distance_stable_span_cm': 6.0,
          'hat_release_s': 0.2,
          'robot_clearance_corridor_fraction': 0.28,
          'robot_exclusion_padding_fraction': 0.08,
          'avoid_yaw': 0.16,
          'avoid_stop_hat_area_fraction': 0.035},
 'OPTICAL_FLOW': {'min_features': 16,
                  'min_motion_px': 0.7,
                  'sample_interval_s': 0.12,
                  'no_motion_period_s': 0.8,
                  'minimum_command': 0.06,
                  'boost_step': 0.015,
                  'max_boost': 0.12,
                  'minimum_clear_tof_cm': 85.0},
 'MOTION_PROGRESS': {'sample_interval_s': 0.12,
                     'cooldown_s': 1.0,
                     'minimum_command': 0.45,
                     'max_width': 160,
                     'min_features': 18,
                     'min_motion_px': 0.35},
 'LOCALIZATION': {'max_reprojection_error_px': 12.0,
                  'partial_goal_enabled': True,
                  'partial_goal_seed_max_age_s': 0.8,
                  'partial_goal_max_chain_s': 2.0,
                  'partial_goal_max_position_jump_m': 0.20,
                  'partial_goal_max_yaw_jump_deg': 12.0,
                  'partial_goal_max_reprojection_error_px': 2.0,
                  'max_camera_pitch_error_deg': 20.0,
                  'use_top_markers': True,
                  'marker_horizon_margin_deg': 2.0,
                  'max_camera_roll_error_deg': 15.0,
                  'mount_fit_max_error_px': 2.5,
                  'max_camera_height_error_m': 0.15,
                  'max_position_jump_m': 0.7,
                  'max_yaw_jump_deg': 55.0,
                  'min_consecutive_poses': 2,
                  'max_pose_age_s': 0.7,
                  'approx_centers_enabled': True,
                  'center_pair_min_sep_px': 16.0,
                  'center_pair_max_baseline_error_fraction': 0.25,
                  'center_pair_max_range_m': 3.0,
                  'approx_pose_max_age_s': 0.45,
                  'position_smoothing': 0.4,
                  'max_ball_age_s': 0.65,
                  'max_robot_age_s': 0.65,
                  'min_ball_range_m': 0.2,
                  'max_ball_range_m': 5.0,
                  'min_hat_range_m': 0.15,
                  'max_hat_range_m': 4.5,
                  'hat_approx_diameter_m': 0.2032,
                  'track_alpha': 0.65,
                  'track_velocity_alpha': 0.25,
                  'max_tracked_speed_m_s': 3.0},
 'PLANNER': {'grid_cell_m': 0.12,
             'behind_ball_distance_m': 0.52,
             'behind_ball_tolerance_m': 0.17,
             'waypoint_tolerance_m': 0.14,
             'ball_avoid_radius_m': 0.32,
             'robot_avoid_radius_m': 0.51,
             'path_recompute_s': 0.35},
 'WORLD_NAV': {'game_round_s': 0.0,
               'goal_memory_max_age_s': 0.50,
               'goal_memory_settle_s': 0.12,
               'goal_memory_ball_shift_x': 0.08,
               'partial_goal_shot_margin_m': 0.12,
               'edge_relocate_enabled': True,
               'edge_relocate_max_s': 10.0,
               'edge_relocate_approach_s': 0.60,
               'edge_relocate_cooldown_s': 6.0,
               'edge_relocate_yaw_pulse_s': 0.08,
               'final_align_pulse_min_s': 0.08,
               'final_align_pulse_max_s': 0.16,
               'final_align_pause_s': 0.12,
               'final_align_pulse_wall_s': 0.60,
               'final_align_no_progress_s': 2.5,
               'final_align_progress_x': 0.03,
               'relative_orbit_feedback_enabled': True,
               'relative_orbit_feedback_deadband': 0.08,
               'relative_orbit_feedback_gain': 0.25,
               'relative_orbit_feedback_max_ratio': 0.10,
               'relative_orbit_feedback_yaw_limit': 1.0,
               'penalty_round_s': 15.0,
               'push_max_s': 4.0,
               'push_approach_max_s': 5.0,
               'push_ball_tolerance': 0.35,
               'push_goal_tolerance': 0.40,
               'push_line_tolerance': 0.25,
               'push_near_forward': 0.65,
               'push_goal_loss_s': 1.5,
               'push_dropout_allowance_s': 1.5,
               'push_align_tolerance': 0.15,
               'push_confirm_s': 0.12,
               'pid_forward_kd': 0.0,
               'pid_strafe_kd': 0.0,
               'pid_yaw_kd': 0.0,
               'heading_error_translation_cutoff_deg': 50,
               'preapproach_heading_tolerance_deg': 12.0,
               'preapproach_heading_hold_s': 0.15,
               'goal_heading_tolerance_deg': 10,
               'rear_goal_scoring_enabled': True,
               'rear_goal_pose_max_age_s': 0.40,
               'rear_goal_shot_margin_m': 0.08,
               'rear_goal_max_heading_error_deg': 8.0,
               'ball_image_tolerance': 0.15,
               'goal_image_tolerance': 0.20,
               'ball_goal_alignment_tolerance': 0.18,
               'stability_time_s': 0.3,
               'shoot_distance_tolerance_cm': 1.0,
               'contact_enabled': True,
               'contact_mode': 'auto',
               'contact_entry_cm': 8.0,
               'contact_range_slack_cm': 2.0,
               'contact_seat_s': 0.20,
               'contact_seat_timeout_s': 0.60,
               'contact_min_approach_s': 0.04,
               'contact_confirm_frames': 2,
               'contact_attempt_s': 3.0,
               'contact_reacquire_cm': 12.0,
               'contact_motion_gap_s': 0.20,
               'tof_camera_difference_tolerance_m': 0.19,
               'post_shot_hold_s': 1.5,
               'shot_corridor_radius_m': 0.42,
               'shot_front_image_corridor_fraction': 0.25,
               'shot_front_hat_padding_fraction': 0.08,
               'allow_relative_shots': True,
               'relative_advance_without_goal': True,
               'relative_preaim_hold_s': 0.12,
               'scoring_missing_hold_s': 0.50,
               'relative_preaim_ball_tolerance': 0.15,
               'relative_preaim_goal_tolerance': 0.20,
               'relative_preaim_line_tolerance': 0.18,
               'relative_pose_reentry_hold_s': 0.25,
               'relative_ball_reacquire_s': 0.4,
               'relative_orbit_close_memory_s': 1.2,
               'relative_orbit_unstick_s': 0.35,
               'relative_orbit_arc_ratio': 0.30,
               'relative_orbit_center_enter': 0.22,
               'relative_orbit_center_exit': 0.1,
               'robot_clearance_corridor_fraction': 0.2,
               'robot_exclusion_padding_fraction': 0.04,
               'avoid_stop_hat_area_fraction': 0.06,
               'hat_lateral_min_area_fraction': 0.003,
               'hat_release_s': 0.1,
               'front_confirm_frames': 2,
               'front_confirm_s': 0.1,
               'route_flank_offset_m': 0.17,
               'max_route_candidates_per_plan': 5,
               'ball_clearance_step_m': 0.2,
               'replan_ball_displacement_m': 0.15,
               'no_progress_timeout_s': 2.5,
               'progress_distance_m': 0.07,
               'progress_heading_deg': 7.0,
               'progress_min_command': 0.07,
               'final_view_search_timeout_s': 2.5,
               'shot_guard_replan_s': 2.0,
               'denied_kick_retry_s': 1.0,
               'post_shot_retry_s': 4.0,
               'post_shot_moved_m': 0.4,
               'max_shots_same_ball': 2},
 'HAT_AVOIDANCE': {'enabled': True,
                   'dimensions_verified': False,
                   'allow_ball_approach': True,
                   'reject_outside_field': True,
                   'hat_width_min_m': 0.18,
                   'hat_width_max_m': 0.23,
                   'min_visible_width_fraction': 0.7,
                   'range_error_fraction': 0.35,
                   'range_error_m': 0.1,
                   'opponent_radius_m': 0.27,
                   'max_frame_age_s': 0.25,
                   'max_pose_age_s': 0.4,
                   'max_relative_speed_m_s': 3.0,
                   'pose_error_m': 0.2,
                   'pose_yaw_error_deg': 10.0,
                   'min_hat_fill': 0.65,
                   'min_hat_width_px': 12.0,
                   'border_margin_px': 3,
                   'ball_center_gate': 0.1,
                   'ball_min_confidence': 0.65,
                   'separation_extra_m': 0.1},
 'SURVEY': {'directory': 'calibration/field_survey',
            'max_drive_fraction': 1.0,
            'default_drive_fraction': 0.5,
            'min_drive_fraction': 0.5,
            'frame_max_age_s': 0.35,
            'max_camera_skew_s': 0.18,
            'still_before_capture_s': 0.7,
            'loop_hz': 20,
            'vision_interval_s': 0.12}}


_SETTING_KEYS = {
    'SPEED': {'motor_minimum', 'motor_maximum', 'forward', 'strafe', 'yaw',
              'travel', 'travel_yaw', 'recovery', 'orbit_motor_minimum',
              'orbit_strafe', 'orbit_yaw', 'orbit_arc_ratio',
              'precision_yaw', 'precision_strafe', 'near_approach',
              'translation_start_minimum', 'translation_running_minimum',
              'rotation_start_minimum', 'rotation_running_minimum',
              'forward_start_minimum','forward_running_minimum','strafe_start_minimum','strafe_running_minimum'},
    'DISTANCE': {'ball_cm', 'orbit_min_cm', 'orbit_max_cm', 'obstacle_cm', 'stop_margin_cm'},
    'TIMING': {'camera_max_age_s', 'range_max_age_s', 'resume_frames',
               'resume_s', 'backoff_s', 'retry_pause_s'},
    'GAME': {'score_method', 'round_duration_s', 'penalty_duration_s',
             'search_direction', 'verify_movement', 'stall_timeout_s'},
    'VISION_SETTINGS': {'hats_enabled', 'object_scale', 'rear_max_vision_hz', 'hat_min_area_px', 'hat_max_area_px',
                        'adaptive_processing', 'rear_active_vision_hz'},
}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_settings(settings):
    if not isinstance(settings, Mapping):
        raise ValueError('Settings must be a mapping of named configuration sections')
    unknown = set(settings) - set(_SETTING_KEYS)
    missing = set(_SETTING_KEYS) - set(settings)
    if missing:
        raise ValueError(f'Missing configuration sections: {sorted(missing)}')
    if unknown:
        warn_tuning(f'Ignoring unknown configuration sections: {sorted(unknown, key=str)}')
    for section, expected in _SETTING_KEYS.items():
        given = settings[section]
        if not isinstance(given, Mapping):
            raise ValueError(f'{section} must be a dictionary')
        unknown, missing = set(given) - expected, expected - set(given)
        if section == 'SPEED':
            missing -= {'orbit_motor_minimum', 'orbit_strafe', 'orbit_yaw', 'orbit_arc_ratio',
                        'precision_yaw', 'precision_strafe', 'near_approach',
                        'translation_start_minimum', 'translation_running_minimum',
                        'rotation_start_minimum', 'rotation_running_minimum',
                        'forward_start_minimum','forward_running_minimum','strafe_start_minimum','strafe_running_minimum'}
        if section == 'VISION_SETTINGS':
            missing -= {'hats_enabled', 'adaptive_processing', 'rear_active_vision_hz'}
        if missing:
            missing_paths = [f'{section}.{key}' for key in sorted(missing)]
            raise ValueError(f'Missing settings: {missing_paths}')
        if unknown:
            unknown_paths = [f'{section}.{key}' for key in sorted(unknown, key=str)]
            warn_tuning(f'Ignoring unknown settings: {unknown_paths}')
    for key, value in settings['SPEED'].items():
        if key not in _SETTING_KEYS['SPEED']:
            continue
        if key == 'orbit_arc_ratio':
            if not _finite(value) or value < 0:
                raise ValueError('SPEED.orbit_arc_ratio must be finite and nonnegative')
        elif (key in ('precision_yaw', 'precision_strafe', 'near_approach') or
              key.endswith('_minimum') and key.startswith(('translation_', 'rotation_', 'forward_', 'strafe_'))) and value is None:
            continue  # automatic precision tuning from the selected minimum
        elif not _finite(value) or not 0 <= value <= 1:
            raise ValueError(f'SPEED.{key} must be finite and in [0,1]')
    speed = settings['SPEED']
    if speed['motor_minimum'] > speed['motor_maximum']:
        warn_tuning('Motor minimum exceeds motor maximum; the maximum wins and low wheels may stall')
    if speed.get('orbit_motor_minimum', min(.35, speed['motor_minimum'])) > speed['motor_maximum']:
        warn_tuning('Orbit motor minimum exceeds motor maximum; the maximum wins and low wheels may stall')
    if speed.get('orbit_arc_ratio', .30) > .50:
        warn_tuning('SPEED.orbit_arc_ratio is above 0.50; expect a tight turn, with configured yaw and wheel caps still applied')
    for key, value in settings['DISTANCE'].items():
        if key not in _SETTING_KEYS['DISTANCE']:
            continue
        if not _finite(value) or value < 0 or (key != 'stop_margin_cm' and value == 0):
            raise ValueError(f'DISTANCE.{key} must be finite and positive (margin may be zero)')
    timing = settings['TIMING']
    for key in ('camera_max_age_s', 'range_max_age_s', 'backoff_s', 'retry_pause_s'):
        if not _finite(timing[key]) or timing[key] <= 0:
            raise ValueError(f'TIMING.{key} must be finite and positive')
    if type(timing['resume_frames']) is not int or timing['resume_frames'] < 1:
        raise ValueError('TIMING.resume_frames must be a positive integer')
    if timing['resume_frames'] < 2:
        warn_tuning('TIMING.resume_frames is below two; vision resume still uses two distinct frames per camera')
    if not _finite(timing['resume_s']) or timing['resume_s'] < 0:
        raise ValueError('TIMING.resume_s must be finite and nonnegative')
    game = settings['GAME']
    if game['score_method'] not in ('auto', 'kick', 'push'):
        raise ValueError('GAME.score_method must be auto, kick or push')
    if not _finite(game['round_duration_s']) or game['round_duration_s'] < 0:
        raise ValueError('GAME.round_duration_s must be finite and nonnegative; 0 means no round timer')
    if not _finite(game['penalty_duration_s']) or game['penalty_duration_s'] <= 0:
        raise ValueError('GAME.penalty_duration_s must be finite and positive')
    if type(game['search_direction']) is not int or game['search_direction'] not in (-1, 1):
        raise ValueError('GAME.search_direction must be -1 or 1')
    if type(game['verify_movement']) is not bool:
        raise ValueError('GAME.verify_movement must be True or False')
    if not _finite(game['stall_timeout_s']) or game['stall_timeout_s'] <= 0:
        raise ValueError('GAME.stall_timeout_s must be finite and positive')
    vision = settings['VISION_SETTINGS']
    if type(vision.get('hats_enabled', True)) is not bool:
        raise ValueError('VISION_SETTINGS.hats_enabled must be True or False')
    if not _finite(vision['object_scale']) or vision['object_scale'] not in (.5, .75, 1.):
        raise ValueError('VISION_SETTINGS.object_scale must be 0.5, 0.75 or 1.0')
    hz = vision['rear_max_vision_hz']
    if hz is not None and (not _finite(hz) or hz <= 0):
        raise ValueError('VISION_SETTINGS.rear_max_vision_hz must be positive or None')
    if type(vision.get('adaptive_processing', True)) is not bool:
        raise ValueError('VISION_SETTINGS.adaptive_processing must be True or False')
    active_hz = vision.get('rear_active_vision_hz', 20.)
    if active_hz is not None and (not _finite(active_hz) or active_hz <= 0):
        raise ValueError('VISION_SETTINGS.rear_active_vision_hz must be positive or None')
    if not vision.get('hats_enabled', True):
        return
    minimum = vision['hat_min_area_px']
    if not _finite(minimum) or minimum <= 0:
        raise ValueError('VISION_SETTINGS.hat_min_area_px must be finite and positive')
    if minimum > 640*480:
        warn_tuning('VISION_SETTINGS.hat_min_area_px exceeds the image area; hats will not be detected at this threshold')
    area = vision['hat_max_area_px']
    if area is not None and not _finite(area):
        raise ValueError('VISION_SETTINGS.hat_max_area_px must be None or a finite number')


def _optional_override_schema(path, runtime):
    """Known optional runtime keys, including camera-specific band refinements."""
    if len(path) == 2 and path[0] == 'MOTORS':
        return {'running_min_forward': None, 'running_min_reverse': None}
    if len(path) == 2 and path[0] == 'CAMERAS' and path[1] in ('front', 'rear'):
        # Either camera can change connection type or provide a per-camera band.
        return {**runtime['CAMERAS']['front'], **runtime['CAMERAS']['rear'],
                'object_bands': runtime['VISION']['object_bands'],
                'horizon_y_fraction': None, 'queue': False, 'buffer_count': 4,
                'ignore_locked_color_profile': False, 'ignore_color_correction': False,
                'ignore_software_white_balance': False, 'timestamp_margin_s': None}
    if len(path) == 3 and path[0] == 'CAMERAS' and path[2] == 'object_bands':
        return runtime['VISION']['object_bands']
    return {}


def _merge_overrides(target, changes, runtime, path=()):
    if not isinstance(changes, Mapping):
        raise ValueError(f'Override {".".join(path) or "root"} must be a dictionary')
    optional = _optional_override_schema(path, runtime)
    for key, value in changes.items():
        label = '.'.join((*path, str(key)))
        if key not in target and key not in optional:
            warn_tuning(f'Ignoring unknown advanced setting: {label}; check the spelling if this was intended to change behavior')
            continue
        reference = target[key] if key in target else optional[key]
        if isinstance(reference, Mapping):
            if not isinstance(value, Mapping):
                raise ValueError(f'Override {label} must be a dictionary')
            if key not in target:
                # Per-camera overrides inherit unspecified properties from the
                # common vision policy at use time, rather than freezing a copy.
                target[key] = {}
            _merge_overrides(target[key], value, runtime, (*path, key))
        else:
            if isinstance(value, Mapping):
                raise ValueError(f'Override {label} must be a value, not a dictionary')
            target[key] = deepcopy(value)


def build_config(settings, hardware, overrides=None):
    """Expand shared controls into independent runtime dictionaries.

    ``settings`` contains SPEED, DISTANCE, TIMING, GAME and VISION_SETTINGS.
    ``hardware`` may be ``vars(robot_hardware)``. Expert overrides are applied
    last; unknown paths are reported and ignored. Normal tuning uses shared controls.
    No input or module default is mutated, and no hardware is initialized.
    """
    _check_settings(settings)
    if not isinstance(hardware, Mapping):
        raise ValueError('Hardware configuration must be a mapping')
    required_hardware = ('MOTOR_HAT_I2C_ADDRESS', 'MOTOR_WIRING', 'GPIO', 'DIGITAL',
                         'TOF_DEVICE', 'CAMERA_COMMON', 'CAMERA_VIEWS', 'KICKER',
                         'FIELD', 'TEAMS', 'GOAL_MARKER_COLORS', 'PID', 'TOF_MOUNT_FORWARD_M')
    missing = [name for name in required_hardware if name not in hardware]
    if missing:
        raise ValueError(f'Missing hardware configuration: {", ".join(missing)}')
    speed, distance, timing, game, vision = (settings[name] for name in (
        'SPEED', 'DISTANCE', 'TIMING', 'GAME', 'VISION_SETTINGS'))
    # The operator chooses the usable minimum. Keep legacy speeds at .50 and
    # above; use lower precision requests only when a lower floor is selected.
    floor = speed['motor_minimum']
    orbit_floor = speed.get('orbit_motor_minimum', min(.35, floor))
    # None preserves old configurations, including legacy per-wheel overrides.
    # Once an axis pair is selected it is shared by all four motors.
    axis_floors = {}
    for axis in ('translation', 'forward', 'strafe', 'rotation'):
        start = speed.get(axis + '_start_minimum')
        run = speed.get(axis + '_running_minimum')
        if start is not None or run is not None:
            inherited = axis_floors.get('translation', (floor,floor)) if axis in ('forward','strafe') else (floor,floor)
            start = inherited[0] if start is None else start
            run = start if run is None else run
            if run > start:
                warn_tuning(f'{axis} running minimum exceeds starting minimum; using the starting value for running')
                run = start
            axis_floors[axis] = (start, run)
    translation_floor = axis_floors.get('forward', axis_floors.get('translation', (floor, floor)))[0]
    strafe_floor = axis_floors.get('strafe', axis_floors.get('translation', (floor, floor)))[0]
    rotation_floor = axis_floors.get('rotation', (floor, floor))[0]
    orbit_turn_floor = axis_floors.get('rotation', (orbit_floor, orbit_floor))[0]
    movement_floor = min(floor, orbit_floor, *(v for pair in axis_floors.values() for v in pair))
    def precision(cap, minimum):
        return min(cap, max(minimum, .05, cap*min(1., minimum/.50)))
    def selected(key, automatic, cap):
        value = speed.get(key)
        return min(cap, automatic if value is None else value)
    precision_yaw = selected('precision_yaw', precision(speed['yaw'], rotation_floor), speed['yaw'])
    precision_strafe = selected('precision_strafe', precision(speed['strafe'], strafe_floor), speed['strafe'])
    near_approach = selected('near_approach', speed['forward'] if translation_floor >= .50 else
                             min(speed['forward'], max(.05, 1.2*translation_floor)), speed['forward'])
    orbit_yaw = speed.get('orbit_yaw', min(.35, speed['yaw']))
    orbit_center_yaw = selected('precision_yaw', precision(orbit_yaw, orbit_turn_floor), orbit_yaw)
    runtime = deepcopy(_DEFAULTS)
    for axis, (start, run) in axis_floors.items():
        runtime['DRIVE'][axis + '_start_minimum'] = start
        runtime['DRIVE'][axis + '_running_minimum'] = run
    runtime['COLOR_PROFILE_FILE'] = 'calibration/color_profiles.json'
    for name in ('MOTOR_HAT_I2C_ADDRESS', 'GPIO', 'DIGITAL', 'KICKER', 'FIELD',
                 'TEAMS', 'GOAL_MARKER_COLORS', 'PID'):
        runtime[name] = deepcopy(hardware[name])
    runtime['KICKER'].setdefault('reload_after_shot', False)
    runtime['KICKER'].pop('limit_debounce_s', None)  # digital inputs own their actual debounce

    runtime['MOTORS'] = deepcopy(hardware['MOTOR_WIRING'])
    for wheel in runtime['MOTORS'].values():
        wheel.setdefault('min_forward', speed['motor_minimum'])
        wheel.setdefault('min_reverse', speed['motor_minimum'])
        wheel.setdefault('running_min_forward', wheel['min_forward'])
        wheel.setdefault('running_min_reverse', wheel['min_reverse'])
    runtime['DRIVE'].update({name: speed['motor_maximum'] for name in (
        'max_forward', 'max_backward', 'max_strafe_left', 'max_strafe_right',
        'max_yaw_cw', 'max_yaw_ccw', 'max_test_throttle')})

    tof = runtime['TOF']
    tof.update(deepcopy(hardware['TOF_DEVICE']))
    tof.update(max_sample_age_s=timing['range_max_age_s'],
               emergency_stop_cm=tof['min_valid_cm'],
               obstacle_stop_cm=distance['obstacle_cm'], stop_margin_cm=distance['stop_margin_cm'],
               near_speed_distance_cm=distance['orbit_max_cm'], ball_near_max_forward=speed['forward'])
    runtime['CAMERAS'] = {
        name: {**deepcopy(hardware['CAMERA_COMMON']), **deepcopy(hardware['CAMERA_VIEWS'][name])}
        for name in ('front', 'rear')}
    runtime['CAMERAS']['max_frame_age_s'] = timing['camera_max_age_s']

    runtime['VISION']['hats_enabled'] = vision.get('hats_enabled', True)
    runtime['VISION']['hat_min_area_px'] = vision['hat_min_area_px']
    runtime['VISION']['hat_max_area_px'] = vision['hat_max_area_px']
    runtime['VISION_RUNTIME'].update(object_scale=vision['object_scale'],
        rear_max_vision_hz=vision['rear_max_vision_hz'],
        adaptive_processing=vision.get('adaptive_processing', True),
        rear_active_vision_hz=vision.get('rear_active_vision_hz', 20.),
        fresh_resume_frames=max(2, timing['resume_frames']), fresh_resume_s=timing['resume_s'])
    runtime['AUTO'].update(search_direction=game['search_direction'],
        approach_limit=speed['forward'], strafe_limit=speed['strafe'], yaw_limit=speed['yaw'],
        search_yaw=speed['yaw'], rear_turn_yaw=speed['yaw'],
        avoid_yaw=min(runtime['AUTO']['avoid_yaw'], speed['yaw']),
        ball_max_frame_age_s=timing['camera_max_age_s'],
        target_shoot_cm=distance['ball_cm'], ball_only_target_cm=distance['ball_cm'],
        stop_margin_cm=distance['stop_margin_cm'], recent_low_hold_s=tof['recent_low_hold_s'],
        ball_forward_min=near_approach, ball_yaw_motor_minimum=(rotation_floor if 'rotation' in axis_floors else min(.35, floor)),
        ball_range_max_age_s=timing['range_max_age_s'],
        ball_emergency_stop_cm=tof['emergency_stop_cm'],
        edge_recovery_speed=speed['recovery'], push_forward=speed['forward'],
        push_contact_cm=distance['obstacle_cm'], min_valid_cm=tof['min_valid_cm'],
        recovery_forward_cutoff_cm=distance['obstacle_cm'] + distance['stop_margin_cm'],
        ball_recovery_distance_cm=distance['orbit_max_cm'],
        ball_recovery_speed=speed['recovery'], ball_recovery_s=timing['backoff_s'],
        ball_recovery_pause_s=timing['retry_pause_s'],
        rear_max_frame_age_s=timing['camera_max_age_s'])
    runtime['MOTION_PROGRESS'].update(enabled=game['verify_movement'],
        no_motion_period_s=game['stall_timeout_s'], frame_max_age_s=timing['camera_max_age_s'],
        minimum_command=min(.45, max(.025, .90*movement_floor)))

    runtime['WORLD_NAV'].update(
        score_method=game['score_method'], search_direction=game['search_direction'],
        game_round_s=game['round_duration_s'], penalty_round_s=game['penalty_duration_s'],
        stop_margin_cm=distance['stop_margin_cm'], recent_low_hold_s=tof['recent_low_hold_s'],
        push_forward=speed['forward'], push_retry_pause_s=timing['retry_pause_s'],
        push_contact_cm=distance['obstacle_cm'], push_contact_dropout_s=tof['push_contact_dropout_s'],
        contact_forward=speed['forward'],
        contact_frame_max_age_s=min(timing['camera_max_age_s'], .25),
        min_valid_cm=tof['min_valid_cm'], search_yaw=speed['yaw'],
        max_path_forward=speed['travel'], max_path_strafe=speed['travel'], max_path_yaw=speed['travel_yaw'],
        max_final_forward=speed['forward'], max_final_strafe=speed['strafe'], max_final_yaw=speed['yaw'],
        final_align_yaw_speed=precision_yaw, final_align_strafe_speed=precision_strafe,
        relative_orbit_center_yaw=orbit_center_yaw, near_approach_forward=near_approach,
        shoot_tof_cm=distance['ball_cm'], tof_mount_forward_m=hardware['TOF_MOUNT_FORWARD_M'],
        tof_mount_height_m=hardware.get('TOF_MOUNT_HEIGHT_M', .03),
        rear_goal_max_age_s=timing['camera_max_age_s'],
        relative_center_ball_for_tof=tof['ball_center_tof_gate'],
        relative_min_ball_radius_px=tof['min_ball_radius_for_close_tof_px'],
        relative_orbit_min_cm=distance['orbit_min_cm'], relative_orbit_max_cm=distance['orbit_max_cm'],
        relative_orbit_hard_min_cm=tof['emergency_stop_cm'],
        relative_orbit_strafe=speed.get('orbit_strafe', speed['strafe']),
        relative_orbit_arc_ratio=speed.get('orbit_arc_ratio', .30),
        relative_orbit_motor_minimum=speed.get('orbit_motor_minimum', min(.35, speed['motor_minimum'])),
        relative_orbit_yaw=speed.get('orbit_yaw', min(.35, speed['yaw'])),
        relative_orbit_approach_forward=speed['forward'],
        relative_orbit_backoff_forward=min(speed['recovery'], max(.25, 1.2*translation_floor)) if translation_floor < .50 else speed['recovery'],
        edge_reposition_speed=min(speed['recovery'], max(.35, 1.2*translation_floor)) if translation_floor < .50 else speed['recovery'],
        edge_reverse_speed=min(speed['recovery'], max(.25, 1.2*translation_floor)) if translation_floor < .50 else speed['recovery'],
        relative_orbit_backoff_s=timing['backoff_s'], relative_orbit_retry_pause_s=timing['retry_pause_s'],
        relative_orbit_frame_max_age_s=timing['camera_max_age_s'],
        relative_orbit_tof_max_age_s=timing['range_max_age_s'],
        relative_orbit_recovery_frames=max(2, timing['resume_frames']), relative_orbit_recovery_s=timing['resume_s'],
        search_frame_max_age_s=timing['camera_max_age_s'], edge_recovery_speed=speed['recovery'],
        edge_relocate_yaw=speed['yaw'],
        route_retry_pause_s=timing['retry_pause_s'], max_clearance_speed=speed['recovery'])
    runtime['HAT_AVOIDANCE']['own_front_extent_m'] = runtime['FIELD']['robot_radius_m']

    if overrides is not None:
        _merge_overrides(runtime, overrides, runtime)
    if (_finite(runtime['AUTO']['ball_yaw_motor_minimum']) and
            runtime['AUTO']['ball_yaw_motor_minimum'] > rotation_floor and rotation_floor < .35):
        warn_tuning('AUTO.ball_yaw_motor_minimum overrides the lower shared motor minimum; remove the old override or set it to your tested yaw floor')
    # Normalize optional HAT tuning before validation, calibration metadata
    # and hardware construction all see the same effective configuration.
    for axis in ('translation','forward','strafe','rotation'):
        start_key, run_key = axis+'_start_minimum', axis+'_running_minimum'
        start, run = runtime['DRIVE'].get(start_key), runtime['DRIVE'].get(run_key)
        if start is None and run is None:
            continue
        if not _finite(start) or not 0 <= start <= 1:
            if start is not None:
                warn_tuning(f'DRIVE.{start_key} invalid; using shared motor_minimum')
            start = floor
        if not _finite(run) or not 0 <= run <= 1:
            if run is not None:
                warn_tuning(f'DRIVE.{run_key} invalid; using starting minimum')
            run = start
        if run > start:
            warn_tuning(f'DRIVE.{run_key} exceeds starting minimum; using starting minimum')
        runtime['DRIVE'].update({start_key:start,run_key:min(start,run)})
    for key, default in (('rear_max_vision_hz',10.),('rear_active_vision_hz',20.)):
        value = runtime['VISION_RUNTIME'].get(key,default)
        if value is not None and (not _finite(value) or value <= 0):
            warn_tuning(f'VISION_RUNTIME.{key} invalid; using {default:g} Hz')
            runtime['VISION_RUNTIME'][key] = default
    if type(runtime['VISION_RUNTIME']['adaptive_processing']) is not bool:
        warn_tuning('VISION_RUNTIME.adaptive_processing invalid; using True')
        runtime['VISION_RUNTIME']['adaptive_processing'] = True
    loop_hz = runtime['DRIVE'].get('loop_hz', 30)
    if not _finite(loop_hz) or loop_hz <= 0:
        warn_tuning('Invalid DRIVE.loop_hz; using 30 Hz')
        runtime['DRIVE']['loop_hz'] = 30
    elif loop_hz > 60:
        warn_tuning('DRIVE.loop_hz above 60 Hz; actual cadence may be limited by I2C and vision workload')
    freq = runtime['DRIVE']['pwm_frequency']
    if not _finite(freq) or not 25 <= freq <= 1600:
        warn_tuning('DRIVE.pwm_frequency outside 25..1600 Hz; using 100 Hz')
        runtime['DRIVE']['pwm_frequency'] = 100
    if runtime['DRIVE']['decay_mode'] not in ('slow', 'fast'):
        warn_tuning('DRIVE.decay_mode must be slow or fast; using slow')
        runtime['DRIVE']['decay_mode'] = 'slow'
    neutral = runtime['DRIVE'].get('reversal_neutral_s', .15)
    if _finite(neutral) and 0 <= neutral < .15:
        warn_tuning('DRIVE.reversal_neutral_s is below 0.15s; using the 0.15s motor direction-change pause')
        runtime['DRIVE']['reversal_neutral_s'] = .15
    area = runtime['VISION'].get('hat_max_area_px')
    if _finite(area) and _finite(runtime['VISION']['hat_min_area_px']) and area < runtime['VISION']['hat_min_area_px']:
        warn_tuning('VISION.hat_max_area_px is below hat_min_area_px; ignoring the maximum area filter')
        runtime['VISION']['hat_max_area_px'] = None
    # This is a physical wheel-output ceiling, not an expert directional override.
    runtime['DRIVE']['max_wheel_throttle'] = speed['motor_maximum']
    runtime['DRIVE']['max_test_throttle'] = min(runtime['DRIVE']['max_test_throttle'], speed['motor_maximum'])
    # A preferred motor floor must not erase orbit yaw before the mixer sees it.
    # Keep the configured yaw caps; the drivetrain caps the complete wheel
    # vector together and reports any unattainable minimum as a warning.
    nav, drive, motors = runtime['WORLD_NAV'], runtime['DRIVE'], runtime['MOTORS']
    for key, cap_key in (('final_align_yaw_speed', 'max_final_yaw'),
                         ('final_align_strafe_speed', 'max_final_strafe'),
                         ('relative_orbit_center_yaw', 'relative_orbit_yaw'),
                         ('near_approach_forward', 'max_final_forward')):
        v = nav[key]
        if not _finite(v) or not 0 <= v <= 1:
            warn_tuning(f'WORLD_NAV.{key} invalid; using {cap_key}')
            v = nav[cap_key]
        nav[key] = min(v, nav[cap_key])
    feedback_limit = nav['relative_orbit_feedback_yaw_limit']
    if not _finite(feedback_limit) or not 0 <= feedback_limit <= 1:
        raise ValueError('WORLD_NAV.relative_orbit_feedback_yaw_limit must be finite and in [0,1]')
    trims_valid = all(_finite(m['trim']) and m['trim'] > 0 for m in motors.values())
    nav['relative_orbit_feedback_yaw_limit'] = min(feedback_limit,
        drive['max_yaw_cw'], drive['max_yaw_ccw'], nav['relative_orbit_yaw'])
    if trims_valid:
        forward_floor = max(m['min_reverse' if m['invert'] else 'min_forward']/m['trim']
                            for m in motors.values())
        reverse_floor = max(m['min_forward' if m['invert'] else 'min_reverse']/m['trim']
                            for m in motors.values())
        shared = drive.get('forward_start_minimum')
        if shared is None:
            shared = drive.get('translation_start_minimum')
        if shared is not None:
            # For either longitudinal direction all wheels use the shared
            # starting PWM, while the calibrated trims still affect body PWM.
            forward_floor = reverse_floor = max(shared/m['trim'] for m in motors.values())
        largest_trim = max(m['trim'] for m in motors.values())
        # Powered-time counters observe applied PWM, not measured movement.
        # A preferred floor above an output cap must not make their threshold
        # unreachable after the driver accepts the capped request.
        forward_floor = min(forward_floor, drive['max_forward'], tof['ball_near_max_forward'],
                            min(drive['max_wheel_throttle'], tof['ball_near_max_forward']) / largest_trim)
        reverse_floor = min(reverse_floor, drive['max_backward'],
                            drive['max_wheel_throttle'] / largest_trim)
    else:
        # The existing motor validator reports the malformed trim clearly.
        nav['relative_orbit_feedback_yaw_limit'], forward_floor, reverse_floor = 0., 1., 1.
    nav.update(contact_forward_ramp_enabled=drive['forward_ramp_enabled'],
               contact_forward_accel_per_s=drive['forward_accel_per_s'],
               contact_start_forward_min=min(forward_floor, nav['contact_forward'], nav['push_forward']))
    # Recovery timers account for applied output using the final motor setup.
    # They must include ramp/reversal time without buying a fresh budget on
    # each control tick. Derive both directions; asymmetric wheel floors and
    # trims can make reverse start at a different body throttle from forward.
    for recovery in (runtime['AUTO'], nav):
        recovery.update(
            recovery_forward_ramp_enabled=drive['forward_ramp_enabled'],
            recovery_forward_accel_per_s=drive['forward_accel_per_s'],
            recovery_forward_decel_per_s=drive['forward_decel_per_s'],
            recovery_forward_start_min=forward_floor,
            recovery_reverse_start_min=reverse_floor,
            recovery_reversal_pause_s=drive['reversal_neutral_s'])
    return runtime
