MOTOR_HAT_I2C_ADDRESS = 0x60

# A wheel may override min_forward/min_reverse here; otherwise SPEED.motor_minimum is used.
MOTOR_WIRING = {'FL': {'channel': 1, 'invert': True, 'trim': 1.0},
 'FR': {'channel': 2, 'invert': False, 'trim': 1.0},
 'RL': {'channel': 3, 'invert': True, 'trim': 1.0},
 'RR': {'channel': 4, 'invert': False, 'trim': 1.0}}

# Enable BCM13; no front sled/unspool switch; rear return limit BCM23.
GPIO = {'ir_front_left': 21,
 'ir_front_right': 20,
 'ir_rear_left': 22,
 'ir_rear_right': 27,
 'team_switch': 6,
 'penalty_mode': 5,
 'sled_limit': None,  # removed; GPIO24 is unused
 'return_limit': 23,
 'run_enable': 13,
 'field_reset': None}

# Maintain switches ON close to GND. DIGITAL.release_debounce_s also governs the limits.
DIGITAL = {'ir_active_low': True,
 'ir_pull_up': True,
 'limit_active_low': True,
 'limit_pull_up': True,
 'team_pull_up': True,
 'team_low_selects': 'TEAM_1',
 'team_high_selects': 'TEAM_0',
 'penalty_mode_pull_up': True,
 'penalty_mode_active_low': True,
 'run_enable_active_low': True,
 'run_enable_pull_up': True,
 'field_reset_pull_up': True,
 'field_reset_active_low': True,
 'run_enable_debounce_s': 0.08,
 'release_debounce_s': 0.04}

# Sensor hardware/range validity; min_valid_cm also supplies the hard motion clearance floor.
TOF_DEVICE = {'i2c_address': 41,
 'distance_mode': 2,
 'timing_budget_ms': 50,
 'min_valid_cm': 4.0,
 'max_valid_cm': 360.0,
 'median_filter_size': 3}

TOF_MOUNT_FORWARD_M = 0.10  # sensor optical origin ahead of robot center
TOF_MOUNT_HEIGHT_M = 0.03   # sensor optical origin above floor; points straight forward

# Shared capture/mount defaults; any field may be overridden in one CAMERA_VIEWS entry.
CAMERA_COMMON = {'width': 640,
 'height': 480,
 'fps': 20,
 'rotate_180': True,
 'mirror': False,
 'lens_model': 'fisheye',
 'pitch_down_deg': 0.0,
 'mount_right_m': 0.0,
 'mount_height_m': 0.24765}

# Front is USB, rear is Pi camera. Keep separate calibration and verification for each mount.
CAMERA_VIEWS = {'front': {'type': 'usb',
           'index': 'auto',
           'nominal_horizontal_fov_deg': 103.0,
           'nominal_diagonal_fov_deg': 130.0,
           'calibration_file': 'calibration/front.json',
           'yaw_offset_deg': 0.0,
           'mount_forward_m': 0.127,
           'mount_verified': True},
 'rear': {'type': 'picamera2',
          'index': 0,
          'queue': False,
          'buffer_count': 4,
          'nominal_horizontal_fov_deg': None,
          'nominal_diagonal_fov_deg': None,
          'nominal_fov_deg_unspecified_axis': 160.0,
          'calibration_file': 'calibration/rear.json',
          'yaw_offset_deg': 180.0,
          'mount_forward_m': -0.127,
          'mount_verified': True}}

# Hardware PWM: spool channel0/BCM18, linkage channel1/BCM19; pulse values are microseconds.
KICKER = {'pwm_chip': 0,
 'pwm_hz': 50,
 'spool_pwm_channel': 0,
 'linkage_pwm_channel': 1,
 'spool_stop_us': 1500,
 'spool_unspool_us': 1000,
 'spool_rewind_us': 2000,
 'linkage_release_us': 1400,
 'linkage_latch_us': 1600,
 'linkage_move_s': 0.4,
 'unspool_duration_s': 1.0,  # override in config.py
 'rewind_timeout_s': 5.0,
 'finish_pause_s': 0.3}

# Mapped geometry is measured from field/robot centers; it is distinct from ToF sensor-face clearance.
FIELD = {'width_m': 2.4384,
 'length_m': 3.6576000000000004,
 'corner_chamfer_m': 0.3048,
 'goal_width_m': 1.2191999999999998,
 'goal_height_m': 0.6095999999999999,
 'goal_depth_m': 0.30479999999999996,
 'goal_box_width_m': 1.2191999999999998,
 'goal_box_depth_m': 0.6095999999999999,
 'marker_side_m': 0.1016,
 'marker_center_x_m': 0.5588,
 'marker_bottom_center_z_m': 0.0508,
 'marker_top_center_z_m': 0.6095999999999999,
 'marker_y_offset_from_field_end_m': 0.0,
 'marker_geometry_verified': True,
 'ball_diameter_m': 0.17779999999999999,
 'robot_boundary_margin_m': 0.27,
 'robot_radius_m': 0.23}

GOAL_MARKER_COLORS = {'A': 'purple', 'B': 'green'}

# Team switch selects marker order and attack goal.
TEAMS = {'TEAM_0': {'name': 'YELLOW',
            'hat_color': 'yellow',
            'attack_goal_order': ('A', 'B'),
            'attack_goal': 'north'},
 'TEAM_1': {'name': 'ORANGE',
            'hat_color': 'orange',
            'attack_goal_order': ('B', 'A'),
            'attack_goal': 'south'}}

# Axis gains; world navigation uses proportional corrections with its zero derivative overrides.
PID = {'forward': {'kp': 0.75, 'ki': 0.0, 'kd': 0.08, 'i_limit': 0.35, 'out_limit': 1.0},
 'strafe': {'kp': 0.75, 'ki': 0.0, 'kd': 0.08, 'i_limit': 0.35, 'out_limit': 1.0},
 'yaw': {'kp': 0.65, 'ki': 0.0, 'kd': 0.06, 'i_limit': 0.35, 'out_limit': 1.0}}
