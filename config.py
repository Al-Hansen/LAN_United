VERSION = "6.0 Lite"
CONFIG_REVISION = "consolidated-30"

ENABLE_DRIVE = True
ENABLE_KICKER = True
ENABLE_ADAPTIVE_MIN = False  # experimental automatic motor-minimum adjustment
DEFAULT_LIGHTING_PROFILE = "default"  # saved active profile / --profile takes precedence

SPEED = {
    "motor_minimum": 0.10,  # preferred starting PWM; caps win if this cannot be reached
    # Shared optional axis floors; None inherits legacy motor_minimum.
    # A running floor is a minimum, NOT a speed cap. Test reliable values first.
    "translation_start_minimum": None,
    "translation_running_minimum": None,
    "forward_start_minimum": 0.10,
    "forward_running_minimum": 0.10,
    "strafe_start_minimum": 0.20,
    "strafe_running_minimum": 0.20,
    "rotation_start_minimum": 0.10,
    "rotation_running_minimum": 0.10,
    "motor_maximum": 1.00,  # hard PWM ceiling on EVERY drive wheel, after mixing
    "precision_yaw": 0.18,  # automatic from motor floor; optional explicit cap
    "precision_strafe": 0.22,  # automatic from motor floor; optional explicit cap
    "near_approach": 0.15,  # automatic near-ball approach throttle; not the push speed
    "orbit_motor_minimum": 0.20,  # legacy orbit floor; explicit shared axis floors take precedence
    "orbit_strafe": 0.75,    # nominal sideways throttle; no upward scaling
    "orbit_yaw": 0.50,      # pure centering turn needs torque; also caps ratio-derived arc yaw
    "orbit_arc_ratio": 0.08, # inward yaw / strafe; 0 = separate timed turns
    "forward": 0.90,       # latest supplied run; approach, push and near-forward wheel cap
    "strafe": 0.65,        # general sideways limit; actual throttle for final correction pulses
    "yaw": 0.55,           # BALL/CENTER and game search/final yaw cap
    "travel": 0.70,        # mapped forward/sideways caps
    "travel_yaw": 0.60,    # mapped yaw cap
    "recovery": 0.65,      # inward edge escape, reverse retreat and mapped ball clearance
}

DISTANCE = {
    "ball_cm": 5.0,        # calibrated valid kicking position; confirmed contact may later return None
    "orbit_min_cm": 10.0,  # circling clearance above contact; regain space below this
    "orbit_max_cm": 20.0,  # orbit outside limit; also start the near-forward speed cap
    "obstacle_cm": 7.0,    # ordinary object clearance; also near-contact push threshold
    "stop_margin_cm": 1.0, # retains the supplied V3.20 run: ordinary cutoff=8cm, ball cutoff=6cm
}

TIMING = {
    "camera_max_age_s": 0.40,  # game, orbit and movement verification
    "range_max_age_s": 0.25,   # actual ToF sample age; not a camera-only orbit timeout
    "resume_frames": 2,        # distinct fresh frames from EACH camera
    "resume_s": 0.15,          # sustained fresh evidence after an outage
    "backoff_s": 0.60,         # ordinary backoff; edge escape also allows ramp startup/braking
    "retry_pause_s": 0.25,     # orbit, push and route reassessment pause
}

GAME = {
    "score_method": "auto",   # auto: kick when armed, otherwise push; also kick / push
    "round_duration_s": 0.0,  # 0 = game round runs until enable OFF; positive = stop and wait at deadline
    "penalty_duration_s": 15.0,  # each penalty round starts its own timer when enable turns ON
    "search_direction": 1,    # +1 right, -1 left; shared with BALL/CENTER search
    "verify_movement": True,
    "stall_timeout_s": 1.50,  # supported still-scene duration before a recovery attempt
}

VISION_SETTINGS = {
    "hats_enabled": True,       # False disables both cameras' hat detection in every mode
    "object_scale": 0.5,          # ball/hat analysis; goal geometry stays native
    "adaptive_processing": True,  # state-dependent rear rate and native shot verification
    "rear_max_vision_hz": 10.0,   # background cap when adaptive; fixed cap otherwise
    "rear_active_vision_hz": 20.0,  # search, orbit, recovery and rear-goal use
    "hat_min_area_px": 2000,     # close-only hats, native 640x480 contour pixels
    "hat_max_area_px": None,     # optional diagnostic contour limit
}

DEBUG = {
    "show_cameras": False,
    "show_detections": True,
    "status_interval_s": 1.0,
    "log_to_file": False,
    "log_path": "robot_telemetry.jsonl",
    "show_map": False,
    "map_debug_panel": True,
}

# Optional expert exceptions use internal section/key names. Most tuning uses
# the controls above. Forward/reverse ramp; strafe and yaw remain direct.
# An explicit override takes precedence over a shared control.
ADVANCED_OVERRIDES = {
    "KICKER": {
        "unspool_duration_s": 2.5,  # timed payout; no front limit switch
        "linkage_latch_us": 1500,
        "linkage_release_us": 2000,
        "linkage_move_s": 0.2,
        "reload_after_shot": True,
    },
    "MOTION_MODEL": {
        "enabled": False,  # fill a measured profile and opt in after calibration
        "file": "calibration/motion_profile.json",
        "current_voltage": None,  # manual motor battery measurement, V
        "voltage_compensation": False,
        "response_delay_s": 0.12,  # conservative initial response delay estimate
        "orbit_radius_m": None,  # optional robot-center to ball radius
    },
    "DRIVE": {
        "pwm_frequency": 100,  # try 50 or 200 if low speed is unsatisfactory
        "decay_mode": "slow",  # slow current decay improves low-speed torque
        "loop_hz": 30,  # target; actual measured rate depends on Pi workload
        "startup_boost_s": 0.15,  # hold starting floor before permitting lower running floor
        "forward_ramp_enabled": True,
        "forward_accel_per_s": 2.0,  # normalized throttle per second; lower = gentler
        "forward_decel_per_s": 3.0,  # planned slowing; safety stops remain immediate
    },
    "WORLD_NAV": {
        # Measured mount: horizontal, on the robot centerline. Edit geometry here.
        "tof_mount_forward_m": 0.10,  # forward from robot center; raw ToF stays sensor-relative
        "tof_mount_height_m": 0.03,   # optical center above the floor
        "rear_goal_scoring_enabled": True,  # shared kick/push fallback from rear goal geometry
        # Contact handling supports either stationary ToF mount.
        # auto accepts calibrated ball_cm and keeps confirmed contact through compression dropout.
        # blind deliberately seats beyond the numeric target when that mount cannot measure contact.
        "contact_mode": "auto",
        "contact_entry_cm": 8.0,  # base near-entry bound; expands to include the ball_cm firing window
        "contact_seat_s": 0.20,   # powered seating budget, plus one bounded ramp-start allowance
        "ball_image_tolerance": 0.15,  # shared kick/push normalized image tolerance
        "goal_image_tolerance": 0.20,
        "ball_goal_alignment_tolerance": 0.18,
        "relative_preaim_hold_s": 0.12,
        "scoring_missing_hold_s": 0.50,
    },
    "VISION": {
        "marker_min_area_px": 60,
        "marker_min_aspect": 0.40,
        "marker_max_aspect": 2.20,
        "marker_min_horizontal_separation": 0.05,
        "marker_y_tolerance": 0.18,
        "marker_max_size_ratio": 9.0,
        "marker_morph_kernel": 3,
    },
    "AUTO": {
        # BALL/CENTER yaw floor automatically follows min(0.35, motor_minimum).
        # Set ball_yaw_motor_minimum here only if a separate tested floor is needed.
        "ball_yaw_kd": 0.03,
        "ball_yaw_pulse_enabled": True,
        "ball_yaw_pulse_min_s": 0.08,
        "ball_yaw_pulse_max_s": 0.15,
        "ball_yaw_pause_s": 0.18,
        "ball_yaw_predict_s": 0.10,
    },
    "PID": {
        "forward": {"kp": 0.75, "ki": 0.0, "kd": 0.08},
        "strafe": {"kp": 0.75, "ki": 0.0, "kd": 0.08},
        "yaw": {"kp": 0.65, "ki": 0.0, "kd": 0.06},
    },
}


# Build runtime settings.
# Do not edit the generated AUTO, WORLD_NAV, TOF, etc. here.
import robot_hardware as _hardware
from config_defaults import build_config as _build_config

_settings = {name: globals()[name] for name in (
    "SPEED", "DISTANCE", "TIMING", "GAME", "VISION_SETTINGS")}
_runtime = _build_config(_settings, vars(_hardware), ADVANCED_OVERRIDES)
globals().update(_runtime)
del _settings, _runtime, _build_config, _hardware


def validate_config(game: bool = False) -> None:
    from config_validation import validate_config as _validate
    _validate(globals(), game=game)


def validate_relative_shot_ready() -> None:
    from config_validation import validate_relative_shot_ready as _validate
    _validate(globals())


def validate_world_ready() -> None:
    from config_validation import validate_world_ready as _validate
    _validate(globals())
