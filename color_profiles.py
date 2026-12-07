from __future__ import annotations
import json
import math
import re
from copy import deepcopy
from pathlib import Path, PurePosixPath
from datetime import datetime

import config as C
from software_white_balance import KEY as SOFTWARE_WB_KEY, validate_gains

TARGETS = {
    'red': 'RED DODGEBALL',
    'yellow': 'YELLOW ROBOT HAT',
    'orange': 'ORANGE ROBOT HAT',
    'green': 'GREEN GOAL MARKER',
    'purple': 'PURPLE GOAL MARKER',
    'goal_gray': 'LIGHT GRAY FLOOR GOAL BOX (48 x 24 in)',
    'boundary_white': 'WHITE PVC PERIMETER / WHITE BOUNDARY TAPE',
}


# The original color_profiles.json remains the "default" lighting profile.
# Keep each named lighting profile self-contained (both cameras, HSV, fixed WB).
_ROOT = Path(__file__).resolve().parent
_PROFILE_OVERRIDE = None  # --profile applies to this process only
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}\Z")

USB_SETTINGS_CONTROLS = {
    'white_balance_automatic', 'white_balance_temperature_auto', 'auto_white_balance',
    'white_balance_temperature', 'brightness', 'contrast', 'saturation', 'hue', 'gamma',
    'gain', 'sharpness', 'backlight_compensation', 'auto_exposure',
    'exposure_time_absolute', 'power_line_frequency', 'exposure_dynamic_framerate',
    'exposure_auto_priority',
}
PI_SETTINGS_CONTROLS = {
    'AwbEnable', 'AeEnable', 'ExposureTime', 'AnalogueGain', 'Brightness', 'Contrast',
    'Saturation', 'Sharpness', 'ExposureValue', 'ColourCorrectionMatrix',
}


def validate_profile_name(name):
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise ValueError("Lighting profile names must be 1-40 letters, digits, '_' or '-', starting with a letter/digit")
    return name


def _path_for_name(name):
    validate_profile_name(name)
    if name == 'default':
        return _ROOT / C.COLOR_PROFILE_FILE
    return _ROOT / 'calibration' / 'lighting_profiles' / f'{name}.json'


def selection_path():
    return _ROOT / 'calibration' / 'active_lighting.txt'


def active_profile_name():
    if _PROFILE_OVERRIDE is not None:
        return _PROFILE_OVERRIDE
    selected = selection_path()
    if selected.exists():
        name = selected.read_text(encoding='utf-8').strip()
    else:
        name = getattr(C, 'DEFAULT_LIGHTING_PROFILE', 'default')
    return validate_profile_name(name)


def profile_path(name=None):
    name = active_profile_name() if name is None else validate_profile_name(name)
    path = _path_for_name(name)
    if name != 'default' and not path.is_file():
        raise FileNotFoundError(f'Lighting profile {name!r} not found at {path}. Copy your saved calibration directory or use --profile default.')
    return path


def set_active_profile(name):
    """Select for this Python process; does not change the saved selection."""
    global _PROFILE_OVERRIDE
    validate_profile_name(name)
    path = profile_path(name)  # Named profiles must exist and be readable.
    if path.exists():
        load_profile(path)
    _PROFILE_OVERRIDE = name
    return name


def load_profile(path=None):
    path = Path(path) if path is not None else profile_path()
    if not path.exists():
        return {'version': 1, 'cameras': {}}
    with path.open(encoding='utf-8') as f:
        profile = json.load(f)
    return _validate_profile(profile, path)


def _validate_profile(profile, path):
    """Validate parsed JSON; shared with narrowly scoped reference recovery."""
    if (not isinstance(profile, dict) or type(profile.get('version')) is not int
            or profile['version'] not in (1, 2, 3, 4)
            or not isinstance(profile.get('cameras'), dict)):
        raise ValueError(f'Invalid or unsupported color profile: {path}')
    for camera, entry in profile['cameras'].items():
        try:
            if camera not in ('front', 'rear'):
                raise ValueError('Unknown camera')
            if not isinstance(entry, dict) or not isinstance(entry.get('ranges', {}), dict):
                raise ValueError('Expected an object with per-color HSV ranges')
            for color, ranges in entry.get('ranges', {}).items():
                if color not in C.HSV_RANGES:
                    raise ValueError(f'Unknown calibrated color {color!r}')
                try:
                    validate_ranges(ranges)
                except ValueError as exc:
                    raise ValueError(f'{color}: {exc}') from exc
            validate_settings(entry.get('settings', {}))
            if SOFTWARE_WB_KEY in entry.get('settings', {}):
                if profile['version'] < 4:
                    raise ValueError('Software white balance requires color profile version 4')
                validate_locked_white_balance(entry['settings'], C.CAMERAS[camera]['type'])
            if settings_require_v3(entry.get('settings', {})) and profile['version'] < 3:
                raise ValueError('Expanded camera settings require color profile version 3')
            if 'reference' in entry:
                if profile['version'] < 2:
                    raise ValueError('Reference-card metadata requires color profile version 2')
                validate_reference(entry['reference'])
                reference = entry['reference']
                for key in ('baseline', 'capture'):
                    if (key in reference and SOFTWARE_WB_KEY in reference[key]['settings']
                            and profile['version'] < 4):
                        raise ValueError('Software white balance requires color profile version 4')
                    if (key in reference and settings_require_v3(reference[key]['settings'])
                            and profile['version'] < 3):
                        raise ValueError('Expanded camera settings require color profile version 3')
                record = reference.get('capture', reference['baseline'])
                if record['settings'] != entry.get('settings', {}):
                    raise ValueError('Reference card white balance differs from saved settings; refit or clear it')
        except ValueError as exc:
            raise ValueError(f'{path} ({camera}): {exc}') from exc
    return profile


def validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('Camera settings must be an object')
    if set(settings) - {'picam_colour_gains', 'picam_controls', 'v4l2_controls', SOFTWARE_WB_KEY}:
        raise ValueError('Unsupported camera settings fields')
    if SOFTWARE_WB_KEY in settings:
        validate_gains(settings[SOFTWARE_WB_KEY])
    if 'picam_colour_gains' in settings:
        gains = settings['picam_colour_gains']
        if (not isinstance(gains, (tuple, list)) or len(gains) != 2 or
                any(type(gain) not in (int, float) or not math.isfinite(gain)
                    or gain <= 0 for gain in gains)):
            raise ValueError('Pi Camera white balance requires two finite positive gains')
    if 'v4l2_controls' in settings:
        controls = settings['v4l2_controls']
        if not isinstance(controls, dict) or any(type(value) is not int
                                                 for value in controls.values()):
            raise ValueError('USB camera controls must be an object of integer values')
        if set(controls) - USB_SETTINGS_CONTROLS:
            raise ValueError('Unsupported USB camera control in saved settings')
    if 'picam_controls' in settings:
        controls = settings['picam_controls']
        if not isinstance(controls, dict) or set(controls) - PI_SETTINGS_CONTROLS:
            raise ValueError('Unsupported Pi Camera controls')
        for name, value in controls.items():
            if name in ('AwbEnable', 'AeEnable'):
                if type(value) is not bool:
                    raise ValueError(f'{name} requires a boolean')
            elif name == 'ColourCorrectionMatrix':
                if (not isinstance(value, (list, tuple)) or len(value) != 9 or
                        any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
                    raise ValueError('ColourCorrectionMatrix requires nine finite numbers')
            elif (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f'{name} requires a finite number')
            elif name == 'ExposureTime' and (type(value) is not int or value <= 0):
                raise ValueError('ExposureTime requires positive integer microseconds')
            elif name == 'AnalogueGain' and value <= 0:
                raise ValueError('AnalogueGain must be positive')
            elif name in ('Contrast', 'Saturation', 'Sharpness') and value < 0:
                raise ValueError(f'{name} must be nonnegative')
        if controls.get('AwbEnable') is True and 'picam_colour_gains' in settings:
            raise ValueError('Automatic white balance and fixed Pi gains cannot both be saved')


def settings_require_v3(settings):
    legacy_usb = {'white_balance_automatic', 'white_balance_temperature_auto',
                  'auto_white_balance', 'white_balance_temperature'}
    return bool(settings.get('picam_controls') or
                set(settings.get('v4l2_controls', {})) - legacy_usb)


def validate_ranges(ranges):
    if not isinstance(ranges, (list, tuple)) or not ranges:
        raise ValueError('At least one HSV range is required')
    result = []
    for interval in ranges:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            raise ValueError('Expected [lower HSV, upper HSV] range')
        lo, hi = interval
        if any(not isinstance(end, (tuple, list)) or len(end) != 3 for end in (lo, hi)):
            raise ValueError('HSV endpoints need three values')
        if any(type(x) is not int for x in list(lo) + list(hi)):
            raise ValueError('HSV endpoint values must be integers')
        if any(not (0 <= x <= m) for x, m in zip(list(lo)+list(hi), [179,255,255]*2)):
            raise ValueError('HSV endpoint value out of range')
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError('HSV lower must be <= upper; split hue wrap into two ranges')
        result.append((tuple(lo), tuple(hi)))
    return result


def has_calibrated_color(camera, color, path=None):
    """Do not enable gray-area detection using broad uncalibrated defaults."""
    if camera not in ('front', 'rear') or color not in TARGETS:
        raise ValueError('Unknown camera/color')
    return color in load_profile(path)['cameras'].get(camera, {}).get('ranges', {})


def ranges_for(camera, default=None, path=None):
    """Return a complete dict of validated ranges for one camera."""
    if camera not in ('front', 'rear'):
        raise ValueError('Camera must be front or rear')
    out = deepcopy(C.HSV_RANGES if default is None else default)
    for color, ranges in load_profile(path)['cameras'].get(camera, {}).get('ranges', {}).items():
        if color not in out:
            raise ValueError(f'Unrecognized calibrated color: {color}')
        out[color] = validate_ranges(ranges)
    return out


_REFERENCE_SIGNATURE_KEYS = {'type', 'index', 'width', 'height', 'fps',
                             'rotate_180', 'mirror', 'pixel_format'}
_REFERENCE_AUTO_WB = ('white_balance_automatic', 'white_balance_temperature_auto',
                     'auto_white_balance')


def camera_signature(cfg):
    """Capture settings affecting the measured card; mount pose is independent.

    A stable configured USB by-id path also records physical device identity.
    With index='auto', reusing the same physical camera remains the operator's
    responsibility because a replacement USB camera could also be the only one.
    """
    signature = {key: cfg[key] for key in ('type', 'index', 'width', 'height', 'fps')}
    signature.update(rotate_180=bool(cfg.get('rotate_180', False)),
                     mirror=bool(cfg.get('mirror', False)), pixel_format='BGR8')
    _validate_camera_signature(signature)
    return signature


def _validate_camera_signature(signature):
    if not isinstance(signature, dict) or set(signature) != _REFERENCE_SIGNATURE_KEYS:
        raise ValueError('Reference camera signature is incomplete or unsupported')
    if signature['type'] not in ('usb', 'picamera2') or signature['pixel_format'] != 'BGR8':
        raise ValueError('Reference camera type or pixel format is unsupported')
    if type(signature['index']) not in (str, int) or signature['index'] == '':
        raise ValueError('Reference camera index must be a device name or index')
    for dimension in ('width', 'height'):
        if type(signature[dimension]) is not int or signature[dimension] <= 0:
            raise ValueError('Reference image dimensions must be positive integers')
    if (type(signature['fps']) not in (int, float) or
            not math.isfinite(signature['fps']) or signature['fps'] <= 0):
        raise ValueError('Reference frame rate must be finite and positive')
    if any(type(signature[key]) is not bool for key in ('rotate_180', 'mirror')):
        raise ValueError('Reference orientation flags must be booleans')


def validate_locked_white_balance(settings, camera_type):
    validate_settings(settings)
    if camera_type == 'picamera2':
        if ('picam_colour_gains' not in settings or
                settings.get('picam_controls', {}).get('AwbEnable') is True):
            raise ValueError('Reference card requires locked Pi Camera white balance')
    else:
        controls = settings.get('v4l2_controls', {})
        auto_values = [controls[key] for key in _REFERENCE_AUTO_WB if key in controls]
        if (not auto_values or any(value != 0 for value in auto_values) or
                controls.get('white_balance_temperature', 0) <= 0):
            raise ValueError('Reference card requires locked USB white balance and temperature')


def validate_reference_record(record):
    """Validate a portable measurement record without opening its audit image."""
    if not isinstance(record, dict):
        raise ValueError('Reference measurement must be an object')
    image = record.get('image')
    if not isinstance(image, str) or '\\' in image:
        raise ValueError('Reference image must be a relative calibration/reference_cards path')
    parts = PurePosixPath(image).parts
    if (PurePosixPath(image).is_absolute() or '..' in parts or len(parts) < 3
            or parts[:2] != ('calibration', 'reference_cards')):
        raise ValueError('Reference image must be under calibration/reference_cards')
    stamp = record.get('captured_utc')
    try:
        parsed_stamp = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
        if parsed_stamp.tzinfo is None:
            raise ValueError('timezone missing')
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError('Reference capture time must include its timezone') from exc
    signature = record.get('camera_signature')
    _validate_camera_signature(signature)
    validate_locked_white_balance(record.get('settings'), signature['type'])
    samples = record.get('samples_bgr')
    if (not isinstance(samples, (list, tuple)) or len(samples) != 24 or
            any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in samples)):
        raise ValueError('Reference measurement requires 24 BGR triples')
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 255
           for row in samples for value in row):
        raise ValueError('Reference patches must contain finite BGR values from 0 to 255')
    return record


def validate_reference(reference):
    if (not isinstance(reference, dict) or reference.get('version') != 1
            or reference.get('chart') != 'colorchecker24'):
        raise ValueError('Invalid or unsupported reference-card calibration')
    validate_reference_record(reference.get('baseline'))
    if ('capture' in reference) != ('correction' in reference):
        raise ValueError('A reference correction and its capture must be saved together')
    if 'correction' in reference:
        if not isinstance(reference['correction'], dict):
            raise ValueError('Active reference correction must be an object')
        from color_reference import validate_correction
        validate_reference_record(reference['capture'])
        validate_correction(reference['correction'])
        if reference['capture']['camera_signature'] != reference['baseline']['camera_signature']:
            raise ValueError('Reference baseline and match use different camera configurations')
    return reference


def validate_reference_for_camera(reference, cfg, settings=None):
    """Reject a card captured with a different camera setup or white balance."""
    if reference is None:
        return
    validate_reference(reference)
    record = reference.get('capture', reference['baseline'])
    if record['camera_signature'] != camera_signature(cfg):
        raise ValueError('Camera capture settings changed since reference-card calibration; '
                         'clear and recapture the baseline for this camera setup')
    if settings is not None and settings != record['settings']:
        raise ValueError('Camera white balance differs from reference calibration; refit or clear it')
