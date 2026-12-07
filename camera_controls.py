from __future__ import annotations
from copy import deepcopy
import logging
import math
import re
import time

from software_white_balance import KEY as SOFTWARE_WB_KEY

LOG = logging.getLogger('soccer_robot.camera_controls')
USB_AUTO_WB_NAMES = ('white_balance_automatic', 'white_balance_temperature_auto',
                     'auto_white_balance')
USB_CONTROLS = set(USB_AUTO_WB_NAMES) | {
    'white_balance_temperature', 'brightness', 'contrast', 'saturation', 'hue',
    'gamma', 'gain', 'sharpness', 'backlight_compensation', 'auto_exposure',
    'exposure_time_absolute',
}
USB_FIXED = {'power_line_frequency': 2, 'exposure_dynamic_framerate': 0,
             'exposure_auto_priority': 0}
PI_SCALARS = {'AwbEnable', 'AeEnable', 'ExposureTime', 'AnalogueGain', 'Brightness',
              'Contrast', 'Saturation', 'Sharpness', 'ExposureValue'}
PI_ARRAYS = {'ColourGains', 'ColourCorrectionMatrix'}
LABELS = {
    'white_balance_temperature': 'White balance temperature (K)',
    'exposure_time_absolute': 'Exposure (100 us units)',
    'ExposureTime': 'Exposure (us)', 'AnalogueGain': 'Sensor analogue gain',
    'AwbEnable': 'Automatic white balance', 'AeEnable': 'Automatic exposure',
    'ColourGainRed': 'Red gain', 'ColourGainBlue': 'Blue gain',
}


def parse_v4l2_controls(output):
    """Parse list-ctrls-menus without assuming fixed ranges or menu choices."""
    specs, current = {}, None
    pattern = re.compile(r'^\s*([a-z][a-z0-9_]*)\s+0x[0-9a-fA-F]+\s+\(([^)]+)\)\s*:(.*)$')
    for line in (output or '').splitlines():
        match = pattern.match(line)
        if match:
            name, kind, tail = match.groups()
            numbers = {key: int(value) for key,value in
                       re.findall(r'\b(min|max|step|default|value)=(-?\d+)', tail)}
            if 'value' not in numbers:
                current = None
                continue
            flags = re.search(r'\bflags=(.*)$', tail)
            flag_text = flags.group(1) if flags else ''
            specs[name] = {'type': 'bool' if kind == 'bool' else 'menu' if 'menu' in kind else 'int',
                           'min': numbers.get('min', 0 if kind == 'bool' else numbers['value']),
                           'max': numbers.get('max', 1 if kind == 'bool' else numbers['value']),
                           'step': max(1, numbers.get('step', 1)),
                           'default': numbers.get('default', numbers['value']),
                           'value': numbers['value'], 'menu': {},
                           'inactive': 'inactive' in flag_text,
                           'read_only': 'read-only' in flag_text,
                           'label': LABELS.get(name, name.replace('_', ' ').capitalize())}
            current = name
        elif current:
            item = re.match(r'^\s*(-?\d+):\s*(.+)$', line)
            if item:
                specs[current]['menu'][int(item.group(1))] = item.group(2).strip()
    return specs


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_control_value(name, value, spec):
    if spec.get('read_only'):
        raise ValueError(f'{name} is read-only')
    kind = spec['type']
    if kind == 'bool':
        if type(value) not in (bool, int) or value not in (0, 1):
            raise ValueError(f'{name} must be on or off')
        return bool(value)
    if not _finite(value):
        raise ValueError(f'{name} requires a finite number')
    if kind in ('int', 'menu') and int(value) != value:
        raise ValueError(f'{name} requires an integer')
    if value < spec['min'] or value > spec['max']:
        raise ValueError(f'{name} must be within {spec["min"]}..{spec["max"]}')
    if kind == 'menu' and spec.get('menu') and int(value) not in spec['menu']:
        raise ValueError(f'{name}: unsupported menu choice {value}')
    step = spec.get('step', 1)
    if kind == 'int' and step > 1 and (int(value)-spec['min']) % step:
        raise ValueError(f'{name}: value must follow step {step}')
    return int(value) if kind in ('int','menu') else float(value)


def _matches(actual, expected):
    if isinstance(expected, (tuple, list)):
        return (isinstance(actual, (tuple, list)) and len(actual) == len(expected)
                and all(_matches(a,b) for a,b in zip(actual, expected)))
    if isinstance(expected, bool):
        return actual == expected
    return (_finite(actual) and _finite(expected)
            and abs(actual-expected) <= max(.02, abs(expected)*.02))


class CameraControlMixin:
    """Requires CameraStream's capture handles, locks, and v4l2 helper."""

    def _pi_capabilities(self):
        controls = getattr(self.picam, 'camera_controls', {}) if self.picam is not None else {}
        return controls if isinstance(controls, dict) else {}

    def _usb_specs(self):
        if self.usb_source is None:
            return {}
        output = self._run_v4l2('-d', str(self.usb_source), '--list-ctrls-menus')
        return parse_v4l2_controls(output)

    def _metadata_for_controls(self):
        # Once the continuous stream owns capture, use its associated metadata
        # rather than asking Picamera2 to race another capture_metadata request.
        if self._thread is not None and self._thread.is_alive():
            with self._lock:
                return deepcopy(self._metadata)
        if self.picam is not None and getattr(self, '_camera_started', False):
            metadata = self.picam.capture_metadata()
            return dict(metadata) if isinstance(metadata, dict) else {}
        return {}

    def control_specs(self):
        if self.picam is None:
            specs = {key:value for key,value in self._usb_specs().items()
                     if key in USB_CONTROLS and not value['read_only']}
            if 'exposure_time_absolute' in specs and self.cfg.get('fps'):
                # Native UVC exposure units are 100 us; keep a manual setting
                # inside the requested frame period, just like the Pi backend.
                spec = specs['exposure_time_absolute']
                spec['max'] = min(spec['max'],int(10000/self.cfg['fps']))
                if spec['max'] < spec['min']:
                    specs.pop('exposure_time_absolute')
            return specs
        caps = self._pi_capabilities()
        current = self.read_controls()
        specs = {}
        for name in PI_SCALARS:
            if name not in caps:
                continue
            bounds = caps[name]
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 3:
                continue
            lo, hi, default = bounds
            boolean = name in ('AwbEnable','AeEnable')
            if boolean:
                lo, hi = 0, 1
                default = True if default is None else bool(default)
                kind = 'bool'
            elif not (_finite(lo) and _finite(hi)):
                continue
            else:
                kind = 'int' if name == 'ExposureTime' else 'float'
                if name == 'ExposureTime':
                    hi = min(hi, int(round(1e6/self.cfg['fps'])))
                if hi < lo:
                    continue
                if default is None or not _finite(default):
                    default = min(hi,max(lo,1.0 if name in ('Contrast','Saturation','Sharpness','AnalogueGain') else 0.0))
            specs[name] = {'type': kind, 'min': lo, 'max': hi,
                           'step': 1 if kind in ('bool','int') else .01,
                           'default': default, 'value': current.get(name, default),
                           'label': LABELS.get(name,name), 'menu': {}, 'read_only': False,
                           'inactive': (name in ('ExposureTime','AnalogueGain') and current.get('AeEnable',True))}
        gain_info = caps.get('ColourGains')
        if isinstance(gain_info, (tuple, list)) and len(gain_info) == 3:
            lo, hi, default = gain_info
            for index,name in enumerate(('ColourGainRed','ColourGainBlue')):
                low = lo[index] if isinstance(lo,(tuple,list)) else lo
                high = hi[index] if isinstance(hi,(tuple,list)) else hi
                fallback = default[index] if isinstance(default,(tuple,list)) and len(default) == 2 else 1.0
                if not _finite(low) or not _finite(high):
                    continue
                if not _finite(fallback):
                    fallback = 1.0
                specs[name] = {'type':'float', 'min':max(.01,float(low)), 'max':float(high),
                               'step':.01, 'default':float(fallback), 'value':current.get(name,fallback),
                               'label':LABELS[name], 'menu':{}, 'read_only':False,
                               'inactive':False}
        return specs

    def read_controls(self):
        if self.picam is None:
            return self._usb_controls()
        caps = self._pi_capabilities()
        values = {}
        for name in PI_SCALARS:
            if name in caps and isinstance(caps[name], (tuple,list)) and len(caps[name]) == 3:
                default = caps[name][2]
                if default is not None:
                    values[name] = deepcopy(default)
        values.setdefault('AwbEnable',True)
        values.setdefault('AeEnable',True)
        values.update(deepcopy(self._requested_controls))
        metadata = self._metadata_for_controls()
        values.update({name:deepcopy(value) for name,value in metadata.items()
                       if name in PI_SCALARS | PI_ARRAYS | {'FrameDuration','ColourTemperature','Lux'}})
        gains = values.get('ColourGains')
        if isinstance(gains,(tuple,list)) and len(gains)==2:
            values['ColourGainRed'], values['ColourGainBlue'] = map(float,gains)
        else:
            values.setdefault('ColourGainRed',1.0)
            values.setdefault('ColourGainBlue',1.0)
        return values


    def _pi_array(self, name, value):
        caps = self._pi_capabilities()
        if name not in caps:
            raise ValueError(f'Pi camera does not expose writable {name}')
        length = 2 if name == 'ColourGains' else 9
        if not isinstance(value, (tuple,list)) or len(value) != length or any(not _finite(x) for x in value):
            raise ValueError(f'{name} needs {length} finite numbers')
        bounds = caps[name]
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 3:
            raise ValueError(f'Pi camera has no usable range for {name}')
        lo, hi, _ = bounds
        for index,element in enumerate(value):
            low = lo[index] if isinstance(lo,(tuple,list)) and len(lo)==length else lo
            high = hi[index] if isinstance(hi,(tuple,list)) and len(hi)==length else hi
            if (_finite(low) and element < low) or (_finite(high) and element > high):
                raise ValueError(f'{name} value outside advertised range')
            if name == 'ColourGains' and element <= 0:
                raise ValueError('Colour gains must be positive')
        return tuple(map(float,value))


    def _apply_pi(self, requested, wait=True):
        specs = self.control_specs()
        native = {}
        for name,value in requested.items():
            if name in PI_ARRAYS:
                native[name] = self._pi_array(name,value)
            elif name in specs:
                native[name] = validate_control_value(name,value,specs[name])
            else:
                raise ValueError(f'Unsupported Pi camera control: {name}')
        if 'ColourGainRed' in native or 'ColourGainBlue' in native:
            current = self.read_controls()
            native['ColourGains'] = self._pi_array('ColourGains',(
                native.pop('ColourGainRed',current['ColourGainRed']),
                native.pop('ColourGainBlue',current['ColourGainBlue'])))
        if 'ColourGains' in native:
            if requested.get('AwbEnable') is True:
                raise ValueError('Manual colour gains conflict with automatic white balance')
            if 'AwbEnable' not in self._pi_capabilities():
                raise ValueError('Pi camera does not expose writable AwbEnable')
            native['AwbEnable'] = False
        if ('ExposureTime' in native or 'AnalogueGain' in native) and native.get('AeEnable',self.read_controls().get('AeEnable',True)):
            raise ValueError('Disable automatic exposure before changing manual exposure or gain')
        if 'ColourCorrectionMatrix' in native and native.get('AwbEnable',self.read_controls().get('AwbEnable',True)):
            raise ValueError('Disable automatic white balance before setting the sensor colour matrix')
        # libcamera applies a request as a set; keep mode controls first as well
        # for backends which consume this mapping in insertion order.
        native = {name:native[name] for name in ('AwbEnable', 'AeEnable') if name in native} | native
        self.picam.set_controls(native)
        self._requested_controls.update(deepcopy(native))
        if wait and self._camera_started:
            observed = {k:v for k,v in native.items() if k in PI_ARRAYS or k in ('ExposureTime','AnalogueGain')}
            if observed:
                deadline = time.monotonic()+1.0
                while True:
                    metadata = self._metadata_for_controls()
                    if all(_matches(metadata.get(key),value) for key,value in observed.items()):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Pi control readback did not reach the requested values')
                    self._stop.wait(.02)
        return self.read_controls()


    def _apply_controls(self, values):
        """Internal startup path; before corrected frames can be published."""
        if not isinstance(values,dict) or not values:
            raise ValueError('Supply a nonempty control dictionary')
        if self.picam is not None:
            applied = self._apply_pi(values)
            saved = deepcopy(self.locked_settings)
            extra = saved.setdefault('picam_controls',{})
            for name in values:
                if name in PI_SCALARS or name == 'ColourCorrectionMatrix':
                    extra[name] = deepcopy(self._requested_controls[name])
            if any(name in values for name in ('ColourGainRed','ColourGainBlue','ColourGains')):
                saved['picam_colour_gains'] = list(self._requested_controls['ColourGains'])
                extra['AwbEnable'] = False
            if self._requested_controls.get('AwbEnable') is True:
                saved.pop('picam_colour_gains',None)
                saved.pop(SOFTWARE_WB_KEY,None)
                extra.pop('ColourCorrectionMatrix',None)
            if self._requested_controls.get('AeEnable') is True:
                extra.pop('ExposureTime',None)
                extra.pop('AnalogueGain',None)
            self.locked_settings = saved
            self._sync_software_white_balance()
            return applied
        specs = self.control_specs()
        native = {}
        for name,value in values.items():
            if name not in specs:
                raise ValueError(f'Unsupported USB camera control: {name}')
            native[name] = int(validate_control_value(name,value,specs[name]))
        current = self.read_controls()
        final = dict(current,**native)
        auto_key = next((key for key in USB_AUTO_WB_NAMES if key in final),None)
        if 'white_balance_temperature' in native and auto_key and final[auto_key]:
            raise ValueError('Disable automatic white balance before changing manual temperature')
        if 'exposure_time_absolute' in native and final.get('auto_exposure',1) != 1:
            raise ValueError('Disable automatic exposure before changing manual exposure time')
        if ('gain' in native and specs['gain'].get('inactive')
                and final.get('auto_exposure',1) != 1):
            raise ValueError('Disable automatic exposure before changing the inactive gain control')
        if not self._apply_usb_white_balance(native):
            raise RuntimeError('USB camera rejected the requested controls')
        applied = self.read_controls()
        if any(applied.get(key) != value for key,value in native.items()):
            raise RuntimeError('USB control readback differs from requested settings')
        saved = deepcopy(self.locked_settings)
        stored = saved.setdefault('v4l2_controls',{})
        stored.update(native)
        if auto_key and final[auto_key]:
            stored.pop('white_balance_temperature',None)
            saved.pop(SOFTWARE_WB_KEY,None)
        if final.get('auto_exposure',1) != 1:
            stored.pop('exposure_time_absolute',None)
        self.locked_settings = saved
        self._sync_software_white_balance()
        return applied


    def _restore_profile_settings(self, settings, wait=False):
        from color_profiles import validate_settings, validate_locked_white_balance
        validate_settings(settings)
        if SOFTWARE_WB_KEY in settings:
            validate_locked_white_balance(settings, self.cfg['type'])
        saved = deepcopy(settings)
        if self.picam is not None:
            if 'v4l2_controls' in saved:
                raise ValueError('USB controls cannot be applied to a Pi camera')
            values = deepcopy(saved.get('picam_controls',{}))
            if 'picam_colour_gains' in saved:
                values['AwbEnable'] = False
                values['ColourGains'] = saved['picam_colour_gains']
            if values:
                self._apply_pi(values,wait=wait)
        else:
            if 'picam_controls' in saved or 'picam_colour_gains' in saved:
                raise ValueError('Pi controls cannot be applied to a USB camera')
            values = deepcopy(saved.get('v4l2_controls',{}))
            for key in USB_FIXED:
                if key in values:
                    if values.pop(key) != USB_FIXED[key]:
                        raise ValueError(f'{key} conflicts with the fixed 60 Hz/frame timing policy')
                    specs = self._usb_specs()
                    if key not in specs or specs[key].get('read_only'):
                        raise ValueError(f'Unsupported saved USB camera control: {key}')
                    if self._usb_controls().get(key) != USB_FIXED[key]:
                        raise RuntimeError(f'Saved USB control {key} was not confirmed')
            if values:
                self._apply_controls(values)
        # Preserve the exact shape of an old profile for reference validation;
        # fixed device policy is applied separately and never inserted silently.
        self.locked_settings = saved
        self._sync_software_white_balance()

    def configure_fixed_controls(self):
        self.fixed_settings_status = {}
        if self.picam is not None:
            caps = self._pi_capabilities()
            flicker = {'AeFlickerMode':1, 'AeFlickerPeriod':8333}
            if all(name in caps for name in flicker):
                try:
                    self._validate_fixed_pi_ranges(flicker)
                    self.picam.set_controls(flicker)
                    self.fixed_settings_status['mains'] = '60 Hz requested (8333 us); AE flicker avoidance'
                except Exception as exc:
                    self.fixed_settings_status['mains'] = f'60 Hz request failed: {exc}'
            else:
                self.fixed_settings_status['mains'] = '60 Hz flicker controls unavailable on this Pi camera stack'
            if 'FrameDurationLimits' in caps:
                duration = int(round(1e6/self.cfg['fps']))
                try:
                    self._validate_fixed_pi_ranges({'FrameDurationLimits':(duration,duration)})
                    self.picam.set_controls({'FrameDurationLimits':(duration,duration)})
                    self.fixed_settings_status['frame_timing'] = f'Fixed frame duration requested: {duration} us'
                except Exception as exc:
                    self.fixed_settings_status['frame_timing'] = f'Fixed frame duration request failed: {exc}'
            else:
                self.fixed_settings_status['frame_timing'] = 'FrameDurationLimits unavailable; configured fps is a request'
        else:
            specs = self._usb_specs()
            for name,value in USB_FIXED.items():
                if name not in specs:
                    continue
                try:
                    checked = int(validate_control_value(name,value,specs[name]))
                    if not self._apply_usb_white_balance({name:checked}) or self._usb_controls().get(name) != checked:
                        raise RuntimeError('device did not confirm the requested value')
                    self.fixed_settings_status[name] = ('60 Hz verified' if name == 'power_line_frequency'
                                                        else 'Dynamic frame-rate changes disabled (verified)')
                except (ValueError,RuntimeError) as exc:
                    self.fixed_settings_status[name] = f'fixed control failed: {exc}'
            if 'power_line_frequency' not in specs:
                self.fixed_settings_status['power_line_frequency'] = '60 Hz control unavailable on this USB camera'
            if not any(name in specs for name in ('exposure_dynamic_framerate','exposure_auto_priority')):
                self.fixed_settings_status['frame_timing'] = 'Dynamic frame-rate control unavailable'
        for name,status in self.fixed_settings_status.items():
            if any(word in status.lower() for word in ('unavailable','failed')):
                LOG.warning('%s %s: %s',self.name,name,status)
            else:
                LOG.info('%s %s: %s',self.name,name,status)

    def _validate_fixed_pi_ranges(self, values):
        caps = self._pi_capabilities()
        for name,value in values.items():
            bounds = caps[name]
            if not isinstance(bounds,(tuple,list)) or len(bounds) != 3:
                raise ValueError(f'{name}: no usable supported range')
            lo,hi,_ = bounds
            items = value if isinstance(value,(list,tuple)) else (value,)
            for index,item in enumerate(items):
                lower = lo[index] if isinstance(lo,(tuple,list)) else lo
                upper = hi[index] if isinstance(hi,(tuple,list)) else hi
                if not (_finite(lower) and _finite(upper)) or not lower <= item <= upper:
                    raise ValueError(f'{name}: fixed value {item} is outside the supported range')
