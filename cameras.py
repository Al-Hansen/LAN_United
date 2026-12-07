from __future__ import annotations
from threading import Event, Lock, Thread
from copy import deepcopy
import time
from pathlib import Path
import logging
import subprocess
import re
import math

from color_profiles import (load_profile, validate_reference_for_camera,
                            validate_locked_white_balance)
from camera_controls import CameraControlMixin, USB_AUTO_WB_NAMES, _matches
from software_white_balance import KEY as SOFTWARE_WB_KEY, IDENTITY, prepare_lut, apply_lut

LOG = logging.getLogger("soccer_robot.cameras")


def boot_clock_offset():
    """Map Linux CLOCK_BOOTTIME metadata to Python's monotonic control clock."""
    if hasattr(time, 'CLOCK_BOOTTIME'):
        try:
            before = time.monotonic()
            boot = time.clock_gettime(time.CLOCK_BOOTTIME)
            after = time.monotonic()
            return max(0., boot-(before+after)/2.)
        except OSError:
            pass
    return 0.


def picamera_timestamp(metadata, delivered, *, boot_offset=0., fallback_delay=0.):
    """Conservative first-pixel exposure estimate, on control clock.

    Picamera2 describes SensorTimestamp as first-pixel readout; subtract the
    reported exposure. libcamera's clock is CLOCK_BOOTTIME. A stale valid
    timestamp remains stale. Missing metadata has a labeled estimated age;
    malformed present metadata is rejected rather than restamped as fresh.
    """
    if 'SensorTimestamp' not in metadata:
        return delivered-fallback_delay, 'Pi delivery estimate (no sensor timestamp)'
    sensor = float(metadata['SensorTimestamp']) / 1e9 - boot_offset
    exposure = float(metadata.get('ExposureTime', 0.0)) / 1e6
    stamp = sensor - exposure
    if (not math.isfinite(sensor) or not math.isfinite(exposure) or
            exposure < 0 or stamp <= 0 or sensor > delivered+.001):
        raise ValueError('invalid Pi camera sensor clock/exposure')
    return min(stamp, delivered), ('Pi sensor exposure start (monotonic)' if 'ExposureTime' in metadata
                  else 'Pi sensor timestamp (exposure unavailable)')


class USBFrameClock:
    """Use OpenCV V4L2's buffer timestamp if it matches a host clock.

    OpenCV does not expose V4L2 timestamp flags. Do not claim an exact
    exposure start. Deduct a conservative configurable margin; never reset
    an established hardware clock to delivery time after stale/invalid data.
    No new capture backend or dependencies are required.
    """
    def __init__(self, margin):
        self.margin = margin
        self.clock = None
        self.wall_offset = None
        self.last_raw = None

    def stamp(self, raw_ms, delivered, wall):
        try:
            raw = float(raw_ms)/1000.
        except (ValueError, TypeError, OverflowError):
            raw = float('nan')
        valid = math.isfinite(raw) and raw > 0.
        if self.clock is None and valid:
            # A file-relative timestamp, zero or unsupported property must
            # not be treated as the host's absolute monotonic clock.
            if 0. <= delivered-raw <= 2.:
                self.clock = 'monotonic'
            elif 0. <= wall-raw <= 2.:
                self.clock = 'realtime'
                self.wall_offset = wall-delivered
        if self.clock is None:
            return delivered-self.margin, 'USB delivery estimate (driver clock unavailable)'
        if not valid or (self.last_raw is not None and raw <= self.last_raw):
            raise ValueError('USB buffer timestamp missing, repeated or out of order')
        if self.clock == 'realtime' and abs((wall-delivered)-self.wall_offset) > .25:
            raise ValueError('Wall clock changed; restart camera to reestablish timestamp mapping')
        stamp = raw if self.clock == 'monotonic' else raw-self.wall_offset
        if stamp <= 0 or stamp > delivered+.001:
            raise ValueError('USB buffer timestamp not on expected host clock')
        self.last_raw = raw
        return min(stamp, delivered)-self.margin, f'USB V4L2 {self.clock} buffer (estimated exposure margin)'


def resolve_usb_camera(source, by_id="/dev/v4l/by-id", by_path="/dev/v4l/by-path"):
    """Select the sole UVC capture endpoint, never assume /dev/video0 is USB.

    A stable symlink is preferable to a video index. If multiple USB cameras
    exist, require an explicit configured device rather than guessing.
    """
    if source != "auto":
        return source
    for directory in (by_id, by_path):
        # UVC cameras usually expose both video-index0 and video-index1.
        # index0 is the video-capture interface; index1 is often metadata.
        choices = sorted(str(p) for p in Path(directory).glob("*video-index0")
                         if p.exists())
        if len(choices) == 1:
            return choices[0]
        if len(choices) > 1:
            raise RuntimeError(
                f"Multiple USB capture devices found: {choices}. "
                "Set CAMERAS[\"front\"][\"index\"] to the desired stable device path.")
    raise RuntimeError(
        "USB camera auto-discovery found no video-index0 device under "
        "/dev/v4l/by-id or /dev/v4l/by-path. Run: sudo apt install v4l-utils; "
        "v4l2-ctl --list-devices; ls -l /dev/v4l/by-id/. "
        "Set CAMERAS[\"front\"][\"index\"] to the webcam capture node "
        "(for example /dev/video2, not necessarily /dev/video0).")


class CameraStream(CameraControlMixin):
    def __init__(self, name, cfg):
        self.name = name
        self.cfg = cfg
        self._lock = Lock()
        self._stop = Event()
        self._thread = None
        self.frame = None
        self.timestamp = None
        self.error = None
        self.picam = None
        self.webcam = None
        self.usb_source = None
        self.locked_settings = {}
        self._software_wb_lut = None
        self._color_matrix = None
        self.correction_active = False
        self.reference_active = False
        self.frame_sequence = 0
        self.timestamp_source = "unavailable"
        # Default fallback/exposure margin = one configured frame period.
        # This is an estimate, not a guarantee about driver buffering.
        margin = cfg.get('timestamp_margin_s', 1./max(1., float(cfg['fps'])))
        if not isinstance(margin, (int,float)) or not math.isfinite(margin) or margin < 0:
            margin = 1./max(1., float(cfg['fps']))
        self._timestamp_margin = margin
        self._usb_clock = USBFrameClock(margin)
        self._pi_metadata_seen = False
        self._capture_delivery_age_ms = None
        self._timestamp_drops = 0
        self.capture_ms = 0.0
        self.capture_stages_ms = {}
        self.capture_fps = 0.0
        self._last_capture_delivery = None
        self._metadata = {}
        self._metadata_time = 0.0
        self._requested_controls = {}
        self._camera_started = False
        self.fixed_settings_status = {}
        self.white_balance_warning = ''

    def start(self):
        import cv2
        self.cv2 = cv2
        # One JSON snapshot keeps WB, reference and matrix consistent even if a
        # calibration terminal saves another profile version during startup.
        entry = load_profile()['cameras'].get(self.name, {})
        ignore_lock = self.cfg.get("ignore_locked_color_profile", False)
        raw = self.cfg.get("ignore_color_correction", False) or ignore_lock
        settings = {} if ignore_lock else entry.get('settings', {})
        reference = entry.get('reference')
        self._software_wb_lut = None
        self._color_matrix = None
        self.correction_active = False
        self.reference_active = False
        uses_reference = not raw and reference is not None
        if uses_reference:
            validate_reference_for_camera(reference, self.cfg, settings)
            if 'correction' in reference:
                from color_reference import prepare_correction
                self._color_matrix = prepare_correction(reference['correction'])
        try:
            self._open(settings)
            if uses_reference:
                if self.locked_settings != settings:
                    raise RuntimeError(f'{self.name}: reference calibration requires its saved white balance; '
                                       'the lock could not be applied')
                self.verify_white_balance(settings)
                self.reference_active = True
                self.correction_active = self._color_matrix is not None
                LOG.info('%s: reference-card %s active', self.name,
                         'correction' if self.correction_active else 'baseline color space')
            self._thread = Thread(target=self._run, name=f"Camera-{self.name}", daemon=True)
            self._thread.start()
        except Exception:
            # A failed calibration prerequisite must not leave a device open or
            # start publishing uncorrected frames under corrected HSV ranges.
            try:
                self.close()
            except Exception:
                LOG.exception('%s: camera cleanup after failed startup', self.name)
            raise

    def _sync_software_white_balance(self):
        # Hardware-settings preview needs true raw pixels; card capture skips
        # only the card transform and retains this first-stage correction.
        gains = self.locked_settings.get(SOFTWARE_WB_KEY, IDENTITY)
        self._software_wb_lut = (None if self.cfg.get("ignore_software_white_balance", False)
                                 else prepare_lut(gains))

    def _open(self, settings):
        cv2 = self.cv2
        if self.cfg["type"] == "picamera2":
            from picamera2 import Picamera2
            self.picam = Picamera2(self.cfg["index"])
            LOG.info("%s camera: opening Picamera2 camera index %s", self.name, self.cfg["index"])
            video_cfg = self.picam.create_video_configuration(
                main={"size": (self.cfg["width"], self.cfg["height"]), "format": "RGB888"},
                controls={"FrameRate": self.cfg["fps"]},
                buffer_count=int(self.cfg.get("buffer_count", 4)),
                queue=bool(self.cfg.get("queue", False)))
            self.picam.configure(video_cfg)
            self.configure_fixed_controls()
            self.picam.start()
            self._camera_started = True
            if not self.cfg.get("ignore_locked_color_profile", False):
                # Capabilities such as exposure ranges can be finalised at
                # start. No frame is published until saved controls read back.
                self._restore_profile_settings(settings, wait=True)
                if 'picam_colour_gains' not in settings:
                    LOG.warning('%s camera has no locked WB profile; AWB may drift. Copy your saved profile or calibrate using full V6', self.name)
        elif self.cfg["type"] == "usb":
            source = resolve_usb_camera(self.cfg["index"])
            self.usb_source = source
            LOG.info("%s camera: opening USB webcam at %s", self.name, source)
            self.webcam = cv2.VideoCapture(source, cv2.CAP_V4L2)
            if not self.webcam.isOpened():
                self.webcam.release()
                self.webcam = None
                raise RuntimeError(
                    f"Could not open {self.name} USB camera at {source!r}. "
                    "Check v4l2-ctl --list-devices, /dev/v4l/by-id, permissions and "
                    "whether another program is using the webcam.")
            self.webcam.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg["width"])
            self.webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg["height"])
            self.webcam.set(cv2.CAP_PROP_FPS, self.cfg["fps"])
            if not self.webcam.set(cv2.CAP_PROP_BUFFERSIZE, 1):
                LOG.warning('%s: USB backend refused buffer size 1; delivery fallback may underestimate driver buffering',
                            self.name)
            self.configure_fixed_controls()
            if not self.cfg.get("ignore_locked_color_profile", False):
                if not settings.get('v4l2_controls'):
                    LOG.warning('%s camera has no locked WB profile; AWB may drift. Copy your saved profile or calibrate using full V6', self.name)
                self._restore_profile_settings(settings)
            self._camera_started = True
        else:
            raise ValueError(f"Unknown camera type: {self.cfg['type']}")

    def verify_white_balance(self, settings=None):
        """Read back the applied lock without changing it, including in raw mode.

        None selects this stream's current locked_settings. A caller-supplied
        snapshot must still match that applied lock. Calibration should call
        this after startup or after freezing WB and allowing frames to settle.
        """
        expected = self.locked_settings if settings is None else settings
        if not self.locked_settings or expected != self.locked_settings:
            raise RuntimeError(f'{self.name}: no matching applied white-balance lock to verify')
        try:
            validate_locked_white_balance(expected, self.cfg['type'])
        except (ValueError, KeyError) as exc:
            raise RuntimeError(f'{self.name}: invalid white-balance lock: {exc}') from exc
        if self.cfg['type'] == 'picamera2' and self.picam is None:
            raise RuntimeError(f'{self.name}: Pi Camera is not open for white-balance verification')
        if self.cfg['type'] == 'usb' and self.webcam is None:
            raise RuntimeError(f'{self.name}: USB camera is not open for white-balance verification')
        self._verify_reference_white_balance(expected)
        return True

    def _verify_reference_white_balance(self, settings):
        """Read back locked controls before any corrected frame is published."""
        if self.picam is not None:
            wanted = {'ColourGains':settings['picam_colour_gains']}
            extra = settings.get('picam_controls',{})
            for name in ('ExposureTime','AnalogueGain','ColourCorrectionMatrix'):
                if name in extra:
                    wanted[name] = extra[name]
            # Initial requests can still carry pre-lock controls. Metadata
            # captures drain those requests without publishing them to vision.
            for _ in range(12):
                threaded = self._thread is not None and self._thread.is_alive()
                metadata = (self._metadata_for_controls() if threaded
                            else self.picam.capture_metadata())
                if all(_matches(metadata.get(name),value) for name,value in wanted.items()):
                    return
                if threaded:
                    self._stop.wait(max(.02, 1.0/self.cfg['fps']))
            raise RuntimeError(f'{self.name}: Pi Camera white balance did not reach the reference lock')
        controls = self._usb_controls()
        if any(controls.get(key) != value for key, value in settings['v4l2_controls'].items()):
            raise RuntimeError(f'{self.name}: USB white balance readback differs from the reference lock')

    @staticmethod
    def _run_v4l2(*args):
        try:
            result = subprocess.run(['v4l2-ctl', *args], capture_output=True,
                                    text=True, timeout=5, check=False)
            if result.returncode:
                LOG.warning('v4l2-ctl %s failed: %s', args, result.stderr.strip())
                return None
            return result.stdout
        except (OSError, subprocess.TimeoutExpired) as exc:
            LOG.warning('Unable to query USB camera controls: %s', exc)
            return None

    def _usb_controls(self):
        if self.usb_source is None:
            return {}
        output = self._run_v4l2('-d', str(self.usb_source), '--list-ctrls')
        if output is None:
            return {}
        controls = {}
        for line in output.splitlines():
            m = re.search(r'^\s*([a-z][a-z0-9_]*)\s+0x[0-9a-fA-F]+.*?value=(-?\d+)', line)
            if m:
                controls[m.group(1)] = int(m.group(2))
        return controls

    def _apply_usb_white_balance(self, controls):
        if self.usb_source is None or not controls:
            return False
        # A manual temperature can be inactive until auto WB is disabled.
        # JSON objects do not guarantee a meaningful control order.
        ordered = sorted(controls, key=lambda name: name not in USB_AUTO_WB_NAMES + ('auto_exposure',))
        for name in ordered:
            value = controls[name]
            if self._run_v4l2('-d', str(self.usb_source),
                              '--set-ctrl', f'{name}={int(value)}') is None:
                LOG.warning('%s: USB camera rejected a control; check supported values',
                            self.name)
                return False
        LOG.info('%s: applied USB camera controls %s', self.name, controls)
        return True

    def _run(self):
        consecutive_failures = 0
        while not self._stop.is_set():
            try:
                capture_started = time.monotonic()
                metadata = {}
                if self.picam is not None:
                    # Picamera2 RGB888 is already B,G,R byte order for OpenCV.
                    # Copy before release: the request owns reusable camera buffers.
                    if hasattr(self.picam, 'capture_request'):
                        request = self.picam.capture_request()
                        try:
                            metadata = request.get_metadata()
                            frame = request.make_array('main').copy()
                        finally:
                            request.release()
                        delivered = time.monotonic()
                        if self._pi_metadata_seen and 'SensorTimestamp' not in metadata:
                            raise RuntimeError('Pi sensor timestamp disappeared after successful metadata capture')
                        stamp, source = picamera_timestamp(metadata, delivered,
                            boot_offset=boot_clock_offset(), fallback_delay=self._timestamp_margin)
                        self._pi_metadata_seen |= 'SensorTimestamp' in metadata
                    else:
                        frame = self.picam.capture_array()
                        stamp, source = time.monotonic()-self._timestamp_margin, 'Pi delivery estimate (no metadata API)'
                else:
                    ok, frame = self.webcam.read()
                    if not ok:
                        raise RuntimeError("USB capture returned no frame")
                    delivered = time.monotonic()
                    try:
                        raw_ms = self.webcam.get(self.cv2.CAP_PROP_POS_MSEC)
                    except (AttributeError, OSError, self.cv2.error):
                        raw_ms = None
                    stamp, source = self._usb_clock.stamp(raw_ms, delivered, time.time())
                if not math.isfinite(stamp) or stamp <= 0 or stamp > time.monotonic():
                    raise RuntimeError('Camera frame has an invalid capture timestamp')
                # In particular, changing from a delivery estimate to a real
                # driver clock must not publish the same/older image as new.
                if self.timestamp is not None and stamp <= self.timestamp:
                    with self._lock:
                        self._timestamp_drops += 1
                    continue
                expected = (self.cfg["height"], self.cfg["width"], 3)
                if frame.shape != expected:
                    # Calibration and obstacle geometry use pixels in this exact image.
                    raise RuntimeError(f"{self.name} frame shape {frame.shape}; expected {expected}")
                t_capture = time.monotonic()
                if self.cfg["rotate_180"]:
                    frame = self.cv2.flip(frame, -1)
                if self.cfg["mirror"]:
                    frame = self.cv2.flip(frame, 1)
                t_orientation = time.monotonic()
                frame = apply_lut(frame, self._software_wb_lut)
                t_wb = time.monotonic()
                if self._color_matrix is not None:
                    # Matrix was validated once at startup; cv2.transform uses
                    # saturating uint8 output. Every consumer sees this frame.
                    frame = self.cv2.transform(frame, self._color_matrix)
                t_color = time.monotonic()
                if self._stop.is_set():
                    break
                with self._lock:
                    self.capture_stages_ms = {
                        'read': round((t_capture-capture_started)*1000, 2),
                        'orientation': round((t_orientation-t_capture)*1000, 2),
                        'software_wb': round((t_wb-t_orientation)*1000, 2),
                        'card_transform': round((t_color-t_wb)*1000, 2)}
                    self.frame = frame
                    delivered = time.monotonic()
                    self.timestamp = stamp
                    self.timestamp_source = source
                    self._capture_delivery_age_ms = 1000.0*(delivered-stamp)
                    self.capture_ms = 1000.0 * (delivered - capture_started)
                    if self._last_capture_delivery is not None and delivered > self._last_capture_delivery:
                        fps = 1.0 / (delivered - self._last_capture_delivery)
                        self.capture_fps = fps if not self.capture_fps else .9 * self.capture_fps + .1 * fps
                    self._last_capture_delivery = delivered
                    self._metadata = deepcopy(metadata)
                    self._metadata_time = delivered
                    self.frame_sequence += 1
                    self.error = None
                consecutive_failures = 0
            except Exception as exc:
                consecutive_failures += 1
                with self._lock:
                    self.error = str(exc)
                # Keep attempting, but stale timestamps prevent driving.
                time.sleep(min(0.1 * consecutive_failures, 0.5))

    def latest(self):
        with self._lock:
            return self.frame, self.timestamp, self.error

    def metrics(self):
        with self._lock:
            return {'capture_fps': self.capture_fps, 'capture_ms': self.capture_ms,
                    'sequence': self.frame_sequence, 'timestamp_source': self.timestamp_source,
                    'capture_delivery_age_ms': self._capture_delivery_age_ms,
                    'timestamp_drops': self._timestamp_drops,
                    'capture_stages_ms': dict(self.capture_stages_ms)}

    def close(self):
        """Release every resource, including failed/partially opened cameras.

        Cleanup errors are logged rather than hiding the original capture or
        startup failure. Detaching handles first makes a second close harmless.
        """
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            try:
                thread.join(timeout=1.5)
            except Exception:
                LOG.exception('%s: camera thread cleanup failed', self.name)
        picam, self.picam = self.picam, None
        webcam, self.webcam = self.webcam, None
        self.correction_active = False
        self.reference_active = False
        self._software_wb_lut = None
        self._color_matrix = None
        self.locked_settings = {}
        self._camera_started = False
        if picam is not None:
            try:
                picam.stop()
            except Exception:
                LOG.warning('%s: camera stop failed during cleanup', self.name, exc_info=True)
            finally:
                try:
                    picam.close()
                except Exception:
                    LOG.exception('%s: camera release failed during cleanup', self.name)
        if webcam is not None:
            try:
                webcam.release()
            except Exception:
                LOG.exception('%s: USB camera release failed during cleanup', self.name)
