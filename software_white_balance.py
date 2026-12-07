from __future__ import annotations
import math
import numpy as np

KEY = 'software_wb_rgb'
IDENTITY = (1., 1., 1.)
MIN_GAIN, MAX_GAIN = .5, 2.


def validate_gains(gains):
    if (not isinstance(gains, (list, tuple)) or len(gains) != 3 or
            any(type(g) not in (float, int) or not math.isfinite(g) or
                not MIN_GAIN <= g <= MAX_GAIN for g in gains)):
        raise ValueError('Software WB needs three RGB gains between 0.50 and 2.00')
    return tuple(float(g) for g in gains)


def prepare_lut(gains):
    gains = validate_gains(gains)
    if gains == IDENTITY:
        return None
    # OpenCV frames use BGR byte order, settings use the human-readable RGB order.
    return np.clip(np.rint(np.arange(256)[:, None] * np.array(gains[::-1])),
                   0, 255).astype(np.uint8).reshape(256, 1, 3)


def apply_lut(frame, lut):
    if lut is None:
        return frame
    import cv2
    return cv2.LUT(frame, lut)


def fit_gains(raw_stats, target_stats=None):
    """Match pre-lock chromaticity, or neutralize when target_stats is None.

    Preserve the sum of the representative raw RGB values. Do not mistake
    exposure changes for color shifts. Reject rather than silently clamp bad
    fits; user can change hardware settings or choose the bounded sliders.
    """
    def checked(stats):
        rgb = np.asarray(stats['rgb'], dtype=float)
        clipped = float(stats['clipped_fraction'])
        if (rgb.shape != (3,) or not np.isfinite(rgb).all() or
                np.min(rgb) < 12 or np.max(rgb) > 240 or
                not math.isfinite(clipped) or not 0 <= clipped <= .10):
            raise ValueError('Use a brighter, unclipped neutral patch; automatic software WB not changed')
        return rgb
    raw = checked(raw_stats)
    target = np.ones(3) if target_stats is None else checked(target_stats)
    wanted = target / target.sum() * raw.sum()
    if np.max(wanted) > 245:
        raise ValueError('Software WB would clip the sampled patch; reduce exposure or use manual gains')
    gains = [round(float(g), 4) for g in wanted / raw]
    return validate_gains(gains)
