from __future__ import annotations

import math
from collections.abc import Mapping

import cv2
import numpy as np

MODEL = 'affine_bgr8_v1'


def _frame(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
            frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1):
        raise ValueError('Expected an 8-bit BGR camera image with three channels')
    return frame


def _validate_matrix(matrix):
    try:
        result = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError('Reference correction requires a finite 3 x 4 matrix') from exc
    if result.shape != (3, 4) or not np.isfinite(result).all():
        raise ValueError('Reference correction requires a finite 3 x 4 matrix')
    gains, offset = result[:, :3], result[:, 3]
    singular = np.linalg.svd(gains, compute_uv=False)
    if ((np.diag(gains) < 0.25).any() or (np.diag(gains) > 3).any() or
            np.max(np.abs(gains)) > 3 or np.max(np.abs(offset)) > 64 or
            singular[-1] < 0.25 or singular[0] > 3 or singular[0] / singular[-1] > 6 or
            np.linalg.det(gains) <= 0 or (gains.sum(axis=1) < 0.25).any() or
            (gains.sum(axis=1) > 3).any()):
        raise ValueError('Required correction is too extreme; check the card, white balance and lighting')
    return result


def validate_correction(spec):
    """Validate saved model data without needing the reference photograph.

    A missing correction is a valid legacy profile. Any malformed or unsupported
    saved correction raises, so a camera cannot silently use the wrong colors.
    """
    if spec is None:
        return None
    if not isinstance(spec, Mapping) or spec.get('model') != MODEL:
        raise ValueError(f'Unsupported reference correction model; expected {MODEL}')
    matrix = _validate_matrix(spec.get('matrix'))
    metrics = spec.get('metrics', {})
    if not isinstance(metrics, Mapping) or any(
            not isinstance(key, str) or type(value) not in (int, float) or
            not math.isfinite(value) or value < 0
            for key, value in metrics.items()):
        raise ValueError('Reference fit metrics must be finite nonnegative numbers')
    return {'model': MODEL, 'matrix': matrix.tolist(), 'metrics': dict(metrics)}


def prepare_correction(spec):
    """Validate once when opening a camera; return an efficient runtime matrix."""
    checked = validate_correction(spec)
    return None if checked is None else np.asarray(checked['matrix'], dtype=np.float32)


def apply_correction(frame, spec_or_matrix):
    """Apply one saturating BGR transform; ``None`` keeps legacy frames intact.

    Pass ``prepare_correction(spec)`` at runtime to avoid repeated validation.
    The prepared matrix is private to the camera and should not be mutated.
    """
    if spec_or_matrix is None:
        return frame
    frame = _frame(frame)
    if isinstance(spec_or_matrix, np.ndarray):
        matrix = spec_or_matrix
        if matrix.shape != (3, 4) or matrix.dtype != np.float32:
            raise ValueError('Prepared correction must be a float32 3 x 4 matrix')
    else:
        matrix = prepare_correction(spec_or_matrix)
    return cv2.transform(frame, matrix)
