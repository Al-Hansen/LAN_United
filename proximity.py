from math import isfinite


def number(value):
    return type(value) in (int, float) and isfinite(value)


def clearance(sensor):
    """Use the nearest current valid return; never reuse a historical range."""
    d = getattr(sensor, 'tof_cm', None)
    if not number(d) or d <= 0:
        return None
    latest = getattr(sensor, 'tof_latest_cm', None)
    return min(d, latest) if number(latest) and latest > 0 else d


def close_ball(front, gate=.15, min_radius=25.):
    """Visual contact candidate, not an independent metric estimate or shot guard."""
    b = front.ball
    return bool(b is not None and abs(b.x) <= gate and
                (getattr(b, 'close_visible', False) or
                 (getattr(b, 'radius_reliable', True) and b.radius_px >= min_radius)))


def scoring_aligned(ball, goal, cfg):
    """Ball and verified scoring direction on one forward scoring line.

    A rear-derived aim also carries a field-geometry check. Image centering
    alone cannot authorize a shot that would pass outside the goal opening.
    """
    return bool(ball is not None and goal is not None and
                getattr(goal, 'shooting_line_clear', True) and
                abs(ball.x) <= cfg.get('ball_image_tolerance', .15) and
                abs(goal.x) <= cfg.get('goal_image_tolerance', .20) and
                abs(ball.x-goal.x) <= cfg.get('ball_goal_alignment_tolerance', .18))


def final_shot_approach_cutoff(target_cm, margin_cm, tolerance_cm):
    """Keep a verified shot approach's stop point inside its firing range.

    The usual stand-off must not stop outside the accepted firing range.
    Callers require a current aligned scoring line and verified ball/range
    identity before using this; ordinary approach keeps its full margin.
    """
    return min(target_cm + margin_cm, target_cm + tolerance_cm)


def fresh(observation, now, max_age=.25):
    stamp = getattr(observation, 'frame_timestamp', None)
    return number(stamp) and 0 <= now-stamp <= max_age


def recent_low(sensor, now, threshold, max_age=.60):
    """Low numeric sample or recent valid low before dropout. For STOP only."""
    if not sensor.healthy:
        return False
    for value, stamp in ((getattr(sensor, 'tof_raw_cm', None), getattr(sensor, 'tof_raw_timestamp', None)),
                         (getattr(sensor, 'tof_last_valid_cm', None), getattr(sensor, 'tof_last_valid_timestamp', None))):
        if number(value) and 0 < value <= threshold and number(stamp) and 0 <= now-stamp <= max_age:
            return True
    return False


def invalid_return(sensor, now, max_age=.25):
    """A fresh out-of-range result, as distinct from a stalled/unreadable sensor.

    None alone cannot distinguish a near object from distant open space. A
    numeric below-minimum return is affirmative near evidence, not this case.
    """
    stamp = getattr(sensor, 'tof_raw_timestamp', None)
    return bool(sensor.healthy and number(now) and number(stamp) and
                0 <= now-stamp <= max_age and clearance(sensor) is None and
                getattr(sensor, 'tof_status', '') in ('invalid', 'above_maximum'))


def measured_near(sensor, now, threshold, max_age=.25):
    """Current positive near measurement; never infer proximity from None."""
    d = clearance(sensor)
    if d is not None and d <= threshold:
        return True
    raw = getattr(sensor, 'tof_raw_cm', None)
    stamp = getattr(sensor, 'tof_raw_timestamp', None)
    return bool(number(now) and number(raw) and 0 < raw <= threshold and
                number(stamp) and 0 <= now-stamp <= max_age)


def visual_approach(sensor, front, now, *, max_age=.25, gate=.15,
                    near_radius=25., near_cm=9., memory_s=.60):
    """Permit camera-guided approach to a small, complete centered ball.

    This is visual pursuit intent, not a replacement distance measurement or
    an obstacle-clearance certificate. Callers still require live cameras,
    clear IR/hat constraints and a straight approach at the near-forward cap.
    A clipped/large ball or recent measured near object revokes permission.
    """
    b = front.ball
    if (not invalid_return(sensor, now, max_age) or b is None or
            not number(b.x) or abs(b.x) > gate or
            getattr(b, 'partial', False) or getattr(b, 'close_visible', False) or
            not getattr(b, 'radius_reliable', False) or
            not number(b.radius_px) or not 0 < b.radius_px < near_radius or
            not number(getattr(b, 'confidence', None)) or b.confidence < .55 or
            recent_low(sensor, now, near_cm, memory_s)):
        return False
    x, y, w, h = b.bbox
    return bool(all(number(v) for v in (x, y, w, h)) and w > 0 and h > 0 and
                x > 1 and y > 1 and x+w < front.width-1 and y+h < front.height-1)


def contact_dropout(sensor, front, now, low_cm, max_age, raw_age=.25):
    """Short continuation evidence for an ALREADY active deliberate push.

    An actual invalid return must be recent, preceded by a valid low reading.
    A timeout, I2C failure, first invalid reading, or generic red fragment
    does not qualify. Caller must independently require live goal/ball and
    other safety inputs. Invalid samples never extend last-valid lifetime.
    """
    b = front.ball
    low = getattr(sensor, 'tof_last_valid_cm', None)
    low_stamp = getattr(sensor, 'tof_last_valid_timestamp', None)
    raw_stamp = getattr(sensor, 'tof_raw_timestamp', None)
    return bool(sensor.healthy and clearance(sensor) is None and b is not None and
                getattr(b, 'close_visible', False) and abs(b.x) <= .15 and
                getattr(sensor, 'tof_status', '') in ('invalid', 'above_maximum') and
                number(low) and 0 < low <= low_cm and number(low_stamp) and
                number(raw_stamp) and low_stamp < raw_stamp <= now and
                0 <= now-low_stamp <= max_age and 0 <= now-raw_stamp <= raw_age)


def required_views(front, rear):
    """Only explicit operator-disabled rear view is omitted. Missing/stale is not disabled."""
    if getattr(rear, 'camera_disabled', False):
        return {'front': front}
    return {'front': front, 'rear': rear}


def views_fresh(front, rear, now, max_age=.25):
    return all(fresh(obs, now, max_age) for obs in required_views(front, rear).values())


def oldest_view_stamp(front, rear):
    """Call only with verified current required observations."""
    return min(obs.frame_timestamp for obs in required_views(front, rear).values())
