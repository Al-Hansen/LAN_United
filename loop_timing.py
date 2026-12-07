from __future__ import annotations

import math
import time


class LoopTiming:
    def __init__(self, started=None):
        self.started = time.monotonic() if started is None else started
        self._boundary = self.started
        self.stages_ms = {}

    def mark(self, stage, now=None):
        now = time.monotonic() if now is None else now
        self.stages_ms[stage] = self.stages_ms.get(stage, 0.0) + max(0.0, now-self._boundary)*1000.0
        self._boundary = now
        return now

    def elapsed(self, now=None):
        now = time.monotonic() if now is None else now
        return max(0.0, now-self.started)

    def snapshot(self):
        return {key: round(value, 1) for key, value in self.stages_ms.items()}

    @property
    def slowest(self):
        return max(self.stages_ms, key=self.stages_ms.get, default=None)


def fresh_timestamp(stamp, now, max_age_s):
    """Never declare startup ready from absent, future, or stale inputs."""
    return (type(stamp) in (int, float) and math.isfinite(stamp)
            and 0.0 <= now-stamp <= max_age_s)
