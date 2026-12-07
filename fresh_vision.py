from math import isfinite
from loop_timing import fresh_timestamp


class FreshVisionGate:
    def __init__(self, frames=3, settle_s=.15, cameras=('front', 'rear')):
        self.frames = max(2, int(frames))
        self.settle = max(0., float(settle_s))
        self.blocked = False
        self.since = None
        self.counts = dict.fromkeys(cameras, 0)
        self.previous = dict.fromkeys(cameras)
        self.reason = ''
        self.not_before = None

    def restart(self, after=None):
        """Require a new recovery sequence, optionally after a round boundary."""
        if after is not None and (type(after) not in (int, float) or not isfinite(after)):
            raise ValueError('Vision restart boundary must be a finite timestamp')
        self.not_before = after
        self.blocked = True
        self.since = None
        self.counts = dict.fromkeys(self.counts, 0)
        self.previous = dict.fromkeys(self.previous)
        self.reason = 'WAIT_FRAME: waiting for new camera observations'

    def check(self, stamps, now, limit):
        reason = None
        if not all(fresh_timestamp(stamps.get(name), now, limit[name] if isinstance(limit, dict) else limit)
                   for name in self.counts):
            reason = 'WAIT_FRAME: camera observation stale or missing'
        elif self.not_before is not None and not all(stamps[name] > self.not_before for name in self.counts):
            reason = 'WAIT_FRAME: waiting for required cameras to capture after round start'
        if reason is not None:
            self.blocked = True
            self.since = None
            self.counts = dict.fromkeys(self.counts, 0)
            self.previous = dict.fromkeys(self.previous)
            self.reason = reason
            return False
        if not self.blocked:
            return True
        if self.since is None:
            self.since = now
        for name in self.counts:
            stamp = stamps[name]
            previous = self.previous[name]
            if previous is None or stamp > previous:
                self.previous[name] = stamp
                self.counts[name] += 1
        if min(self.counts.values()) >= self.frames and now-self.since >= self.settle:
            self.blocked = False
            self.reason = ''
            return True
        self.reason = ('WAIT_FRAME: recovering fresh vision ' +
                       ' '.join(f'{name[0].upper()}={count}/{self.frames}' for name, count in self.counts.items()))
        return False
