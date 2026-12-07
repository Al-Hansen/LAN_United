import logging
import shutil
import subprocess
from threading import Event, Thread

LOG = logging.getLogger('soccer_robot.power')


def decode_throttled(raw):
    flags = int(raw.strip().split('=')[-1], 16)
    return dict(hex=hex(flags), undervoltage_now=bool(flags & 1),
                frequency_capped_now=bool(flags & 2), throttled_now=bool(flags & 4),
                soft_temp_limit_now=bool(flags & 8),
                undervoltage_seen=bool(flags & (1<<16)),
                frequency_capped_seen=bool(flags & (1<<17)),
                throttled_seen=bool(flags & (1<<18)), soft_temp_limit_seen=bool(flags & (1<<19)))


class PowerMonitor:
    def __init__(self, interval=2.):
        self.interval = max(1., float(interval))
        self.stop_event = Event()
        self.thread = None
        self.latest = {'status': 'vcgencmd unavailable'}

    def start(self):
        executable = shutil.which('vcgencmd')
        if executable:
            self.thread = Thread(target=self._run, args=(executable,), daemon=True, name='PiPower')
            self.thread.start()
        return self

    def _run(self, executable):
        previous = None
        while not self.stop_event.is_set():
            try:
                output = subprocess.check_output([executable, 'get_throttled'], text=True,
                                                 stderr=subprocess.DEVNULL, timeout=.8)
                result = decode_throttled(output)
                self.latest = result
                if result != previous:
                    flags = [name for name, value in result.items() if name != 'hex' and value]
                    if flags:
                        LOG.warning('PI POWER %s: %s', result['hex'], ', '.join(flags))
                    elif previous is not None and previous.get('hex') != '0x0':
                        LOG.info('PI POWER: flags cleared')
                previous = result
            except (OSError, ValueError, subprocess.SubprocessError):
                self.latest = {'status': 'firmware query failed'}
            self.stop_event.wait(self.interval)

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=1.)
