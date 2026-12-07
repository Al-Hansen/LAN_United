from copy import deepcopy
import multiprocessing as mp
from queue import Empty, Full
from types import SimpleNamespace
import time


def _display_main(inbox, ready, quit_event, stop_event, stats, show, show_map, save_path,
                  show_detections, retain_oversized):
    import os
    try:
        os.nice(5)  # prioritize capture/control when CPU is busy (best effort)
    except OSError:
        pass
    import cv2
    from map_view import render_map
    from vision import VisionProcessor
    cv2.setNumThreads(1)
    painter = VisionProcessor.__new__(VisionProcessor)
    painter.cv2 = cv2
    painter.retain_oversized_hats = retain_oversized
    last_save = -float('inf')
    ready.set()
    try:
        while not stop_event.is_set():
            try:
                packet = inbox.get(timeout=.05)
            except Empty:
                if show or show_map:
                    if cv2.waitKey(1) & 0xff == ord('q'):
                        quit_event.set()
                        break
                continue
            began = time.monotonic()
            frames, world, nav, now, team, debug, hats, preview_due, map_due = packet
            if show and preview_due:
                for name, (frame, obs) in frames.items():
                    if frame is not None:
                        image = (painter.annotated(frame, obs, name.upper(), hat_context=hats)
                                 if show_detections else frame)
                        cv2.imshow('Soccer '+name.upper(), image)
            save_due = save_path and began-last_save >= 1.
            if world is not None and (show_map and map_due or save_due):
                rendered = render_map(world, nav, now, team, debug=debug)
                if show_map and map_due:
                    cv2.imshow('Soccer field map', rendered)
                if save_due:
                    if not cv2.imwrite(save_path, rendered):
                        print('Could not save map to '+save_path, flush=True)
                    last_save = began
            if show or show_map:
                if cv2.waitKey(1) & 0xff == ord('q'):
                    quit_event.set()
                    break
            stats[0] = (time.monotonic()-began)*1000
            stats[1] += 1
            ready.set()
    except Exception as exc:
        print(f'Display worker stopped: {exc}', flush=True)
        quit_event.set()
    finally:
        if show or show_map:
            cv2.destroyAllWindows()


class DisplayWorker:
    def __init__(self, *, show, show_map, save_path, show_detections, retain_oversized):
        # Spawn, never fork live camera/I2C threads. Do not open hardware in child.
        ctx = mp.get_context('spawn')
        self.inbox = ctx.Queue(maxsize=1)
        self.ready = ctx.Event()
        self.quit_event = ctx.Event()
        self.stop_event = ctx.Event()
        self.stats = ctx.Array('d', 2, lock=False)
        self.dropped = 0
        self.proc = ctx.Process(target=_display_main,
            args=(self.inbox,self.ready,self.quit_event,self.stop_event,self.stats,
                  show,show_map,save_path,show_detections,retain_oversized), daemon=True)

    def start(self):
        self.proc.start()
        return self

    def offer(self, frames, world, nav, now, team, debug, hats, preview_due, map_due):
        if not self.ready.is_set():
            self.dropped += 1
            return False
        # Capture immutable metadata for the asynchronous serializer. No frame
        # copies: the capture threads publish new arrays instead of mutating old ones.
        nav_view = (SimpleNamespace(**{key: deepcopy(getattr(nav, key, None))
                    for key in ('state','nav_mode','path','path_goal','ball_for_path','teams',
                                'relative_preaim_since')})
                    if nav is not None else None)
        packet = (dict(frames), deepcopy(world), nav_view, now, team, deepcopy(debug),
                  deepcopy(hats), preview_due, map_due)
        self.ready.clear()
        try:
            self.inbox.put_nowait(packet)
            return True
        except Full:
            self.dropped += 1
            self.ready.set()
            return False

    def metrics(self):
        return dict(render_ms=round(self.stats[0],1), rendered=int(self.stats[1]), dropped=self.dropped)

    def should_stop(self):
        return self.quit_event.is_set() or not self.proc.is_alive()

    def close(self):
        self.stop_event.set()
        if self.proc.pid is not None:
            self.proc.join(timeout=1.)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=1.)
        self.inbox.cancel_join_thread()
        self.inbox.close()
