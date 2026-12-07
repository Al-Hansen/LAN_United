from __future__ import annotations
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class ScoringAim:
    x: float
    order: tuple[str, str]
    source: str
    front_timestamp: float
    rear_timestamp: float | None
    evidence_timestamp: float
    expires_at: float
    shooting_line_clear: bool = True
    pose_timestamp: float | None = None
    rear_order: tuple[str, str] | None = None
    heading_error_deg: float | None = None
    front_goal: object | None = field(default=None, repr=False, compare=False)
    rear_goal: object | None = field(default=None, repr=False, compare=False)
    # A remembered direction preserves an established hold, but cannot drive.
    navigation_allowed: bool = True
    continuity_source: str | None = None
    landmark_camera: str | None = None
    landmark_markers: tuple = field(default=(), repr=False, compare=False)
    memory_lease: object | None = field(default=None, repr=False, compare=False)
    identity_expires_at: float | None = None

    @property
    def source_key(self):
        source = (self.landmark_camera+'_partial_goal'
                  if self.source == 'partial_goal' and self.landmark_camera else self.source)
        return self.continuity_source or source, self.order

    def valid_for(self, front, rear, now, order=None):
        """A direction belongs to these exact observations, not later frames."""
        if (not isinstance(now, (int, float)) or not math.isfinite(now) or
                not math.isfinite(self.x) or not self.evidence_timestamp <= now <= self.expires_at or
                (self.identity_expires_at is not None and now > self.identity_expires_at) or
                self.front_timestamp != getattr(front, 'frame_timestamp', None) or
                self.rear_timestamp != getattr(rear, 'frame_timestamp', None) or
                front.ball is None or (order is not None and tuple(order) != self.order)):
            return False
        if self.source == 'penalty_line':
            # Explicit operator-provided straight starting line, not a detected goal.
            return self.x == 0.0
        if self.source == 'front_goal':
            return front.goal_for(self.order) is self.front_goal and self.front_goal is not None
        if self.source == 'rear_goal':
            return (self.pose_timestamp is not None and self.pose_timestamp <= now and
                    self.rear_order is not None and self.rear_order != self.order and
                    front.goal_for(self.order) is None and
                    self.rear_goal is not None and any(
                        g is self.rear_goal and tuple(g.order) == self.rear_order for g in rear.goals))
        if self.source == 'partial_goal':
            observation = front if self.landmark_camera == 'front' else rear if self.landmark_camera == 'rear' else None
            return (self.pose_timestamp is not None and self.pose_timestamp <= now and
                    front.goal_for(self.order) is None and observation is not None and
                    bool(self.landmark_markers) and all(any(marker is current for current in
                        getattr(observation, 'goal_markers', ())) for marker in self.landmark_markers))
        if self.source == 'goal_memory':
            return (not self.navigation_allowed and self.memory_lease is not None and
                    bool(getattr(self.memory_lease, 'valid', False)) and
                    front.goal_for(self.order) is None)
        return False
