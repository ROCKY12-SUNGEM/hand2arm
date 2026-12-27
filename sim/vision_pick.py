"""카메라로 찾은 물체 중 집을 것을 고른다. robot.py와 detector.py가 서로를 부르지 않게 따로 둔다."""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sim.detector import Detection


READY_RADIUS = 0.012  # m. 물체 중심과의 오차가 이 안일 때만 하강
LOCK_RADIUS = 0.03    # 같은 종류가 여러 개면 클릭한 자리 주변에서만 다시 찾는다
MIN_SCORE = 0.50


def nearest(found, xy, reach):
    """xy에서 reach(m) 안에 있는 가장 가까운 Detection. 없으면 None."""
    near = [d for d in found if math.dist(d.xy, xy[:2]) <= reach]
    return min(near, key=lambda d: math.dist(d.xy, xy[:2]), default=None)


@dataclass(frozen=True)
class Selection:
    item: "Detection | None" = None
    distance: float = math.inf

    @property
    def ready(self):
        return self.item is not None and self.distance <= READY_RADIUS


def select(found, xy, reach, lock=None):
    """클릭 고정 중에는 다른 물체로 자동 전환하지 않는다."""
    candidates = [d for d in found if d.score >= MIN_SCORE]
    if lock is None:
        item = nearest(candidates, xy, reach)
    else:
        item = nearest([d for d in candidates if d.name == lock.name], lock.xy, LOCK_RADIUS)
    return Selection(item, math.dist(item.xy, xy[:2])) if item else Selection()
