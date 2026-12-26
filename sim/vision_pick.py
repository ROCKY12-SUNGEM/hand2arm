"""카메라로 찾은 물체 중 집을 것을 고른다. robot.py와 detector.py가 서로를 부르지 않게 따로 둔다."""

import math


def nearest(found, xy, reach):
    """xy에서 reach(m) 안에 있는 가장 가까운 Detection. 없으면 None."""
    near = [d for d in found if math.dist(d.xy, xy[:2]) <= reach]
    return min(near, key=lambda d: math.dist(d.xy, xy[:2]), default=None)
