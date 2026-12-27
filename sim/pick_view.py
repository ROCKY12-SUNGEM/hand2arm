"""웹캠·키보드 공용 YOLO 선택 창. 클릭은 선택만 하고 로봇 명령은 보내지 않는다."""

import math

import cv2
import numpy as np

from sim.camera import HEIGHT, WIDTH
from sim.detector import DetectorProcess
from sim.robot import CENTER, HALF
from sim.vision_pick import READY_RADIUS

TITLE = "Robot camera"
SCALE = 2
READY = (90, 235, 105)
MOVE = (30, 190, 255)
WHITE = (245, 245, 245)


def reachable(d):
    """작업대 경계에서 최대한 다가가도 집기 허용 거리 밖인 검출은 제외한다."""
    return math.hypot(*(max(abs(v-c)-h, 0) for v, c, h in zip(d.xy, CENTER, HALF))) <= READY_RADIUS


def clicked(found, x, y):
    """겹친 상자는 클릭 지점과 중심이 가까운 것을 우선한다."""
    hits = [d for d in found if d.box[0] <= x <= d.box[2] and d.box[1] <= y <= d.box[3]]
    return min(hits, key=lambda d: (d.box[0]+d.box[2]-2*x)**2 + (d.box[1]+d.box[3]-2*y)**2,
               default=None)


def draw_camera(sim, eyes):
    image = eyes.image
    if image is None:
        image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    view = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), (WIDTH*SCALE, HEIGHT*SCALE))
    choice = sim.selection()
    accent = READY if choice.ready else MOVE
    for d in sim.seen:
        x0, y0, x1, y1 = (round(v*SCALE) for v in d.box)
        active = d is choice.item
        color = accent if active else (230, 190, 80)
        cv2.rectangle(view, (x0, y0), (x1, y1), color, 4 if active else 2)
        label = f"{d.name} {d.score:.0%}"
        y = (y0 + y1) // 2 + 7
        x = x1 + 4 if x1 + 100 < WIDTH*SCALE else max(0, x0 - 98)
        cv2.rectangle(view, (x, y-17), (x+94, y+2), (35, 30, 22), -1)
        cv2.putText(view, label, (x+3, y-2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

    mode = "LOCK" if sim.lock else "AUTO"
    if sim.busy:
        text = f"{sim.action.upper()}   {sim.picked or '-'}"
    elif sim.holding:
        text = f"HOLDING   {sim.picked}   |   Move to a basket or zone"
    elif sim.aim:
        text = f"{sim.aim[0]} aligned   |   Thumb down, then pinch"
    elif eyes.error:
        text = "DETECTOR STOPPED   |   Grab disabled"
    elif eyes.stale:
        text = "Waiting for fresh detections   |   Grab disabled"
    elif choice.item:
        d = choice.item
        text = f"{mode}   {d.name}   {d.score:.0%}   |   "
        if choice.ready:
            text += "READY"
        else:
            # 시점 2의 조작 방향. 맞은편에서 본 카메라 영상과 좌우가 반대다.
            dx, dy = sim.target[1]-d.xy[1], d.xy[0]-sim.target[0]
            text += "  ".join(f"{pos if v > 0 else neg} {abs(v)*1000:.0f} mm"
                              for v, pos, neg in ((dx, "Right", "Left"), (dy, "Up", "Down"))
                              if abs(v) >= 0.001)
    elif sim.lock:
        text = f"LOCK   {sim.lock.name} lost   |   Grab disabled"
    else:
        text = "AUTO   |   Move closer or click an object"
    view = cv2.copyMakeBorder(view, 0, 74, 0, 0, cv2.BORDER_CONSTANT, value=(35, 30, 22))
    cv2.putText(view, text, (16, HEIGHT*SCALE+29), cv2.FONT_HERSHEY_SIMPLEX, 0.67, accent, 2, cv2.LINE_AA)
    cv2.putText(view, "Left click: lock     Right click: auto     Directions: view 2",
                (16, HEIGHT*SCALE+58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, WHITE, 1, cv2.LINE_AA)
    return view


class PickView:
    def __init__(self, sim):
        self.sim = sim
        self.eyes = DetectorProcess(zone_half=sim.single_zone_half)
        sim.seen = []
        self.opened = False

    def mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.sim.lock = None
        elif event == cv2.EVENT_LBUTTONDOWN and not (self.sim.busy or self.sim.holding or self.eyes.stale):
            item = clicked(self.sim.seen, x/SCALE, y/SCALE)
            if item:
                self.sim.lock = item

    def clear(self):
        self.eyes.clear()
        self.sim.seen, self.sim.lock = [], None

    def update(self):
        previous = self.eyes.error
        self.eyes.update(self.sim)
        if self.eyes.error and not previous:
            print(f"물체 인식 중단: {self.eyes.error}")
        self.sim.seen = [d for d in self.eyes.found if reachable(d)]

    def show(self):
        if self.opened and cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            return False
        cv2.imshow(TITLE, draw_camera(self.sim, self.eyes))
        if not self.opened:
            cv2.setMouseCallback(TITLE, self.mouse)
            self.opened = True
        return True

    def close(self):
        self.eyes.close()
