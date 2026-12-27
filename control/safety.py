"""failsafe. 인식 결과가 제어기로 가기 전에 거치는 한 곳이며, 로봇이 멈춰야 할 이유를 모아 판단한다.

  OK    정상
  HOLD  일시 정지. 원인이 사라지고 손을 0.3초 펴고 있으면 스스로 풀린다 (카메라 끊김, 손 위치 튐)
  LOCK  잠금. C 키(계속)나 R(초기화)을 눌러야 풀린다 (충돌, 밀림, 위치 튐 반복)

어느 단계에서도 그리퍼를 열지 않는다. 충돌 감지와 즉시 정지는 sim/robot.py가 하고 여기서는 잠금만 맡는다.
손 미검출, 낮은 점수, 오래된 입력은 전처럼 control/follow.py가 바로 멈춘다.
시뮬레이터용이다. 실제 로봇의 비상 정지나 안전 인증을 대신하지 않는다.
"""

import csv
import math
from datetime import datetime
from pathlib import Path

from control.follow import STALE_MS

LOG_PATH = Path(__file__).resolve().parents[1] / "data" / "private" / "safety.csv"  # .gitignore 대상

# 시작값. 웹캠으로 시험한 뒤 조정한다.
JUMP_DIST = 0.15      # 이웃한 두 프레임에서 손바닥이 화면의 이만큼 넘게 움직이고
JUMP_SPEED = 3.0      # 초당 화면 3개 폭보다 빠르면 다른 손으로 넘어간 것으로 본다
JUMP_GAP_MS = 150     # 두 프레임이 이보다 떨어져 있으면 비교하지 않는다
REPEAT, REPEAT_MS = 3, 10_000  # 이 시간 안에 이만큼 튀면 잠근다
RESUME_MS = 300       # 손을 이만큼 계속 펴고 있어야 일시 정지가 풀린다
ABORT_MS = 500        # 자동으로 내려가는 중에 손을 이만큼 잃으면 동작을 취소한다


class SafetyGuard:
    def __init__(self):
        self.reset()

    def reset(self):
        self.state, self.reason = "OK", ""
        self.jumps, self.last = [], None
        self.palm_since = self.lost_since = None

    def unlock(self):
        """C 키. 바로 움직이지 않고, 손을 다시 펴야 시작한다."""
        if self.state == "LOCK":
            self.jumps = []
            self._set("HOLD", "UNLOCKED")

    @property
    def text(self):
        """화면 표시용. OpenCV 글꼴이 한글을 못 그려 영문으로 쓴다."""
        if self.state == "LOCK":
            return f"LOCK {self.reason}  [C]"
        return f"HOLD {self.reason}" if self.state == "HOLD" else ""

    def _set(self, state, reason):
        self.state, self.reason, self.palm_since = state, reason, None

    def _jumped(self, msg):
        before, self.last = self.last, msg if msg.detected and msg.palm_xy else None
        if before is None or self.last is None:
            return False
        dt = msg.t_ms - before.t_ms
        if not 0 < dt <= JUMP_GAP_MS:
            return False
        moved = math.dist(msg.palm_xy, before.palm_xy)
        return moved > JUMP_DIST and moved / dt * 1000 > JUMP_SPEED

    def step(self, msg, now_ms, camera_ok=True, fault="", busy=False):
        """(제어기에 넘길 HandFrame 또는 None, 진행 중인 자동 하강을 취소할지)를 돌려준다."""
        new = msg is not None and (self.last is None or msg.t_ms != self.last.t_ms)
        jumped = self._jumped(msg) if new else False

        lost = not camera_ok or msg is None or not msg.detected or now_ms - msg.t_ms > STALE_MS
        self.lost_since = (self.lost_since if self.lost_since is not None else now_ms) if lost else None
        cancel = busy and lost and now_ms - self.lost_since >= ABORT_MS

        if self.state == "LOCK":
            return None, cancel
        if fault:
            self._set("LOCK", fault)
            return None, False
        if not camera_ok:
            self._set("HOLD", "CAMERA LOST")
            return None, cancel
        if jumped:
            self.jumps = [t for t in self.jumps if now_ms - t < REPEAT_MS] + [now_ms]
            self._set(*(("LOCK", "HAND UNSTABLE") if len(self.jumps) >= REPEAT else ("HOLD", "HAND JUMP")))
            return None, cancel
        if self.state == "HOLD":
            if lost or not msg.valid or msg.label != "palm":
                self.palm_since = None
                return None, cancel
            if self.palm_since is None:
                self.palm_since = now_ms
            if now_ms - self.palm_since < RESUME_MS:
                return None, cancel
            self._set("OK", "")
        return msg, cancel


def log_event(event, player, hand, path=LOG_PATH):
    """멈춘 이유를 한 줄 남긴다."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.is_file()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if fresh:
            writer.writerow(("time", "player", "hand", "event"))
        writer.writerow((datetime.now().isoformat(timespec="seconds"), player, hand, event))
