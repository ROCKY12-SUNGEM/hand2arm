"""손 위치 추종 제어기. HandFrame을 받아 시뮬레이터 명령(Command)을 낸다.

PLAN.md §4-2·§4-3, REQUIREMENTS.md F4·F5·F6의 규칙을 상태기계로 옮겼다.
제어기는 그리퍼 위치를 모른다. 손이 움직인 만큼의 속도를 내고, 작업대 경계는 시뮬레이터가 막는다.
시뮬레이터는 새 명령이 올 때까지 마지막 속도를 유지하고, 제어기는 오래된 입력이면 0을 보낸다.
"""

from dataclasses import dataclass

import numpy as np

# 예비 시험 전 시작값. 바꾸면 DECISIONS.md에 남긴다.
GAIN = 0.60          # 손이 화면 가로 전체를 움직일 때 그리퍼가 움직이는 거리(m)
MAX_SPEED = 0.25     # 평면 최대 속도(m/s). 키보드 모드와 같은 값을 쓴다.
DEADBAND = 0.004     # 기준점에서 이만큼(화면 비율) 벗어나기 전에는 떨림으로 보고 움직이지 않는다.
STALE_MS = 250       # 마지막 입력이 이보다 오래되면 정지한다 (F6).
CONFIRM_MS = 300     # 핀치를 이만큼 유지해야 집기·놓기를 한 번 요청한다 (F4).
MIN_SCORE = 0.60     # 학습 모델 점수 하한 (F5).


@dataclass
class Command:
    """제어 → 시뮬레이터 메시지. status는 화면 표시용이며 시뮬레이터는 쓰지 않는다."""
    vx: float = 0.0
    vy: float = 0.0
    action: str | None = None  # None / "grab" / "release" (한 번만 나온다)
    stop: bool = True
    reset: bool = False
    status: str = ""

    def to_dict(self):
        return {"vx": self.vx, "vy": self.vy, "action": self.action,
                "stop": self.stop, "reset": self.reset}


class FollowController:
    """한 손 추종 상태기계.

    상태 변수
      anchor     : 직전 기준 손바닥 위치. None이면 다음 palm에서 새로 잡고 첫 이동량은 0
      armed      : 손을 편 뒤에만 True. 핀치 요청을 한 번 보내면 False로 돌아간다
      pinch_since: 현재 핀치가 시작된 시각. 끊기면 None (요청 취소)
    """

    def __init__(self, gain=GAIN, max_speed=MAX_SPEED, deadband=DEADBAND,
                 stale_ms=STALE_MS, confirm_ms=CONFIRM_MS, min_score=MIN_SCORE,
                 require_trained=False):
        self.gain, self.max_speed, self.deadband = gain, max_speed, deadband
        self.stale_ms, self.confirm_ms, self.min_score = stale_ms, confirm_ms, min_score
        self.require_trained = require_trained  # 1/31 모드: 학습 모델의 pinch만 동작시킨다
        self.paused = False
        self._reset_pending = False
        self._clear()

    # --- 외부 키 입력 -------------------------------------------------------
    def toggle_pause(self):
        """Esc. 일시정지 중에는 모든 이동과 요청을 막고, 풀리면 손을 다시 펴야 시작한다."""
        self.paused = not self.paused
        self._clear()

    def reset(self):
        """R. 다음 step에서 reset=True를 한 번 보내고 입력 기록을 비운다."""
        self._reset_pending = True

    # --- 내부 도우미 ---------------------------------------------------------
    def _clear(self):
        self.anchor = None
        self.prev_t = None
        self.armed = False
        self.pinch_since = None
        self.hand = None

    def _halt(self, status, keep_armed=True):
        """평면 정지. 기준점과 대기 중인 핀치는 지운다. 그리퍼는 건드리지 않는다."""
        self.anchor = None
        self.prev_t = None
        self.pinch_since = None
        if not keep_armed:
            self.armed = False
        return Command(stop=True, status=status)

    def _lose(self, status):
        """입력을 잃었다. 손을 다시 펴기 전까지 아무 요청도 받지 않는다."""
        self._clear()
        return Command(stop=True, status=status)

    # --- 한 주기 -------------------------------------------------------------
    def step(self, frame, now_ms, holding=False, busy=False):
        """frame: HandFrame 또는 None(아직 입력 없음). holding·busy는 시뮬레이터 상태."""
        if self._reset_pending:
            self._reset_pending = False
            self._clear()
            return Command(stop=True, reset=True, status="RESET")
        if self.paused:
            return Command(stop=True, status="PAUSED")
        if busy:
            # 집기·놓기 자동 동작 중. 이동과 새 요청을 막는다.
            return self._halt("BUSY", keep_armed=False)
        if frame is None or now_ms - frame.t_ms > self.stale_ms:
            return self._lose("NO INPUT")
        if not frame.detected:
            return self._lose("NO HAND")
        if self.hand and frame.handedness and frame.handedness != self.hand:
            return self._lose("HAND CHANGED")
        if frame.handedness:
            self.hand = frame.handedness

        if not frame.valid or frame.label is None:
            return self._halt("UNCERTAIN")
        if frame.source == "trained" and (frame.score is None or frame.score < self.min_score):
            return self._halt("LOW SCORE")

        if frame.label == "palm":
            return self._follow(frame)
        if frame.label == "pinch":
            return self._pinch(frame, holding)
        if frame.label == "fist":
            return self._halt("CLUTCH")
        # no_gesture: 정지만 한다. 펴기→핀치 사이 전환 구간이므로 armed는 유지한다.
        return self._halt("OTHER")

    def _follow(self, frame):
        self.armed = True
        self.pinch_since = None
        palm = np.asarray(frame.palm_xy, dtype=np.float64)
        if self.anchor is None:
            self.anchor, self.prev_t = palm, frame.t_ms
            return Command(stop=True, status="ANCHOR")
        offset = palm - self.anchor
        dt = (frame.t_ms - self.prev_t) / 1000.0  # 직전 프레임과의 간격
        self.prev_t = frame.t_ms
        if np.linalg.norm(offset) < self.deadband or dt <= 0:
            # 기준점은 그대로 둔다. 천천히 움직여도 누적되면 결국 이동한다.
            return Command(vx=0.0, vy=0.0, stop=False, status="FOLLOW")
        # 이번 프레임 동안 offset만큼 따라가도록 속도로 바꾼다.
        # 화면 아래가 +y인 영상 좌표를 위쪽 +y로 바꾼다.
        v = self.gain * np.array([offset[0], -offset[1]]) / dt
        speed = np.linalg.norm(v)
        if speed > self.max_speed:
            v *= self.max_speed / speed
        self.anchor = palm
        return Command(vx=float(v[0]), vy=float(v[1]), stop=False, status="FOLLOW")

    def _pinch(self, frame, holding):
        self.anchor = None  # 핀치가 시작되면 평면 이동을 멈춘다.
        self.prev_t = None
        if self.require_trained and frame.source != "trained":
            self.pinch_since = None
            return Command(stop=True, status="PINCH BLOCKED (baseline)")
        if not self.armed:
            return Command(stop=True, status="OPEN HAND FIRST")
        if self.pinch_since is None:
            self.pinch_since = frame.t_ms
        if frame.t_ms - self.pinch_since < self.confirm_ms:
            return Command(stop=True, status="PINCH HOLD")
        self.armed = False
        self.pinch_since = None
        action = "release" if holding else "grab"
        return Command(stop=True, action=action, status=action.upper())
