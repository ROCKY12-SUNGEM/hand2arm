"""웹캠 → HandFrame → FollowController를 PyBullet 없이 확인한다.

오른쪽 패널의 점은 가짜 그리퍼다. 명령 속도를 그대로 적분하고 작업대 경계에서 멈춘다.
grab/release가 나오면 1초 동안 BUSY로 두고 잡은 상태를 바꾼다. 실제 집기 물리는 sim 담당.

    .\\.venv\\Scripts\\python.exe vision\\follow_demo.py          # 웹캠
    .\\.venv\\Scripts\\python.exe vision\\follow_demo.py --check  # 카메라 없이 빈 화면 정지 검사
키: Q 종료, Esc 일시정지, R 초기화
"""

import argparse
import sys
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.follow import FollowController  # noqa: E402
from vision.hand_input import from_result  # noqa: E402
from vision.landmark_demo import MODEL, draw_skeleton, read_landmarks  # noqa: E402

WORKSPACE = 0.30   # 가짜 작업대 한 변(m). 실제 크기는 sim에서 정한다.
ACTION_MS = 1000   # 가짜 집기·놓기 동작 시간


class FakeGripper:
    """명령을 받아 위치와 잡은 상태만 흉내 낸다."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.xy = np.zeros(2)
        self.holding = False
        self.busy_until = -1
        self.last_t = None
        self.last_action = None

    def busy(self, now_ms):
        return now_ms < self.busy_until

    def apply(self, cmd, now_ms):
        if cmd.reset:
            self.reset()
        dt = 0.0 if self.last_t is None else (now_ms - self.last_t) / 1000.0
        self.last_t = now_ms
        if not cmd.stop:
            half = WORKSPACE / 2
            self.xy = np.clip(self.xy + np.array([cmd.vx, cmd.vy]) * dt, -half, half)
        if cmd.action:
            self.busy_until = now_ms + ACTION_MS
            self.holding = cmd.action == "grab"
            self.last_action = cmd.action


def draw_panel(height, frame_msg, cmd, grip, now_ms):
    panel = np.full((height, 360, 3), (34, 28, 23), dtype=np.uint8)
    green, orange, white = (150, 230, 85), (55, 190, 255), (245, 245, 245)

    def text(y, s, color=white):
        cv2.putText(panel, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    text(30, "HAND2ARM  /  FOLLOW TEST", green)
    if frame_msg.detected:
        score = "-" if frame_msg.score is None else f"{frame_msg.score:.0%}"
        ratio = "-" if frame_msg.pinch_ratio is None else f"{frame_msg.pinch_ratio:.2f}"
        text(62, f"Label  {frame_msg.label}   score {score}")
        text(88, f"Hand   {frame_msg.handedness}   ratio 4-8 {ratio}")
    else:
        text(62, "NO HAND", orange)
    text(122, f"Status {cmd.status}", orange if cmd.stop else green)
    text(148, f"vx {cmd.vx:+.3f}  vy {cmd.vy:+.3f} m/s")
    if grip.busy(now_ms):
        text(174, "Gripper " + {"grab": "GRABBING...", "release": "RELEASING..."}[grip.last_action], orange)
    else:
        text(174, f"Gripper {'HOLDING' if grip.holding else 'EMPTY'}",
             orange if grip.holding else green)

    # 위에서 본 가짜 작업대. 오른쪽 +x, 위쪽 +y.
    top, size = 200, 300
    cv2.rectangle(panel, (30, top), (30 + size, top + size), (90, 90, 90), 1)
    scale = size / WORKSPACE
    cx = int(30 + size / 2 + grip.xy[0] * scale)
    cy = int(top + size / 2 - grip.xy[1] * scale)
    color = orange if grip.holding else green
    cv2.drawMarker(panel, (cx, cy), color, cv2.MARKER_CROSS, 24, 2)
    text(top + size + 28, "Q quit   Esc pause   R reset")
    return panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="카메라 없이 빈 화면 정지 검사")
    parser.add_argument("--camera", type=int, default=0)
    options = parser.parse_args()
    if not MODEL.is_file():
        raise SystemExit(f"모델 파일을 내려받아 이 위치에 두세요. {MODEL}")
    import mediapipe as mp

    vision = mp.tasks.vision
    config = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    controller, grip = FollowController(), FakeGripper()

    with vision.GestureRecognizer.create_from_options(config) as recognizer:
        if options.check:
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            result = recognizer.recognize_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=blank), 0)
            msg = from_result(result, 0, 320, 240)
            cmd = controller.step(msg, 0)
            if msg.detected or not cmd.stop or cmd.action or (cmd.vx, cmd.vy) != (0.0, 0.0):
                raise RuntimeError("빈 화면 정지 검사 실패")
            print(f"OK: NO HAND -> {cmd.status} {cmd.to_dict()}")
            return

        cap = cv2.VideoCapture(options.camera)
        title = "Hand2Arm | Follow test"
        try:
            if not cap.isOpened():
                raise SystemExit("웹캠 열기 실패. 카메라 권한 또는 --camera 1을 확인하세요.")
            previous_ms = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("웹캠에서 프레임을 받지 못했습니다.")
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                now_ms = max(previous_ms + 1, monotonic_ns() // 1_000_000)
                result = recognizer.recognize_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), now_ms)
                previous_ms = now_ms

                msg = from_result(result, now_ms, w, h)
                cmd = controller.step(msg, now_ms, holding=grip.holding, busy=grip.busy(now_ms))
                grip.apply(cmd, now_ms)
                if cmd.action:
                    print(f"{now_ms} ms  {cmd.action}  {cmd.to_dict()}")

                xyz = read_landmarks(result)
                if xyz is not None:
                    draw_skeleton(frame, (xyz[:, :2] * [w, h]).astype(np.int32))
                    if msg.palm_xy:
                        cv2.drawMarker(frame, (int(msg.palm_xy[0] * w), int(msg.palm_xy[1] * h)),
                                       (150, 230, 85), cv2.MARKER_CROSS, 22, 3)
                panel = draw_panel(max(h, 560), msg, cmd, grip, now_ms)
                if h < len(panel):
                    frame = cv2.copyMakeBorder(frame, 0, len(panel) - h, 0, 0, cv2.BORDER_CONSTANT)
                cv2.imshow(title, np.hstack((frame, panel)))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key == 27:
                    controller.toggle_pause()
                if key in (ord("r"), ord("R")):
                    controller.reset()
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
