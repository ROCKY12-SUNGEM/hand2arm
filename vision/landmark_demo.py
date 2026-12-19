"""한 손의 기본 제스처를 표시한다. --lab에서는 관절 좌표와 손끝 간격을 관찰한다."""

import argparse
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "gesture_recognizer.task"
COMMANDS = {
    "Victory": "RIGHT",
    "Pointing_Up": "LEFT",
    "Thumb_Up": "FORWARD",
    "Thumb_Down": "BACKWARD",
    "Open_Palm": "STOP",
}
MIN_SCORE = 0.60  # 첫 실습을 위한 시작값. 팀별 검증 후 조정한다.
CHAINS = ((0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12),
          (13, 14, 15, 16), (17, 18, 19, 20), (0, 5, 9, 13, 17, 0))


def read_landmarks(result):
    """한 손의 좌표를 읽는다. 각 행은 관절 번호, 각 열은 x, y, z다."""
    if not result.hand_landmarks:
        return None
    xyz = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]],
                   dtype=np.float32)
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
        return None
    return xyz


def draw_skeleton(frame, xy):
    for chain in CHAINS:
        cv2.polylines(frame, [xy[list(chain)]], False, (165, 247, 65), 2)
    for x, y in xy:
        cv2.circle(frame, (x, y), 4, (255, 255, 255), -1)


def measure(xyz, width, height):
    """손바닥 중심은 영상 좌표로, 두 손끝 거리는 원본 영상의 픽셀로 구한다."""
    center = xyz[[0, 5, 9, 13, 17], :2].mean(axis=0)
    pixels = xyz[:, :2] * [width, height]
    gap = np.linalg.norm(pixels[4] - pixels[8])
    return center, gap


def draw_lab(frame, result, xyz, show_ids):
    """왼쪽은 좌우 반전 영상, 오른쪽은 현재 프레임의 관찰값이다."""
    height, width = frame.shape[:2]
    scale = min(1.0, 900 / width, 600 / height)
    w, h = round(width * scale), round(height * scale)
    view = cv2.resize(frame, (w, h)) if scale < 1 else frame.copy()
    panel = np.full((max(420, h), 350, 3), (34, 28, 23), dtype=np.uint8)
    green, orange = (150, 230, 85), (55, 190, 255)

    def label(y, message, color=(245, 245, 245), x=16):
        cv2.putText(panel, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color, 1, cv2.LINE_AA)

    label(30, "HAND2ARM   /   LANDMARK LAB", green)
    if xyz is None:
        label(80, "NO HAND  ->  STOP", orange)
        label(115, "Show one hand to the camera.")
    else:
        center, gap = measure(xyz, width, height)
        xy = (xyz[:, :2] * [w, h]).astype(np.int32)
        draw_skeleton(view, xy)
        cv2.line(view, tuple(xy[4]), tuple(xy[8]), orange, 2, cv2.LINE_AA)
        cv2.drawMarker(view, tuple((center * [w, h]).astype(int)), green,
                       cv2.MARKER_CROSS, 22, 3)
        ids = range(21) if show_ids else (0, 4, 8)
        for i in ids:
            x, y = xy[i]
            pos = (max(0, min(x + 5, w - 24)), max(15, min(y - 6, h - 3)))
            cv2.putText(view, str(i), pos, 0, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(view, str(i), pos, 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        side = result.handedness[0][0].category_name if result.handedness and result.handedness[0] else "?"
        gesture = result.gestures[0][0] if result.gestures and result.gestures[0] else None
        label(66, f"MP hand   {side}    |    21 x 3 = 63")
        name = f"{gesture.category_name}  {gesture.score:.0%}" if gesture else "None"
        label(94, f"Gesture   {name}")
        label(135, "Point", green)
        for col, axis in enumerate("xyz"):
            label(135, axis, green, 120 + col * 78)
        for row, (i, part) in enumerate(((0, "Wrist"), (4, "Thumb"), (8, "Index"))):
            label(165 + row * 30, f"{i} {part}")
            for col, value in enumerate(xyz[i]):
                label(165 + row * 30, f"{value:.3f}", x=108 + col * 78)
        label(273, f"Palm   x {center[0]:.3f}    y {center[1]:.3f}", green)
        label(307, f"Gap   4 - 8     {gap:.1f} px", orange)
        label(337, f"Mirror   {width} x {height}   |   y down")

    label(380, "N  toggle IDs     P  print XYZ")
    label(405, "Q / Esc  quit")
    if h < len(panel):
        view = cv2.copyMakeBorder(view, 0, len(panel) - h, 0, 0, cv2.BORDER_CONSTANT)
    return np.hstack((view, panel))


def annotate(frame, result):
    """검출 실패와 미등록 손 모양은 구분해서 표시하고 둘 다 정지한다."""
    label, score, command = "NO HAND", 0.0, "STOP"
    xyz = read_landmarks(result)
    if xyz is not None:
        height, width = frame.shape[:2]
        xy = (xyz[:, :2] * [width, height]).astype(np.int32)
        draw_skeleton(frame, xy)

        label = "OTHER"
        if result.gestures and result.gestures[0]:
            best = result.gestures[0][0]
            label, score = best.category_name or "OTHER", best.score
            if score >= MIN_SCORE:
                command = COMMANDS.get(label, "STOP")
        cv2.putText(frame, f"{xyz.shape} -> {xyz.size} features", (12, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 240, 255), 2)

    cv2.putText(frame, f"{label} {score:.0%}  ->  {command}", (12, 33),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (70, 255, 160), 2)
    return command


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true", help="카메라 없이 모델만 검사")
    args.add_argument("--camera", type=int, default=0, help="카메라 장치 번호")
    args.add_argument("--lab", action="store_true", help="관절 관찰 모드 (N 번호, P 좌표 출력)")
    options = args.parse_args()
    if not MODEL.is_file():
        raise SystemExit(f"모델 파일을 내려받아 이 위치에 두세요. {MODEL}")
    import mediapipe as mp

    # 1. 모델 로드. VIDEO 모드는 시간 순서대로 한 프레임씩 처리한다.
    vision = mp.tasks.vision
    config = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    with vision.GestureRecognizer.create_from_options(config) as recognizer:
        if options.check:
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=blank)
            result = recognizer.recognize_for_video(image, 0)
            if result.hand_landmarks or annotate(blank, result) != "STOP":
                raise RuntimeError("빈 화면 정지 검사 실패")
            print("OK: model loaded | NO HAND -> STOP")
            return

        cap = cv2.VideoCapture(options.camera)
        try:
            if not cap.isOpened():
                raise SystemExit("웹캠 열기 실패. 카메라 권한 또는 --camera 1을 확인하세요.")
            previous_ms = -1
            show_ids = False
            title = "Hand2Arm | Landmark Lab" if options.lab else "Hand2Arm | Q or Esc to quit"
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("웹캠에서 프레임을 받지 못했습니다.")
                # 2. 좌우 반전 기준을 고정하고 OpenCV BGR을 MediaPipe RGB로 변환한다.
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                now_ms = max(previous_ms + 1, monotonic_ns() // 1_000_000)
                result = recognizer.recognize_for_video(image, now_ms)
                previous_ms = now_ms

                # 3. 관찰 모드는 관절 번호와 좌표를, 기본 모드는 명령을 표시한다.
                if options.lab:
                    xyz = read_landmarks(result)
                    frame = draw_lab(frame, result, xyz, show_ids)
                else:
                    annotate(frame, result)
                cv2.imshow(title, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if options.lab and key in (ord("n"), ord("N")):
                    show_ids = not show_ids
                if options.lab and key in (ord("p"), ord("P")):
                    if xyz is None:
                        print("NO HAND -> STOP")
                    else:
                        print("ID       x        y        z")
                        for i, (x, y, z) in enumerate(xyz):
                            print(f"{i:2d} {x:8.4f} {y:8.4f} {z:8.4f}")
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
