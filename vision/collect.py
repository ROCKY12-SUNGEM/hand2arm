"""웹캠으로 라벨별 손 좌표를 모은다. 영상은 저장하지 않고 관절 좌표만 CSV에 남긴다.

    .\\.venv\\Scripts\\python.exe vision\\collect.py --player P1 --hand right
    .\\.venv\\Scripts\\python.exe vision\\collect.py --check     # 카메라 없이 검사

  1~4    라벨 선택 (palm, pinch, fist, no_gesture)
  Space  녹화 시작. 2초 준비 후 5초 동안 25개를 모은다
  S / D  방금 녹화한 구간 저장 / 버리기
  Q, Esc 종료

연속한 프레임은 거의 똑같아서 모두 저장해도 정보가 늘지 않는다. 그래서 0.2초 간격으로만 뽑는다.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from time import monotonic_ns

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.tasks import player_code  # noqa: E402
from vision.hand_input import LABELS, from_result  # noqa: E402
from vision.landmark_csv import append_rows, landmark_cells, read_rows  # noqa: E402
from vision.landmark_demo import MODEL, draw_skeleton, read_landmarks  # noqa: E402

OUT = ROOT / "data" / "private" / "landmarks.csv"  # .gitignore 대상
READY_MS, STEP_MS, SAMPLES = 2000, 200, 25
ROUNDS = 3  # 라벨마다 권장하는 구간 수

# 구간마다 자세를 바꿔야 다양한 표본이 모인다. OpenCV 글꼴 때문에 영문으로 쓴다.
HINTS = {
    "palm": ("open hand, face camera", "move near and far", "tilt hand left and right"),
    "pinch": ("thumb+index touch, 3 fingers open", "move near and far", "tilt hand left and right"),
    "fist": ("close all fingers", "move near and far", "tilt hand left and right"),
    "no_gesture": ("V sign, then thumb up", "half closed hand", "ALMOST pinch, do not touch"),
}
GREEN, ORANGE, WHITE = (150, 230, 85), (55, 190, 255), (245, 245, 245)


class Clip:
    """녹화 한 구간. 시간 칸(0.2초)마다 표본 하나를 받는다."""

    def __init__(self, info, start_ms):
        self.info, self.begin = info, start_ms + READY_MS
        self.rows, self.next = [], 0

    def ready_left(self, now_ms):
        return max(0.0, (self.begin - now_ms) / 1000)

    @property
    def done(self):
        return self.next >= SAMPLES

    @property
    def missed(self):
        return self.next - len(self.rows)

    def add(self, now_ms, xyz, msg, gesture, score, width, height):
        """이번 프레임을 넣는다. 손이 없으면 그 칸을 비워 미검출로 센다."""
        slot = (now_ms - self.begin) // STEP_MS
        if self.done or slot < self.next:
            return
        slot = min(slot, SAMPLES)
        self.next = slot + 1 if slot < SAMPLES else SAMPLES  # 프레임이 늦어 건너뛴 칸도 미검출이다
        if xyz is None or slot >= SAMPLES:
            return
        self.rows.append({
            **self.info, "frame": slot, "width": width, "height": height,
            "mp_hand": msg.handedness or "", "mp_gesture": gesture or "",
            "mp_score": "" if score is None else f"{score:.4f}",
            "gap_ratio": "" if msg.pinch_ratio is None else f"{msg.pinch_ratio:.4f}",
            **landmark_cells(xyz)})


def count_clips(rows, player, hand):
    """라벨별로 이미 저장한 구간 수."""
    done = {(r["label"], r["clip"]) for r in rows if r["subject"] == player and r["hand"] == hand}
    return Counter(label for label, _ in done)


def clip_info(player, hand, label, number):
    return {"source": "collect", "split": "", "subject": player, "hand": hand,
            "label": label, "raw_label": label, "clip": number}


def draw(frame, player, hand, label, counts, clip, now_ms, message):
    h, w = frame.shape[:2]
    panel = np.full((max(h, 480), 400, 3), (34, 28, 23), dtype=np.uint8)

    def text(y, s, color=WHITE, scale=0.55):
        cv2.putText(panel, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text(30, f"COLLECT   {player}   {hand.upper()} HAND", GREEN)
    for i, name in enumerate(LABELS):
        mark = ">" if name == label else " "
        text(70 + i * 28, f"{mark} {i + 1}  {name}   {counts[name]}/{ROUNDS}",
             GREEN if name == label else WHITE)
    text(205, HINTS[label][counts[label] % ROUNDS], ORANGE)
    if clip is None:
        text(245, "Space: record")
    elif not clip.done:
        left = clip.ready_left(now_ms)
        text(245, f"GET READY {left:.1f}" if left > 0 else f"RECORDING {clip.next}/{SAMPLES}", ORANGE, 0.7)
    else:
        text(245, f"{len(clip.rows)} samples   missed {clip.missed}", ORANGE)
        ratios = [float(r["gap_ratio"]) for r in clip.rows if r["gap_ratio"]]
        if ratios:
            text(273, f"gap 4-8: min {min(ratios):.2f}  mid {median(ratios):.2f}  max {max(ratios):.2f}")
        text(305, "S: save    D: discard", GREEN, 0.7)
    text(350, message, ORANGE, 0.5)
    text(460, "1-4 label   Space record   Q quit", WHITE, 0.48)
    if h < len(panel):
        frame = cv2.copyMakeBorder(frame, 0, len(panel) - h, 0, 0, cv2.BORDER_CONSTANT)
    return np.hstack((frame, panel))


def make_recognizer():
    """app.py와 같은 모델·설정을 쓴다. 그래야 모은 좌표와 실제 조작 때의 좌표가 같은 성질을 가진다."""
    import mediapipe as mp

    vision = mp.tasks.vision
    config = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    return mp, vision.GestureRecognizer.create_from_options(config)


def detect(mp, recognizer, frame, now_ms):
    """좌우 반전된 BGR 프레임 → (좌표 또는 None, HandFrame, 기본 분류, 점수)."""
    h, w = frame.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = recognizer.recognize_for_video(image, now_ms)
    best = result.gestures[0][0] if result.gestures and result.gestures[0] else None
    return (read_landmarks(result), from_result(result, now_ms, w, h),
            best.category_name if best else None, best.score if best else None)


def check():
    mp, recognizer = make_recognizer()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    clip = Clip(clip_info("P1", "right", "palm", 1), 0)
    with recognizer:
        for t in range(0, READY_MS + STEP_MS * (SAMPLES + 1), 100):
            found = detect(mp, recognizer, blank, t)
            clip.add(t, *found, 640, 480)
    draw(blank, "P1", "right", "palm", Counter(), clip, t, "")
    if not clip.done or clip.rows or clip.missed != SAMPLES:
        raise RuntimeError("빈 화면 수집 검사 실패")
    print(f"OK: 빈 화면 -> 표본 0개, 미검출 {clip.missed}/{SAMPLES}")


def run(camera, player, hand, out=OUT):
    counts = count_clips(read_rows(out), player, hand)
    mp, recognizer = make_recognizer()
    cap = cv2.VideoCapture(camera)
    label, clip, message, previous_ms = LABELS[0], None, "", -1
    title = "Hand2Arm | Collect"
    try:
        if not cap.isOpened():
            raise SystemExit("웹캠 열기 실패. 카메라 권한 또는 --camera 1을 확인하세요.")
        with recognizer:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise SystemExit("웹캠에서 프레임을 받지 못했습니다.")
                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                now_ms = max(previous_ms + 1, monotonic_ns() // 1_000_000)
                previous_ms = now_ms
                xyz, msg, gesture, score = detect(mp, recognizer, frame, now_ms)
                if clip and not clip.done:
                    clip.add(now_ms, xyz, msg, gesture, score, w, h)
                if xyz is not None:
                    draw_skeleton(frame, (xyz[:, :2] * [w, h]).astype(np.int32))
                cv2.imshow(title, draw(frame, player, hand, label, counts, clip, now_ms, message))

                key = cv2.waitKey(1) & 0xFF
                char = chr(key).lower() if key != 255 else ""
                if key == 27 or char == "q" or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    if clip and clip.done and clip.rows:
                        print("저장하지 않은 마지막 구간은 버렸습니다.")
                    break
                if clip is None and char and char in "1234":
                    label, message = LABELS[int(char) - 1], ""
                elif clip is None and char == " ":
                    clip = Clip(clip_info(player, hand, label, counts[label] + 1), now_ms)
                    message = ""
                elif clip and clip.done and char == "d":
                    clip, message = None, "discarded"
                elif clip and clip.done and char == "s":
                    if not clip.rows:
                        clip, message = None, "no hand found, not saved"
                        continue
                    try:
                        append_rows(out, clip.rows)
                    except OSError as e:
                        message = "SAVE FAILED: close the CSV, press S"  # 구간은 남겨 두고 다시 시도
                        print(f"저장 실패: {e}")
                        continue
                    counts[label] += 1
                    clip, message = None, f"saved {label} {counts[label]}/{ROUNDS}"
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"{player} {hand}: " + ", ".join(f"{k} {counts[k]}/{ROUNDS}" for k in LABELS))
    print(f"저장 위치: {out}")


def main():
    parser = argparse.ArgumentParser(description="손 좌표 수집")
    parser.add_argument("--check", action="store_true", help="카메라 없이 검사")
    parser.add_argument("--player", help="참가자 코드(P1 등). 실명은 받지 않는다")
    parser.add_argument("--hand", choices=("left", "right"), help="실제로 쓰는 손")
    parser.add_argument("--camera", type=int, default=0)
    options = parser.parse_args()
    if not MODEL.is_file():
        raise SystemExit(f"모델 파일을 내려받아 이 위치에 두세요. {MODEL}")
    if options.check:
        return check()
    if not options.player or not options.hand:
        parser.error("--player P1 --hand right처럼 두 값을 모두 주세요")
    try:
        player_code(options.player)
    except ValueError as e:
        parser.error(str(e))
    run(options.camera, options.player, options.hand)


if __name__ == "__main__":
    main()
