"""기존 웹캠 데모와 같은 설정으로 XR 사진을 시간순 재생한다. 로봇 명령은 보내지 않는다."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

from vision.landmark_demo import MODEL, read_landmarks

ROOT = Path(__file__).resolve().parents[1]
NAME = "egocentric-xr-hand-gestures"
DATA = ROOT / "data" / "raw" / NAME / "data"
OUT = ROOT / "data" / "derived" / NAME


def main():
    with (DATA / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    config = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )
    results = []
    counts = defaultdict(Counter)
    with vision.GestureRecognizer.create_from_options(config) as recognizer:
        for r in rows:
            path = DATA / r["file_name"]
            frame = cv2.imread(str(path))
            if frame is None or frame.shape != (1080, 1920, 3):
                raise ValueError(path)
            rgb = cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = recognizer.recognize_for_video(image, round(float(r["t_seconds"]) * 1000))
            xyz = read_landmarks(result)
            # 좌우 반전을 되돌린 원본 사진의 손목 x. 실제 왼손/오른손 판정에 쓰지 않는다.
            x = round(1 - float(xyz[0, 0]), 5) if xyz is not None else ""
            top = result.gestures[0][0] if result.gestures and result.gestures[0] else None
            name = top.category_name if top else "NO_HAND" if xyz is None else "UNCLASSIFIED"
            counts[r["label"]][name] += 1
            results.append([r["file_name"], r["label"], x, name, top.score if top else ""])
            if len(results) % 1000 == 0:
                print(len(results), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "replay.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "segment_label", "original_wrist_x", "top_gesture", "score"])
        writer.writerows(results)
    for label, counts_by_name in counts.items():
        print(label, dict(counts_by_name))


if __name__ == "__main__":
    main()
