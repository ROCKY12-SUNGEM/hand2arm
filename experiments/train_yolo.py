"""물체 인식 YOLO 전이학습. 앱과 충돌하지 않도록 별도 가상환경(.venv-yolo)에서 실행한다.

    .\\.venv-yolo\\Scripts\\python.exe experiments\\train_yolo.py

COCO 사진으로 학습된 작은 모델에서 시작해 make_yolo_data.py가 만든 사진으로 다시 학습하고,
OpenCV가 읽을 수 있는 ONNX로 바꿔 models/objects.onnx에 둔다. 앱에는 이 파일만 있으면 된다.
Ultralytics 코드와 이것으로 학습한 모델에는 AGPL-3.0이 적용된다. 모델 파일은 커밋하지 않는다.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "derived" / "objects" / "data.yaml"
RUNS = ROOT / "data" / "derived" / "yolo_runs"
SIZE = (320, 416)  # 세로, 가로. sim/camera.py의 사진 크기와 같다


def main():
    parser = argparse.ArgumentParser(description="물체 인식 전이학습")
    parser.add_argument("--base", default="yolo11n.pt", help="시작 가중치")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "objects.onnx")
    options = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(RUNS / options.base))  # 없으면 이 위치로 내려받는다
    model.train(data=str(DATA), epochs=options.epochs, batch=options.batch, imgsz=max(SIZE),
                project=str(RUNS), name="objects", exist_ok=True, seed=0, workers=4,
                fliplr=0.5, mosaic=0.5, close_mosaic=10, hsv_h=0.01, plots=False)
    best = YOLO(str(RUNS / "objects" / "weights" / "best.pt"))
    scores = best.val(data=str(DATA), split="test", imgsz=max(SIZE), project=str(RUNS),
                      name="test", exist_ok=True, plots=False)
    print(f"test mAP50 {scores.box.map50:.4f}  mAP50-95 {scores.box.map:.4f}")
    # opencv의 DNN이 읽기 쉬운 고정 크기로 내보낸다.
    path = best.export(format="onnx", imgsz=SIZE, opset=12, simplify=True, dynamic=False)
    options.out.parent.mkdir(exist_ok=True)
    shutil.copy2(path, options.out)
    print(f"저장: {options.out}")


if __name__ == "__main__":
    main()
