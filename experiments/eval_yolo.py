"""앱이 쓰는 것과 같은 경로(ONNX + OpenCV)로 test 사진을 평가한다. .venv에서 실행한다.

    .\\.venv\\Scripts\\python.exe -m experiments.eval_yolo

실제 물체와 0.5 이상 겹친 상자만 찾은 것으로 본다. 위치 오차는 똑바로 서서 바닥에 있는 물체만 잰다.
"""

import argparse
import json
import time
from collections import Counter

import cv2
import numpy as np

from experiments.make_yolo_data import OUT
from sim import objects
from sim.detector import MODEL, ObjectDetector


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def match(found, truth):
    """점수가 높은 것부터 가장 많이 겹치는 실제 물체와 짝짓는다. (짝, 짝 없는 Detection, 놓친 물체)."""
    left, pairs, extra = list(truth), [], []
    for d in found:
        best = max(left, key=lambda t: iou(d.box, t["box"]), default=None)
        if best is None or iou(d.box, best["box"]) < 0.5:
            extra.append(d)
        else:
            left.remove(best)
            pairs.append((d, best))
    return pairs, extra, left


def main():
    parser = argparse.ArgumentParser(description="물체 인식 평가")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    options = parser.parse_args()
    detector = ObjectDetector(options.model)
    truths = json.loads((OUT / f"truth_{options.split}.json").read_text(encoding="utf-8"))
    total, right, wrong, false, errors, times = Counter(), Counter(), Counter(), 0, {}, []
    for name, truth in truths.items():
        rgb = cv2.imread(str(OUT / "images" / options.split / f"{name}.png"))[:, :, ::-1].copy()
        start = time.perf_counter()
        found = detector(rgb)
        times.append((time.perf_counter() - start) * 1000)
        pairs, extra, _ = match(found, truth)
        # 거의 가려져 정답에서 뺀 물체는 찾아도 못 찾아도 점수에 넣지 않는다.
        total.update(t["name"] for t in truth if t["labeled"])
        false += len(extra)
        for d, t in pairs:
            if not t["labeled"]:
                continue
            if d.name != t["name"]:
                wrong[t["name"], d.name] += 1
                continue
            right[t["name"]] += 1
            if t["upright"] and not t["held"]:
                errors.setdefault(t["name"], []).append(1000 * np.hypot(d.xy[0] - t["pos"][0],
                                                                        d.xy[1] - t["pos"][1]))
    print(f"{options.split} {len(truths)}장, 물체 {sum(total.values())}개")
    print(f"{'물체':8s} 찾음        위치 오차 중앙값 / 95% (mm)")
    for name in objects.NAMES:
        e = errors.get(name, [float("nan")])
        print(f"{name:8s} {right[name]:4d}/{total[name]:<4d}   {np.median(e):5.1f} / {np.percentile(e, 95):5.1f}")
    e = np.concatenate(list(errors.values()))
    print(f"전체     {sum(right.values()):4d}/{sum(total.values()):<4d}   {np.median(e):5.1f} / "
          f"{np.percentile(e, 95):5.1f}   최대 {e.max():.1f}")
    print(f"다른 물체로 앎 {dict(wrong)}, 없는 물체를 찾음 {false}")
    print(f"인식 시간 중앙값 {np.median(times):.0f} ms (사진 그리기 제외)")


if __name__ == "__main__":
    main()
