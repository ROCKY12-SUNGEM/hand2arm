"""README의 웹캠 결과를 남이 확인할 수 있게 results/에 CSV로 내보낸다. 원본 기록과 모델은 바꾸지 않는다.

    .\\.venv\\Scripts\\python.exe -m experiments.export_results

공개하지 않는 것: 측정 날짜와 시각, 손 관절 좌표.
2026-12-27까지의 기록만 다룬다. 그 뒤에 잰 기록은 섞지 않는다.
"""

import csv

from sim.tasks import read_rows as read_trials
from vision.classifier import PRETRAINED, TrainedClassifier
from vision.curves import ROOT
from vision.hand_input import LABELS
from vision.landmark_csv import read_rows
from vision.train import COLLECTED, app_predictions, rule_predictions

OUT = ROOT / "results"
SESSIONS = {"2026-12-24": 1, "2026-12-27": 2}
FIRST_NEW_CLIP, LAST_NEW_CLIP = 4, 6  # 핀치 기준을 0.20으로 정한 뒤 새로 모은 구간


def trials(rows):
    """운반 시도. 날짜는 측정 묶음 번호로, 시각은 전체 순서로 바꾼다."""
    out = []
    for r in rows:
        session = SESSIONS.get(r["time"][:10])
        if session is None:
            continue
        # 첫 측정 때 학습 모델의 핀치 기준은 0.30이었다. 기존 방식은 처음부터 0.20이다.
        limit = "0.30" if session == 1 and r["classifier"] != "baseline" else "0.20"
        out.append({"order": len(out) + 1, "session": session, "pinch_limit": limit,
                    **{k: v for k, v in r.items() if k != "time"}})
    return out


def predictions(rows):
    """새로 모은 웹캠 표본의 정답과 두 방식의 판정."""
    rows = [r for r in rows if FIRST_NEW_CLIP <= int(r["clip"]) <= LAST_NEW_CLIP]
    base, app = rule_predictions(rows), app_predictions(TrainedClassifier(PRETRAINED), rows)
    return [{"id": i, "subject": r["subject"], "hand": r["hand"], "clip": r["clip"], "frame": r["frame"],
             "label": r["label"], "baseline": LABELS[b], "trained_app": LABELS[a]}
            for i, (r, b, a) in enumerate(zip(rows, base, app), 1)]


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"저장: {OUT / name} ({len(rows)}행)")


if __name__ == "__main__":
    write("trials.csv", trials(read_trials()))
    write("webcam_predictions.csv", predictions(read_rows(COLLECTED)))
