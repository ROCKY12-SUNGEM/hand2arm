"""손 좌표 CSV의 공통 형식. collect.py(직접 수집)와 convert_hagrid.py(공개 자료)가 함께 쓴다.

한 행 = 한 손. 좌표는 MediaPipe가 낸 원본 그대로(화면 비율 0~1)이고 정규화하지 않는다.
x는 가로, y는 세로로 나눈 값이라 거리를 재려면 먼저 width, height를 곱해야 한다.
모르는 값은 0이 아니라 빈칸이다. (HaGRID에는 z, 실제 사용한 손, 기본 분류 결과가 없다)
"""

import csv
from pathlib import Path

SAMPLES = 25  # collect.py가 한 구간에서 모으는 프레임 수. 학습 코드가 시뮬레이터 없이 돌도록 여기에 둔다
LANDMARKS = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
FIELDS = ["source",      # collect / hagrid
          "split",       # HaGRID의 train/val/test. 직접 수집은 빈칸 (사람 기준으로 직접 나눈다)
          "subject",     # 사람 구분. 학습·평가를 나눌 때 같은 사람이 양쪽에 들어가면 안 된다
          "hand",        # 실제 사용한 손 left/right
          "label",       # palm / pinch / fist / no_gesture
          "raw_label",   # 원래 이름 (HaGRID의 ok, stop 등)
          "clip",        # 같은 사람·손·라벨의 몇 번째 구간인지 (HaGRID는 사진 이름)
          "frame",       # 구간 안의 순번 0~24. 빠진 번호는 손을 못 찾은 프레임
          "width", "height",
          "mp_hand", "mp_gesture", "mp_score",  # MediaPipe의 좌우 판정과 기본 분류
          "gap_ratio",   # 엄지-검지 끝 거리 ÷ 손 크기(픽셀). 이상한 표본을 찾는 용도
          *LANDMARKS]


def landmark_cells(points):
    """(21, 2) 또는 (21, 3) 좌표를 CSV 칸으로 바꾼다. z가 없으면 빈칸으로 둔다."""
    cells = {}
    for i, p in enumerate(points):
        cells[f"x{i}"], cells[f"y{i}"] = f"{p[0]:.6f}", f"{p[1]:.6f}"
        cells[f"z{i}"] = f"{p[2]:.6f}" if len(p) > 2 else ""
    return cells


def read_rows(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        if new:
            writer.writeheader()
        writer.writerows(rows)
