"""vision/train.ipynb를 코랩에서 돌릴 때 올릴 묶음을 만든다.

    .\\.venv\\Scripts\\python.exe -m experiments.make_colab_zip

학습에 필요한 코드, HaGRID 좌표, 비교용 모델만 정해진 목록대로 넣는다.
직접 수집한 좌표와 기록(data/private)은 넣지 않는다. 코드나 모델이 바뀌면 다시 만들어 올린다.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "derived" / "hand2arm_colab.zip"
CODE = ("control/follow.py", "vision/classifier.py", "vision/curves.py", "vision/hand_input.py",
        "vision/landmark_csv.py", "vision/landmark_demo.py", "vision/model.py", "vision/preprocess.py",
        "vision/train.py")
DATA = ("data/derived/hagrid/landmarks.csv", "models/hagrid.pt")
OPTIONAL = ("data/derived/yolo_runs/objects/results.csv",)  # 없으면 노트북이 YOLO 그래프만 건너뛴다


def main(out=OUT):
    missing = [name for name in (*CODE, *DATA) if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("필요한 파일이 없습니다: " + ", ".join(missing))
    names = [*CODE, *DATA, *(n for n in OPTIONAL if (ROOT / n).is_file())]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in names:
            z.write(ROOT / name, name)
    print(f"{out}  ({Path(out).stat().st_size / 1e6:.1f} MB)\n  " + "\n  ".join(names))


if __name__ == "__main__":
    main()
