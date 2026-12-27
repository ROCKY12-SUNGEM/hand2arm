"""기존 PyBullet 합성 이미지와 라벨, YOLO11n 시작 가중치만 코랩용으로 묶는다."""

import hashlib
import zipfile
from pathlib import Path

DERIVED = Path(__file__).resolve().parents[1] / "data" / "derived"
DATA = DERIVED / "objects"
BASE = DERIVED / "yolo_runs" / "yolo11n.pt"
COUNTS = {"train": 3000, "val": 400, "test": 400}
QUICK = {"train": 64, "val": 16, "test": 16}


def pack(counts, suffix):
    out = DERIVED / f"hand2arm_yolo{suffix}.zip"
    temp = out.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.write(BASE, BASE.name)
            for split, count in counts.items():
                for i in range(count):
                    for folder, ext in (("images", "png"), ("labels", "txt")):
                        name = f"{folder}/{split}/{split}_{i:05d}.{ext}"
                        archive.write(DATA / name, name)
        temp.replace(out)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{out.name}  {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1":
        raise SystemExit("노트북과 YOLO11n 시작 가중치가 일치하지 않습니다.")
    pack(QUICK, "_quick")
    pack(COUNTS, "")
