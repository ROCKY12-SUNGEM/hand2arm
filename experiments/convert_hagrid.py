"""HaGRIDv2 손 좌표에서 필요한 만큼만 골라 우리 CSV 형식으로 바꾼다. 사진은 저장하지 않는다.

    .\\.venv\\Scripts\\python.exe -m experiments.convert_hagrid              # 조작용 라벨 4종
    .\\.venv\\Scripts\\python.exe -m experiments.convert_hagrid --gestures   # 이름만 알아볼 추가 제스처

원본 주석에는 사진 크기가 없는데 세로·가로 사진이 섞여 있다. 크기를 모르면 손이 찌그러지므로
고른 사진마다 zip 안의 JPEG 앞부분만 읽어 실제 가로·세로를 구한다.
받은 주석과 사진 크기는 data/raw/hagrid/에 남아 다시 실행하면 이어서 쓴다.

출처: https://github.com/hukenovs/hagrid (CC BY-SA 4.0을 고친 자체 라이선스. 공개 시 출처 표시와
      동일 조건 공유가 필요하다)
"""

import argparse
import http.client
import io
import json
import random
import struct
import threading
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np

from vision.hand_input import GESTURES, pinch_ratio
from vision.landmark_csv import append_rows, landmark_cells

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "hagrid"
OUT = ROOT / "data" / "derived" / "hagrid" / "landmarks.csv"
GESTURES_OUT = OUT.with_name("gestures.csv")
BASE = "https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/"
ANNOTATIONS = BASE + "hagrid_v2/annotations_with_landmarks/annotations.zip"
V1_IMAGES = BASE + "hagrid/hagrid_dataset_new_554800/hagrid_dataset/{}.zip"
V2_IMAGES = BASE + "hagrid_v2/hagrid_v2_zip/{}.zip"
V2_CLASSES = {"grip", "point", "rock", "one", "no_gesture"}

# 우리 라벨 ← HaGRID 이름. four처럼 palm과 구분이 애매한 모양은 넣지 않는다.
SOURCES = {
    "palm": ("palm", "stop"),
    "pinch": ("ok",),
    "fist": ("fist",),
    "no_gesture": ("peace", "like", "dislike", "one", "call", "rock", "three", "point",
                   "grip", "no_gesture"),
}
HEAD_BYTES = (16_000, 300_000)  # 먼저 조금 읽고, 크기 정보가 더 뒤에 있으면 넉넉히 다시 읽는다
WORKERS = 8
_local = threading.local()


def fetch(url, start, end):
    """url의 start~end 바이트(양끝 포함). 스레드마다 연결을 재사용한다."""
    part = urlsplit(url)
    for attempt in range(4):
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPSConnection(part.netloc, timeout=30)
            _local.conn.request("GET", part.path, headers={"Range": f"bytes={start}-{end}"})
            response = _local.conn.getresponse()
            data = response.read()
            if response.status != 206:
                raise OSError(f"HTTP {response.status}")
            return data, int(response.headers["Content-Range"].rsplit("/", 1)[1])
        except (OSError, http.client.HTTPException):
            if getattr(_local, "conn", None) is not None:
                _local.conn.close()
            _local.conn = None
            if attempt == 3:
                raise


class RemoteFile(io.RawIOBase):
    """zipfile이 인터넷의 zip을 필요한 부분만 읽게 해 준다."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = fetch(url, 0, 0)[1]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buffer):
        if self.pos >= self.size or not len(buffer):
            return 0
        data, _ = fetch(self.url, self.pos, min(self.size, self.pos + len(buffer)) - 1)
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def open_zip(url):
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(url), 1 << 20))


def jpeg_size(data):
    """JPEG 앞부분에서 (가로, 세로)를 읽는다. 정보가 아직 안 나왔으면 None."""
    if data[:2] != b"\xff\xd8":
        raise ValueError("JPEG가 아님")
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None
        if 0xC0 <= data[i + 1] <= 0xC2:
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return w, h
        i += 2 + struct.unpack(">H", data[i + 2:i + 4])[0]
    return None


def image_size(url, offset):
    """zip 안 한 파일의 시작 위치에서 사진 크기만 읽는다."""
    for n in HEAD_BYTES:
        b, _ = fetch(url, offset, offset + n)
        name_len, extra_len = struct.unpack("<HH", b[26:30])
        body = b[30 + name_len + extra_len:]
        if struct.unpack("<H", b[8:10])[0] == 8:
            body = zlib.decompressobj(-15).decompress(body)
        size = jpeg_size(body)
        if size:
            return size
    return None


def load_annotation(archive_names, split, name):
    """클래스 하나의 주석. 없으면 내려받아 보관한다."""
    path = RAW / "annotations" / split / f"{name}.json"
    if not path.is_file():
        member = next(n for n in archive_names
                      if n.endswith(f"{split}/{name}.json") and ".ipynb_checkpoints" not in n)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(open_zip(ANNOTATIONS).read(member))
        part.replace(path)  # 받다가 끊긴 파일을 완성본으로 착각하지 않게 마지막에 이름을 바꾼다
    return json.loads(path.read_text(encoding="utf-8"))


def pick(records, name, count, rng):
    """한 사람당 한 장씩만 골라 최대한 많은 사람을 담는다."""
    items = sorted(records.items())
    rng.shuffle(items)
    users, chosen = set(), []
    for image, r in items:
        if len(chosen) == count:
            break
        if r["user_id"] in users:
            continue
        points = next((p for lab, p in zip(r["labels"], r["hand_landmarks"] or [])
                       if lab == name and len(p) == 21), None)
        if points is None:
            continue
        users.add(r["user_id"])
        chosen.append((image, r["user_id"], points))
    return chosen


def find_sizes(name, images):
    """사진 이름 → (가로, 세로). 이미 구한 값은 다시 받지 않는다."""
    path = RAW / "sizes" / f"{name}.json"
    known = json.loads(path.read_text()) if path.is_file() else {}
    todo = [i for i in images if i not in known]
    if todo:
        url = (V2_IMAGES if name in V2_CLASSES else V1_IMAGES).format(name)
        offsets = {Path(z.filename).stem: z.header_offset for z in open_zip(url).infolist()}

        def one(image):
            try:
                return image, image_size(url, offsets[image]) if image in offsets else None
            except (OSError, ValueError, http.client.HTTPException, zlib.error, struct.error):
                return image, None

        with ThreadPoolExecutor(WORKERS) as pool:
            known.update({i: s for i, s in pool.map(one, todo) if s})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(known))
    return known


def main():
    parser = argparse.ArgumentParser(description="HaGRIDv2 좌표 변환")
    parser.add_argument("--train", type=int, help="라벨당 학습 표본 수 (기본 2000, --gestures는 1000)")
    parser.add_argument("--val", type=int, help="라벨당 검증 표본 수 (기본 학습의 1/5)")
    parser.add_argument("--test", type=int, help="라벨당 평가 표본 수 (기본 학습의 1/5)")
    parser.add_argument("--gestures", action="store_true",
                        help="추가 제스처를 landmarks.csv와 별도의 gestures.csv로 변환")
    options = parser.parse_args()
    sources = {name: (name,) for name in GESTURES} if options.gestures else SOURCES
    out = GESTURES_OUT if options.gestures else OUT
    train = options.train or (1000 if options.gestures else 2000)
    counts = {"train": train, "val": options.val or train // 5, "test": options.test or train // 5}
    start = perf_counter()
    RAW.mkdir(parents=True, exist_ok=True)

    names = open_zip(ANNOTATIONS).namelist()
    jobs = [(split, label, name) for split in counts for label, group in sources.items()
            for name in group]
    with ThreadPoolExecutor(3) as pool:  # 내려받기만 동시에 한다
        list(pool.map(lambda j: load_annotation(names, j[0], j[2]) and None, jobs))
    print(f"주석 준비 {perf_counter() - start:.0f}초", flush=True)

    chosen = {}
    for split, label, name in jobs:
        n = counts[split] // len(sources[label])
        rng = random.Random(f"{split}/{name}")  # 다시 실행해도 같은 표본
        chosen[split, label, name] = pick(load_annotation(names, split, name), name, n, rng)

    rows, lost = [], 0
    groups = {name: {k: v for k, v in chosen.items() if k[2] == name}
              for name in dict.fromkeys(j[2] for j in jobs)}
    with ThreadPoolExecutor(3) as pool:  # 클래스마다 zip과 크기 파일이 달라 동시에 받아도 섞이지 않는다
        found = pool.map(lambda g: find_sizes(g[0], [i for v in g[1].values() for i, _, _ in v]),
                         groups.items())
        all_sizes = dict(zip(groups, found))
    for name, mine in groups.items():
        sizes = all_sizes[name]
        for (split, label, _), items in mine.items():
            for image, user, points in items:
                if image not in sizes:
                    lost += 1
                    continue
                w, h = sizes[image]
                ratio = pinch_ratio(np.array(points), w, h)
                rows.append({"source": "hagrid", "split": split, "subject": f"H{user[:16]}",
                             "label": label, "raw_label": name, "clip": image, "frame": 0,
                             "width": w, "height": h,
                             "gap_ratio": "" if ratio is None else f"{ratio:.4f}",
                             **landmark_cells(points)})
        print(f"{name:12s} {sum(map(len, mine.values())):5d}장  {perf_counter() - start:.0f}초",
              flush=True)

    part = out.with_suffix(".part")
    part.unlink(missing_ok=True)
    append_rows(part, rows)
    part.replace(out)

    print(f"\n{len(rows)}행 저장, 사진 크기를 못 읽어 뺀 표본 {lost}개: {out}")
    people = {s: {r["subject"] for r in rows if r["split"] == s} for s in counts}
    print("사람 수 " + ", ".join(f"{s} {len(p)}" for s, p in people.items()))
    print("나눔 사이에 겹치는 사람",
          len(people["train"] & (people["val"] | people["test"])) + len(people["val"] & people["test"]))
    for split in counts:
        print(split, dict(Counter(r["label"] for r in rows if r["split"] == split)))
    for name in dict.fromkeys(r["raw_label"] for r in rows):
        g = [float(r["gap_ratio"]) for r in rows if r["raw_label"] == name and r["gap_ratio"]]
        print(f"{name:12s} 간격비 중앙값 {median(g):.2f}  0.20 이하 {np.mean(np.array(g) <= .2):.0%}")


if __name__ == "__main__":
    main()
