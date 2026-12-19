"""공개 XR 원본의 무결성과 좌표를 확인하고 사람 검토용 표를 만든다."""
import csv
import hashlib
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = "egocentric-xr-hand-gestures"
RAW = ROOT / "data" / "raw" / NAME
OUT = ROOT / "data" / "derived" / NAME
EXAMPLES = {121, 388, 584, 723, 1800, 1980, 900, 1170, 1450, 2200, 2880, 5330}


def verify_files(rows):
    manifest = json.loads((RAW / "source_manifest.json").read_text(encoding="utf-8"))
    names = {"data/" + r["file_name"] for r in rows}
    names.update({"data/metadata.csv", "data/apple_keypoints.jsonl", "data/mediapipe_keypoints.jsonl"})
    if names != {k for k in manifest["files"] if k.startswith("data/")} or len(names) != len(rows) + 3:
        raise ValueError("원본 목록과 CSV 파일명이 다르거나 중복됨")
    size = 0
    for name in sorted(names):
        info = manifest["files"][name]
        data = (RAW / name).read_bytes()
        if "lfs" in info:
            valid = hashlib.sha256(data).hexdigest() == info["lfs"]["sha256"]
        else:
            valid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == info["blobId"]
        if not valid or len(data) != info["size"]:
            raise ValueError(name)
        size += len(data)
    print("Verified", len(names), "files,", size, "bytes")


def read_tracker(name, keys):
    with (RAW / "data" / f"{name}_keypoints.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    by_name = {row["file_name"]: row["hands"] for row in records}
    if len(records) != len(by_name) or by_name.keys() != keys:
        raise ValueError(name)
    return by_name


def points(hand, field):
    a = np.asarray(hand[field], dtype=float)
    if a.shape != (21, 3) or not np.isfinite(a).all():
        raise ValueError(field)
    return a


def gap_ratio(xyz):
    px = xyz[:, :2] * [1920, 1080]
    return np.linalg.norm(px[4] - px[8]) / np.linalg.norm(px[0] - px[9])


def make_gallery(samples):
    cards = []
    for row, ratios in samples:
        src = f'../../raw/{NAME}/data/{escape(row["file_name"])}'
        title = f'#{row["frame"]} · {escape(row["label"])}'
        details = "　".join(f"손 {i}　x {x:.2f} · 간격비 {v:.3f}" for x, i, v in sorted(ratios))
        cards.append(f'<article><a href="{src}"><img src="{src}" alt="{title}"></a>'
                     f'<h2>{title}</h2><p>{details or "손 미검출"}</p></article>')
    page = """<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Hand2Arm · XR 사진 검토</title><style>
body{max-width:1140px;margin:3em auto;padding:0 4%;font:16px/1.6 'Malgun Gothic',sans-serif;
color:#182e42;background:#f3f6fb}main{display:grid;gap:22px;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr))}
article{background:white;border-radius:12px;overflow:hidden}img{width:100%}
h2,article p{margin:8px 18px 15px}h2{font-size:20px}a{color:#126677}footer{margin:32px 0}
</style><h1>같은 핀치 구간, 서로 다른 손 모양</h1>
<p>388번 양손과 1800번 주먹을 비교해 보세요. 제목은 촬영 구간이며 사진을 누르면 원본이 열립니다.<br>
손 번호는 사진 안에서만 유효합니다. 손목의 x가 작을수록 화면 왼쪽에 있습니다.
간격비는 엄지와 검지 끝 사이 거리를 손목과 중지 뿌리 사이 거리로 나눈 값입니다.</p><main>"""
    page += "".join(cards) + """</main><footer>사진과 좌표 ©
<a href="https://huggingface.co/datasets/travis-moore/egocentric-xr-hand-gestures">travis-moore · Egocentric XR Hand Gestures</a>
 · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · Hand2Arm에서 사진 선별 및 손별 간격비 계산</footer></html>"""
    (OUT / "review.html").write_text(page, encoding="utf-8")


def main():
    with (RAW / "data" / "metadata.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    verify_files(rows)
    keys = {r["file_name"] for r in rows}
    mp = read_tracker("mediapipe", keys)
    apple = read_tracker("apple", keys)
    samples, hands = [], []
    groups = defaultdict(list)
    apple_diff = 0
    for row in rows:
        key, label = row["file_name"], row["label"]
        for hand in apple[key]:
            points(hand, "joints")  # 마지막 열은 confidence
        apple_diff += bool(apple[key]) != bool(int(row["apple_hand_found"]))
        ratios = []
        for i, hand in enumerate(mp[key]):
            xyz = points(hand, "landmarks")
            points(hand, "world_m")
            ratio = gap_ratio(xyz)
            ratios.append((xyz[0, 0], i, ratio))
            hands.append([key, row["session"], row["frame"], row["t_seconds"], label, i,
                          hand["handedness"], hand["score"], round(ratio, 6), *xyz.flat])
        if bool(ratios) != bool(int(row["mediapipe_hand_found"])):
            raise ValueError(key)
        if ratios:
            # 원본 JSON의 좌표는 소수점 다섯 자리로 반올림되어 있다.
            if abs(min(v for _, _, v in ratios) - float(row["mediapipe_pinch_ratio_px"])) > 0.001:
                raise ValueError(key)
        if int(row["frame"]) in EXAMPLES:
            samples.append((row, ratios))
        groups[label].append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "hands.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "session", "frame", "t_seconds", "segment_label",
                         "hand_index", "mp_handedness", "handedness_score", "gap_ratio_px",
                         *(f"{axis}{i}" for i in range(21) for axis in "xyz")])
        writer.writerows(hands)
    with (OUT / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["segment_label", "frames", "mp_zero", "mp_one", "mp_two",
                         "median_min_ratio_px", "min_ratio_px_le_0.20", "min_ratio_px_le_0.26"])
        for label, group in groups.items():
            n = [len(mp[r["file_name"]]) for r in group]
            values = [float(r["mediapipe_pinch_ratio_px"]) for r in group if r["mediapipe_pinch_ratio_px"]]
            writer.writerow([label, len(group), n.count(0), n.count(1), n.count(2),
                             round(median(values), 5) if values else "",
                             sum(v <= 0.20 for v in values), sum(v <= 0.26 for v in values)])
    make_gallery(samples)
    print("MediaPipe hand rows:", len(hands), "Apple flag differences:", apple_diff)


if __name__ == "__main__":
    main()
