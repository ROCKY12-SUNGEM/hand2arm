"""가상 카메라로 물체 인식 학습 사진과 정답을 만든다. 정답은 시뮬레이터가 알고 있어 손으로 표시하지 않는다.

    .\\.venv\\Scripts\\python.exe -m experiments.make_yolo_data

사진마다 물체 0~5개를 무작위로 놓고 로봇 자세, 조명, 색, 카메라 위치를 조금씩 바꾼다.
상자는 가려진 부분까지 포함한 물체 전체 범위다. 그래야 로봇 손에 일부가 가려도 중심이 치우치지 않는다.
거의 다 가려진 물체는 표시하지 않는다. test는 카메라를 흔들지 않아 실제 앱과 같은 조건이다.

결과: data/derived/objects/{images,labels}/{train,val,test}, data.yaml, truth_{나눔}.json(실제 위치)
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pybullet as pb

from sim import objects
from sim import robot as R
from sim.camera import EYE, FOV, HEIGHT, LOOK_AT, WIDTH, Camera
from sim.robot import PandaSim

OUT = Path(__file__).resolve().parents[1] / "data" / "derived" / "objects"
SPLITS = {"train": (3000, 0), "val": (400, 1_000_000), "test": (400, 2_000_000)}  # 장수, 시작 번호
MIN_VISIBLE = 0.25  # 가림이 없을 때 보일 화소 중 이만큼은 보여야 정답으로 표시한다
MARGIN = 0.03       # 물체를 놓는 범위를 작업대보다 이만큼 넓힌다


def full_box(camera, name, pos, quat):
    """물체 전체가 차지하는 사진 속 상자 (x0, y0, x1, y1)."""
    points, pad = objects.outline(name)
    if pad:  # 구는 표면의 점들로 바꾼다
        i = np.arange(300) + 0.5
        z, a = 1 - 2 * i / 300, math.pi * (1 + 5 ** 0.5) * i
        r = np.sqrt(1 - z * z)
        points = np.column_stack([r * np.cos(a), r * np.sin(a), z]) * pad
    px = camera.project(points @ objects.rotation(quat).T + np.array(pos))
    return (*px.min(axis=0), *px.max(axis=0))


class Studio:
    """물체를 한 번만 만들어 두고 자세만 바꿔 여러 장을 찍는다."""

    def __init__(self):
        self.sim = PandaSim()
        c = self.sim.cid
        pb.removeBody(self.sim.items[0][1], physicsClientId=c)
        self.bodies = [(n, objects.spawn(n, (0, 0), R.FRICTION, c)) for n in objects.NAMES * 2]

    def place(self, rng):
        """겹치지 않게 놓는다. 일부는 옆으로 넘어뜨린다."""
        c, spots, shown = self.sim.cid, [], []
        for _, body in self.bodies:
            pb.resetBasePositionAndOrientation(body, (0, 0, -5), (0, 0, 0, 1), physicsClientId=c)
        for k in rng.permutation(len(self.bodies))[:rng.integers(0, 6)]:
            name, body = self.bodies[k]
            tilt = (math.pi / 2, 0.0) if rng.random() < 0.12 else (0.0, 0.0)
            quat = pb.getQuaternionFromEuler((*tilt, rng.uniform(-math.pi, math.pi)))
            low = objects.bounds(name, quat=quat)[0][2]
            for _ in range(30):
                xy = [rng.uniform(R.CENTER[i] - R.HALF[i] - MARGIN, R.CENTER[i] + R.HALF[i] + MARGIN)
                      for i in (0, 1)]
                if all(math.dist(xy, s) > 0.075 for s in spots):
                    pb.resetBasePositionAndOrientation(body, (*xy, -low), quat, physicsClientId=c)
                    spots.append(xy)
                    shown.append((name, body))
                    break
        return shown

    def pose_robot(self, rng, shown):
        """로봇 손을 아무 곳에 둔다. 가끔은 물체 하나를 든 모습으로 만든다."""
        sim, c = self.sim, self.sim.cid
        sim.target = [rng.uniform(R.CENTER[i] - R.HALF[i], R.CENTER[i] + R.HALF[i]) for i in (0, 1)]
        sim.target.append(R.Z_TRAVEL if rng.random() < 0.8 else rng.uniform(0.09, R.Z_TRAVEL))
        for joint, angle in zip(sim.arm, R.HOME, strict=True):
            pb.resetJointState(sim.robot, joint, angle, physicsClientId=c)
        for _ in range(8):
            for joint, angle in zip(sim.arm, sim._ik(), strict=True):
                pb.resetJointState(sim.robot, joint, angle, physicsClientId=c)
        held = None
        if shown and rng.random() < 0.2:
            held = shown[-1]
            pb.resetBasePositionAndOrientation(held[1], sim.target, (0, 0, 0, 1), physicsClientId=c)
        width = 0.02 if held else R.FINGER_OPEN
        for f in sim.fingers:
            pb.resetJointState(sim.robot, f, width, physicsClientId=c)
        return held

    def shoot(self, rng, jitter):
        shown = self.place(rng)
        held = self.pose_robot(rng, shown)
        cid = self.sim.cid
        for name, body in shown:  # 색을 조금 바꾼다. 무늬가 있는 물체는 무늬에 곱해진다
            color = np.clip(np.array(objects.OBJECTS[name].color[:3]) * rng.uniform(0.8, 1.1, 3), 0, 1)
            pb.changeVisualShape(body, -1, rgbaColor=(*color, 1), physicsClientId=cid)
        camera, light = Camera(), {}
        if jitter:
            camera = Camera(tuple(np.array(EYE) + rng.normal(0, 0.015, 3)),
                            tuple(np.array(LOOK_AT) + rng.normal(0, 0.01, 3)), FOV + rng.normal(0, 0.7))
            light = {"lightDirection": [rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(1.5, 3)],
                     "lightAmbientCoeff": rng.uniform(0.45, 0.75),
                     "lightDiffuseCoeff": rng.uniform(0.25, 0.5)}
        rgb, seg = camera.render(cid, **light)
        if jitter:
            rgb = np.clip(rgb * rng.uniform(0.8, 1.15) + rng.normal(0, 3, rgb.shape), 0, 255)
        labels, truth = [], []
        for name, body in shown:
            pos, quat = pb.getBasePositionAndOrientation(body, physicsClientId=cid)
            x0, y0, x1, y1 = full_box(camera, name, pos, quat)
            seen = int((seg == body).sum())
            # 상자의 60%쯤을 물체가 채운다고 보고 가려진 정도를 어림한다.
            visible = seen / max(1.0, 0.6 * (x1 - x0) * (y1 - y0))
            x0, x1 = np.clip((x0, x1), 0, WIDTH)
            y0, y1 = np.clip((y0, y1), 0, HEIGHT)
            ok = visible >= MIN_VISIBLE
            upright = abs(objects.rotation(quat)[2, 2]) > 0.99
            truth.append({"name": name, "pos": pos, "box": [float(v) for v in (x0, y0, x1, y1)],
                          "visible": round(visible, 2), "labeled": bool(ok), "upright": bool(upright),
                          "held": bool(held and held[1] == body)})
            if ok:
                labels.append(f"{objects.NAMES.index(name)} {(x0 + x1) / 2 / WIDTH:.6f} "
                              f"{(y0 + y1) / 2 / HEIGHT:.6f} {(x1 - x0) / WIDTH:.6f} "
                              f"{(y1 - y0) / HEIGHT:.6f}")
        return rgb.astype(np.uint8), labels, truth


def make(job):
    split, first, count, seed0, out = job
    studio, result = Studio(), {}
    for i in range(first, first + count):
        # 사진 번호마다 난수를 따로 써서 프로세스 수가 달라도 같은 사진이 나온다.
        rgb, labels, truth = studio.shoot(np.random.default_rng(seed0 + i), split != "test")
        name = f"{split}_{i:05d}"
        cv2.imwrite(str(out / "images" / split / f"{name}.png"), rgb[:, :, ::-1])
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")
        result[name] = truth
    studio.sim.close()
    return split, result


def main():
    parser = argparse.ArgumentParser(description="물체 인식 학습 사진 만들기")
    parser.add_argument("--scale", type=float, default=1.0, help="장수 배율. 0.01이면 시험용으로 조금만")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=OUT)
    options = parser.parse_args()
    out = options.out.resolve()
    if out.exists():
        raise SystemExit(f"이미 있습니다: {out}\n다시 만들려면 이 폴더를 지우거나 --out을 바꾸세요.")
    jobs = []
    for split, (count, seed0) in SPLITS.items():
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        count = max(1, round(count * options.scale))
        jobs += [(split, i, min(50, count - i), seed0, out) for i in range(0, count, 50)]
    truth = {split: {} for split in SPLITS}
    with ProcessPoolExecutor(options.workers) as pool:
        for split, result in pool.map(make, jobs):
            truth[split].update(result)
    for split, items in truth.items():
        (out / f"truth_{split}.json").write_text(json.dumps(items), encoding="utf-8")
        flat = [t for ts in items.values() for t in ts]
        print(f"{split}: 사진 {len(items)}장, 물체 {len(flat)}개 중 정답 표시 {sum(t['labeled'] for t in flat)}개")
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(objects.NAMES))
    (out / "data.yaml").write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\n"
                                   f"test: images/test\nnames:\n{names}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
