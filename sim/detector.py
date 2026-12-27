"""가상 카메라 사진에서 YOLO로 물체를 찾는다. 앱에서는 별도 프로세스로 돌린다.

사진 그리기(약 70ms)가 파이썬 전체를 멈추게 해서, 같은 프로세스에서 돌리면 손 추종이 끊긴다.
그래서 앱은 관절 각도와 물체 자세만 보내고, 작업 프로세스가 같은 장면을 만들어 사진을 찍고 인식한다.
인식기에는 사진만 들어간다. 물체의 정답 이름과 위치는 장면을 그리는 데만 쓰인다.
"""

import multiprocessing as mp
import queue
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sim import objects
from sim.camera import HEIGHT, WIDTH, Camera
from sim.robot import ZONE_HALF, PandaSim
from sim.vision_pick import MIN_SCORE

MODEL = Path(__file__).resolve().parents[1] / "models" / "objects.onnx"
MAX_AGE = 0.5  # 장면을 보낸 시점부터 결과를 사용할 수 있는 시간(초)
OVERLAP = 0.50  # 같은 물체에 겹친 상자를 하나로 합치는 기준(IoU)


@dataclass(frozen=True)
class Detection:
    name: str
    score: float
    box: tuple   # 사진 속 x0, y0, x1, y1
    xy: tuple    # 바닥에 있다고 볼 때의 로봇 좌표


class ObjectDetector:
    def __init__(self, path=MODEL, threads=4):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"물체 인식 모델이 없습니다: {path}\n"
                                    "experiments/train_yolo.py로 먼저 학습하세요.")
        cv2.setNumThreads(threads)
        # 경로에 한글이 있어도 읽도록 파일 내용을 직접 넘긴다.
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(path.read_bytes(), np.uint8))
        self.camera = Camera()

    def __call__(self, rgb):
        self.net.setInput(cv2.dnn.blobFromImage(rgb, 1 / 255, (WIDTH, HEIGHT)))
        return self.decode(self.net.forward())

    def decode(self, out):
        """모델 출력 (1, 4+종류 수, 후보 수) → Detection 목록. 점수가 높은 순서다."""
        out = np.asarray(out)
        if out.ndim != 3 or out.shape[1] != 4 + len(objects.NAMES):
            raise RuntimeError(f"예상과 다른 모델 출력: {out.shape}")
        rows = out[0].T
        kinds, scores = rows[:, 4:].argmax(axis=1), rows[:, 4:].max(axis=1)
        keep = scores >= MIN_SCORE
        rows, kinds, scores = rows[keep], kinds[keep], scores[keep]
        if not len(rows):
            return []
        corner = rows[:, :2] - rows[:, 2:4] / 2
        boxes = np.column_stack([corner, rows[:, 2:4]])
        found = []
        # 종류가 달라도 겹치면 하나만 남긴다. 한 자리에 물체 두 개가 있을 수 없다.
        for i in np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), MIN_SCORE, OVERLAP)).ravel():
            name, (x, y, w, h) = objects.NAMES[kinds[i]], boxes[i]
            xy = self.camera.locate((x + w / 2, y + h / 2), objects.half_height(name))
            found.append(Detection(name, float(scores[i]), tuple(map(float, (x, y, x + w, y + h))), xy))
        return found


def _work(path, zone_half, requests, replies):
    """작업 프로세스. 받은 장면을 그대로 만들어 찍고 결과를 돌려준다. None을 받으면 끝낸다."""
    try:
        detector, sim, names = ObjectDetector(path), PandaSim(zone_half=zone_half), None
        replies.put(("ready", None))
        while (scene := requests.get()) is not None:
            if scene["names"] != names:
                names = scene["names"]
                sim.set_objects(names)
            sim.apply_scene(scene)
            rgb, _ = detector.camera.render(sim.cid)
            replies.put(("found", (scene["id"], detector(rgb), rgb, scene["sent"])))
        sim.close()
    except Exception as e:  # 앱이 이유를 표시하고 인식 없이 계속 돌게 한다
        replies.put(("error", f"{type(e).__name__}: {e}"))


class DetectorProcess:
    """앱 쪽 창구. 한 번에 한 장만 맡기고, 결과가 오면 다음 장면을 보낸다. 앱을 기다리게 하지 않는다."""

    def __init__(self, path=MODEL, zone_half=ZONE_HALF):
        if not Path(path).is_file():
            raise FileNotFoundError(f"물체 인식 모델이 없습니다: {path}")
        ctx = mp.get_context("spawn")
        self.requests, self.replies = ctx.Queue(), ctx.Queue()
        self.process = ctx.Process(target=_work, daemon=True,
                                   args=(str(path), zone_half, self.requests, self.replies))
        self.process.start()
        self.waiting, self.scene_id, self.error = True, 0, None  # ready를 받을 때까지 기다린다
        self.found, self.image = [], None
        self.sent = None

    def clear(self):
        """물체를 바꾸거나 초기화했을 때. 그 전에 보낸 장면의 결과는 버린다."""
        self.scene_id += 1
        self.found, self.image, self.sent = [], None, None

    @property
    def stale(self):
        return self.sent is None or time.monotonic() - self.sent > MAX_AGE

    def update(self, sim):
        """매 프레임 부른다. 새 결과가 왔으면 True."""
        new = False
        try:
            while True:
                kind, data = self.replies.get_nowait()
                self.waiting = False
                if kind == "error":
                    self.error, self.found = data, []
                elif kind == "found" and data[0] == self.scene_id:
                    _, self.found, self.image, self.sent = data
                    new = True
        except queue.Empty:
            pass
        if self.error is None and not self.process.is_alive():
            self.error, self.found = "인식 프로세스가 끝났습니다", []
        if self.stale or self.error:
            self.found = []
        if self.error is None and not self.waiting:
            self.requests.put({**sim.scene(), "id": self.scene_id, "sent": time.monotonic()})
            self.waiting = True
        return new

    def close(self):
        self.requests.put(None)
        self.process.join(3)
        if self.process.is_alive():
            self.process.terminate()
