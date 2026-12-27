"""학습한 모델을 app.py의 인식 단계에 끼운다. from_result와 같은 방식으로 부르고 HandFrame을 돌려준다."""

from pathlib import Path

import torch

from vision.hand_input import GESTURES, HandFrame, from_result, from_trained
from vision.landmark_demo import read_landmarks
from vision.model import load_model, predict

ROOT = Path(__file__).resolve().parents[1]
FINETUNED, PRETRAINED = ROOT / "models" / "finetuned.pt", ROOT / "models" / "hagrid.pt"

# 보조 검사. 모델이 pinch라고 해도 손끝이 이만큼 떨어져 있으면 받지 않는다.
# 반대로 손끝이 붙어 있어도 모델이 pinch라고 하지 않으면 집지 않는다(최종 요건은 모델 판정).
PINCH_MAX_RATIO = 0.20  # 기존 거리 규칙과 같은 값. 0.30에서는 닿기 직전의 손을 핀치로 받았다(D47)


class TrainedClassifier:
    def __init__(self, path=None):
        self.path = Path(path) if path else (FINETUNED if FINETUNED.is_file() else PRETRAINED)
        if not self.path.is_file():
            raise FileNotFoundError(f"학습한 모델이 없습니다. vision/train.py를 먼저 실행하세요: {self.path}")
        torch.set_num_threads(1)  # 작은 모델이라 스레드를 나누면 오히려 느리다
        self.model, self.info = load_model(self.path)
        self.name = self.path.stem

    def __call__(self, result, t_ms, width, height):
        base = from_result(result, t_ms, width, height)
        if not base.detected:
            return base
        return self.classify(read_landmarks(result), t_ms, width, height, base.handedness)

    def classify(self, xyz, t_ms, width, height, handedness=None):
        try:
            label, score = predict(self.model, xyz, width, height)
        except ValueError:
            return HandFrame(t_ms, True, handedness, source="trained")  # valid=False → 정지
        gesture = label if label in GESTURES else None
        if gesture:  # 동작을 정하지 않은 제스처. 이름만 남기고 제어에는 정지로 전달한다
            label = "no_gesture"
        msg = from_trained(xyz, t_ms, width, height, label, score, handedness)
        msg.gesture = gesture
        if label == "pinch" and (msg.pinch_ratio is None or msg.pinch_ratio > PINCH_MAX_RATIO):
            msg.label = "no_gesture"
        return msg
