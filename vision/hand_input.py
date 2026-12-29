"""인식 → 제어 메시지(HandFrame)를 만든다. control/follow.py가 이 메시지를 받는다.

기본 방식(source="baseline")은 MediaPipe 기본 분류와 좌표 규칙을 조합한다.
학습 방식(source="trained")은 조원이 학습한 모델의 결과를 같은 HandFrame에 담는다.
이 파일에는 학습용 정규화가 없다. 규칙 판정과 추종 좌표만 다룬다.
"""

from dataclasses import asdict, dataclass

import numpy as np

LABELS = ("palm", "pinch", "fist", "no_gesture")
# 추가 제스처(HaGRID 이름). label은 no_gesture(정지)로 전달하고, 이름은 HandFrame.gesture에 따로 담는다.
# --lift manual에서만 like와 dislike로 높이를 조절한다. 나머지는 화면에 이름만 표시한다.
GESTURES = ("peace", "like", "dislike", "one", "three", "rock", "call")

# 기본 방식의 시작값. 웹캠 예비 시험 뒤 조정한다.
MIN_SCORE = 0.60       # 기본 분류 점수 하한 (landmark_demo.py와 같은 시작값)
PINCH_RATIO = 0.20     # 엄지 끝(4)–검지 끝(8) 거리 ÷ 손 크기(0–9). XR 자료 분석 기준값
OPEN_RATIO = 0.50      # 이보다 벌어져야 규칙상 '편 손'으로 인정 (핀치와의 여유 구간)
PINCH_OTHERS_OPEN = 3  # 핀치로 인정할 때 펴져 있어야 하는 나머지 손가락 수 (중지·약지·소지)

FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}


@dataclass
class HandFrame:
    """제어 모듈이 받는 한 프레임의 손 정보. None 값은 '모름'이다."""
    t_ms: int
    detected: bool
    handedness: str | None = None          # "Left" / "Right"
    label: str | None = None               # LABELS 중 하나
    source: str = "baseline"               # "baseline" / "trained"
    score: float | None = None             # 규칙으로만 정한 핀치는 None
    valid: bool = False                    # 이 방식의 판정을 믿어도 되는지
    palm_xy: tuple[float, float] | None = None  # 화면 기준 0~1, 오른쪽 +x, 아래 +y
    pinch_ratio: float | None = None
    gesture: str | None = None             # GESTURES 중 하나. 화면 표시용. --lift manual은 like·dislike를 높이 조절에 쓴다

    def to_dict(self):
        return asdict(self)


def to_pixels(xyz, width, height):
    """정규화 좌표를 픽셀로 바꾼다. 가로세로 비율이 달라도 거리가 왜곡되지 않게 한다."""
    return np.asarray(xyz, dtype=np.float64)[:, :2] * [width, height]


def palm_center(xyz):
    """추종용 손바닥 중심. 손목과 네 손가락 뿌리(0, 5, 9, 13, 17)의 평균이다."""
    c = np.asarray(xyz, dtype=np.float64)[[0, 5, 9, 13, 17], :2].mean(axis=0)
    return float(c[0]), float(c[1])


def pinch_ratio(xyz, width, height):
    """엄지–검지 끝 거리 ÷ 손 크기(손목–중지 뿌리). experiments/analyze_xr.py와 같은 정의."""
    px = to_pixels(xyz, width, height)
    size = np.linalg.norm(px[0] - px[9])
    if size < 1e-6:
        return None
    return float(np.linalg.norm(px[4] - px[8]) / size)


def extended_fingers(xyz, width, height):
    """손끝이 둘째 마디보다 손목에서 멀면 편 손가락으로 본다. 손을 돌려도 같은 기준이다."""
    px = to_pixels(xyz, width, height)
    return {name: bool(np.linalg.norm(px[tip] - px[0]) > np.linalg.norm(px[pip] - px[0]))
            for name, (pip, tip) in FINGERS.items()}


def baseline_label(gesture, score, xyz, width, height):
    """기본 분류 결과와 좌표 규칙으로 4종 라벨을 정한다. (label, score, ratio) 반환.

    핀치 규칙을 가장 먼저 본다. 기본 분류는 핀치를 Open_Palm으로 내는 일이 많기 때문이다.
    주먹도 손끝이 가까우므로 나머지 세 손가락이 펴져 있어야 핀치로 인정한다.
    """
    ratio = pinch_ratio(xyz, width, height)
    fingers = extended_fingers(xyz, width, height)
    others_open = sum(fingers[f] for f in ("middle", "ring", "pinky"))
    if ratio is not None and ratio <= PINCH_RATIO and others_open >= PINCH_OTHERS_OPEN:
        return "pinch", None, ratio
    confident = score is not None and score >= MIN_SCORE
    if confident and gesture == "Closed_Fist":
        return "fist", score, ratio
    if not any(fingers.values()):
        return "fist", None, ratio
    if confident and gesture == "Open_Palm" and ratio is not None and ratio >= OPEN_RATIO:
        return "palm", score, ratio
    if all(fingers.values()) and ratio is not None and ratio >= OPEN_RATIO:
        return "palm", None, ratio
    return "no_gesture", score, ratio


def from_result(result, t_ms, width, height):
    """GestureRecognizer 결과 한 개를 HandFrame으로 바꾼다 (num_hands=1 기준)."""
    if not result.hand_landmarks:
        return HandFrame(t_ms=t_ms, detected=False)
    xyz = np.array([(p.x, p.y, p.z) for p in result.hand_landmarks[0]], dtype=np.float64)
    if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
        return HandFrame(t_ms=t_ms, detected=False)
    side = None
    if result.handedness and result.handedness[0]:
        side = result.handedness[0][0].category_name or None
    gesture, score = None, None
    if result.gestures and result.gestures[0]:
        gesture, score = result.gestures[0][0].category_name, float(result.gestures[0][0].score)
    return from_landmarks(xyz, t_ms, width, height, side, gesture, score)


def from_landmarks(xyz, t_ms, width, height, handedness=None, gesture=None, score=None):
    """좌표만으로 HandFrame을 만든다. 저장한 CSV 재생이나 테스트에서도 쓴다."""
    label, label_score, ratio = baseline_label(gesture, score, xyz, width, height)
    return HandFrame(t_ms=t_ms, detected=True, handedness=handedness, label=label,
                     source="baseline", score=label_score, valid=True,
                     palm_xy=palm_center(xyz), pinch_ratio=ratio)


def from_trained(xyz, t_ms, width, height, label, score, handedness=None):
    """학습 모델의 예측을 HandFrame으로 감싼다. 예측 자체는 조원이 만든 모델이 한다."""
    if label not in LABELS:
        raise ValueError(f"알 수 없는 라벨: {label}")
    return HandFrame(t_ms=t_ms, detected=True, handedness=handedness, label=label,
                     source="trained", score=float(score), valid=True,
                     palm_xy=palm_center(xyz), pinch_ratio=pinch_ratio(xyz, width, height))
