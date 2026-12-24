"""손 좌표 정규화. 학습과 실시간 추론이 반드시 이 함수를 함께 쓴다.

MediaPipe 좌표에는 손 모양 말고도 '화면 어디에 있는지', '카메라와 얼마나 가까운지'가 섞여 있다.
분류기는 모양만 보면 되므로 위치와 크기를 없앤다. 추종에 쓰는 손바닥 위치는 hand_input.py가 따로 구한다.
"""

import numpy as np

WRIST = 0
FEATURES = 42  # 관절 21개 × (x, y)


def normalize(points, width, height):
    """(..., 21, 2 또는 3) 좌표 → (..., 42) float32. 순서는 x0, y0, x1, y1, ...

    한 손 (21, 2)와 여러 손 (N, 21, 2)을 모두 받는다. 여러 손이면 width, height도 (N,)으로 준다.
    손 크기를 잴 수 없거나 좌표에 NaN이 있으면 ValueError. 실시간에서는 '불확실'로 보고 정지한다.
    """
    xy = np.asarray(points, dtype=np.float64)[..., :2]  # HaGRID에는 z가 없어 x, y만 쓴다
    if xy.shape[-2:] != (21, 2):
        raise ValueError(f"관절 21개가 필요합니다: {xy.shape}")

    # 1. 비율 → 픽셀. x는 가로, y는 세로로 나눈 값이라 그대로 두면 손이 찌그러진다.
    size = np.stack(np.broadcast_arrays(width, height), axis=-1).astype(np.float64)
    xy = xy * size[..., None, :]

    # 2. 손목을 원점으로. 모든 점에서 같은 값을 빼므로 손의 위치가 사라지고 모양만 남는다.
    xy = xy - xy[..., [WRIST], :]

    # 3. 손목에서 가장 먼 관절까지의 거리로 나누기. 모든 값이 -1~1에 들어온다.
    #    손목–중지 뿌리(0–9)로 나누면 손이 기울어 그 길이가 0에 가까울 때 값이 100 넘게 튄다.
    scale = np.linalg.norm(xy, axis=-1).max(axis=-1)
    if not np.isfinite(xy).all() or not (scale > 1e-6).all():
        raise ValueError("손 크기를 잴 수 없는 좌표입니다")
    xy = xy / scale[..., None, None]

    # 4. (21, 2) → (42,)
    return xy.reshape(*xy.shape[:-2], FEATURES).astype(np.float32)
