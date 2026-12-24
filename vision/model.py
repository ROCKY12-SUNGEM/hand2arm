"""손 모양 분류 MLP. 정규화한 42개 값 → palm / pinch / fist / no_gesture 점수."""

from pathlib import Path

import torch
from torch import nn

from vision.hand_input import LABELS
from vision.preprocess import FEATURES, normalize

FORMAT = "labels4-xy42-maxdist-v1"  # 라벨이나 전처리가 바뀌면 이 이름도 바꿔 옛 가중치를 막는다


class HandMLP(nn.Module):
    def __init__(self, hidden=(128, 64), dropout=0.1):
        super().__init__()
        sizes, layers = [FEATURES, *hidden], []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        # 마지막에 softmax를 두지 않는다. CrossEntropyLoss가 안에서 log-softmax를 계산한다.
        self.net = nn.Sequential(*layers, nn.Linear(sizes[-1], len(LABELS)))
        self.hidden = tuple(hidden)

    def forward(self, x):
        return self.net(x)


def save_model(model, path, info=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": FORMAT, "labels": list(LABELS), "hidden": list(model.hidden),
                "state": model.state_dict(), "info": info or {}}, path)


def load_model(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data["labels"] != list(LABELS):
        raise ValueError(f"라벨이나 전처리 방식이 다른 가중치입니다: {path}")
    model = HandMLP(data["hidden"])
    model.load_state_dict(data["state"])
    return model.eval(), data["info"]


@torch.no_grad()
def predict(model, points, width, height):
    """한 손의 좌표 → (라벨, 확률). 정규화할 수 없는 좌표면 ValueError."""
    x = torch.from_numpy(normalize(points, width, height))[None]
    prob = model(x).softmax(dim=1)[0]
    best = int(prob.argmax())
    return LABELS[best], float(prob[best])
