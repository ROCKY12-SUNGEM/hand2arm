"""손 모양 분류기 학습과 평가.

    .\\.venv\\Scripts\\python.exe vision\\train.py pretrain            # HaGRID로 사전학습 → models/hagrid.pt
    .\\.venv\\Scripts\\python.exe vision\\train.py finetune            # 내 웹캠 데이터로 이어 학습 → models/finetuned.pt
    .\\.venv\\Scripts\\python.exe vision\\train.py test                # 저장한 모델을 HaGRID test로 최종 평가

나누는 기준
  HaGRID   : 배포된 train/val/test (사람이 겹치지 않음). 설정은 val로만 고르고 test는 마지막에 본다.
  직접 수집 : 학습할 사람(--train-subjects)의 마지막 구간은 검증용. 나머지 사람은 전부 처음 보는 사람 평가용.
"""

import argparse
import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from vision.classifier import FINETUNED, PRETRAINED  # noqa: E402
from vision.hand_input import LABELS, baseline_label  # noqa: E402
from vision.landmark_csv import read_rows  # noqa: E402
from vision.model import HandMLP, load_model, save_model  # noqa: E402
from vision.preprocess import normalize  # noqa: E402

HAGRID = ROOT / "data" / "derived" / "hagrid" / "landmarks.csv"
COLLECTED = ROOT / "data" / "private" / "landmarks.csv"
CLEAN_PINCH = 0.30  # HaGRID ok 중 손끝이 이보다 떨어진 표본은 라벨과 맞지 않아 학습에서만 뺀다
NEAR_PINCH = (0.40, 0.80)  # 합성한 '핀치 직전' 손의 손끝 간격 ÷ 손 크기


def points(rows):
    return np.array([[[float(r[f"x{i}"]), float(r[f"y{i}"])] for i in range(21)] for r in rows])


def arrays(rows):
    """CSV 행 → (정규화한 입력, 정답 번호)."""
    if not rows:
        return torch.empty(0, 42), torch.empty(0, dtype=torch.long)
    x = normalize(points(rows), np.array([int(r["width"]) for r in rows]),
                  np.array([int(r["height"]) for r in rows]))
    return torch.from_numpy(x), torch.tensor([LABELS.index(r["label"]) for r in rows])


def augment(x, generator, max_degree=30.0, noise=0.01):
    """좌우 반전, 회전, 작은 떨림. 정규화한 뒤라 손목(원점)을 중심으로 돌리면 된다.

    반전은 왼손·오른손과 웹캠의 거울 화면을 모두 다루기 위해 절반의 표본에 적용한다.
    """
    p = x.reshape(-1, 21, 2).clone()
    n = len(p)
    p[torch.rand(n, generator=generator) < 0.5, :, 0] *= -1
    a = (torch.rand(n, generator=generator) * 2 - 1) * np.deg2rad(max_degree)
    c, s = a.cos()[:, None], a.sin()[:, None]
    p = torch.stack((p[..., 0] * c - p[..., 1] * s, p[..., 0] * s + p[..., 1] * c), dim=-1)
    p = p + torch.randn(p.shape, generator=generator) * noise
    p = p - p[:, :1]
    return (p / p.norm(dim=-1).amax(dim=1)[:, None, None]).reshape(n, -1)


def open_pinch(x, low, high, generator):
    """핀치 좌표에서 엄지와 검지 끝을 벌려 '닿기 직전' 손을 만든다. 정답은 no_gesture다.

    HaGRID에는 이런 손이 없어서, 그대로 학습하면 손끝이 꽤 벌어져도 pinch라고 답한다.
    간격은 손 크기(0–9 거리)의 low~high배다. 끝마디만 크게, 그 아래 마디는 절반만 움직인다.
    """
    p = x.reshape(-1, 21, 2).clone()
    palm = p[:, 9].norm(dim=1)
    gap = p[:, 8] - p[:, 4]
    dist = gap.norm(dim=1)
    # 완전히 붙어 있으면 방향이 없으므로 검지 뿌리 쪽으로 벌린다.
    away = torch.where((dist > 0.05 * palm)[:, None], gap, p[:, 5] - p[:, 4])
    away = away / away.norm(dim=1, keepdim=True).clamp_min(1e-6)
    target = (low + (high - low) * torch.rand(len(p), generator=generator)) * palm
    move = away * (target - dist).clamp_min(0)[:, None]
    for joint, part in ((8, 0.6), (7, 0.3), (4, -0.4), (3, -0.2)):
        p[:, joint] += move * part
    return (p / p.norm(dim=-1).amax(dim=1)[:, None, None]).reshape(len(p), -1)


@torch.no_grad()
def predict_all(model, x):
    model.eval()
    return model(x).argmax(dim=1)


def macro_f1(y, pred):
    return f1_score(y, pred, average="macro", labels=range(len(LABELS)), zero_division=0)


def fit(model, train, val, epochs, lr, seed=0, batch=128):
    """val macro F1이 가장 좋았던 순간의 가중치를 돌려준다."""
    x, y = train
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state = macro_f1(val[1], predict_all(model, val[0])), copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(x), generator=g).split(batch):
            optimizer.zero_grad()
            loss_fn(model(augment(x[idx], g)), y[idx]).backward()
            optimizer.step()
        schedule.step()
        score = macro_f1(val[1], predict_all(model, val[0]))
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best


def report(name, y, pred):
    """macro F1, 혼동행렬, 조작에 중요한 핀치 오류."""
    y, pred = np.asarray(y), np.asarray(pred)
    pinch = LABELS.index("pinch")
    print(f"{name}: macro F1 {macro_f1(y, pred):.4f}  "
          f"핀치 놓침 {int(((y == pinch) & (pred != pinch)).sum())}/{int((y == pinch).sum())}  "
          f"핀치 오인식 {int(((y != pinch) & (pred == pinch)).sum())}/{int((y != pinch).sum())}")
    print("  정답＼예측 " + " ".join(f"{k:>10s}" for k in LABELS))
    for k, row in zip(LABELS, confusion_matrix(y, pred, labels=range(len(LABELS)))):
        print(f"  {k:10s} " + " ".join(f"{v:10d}" for v in row))


def rule_predictions(rows):
    """같은 표본에 기존 방식(기본 분류 + 거리 규칙)을 적용한다. 기본 분류 결과가 있는 직접 수집 자료용."""
    out = []
    for r, p in zip(rows, points(rows)):
        score = float(r["mp_score"]) if r["mp_score"] else None
        label, _, _ = baseline_label(r["mp_gesture"] or None, score, p, int(r["width"]), int(r["height"]))
        out.append(LABELS.index(label))
    return np.array(out)


def hagrid(split, clean=False):
    rows = [r for r in read_rows(HAGRID) if r["split"] == split]
    if not rows:
        raise SystemExit("HaGRID 자료가 없습니다. python -m experiments.convert_hagrid를 먼저 실행하세요.")
    if clean:
        rows = [r for r in rows if r["label"] != "pinch" or float(r["gap_ratio"]) <= CLEAN_PINCH]
    return arrays(rows)


def add_near_pinch(data, part, seed=0):
    """핀치 표본 중 part만큼을 벌려 no_gesture로 덧붙인다."""
    x, y = data
    g = torch.Generator().manual_seed(seed)
    pinch = x[y == LABELS.index("pinch")]
    pinch = pinch[torch.randperm(len(pinch), generator=g)[:int(len(pinch) * part)]]
    near = open_pinch(pinch, *NEAR_PINCH, g)
    return torch.cat((x, near)), torch.cat((y, torch.full((len(near),), LABELS.index("no_gesture"))))


def train_once(job):
    """프로세스 하나가 맡는 학습 한 번."""
    hidden, seed, train, val, epochs = job
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    model, score = fit(HandMLP(hidden), train, val, epochs, 2e-3, seed)
    return hidden, score, model.state_dict()


def report_hagrid(name, model, data):
    """원래 표본과 합성한 '핀치 직전' 표본을 따로 보여 준다."""
    x, y = data
    report(name, y, predict_all(model, x))
    pinch = x[y == LABELS.index("pinch")]
    near = open_pinch(pinch, *NEAR_PINCH, torch.Generator().manual_seed(2))
    wrong = int((predict_all(model, near) == LABELS.index("pinch")).sum())
    print(f"  합성한 핀치 직전 손을 핀치로 오인: {wrong}/{len(near)}")


def pretrain(epochs, seeds):
    train, plain_val = add_near_pinch(hagrid("train", clean=True), 0.5), hagrid("val")
    val = add_near_pinch(plain_val, 0.5, seed=1)  # 두 종류의 손을 모두 잘 보는 모델을 고른다
    print(f"학습 {len(train[0])}개, 검증 {len(val[0])}개 (핀치 직전 합성 포함)")
    jobs = [(hidden, seed, train, val, epochs) for hidden in ((128, 64), (32,)) for seed in range(seeds)]
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        runs = list(pool.map(train_once, jobs))
    mean = {}
    for hidden in dict.fromkeys(h for h, _, _ in runs):
        scores = [s for h, s, _ in runs if h == hidden]
        mean[hidden] = np.mean(scores)
        print(f"은닉층 {hidden}: val macro F1 " + " ".join(f"{s:.4f}" for s in scores)
              + f"  평균 {mean[hidden]:.4f}")
    hidden = max(mean, key=mean.get)
    model = HandMLP(hidden)
    model.load_state_dict(max((r for r in runs if r[0] == hidden), key=lambda r: r[1])[2])
    report_hagrid(f"HaGRID val, 은닉층 {hidden}", model.eval(), plain_val)
    save_model(model, PRETRAINED, {"data": "hagrid"})
    print(f"저장: {PRETRAINED}")


def split_collected(rows, train_subjects):
    """(학습, 검증, 처음 보는 사람). 같은 구간의 비슷한 프레임이 양쪽에 섞이지 않게 구간째 나눈다."""
    mine = [r for r in rows if r["subject"] in train_subjects]
    last = {}
    for r in mine:
        key = (r["subject"], r["hand"], r["label"])
        last[key] = max(last.get(key, 0), int(r["clip"]))
    held = lambda r: int(r["clip"]) == last[r["subject"], r["hand"], r["label"]]  # noqa: E731
    return ([r for r in mine if not held(r)], [r for r in mine if held(r)],
            [r for r in rows if r["subject"] not in train_subjects])


def finetune(train_subjects, epochs, collected=COLLECTED, pretrained=PRETRAINED, out=FINETUNED):
    rows = read_rows(collected)
    train_rows, val_rows, new_rows = split_collected(rows, train_subjects)
    for name, part in (("학습", train_rows), ("검증", val_rows)):
        missing = set(LABELS) - {r["label"] for r in part}
        if missing:
            raise SystemExit(f"{name}용 자료에 {', '.join(sorted(missing))}가 없습니다. "
                             "collect.py로 라벨마다 2구간 이상 모아 주세요.")
    train, val = arrays(train_rows), arrays(val_rows)
    print(f"학습 {len(train_rows)}개, 검증 {len(val_rows)}개, 처음 보는 사람 {len(new_rows)}개")

    base, _ = load_model(pretrained)
    tuned, _ = fit(copy.deepcopy(base), train, val, epochs, 2e-4)  # 작은 학습률: 배운 것을 조금만 고친다
    torch.manual_seed(0)
    scratch, _ = fit(HandMLP(base.hidden), train, val, epochs, 2e-3)
    for title, part in (("내 검증 구간", val_rows), ("처음 보는 사람", new_rows)):
        if not part:
            continue
        x, y = arrays(part)
        for hand in ("left", "right"):
            use = np.array([r["hand"] == hand for r in part])
            if not use.any():
                continue
            print(f"\n== {title} / {hand} ==")
            report("기존 규칙", y[use], rule_predictions([r for r, u in zip(part, use) if u]))
            for name, model in (("HaGRID만", base), ("내 데이터만", scratch), ("파인튜닝", tuned)):
                report(name, y[use], predict_all(model, x[use]))
    hx, hy = hagrid("val")
    print(f"\nHaGRID val macro F1: 파인튜닝 전 {macro_f1(hy, predict_all(base, hx)):.4f} → "
          f"후 {macro_f1(hy, predict_all(tuned, hx)):.4f} (크게 떨어지면 다른 사람 손에 약해진 것)")
    save_model(tuned, out, {"data": "hagrid+" + "+".join(sorted(train_subjects))})
    print(f"저장: {out}")


def main():
    parser = argparse.ArgumentParser(description="손 모양 분류기 학습")
    parser.add_argument("job", choices=("pretrain", "finetune", "test"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=3, help="사전학습 반복 횟수")
    parser.add_argument("--train-subjects", nargs="+", default=["P1"], help="파인튜닝에 쓸 참가자 코드")
    options = parser.parse_args()
    if options.job == "pretrain":
        pretrain(options.epochs, options.seeds)
    elif options.job == "finetune":
        finetune(set(options.train_subjects), options.epochs)
    else:
        data = hagrid("test")
        for path in (PRETRAINED, FINETUNED):
            if path.is_file():
                report_hagrid(f"HaGRID test, {path.stem}", load_model(path)[0], data)


if __name__ == "__main__":
    main()
