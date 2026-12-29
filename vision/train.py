"""손 모양 분류기 학습과 평가.

    .\\.venv\\Scripts\\python.exe vision\\train.py pretrain --epochs 50  # HaGRID로 사전학습 → models/hagrid.pt
    .\\.venv\\Scripts\\python.exe vision\\train.py gestures --epochs 50  # 추가 제스처까지 11종 학습 → models/gestures.pt
    .\\.venv\\Scripts\\python.exe vision\\train.py finetune            # 내 웹캠 데이터로 이어 학습 → models/finetuned.pt
    .\\.venv\\Scripts\\python.exe vision\\train.py test                # 저장한 모델을 HaGRID test로 최종 평가
    .\\.venv\\Scripts\\python.exe vision\\train.py webcam              # collect.py로 모은 좌표로 손별 평가 (학습하지 않음)

학습하면 에포크별 손실·정확도가 data/derived/training/에 CSV와 그래프로 남는다(vision/curves.py).
--no-save를 붙이면 가중치는 저장하지 않고 이 기록만 남긴다.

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

from control.follow import MIN_SCORE  # noqa: E402
from vision import curves  # noqa: E402
from vision.classifier import FINETUNED, PRETRAINED, TrainedClassifier  # noqa: E402
from vision.hand_input import GESTURES, LABELS, baseline_label  # noqa: E402
from vision.landmark_csv import SAMPLES, read_rows  # noqa: E402
from vision.model import ALL_LABELS, HandMLP, load_model, save_model  # noqa: E402
from vision.preprocess import normalize  # noqa: E402

HAGRID = ROOT / "data" / "derived" / "hagrid" / "landmarks.csv"
HAGRID_GESTURES = HAGRID.with_name("gestures.csv")
GESTURE_MODEL = ROOT / "models" / "gestures.pt"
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
    return torch.from_numpy(x), torch.tensor([ALL_LABELS.index(r["label"]) for r in rows])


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


def macro_f1(y, pred, labels=LABELS):
    return f1_score(y, pred, average="macro", labels=range(len(labels)), zero_division=0)


@torch.no_grad()
def measure(model, data, loss_fn):
    """(손실, 정확도, 예측). 드롭아웃을 끄고 원래 자료로 재서 학습·검증 값을 바로 비교할 수 있다."""
    model.eval()
    out = model(data[0])
    pred = out.argmax(dim=1)
    return float(loss_fn(out, data[1])), float((pred == data[1]).float().mean()), pred


def fit(model, train, val, epochs, lr, seed=0, batch=128, history=None):
    """val macro F1이 가장 좋았던 순간의 가중치를 돌려준다.

    history에 리스트를 주면 에포크마다 손실과 정확도를 덧붙인다(0은 학습 전). 재는 동안 난수를 쓰지 않아
    기록 여부와 관계없이 같은 모델이 나온다.
    """
    x, y = train
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=curves.SMOOTHING)

    def check(epoch, used_lr, batch_loss):
        val_loss, val_acc, pred = measure(model, val, loss_fn)
        score = macro_f1(val[1], pred, model.labels)
        if history is not None:
            train_loss, train_acc, _ = measure(model, train, loss_fn)
            history.append({"epoch": epoch, "lr": used_lr, "batch_loss": batch_loss,
                            "train_loss": train_loss, "val_loss": val_loss,
                            "train_acc": train_acc, "val_acc": val_acc, "val_f1": float(score)})
        return score

    best, best_state = check(0, "", ""), copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        model.train()
        total, used_lr = 0.0, schedule.get_last_lr()[0]
        for idx in torch.randperm(len(x), generator=g).split(batch):
            optimizer.zero_grad()
            loss = loss_fn(model(augment(x[idx], g)), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        schedule.step()
        score = check(epoch, used_lr, total / len(x))
        if score > best:
            best, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model.eval(), best


def report(name, y, pred, labels=LABELS):
    """macro F1, 혼동행렬, 조작에 중요한 핀치 오류."""
    y, pred = np.asarray(y), np.asarray(pred)
    pinch = LABELS.index("pinch")
    print(f"{name}: macro F1 {macro_f1(y, pred, labels):.4f}  "
          f"핀치 놓침 {int(((y == pinch) & (pred != pinch)).sum())}/{int((y == pinch).sum())}  "
          f"핀치 오인식 {int(((y != pinch) & (pred == pinch)).sum())}/{int((y != pinch).sum())}")
    print("  정답＼예측 " + " ".join(f"{k:>10s}" for k in labels))
    for k, row in zip(labels, confusion_matrix(y, pred, labels=range(len(labels)))):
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
    hidden, seed, train, val, epochs, labels = job
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    history = []
    model, score = fit(HandMLP(hidden, labels=labels), train, val, epochs, 2e-3, seed, history=history)
    return hidden, score, model.state_dict(), seed, history


def record_runs(name, runs, picked, classes):
    curves.record(name, [("은닉층 " + "-".join(map(str, r[0])), r[3], r is picked, r[4]) for r in runs], classes)


def report_hagrid(name, model, data):
    """원래 표본과 합성한 '핀치 직전' 표본을 따로 보여 준다."""
    x, y = data
    report(name, y, predict_all(model, x))
    pinch = x[y == LABELS.index("pinch")]
    near = open_pinch(pinch, *NEAR_PINCH, torch.Generator().manual_seed(2))
    wrong = int((predict_all(model, near) == LABELS.index("pinch")).sum())
    print(f"  합성한 핀치 직전 손을 핀치로 오인: {wrong}/{len(near)}")


def pretrain(epochs, seeds, save=True):
    train, plain_val = add_near_pinch(hagrid("train", clean=True), 0.5), hagrid("val")
    val = add_near_pinch(plain_val, 0.5, seed=1)  # 두 종류의 손을 모두 잘 보는 모델을 고른다
    print(f"학습 {len(train[0])}개, 검증 {len(val[0])}개 (핀치 직전 합성 포함)")
    jobs = [(hidden, seed, train, val, epochs, LABELS) for hidden in ((128, 64), (32,)) for seed in range(seeds)]
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        runs = list(pool.map(train_once, jobs))
    mean = {}
    for hidden in dict.fromkeys(r[0] for r in runs):
        scores = [r[1] for r in runs if r[0] == hidden]
        mean[hidden] = np.mean(scores)
        print(f"은닉층 {hidden}: val macro F1 " + " ".join(f"{s:.4f}" for s in scores)
              + f"  평균 {mean[hidden]:.4f}")
    hidden = max(mean, key=mean.get)
    model = HandMLP(hidden)
    picked = max((r for r in runs if r[0] == hidden), key=lambda r: r[1])
    model.load_state_dict(picked[2])
    report_hagrid(f"HaGRID val, 은닉층 {hidden}", model.eval(), plain_val)
    record_runs("pretrain", runs, picked, len(LABELS))
    store(model, PRETRAINED, {"data": "hagrid"}, save)


def store(model, path, info, save):
    """가중치를 저장한다. save가 아니면 지금 있는 가중치와 같은지만 알려 준다."""
    if save:
        save_model(model, path, info)
        print(f"저장: {path}")
        return
    same = False
    if Path(path).is_file():
        old, new = load_model(path)[0], model.state_dict()
        same = old.hidden == model.hidden and all(torch.equal(v, new[k]) for k, v in old.state_dict().items())
    print(f"가중치는 저장하지 않음. 지금의 {Path(path).name}과 " + ("완전히 같은 모델이다" if same else "다른 모델이다"))


def gesture_rows(split):
    """추가 제스처까지 11종. landmarks.csv에서 no_gesture로 묶었던 같은 모양은 빼서 정답이 엇갈리지 않게 한다."""
    extra = [r for r in read_rows(HAGRID_GESTURES) if r["split"] == split]
    if not extra:
        raise SystemExit("추가 제스처 자료가 없습니다. "
                         "python -m experiments.convert_hagrid --gestures를 먼저 실행하세요.")
    base = [r for r in read_rows(HAGRID) if r["split"] == split and r["raw_label"] not in GESTURES]
    if split == "train":
        base = [r for r in base if r["label"] != "pinch" or float(r["gap_ratio"]) <= CLEAN_PINCH]
    return base + extra


def to_control(pred):
    """11종 판정 → 제어가 받는 4종. 추가 제스처는 모두 no_gesture(정지)다."""
    pred = np.asarray(pred)
    return np.where(pred < len(LABELS), pred, LABELS.index("no_gesture"))


def train_gestures(epochs, seeds, save=True):
    """기존 모델은 그대로 두고 11종 모델을 따로 만든다."""
    train = add_near_pinch(arrays(gesture_rows("train")), 0.5)
    val = add_near_pinch(arrays(gesture_rows("val")), 0.5, seed=1)
    print(f"학습 {len(train[0])}개, 검증 {len(val[0])}개, 라벨 {len(ALL_LABELS)}종")
    jobs = [((128, 64), seed, train, val, epochs, ALL_LABELS) for seed in range(seeds)]
    with ProcessPoolExecutor(min(3, len(jobs))) as pool:
        runs = list(pool.map(train_once, jobs))
    print("val macro F1 " + " ".join(f"{r[1]:.4f}" for r in runs))
    picked = max(runs, key=lambda r: r[1])
    model = HandMLP(picked[0], labels=ALL_LABELS)
    model.load_state_dict(picked[2])
    record_runs("gestures", runs, picked, len(ALL_LABELS))
    store(model, GESTURE_MODEL, {"data": "hagrid"}, save)


def test_gestures(model):
    """11종 점수와, 조작용 4종만 볼 때 기존 모델보다 나빠졌는지."""
    x, y = arrays(gesture_rows("test"))
    pred = predict_all(model, x)
    report("HaGRID test 11종, gestures", y, pred, ALL_LABELS)
    each = f1_score(y, pred, average=None, labels=range(len(ALL_LABELS)), zero_division=0)
    print("  라벨별 F1 " + "  ".join(f"{k} {v:.3f}" for k, v in zip(ALL_LABELS, each)))
    print("같은 표본을 조작용 4종으로 묶어 비교 (추가 제스처의 정답은 no_gesture)")
    if PRETRAINED.is_file():
        report("  hagrid", to_control(y), predict_all(load_model(PRETRAINED)[0], x))
    report("  gestures", to_control(y), to_control(pred))
    pinch = x[y == LABELS.index("pinch")]
    near = open_pinch(pinch, *NEAR_PINCH, torch.Generator().manual_seed(2))
    wrong = int((predict_all(model, near) == LABELS.index("pinch")).sum())
    print(f"  합성한 핀치 직전 손을 핀치로 오인: {wrong}/{len(near)}")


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


def finetune(train_subjects, epochs, collected=COLLECTED, pretrained=PRETRAINED, out=FINETUNED,
             save=True, folder=curves.FOLDER):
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
    tuned_log, scratch_log = [], []
    tuned, _ = fit(copy.deepcopy(base), train, val, epochs, 2e-4, history=tuned_log)  # 작은 학습률: 배운 것을 조금만 고친다
    torch.manual_seed(0)
    scratch, _ = fit(HandMLP(base.hidden), train, val, epochs, 2e-3, history=scratch_log)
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
    curves.record("finetune", [("파인튜닝", 0, True, tuned_log), ("내 데이터만", 0, False, scratch_log)],
                  len(LABELS), folder)
    store(tuned, out, {"data": "hagrid+" + "+".join(sorted(train_subjects))}, save)


def app_predictions(classifier, rows):
    """app.py가 실제로 쓰는 판정. 모델의 답에 손끝 거리 검사와 점수 기준을 더한다.

    점수가 낮으면 제어기가 로봇을 멈추므로, 멈춤을 뜻하는 no_gesture로 센다.
    """
    out = []
    for r, p in zip(rows, points(rows)):
        msg = classifier.classify(p, 0, int(r["width"]), int(r["height"]))
        sure = msg.valid and msg.score is not None and msg.score >= MIN_SCORE
        out.append(LABELS.index(msg.label if sure else "no_gesture"))
    return np.array(out)


def clips_of(rows):
    """{(라벨, 구간): 그 구간의 행 번호들}. 라벨 순서대로 정렬한다."""
    out = {}
    for i, r in enumerate(rows):
        out.setdefault((r["label"], int(r["clip"])), []).append(i)
    return dict(sorted(out.items(), key=lambda kv: (LABELS.index(kv[0][0]), kv[0][1])))


def webcam(collected=COLLECTED, pretrained=PRETRAINED, finetuned=FINETUNED):
    """직접 수집한 좌표로 기본 방식과 학습 모델을 사람·손별로 비교한다. 가중치는 바꾸지 않는다."""
    rows = read_rows(collected)
    if not rows:
        raise SystemExit("수집한 좌표가 없습니다. vision/collect.py로 먼저 모아 주세요.")
    models = [TrainedClassifier(p) for p in (pretrained, finetuned) if Path(p).is_file()]
    if not models:
        raise SystemExit("학습한 모델이 없습니다. train.py pretrain을 먼저 실행하세요.")
    for subject, hand in sorted({(r["subject"], r["hand"]) for r in rows}):
        part = [r for r in rows if (r["subject"], r["hand"]) == (subject, hand)]
        clips = clips_of(part)
        # 손을 못 찾은 프레임은 행이 없다. 분류 점수에 섞지 않고 따로 센다.
        total = len(clips) * SAMPLES
        print(f"\n== {subject} / {hand}: {len(part)}개, 구간 {len(clips)}개, "
              f"손 미검출 {total - len(part)}/{total} ({1 - len(part) / total:.1%}) ==")
        missing = [k for k in LABELS if k not in {r["label"] for r in part}]
        if missing:
            print(f"주의: {', '.join(missing)} 자료가 없어 macro F1이 실제보다 낮게 나옵니다.")
        x, y = arrays(part)
        report("기본 방식", y, rule_predictions(part))
        for c in models:
            if subject in c.info.get("data", "").split("+"):
                print(f"{c.name}: {subject}의 자료로 학습한 모델이라 평가하지 않습니다.")
                continue
            report(f"{c.name} 모델만", y, predict_all(c.model, x))
            pred = app_predictions(c, part)
            report(f"{c.name} 앱 판정", y, pred)
            # 구간마다 자세가 달라서(collect.py의 HINTS) 어떤 자세에 약한지 볼 수 있다.
            right = pred == y.numpy()
            print("  구간별 정답: " + "  ".join(
                f"{label}#{clip} {int(right[i].sum())}/{len(i)}" for (label, clip), i in clips.items()))


def main():
    parser = argparse.ArgumentParser(description="손 모양 분류기 학습")
    parser.add_argument("job", choices=("pretrain", "gestures", "finetune", "test", "webcam"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, default=3, help="사전학습 반복 횟수")
    parser.add_argument("--train-subjects", nargs="+", default=["P1"], help="파인튜닝에 쓸 참가자 코드")
    parser.add_argument("--no-save", action="store_true", help="가중치는 그대로 두고 학습 기록만 남긴다")
    options = parser.parse_args()
    save = not options.no_save
    if options.job == "pretrain":
        pretrain(options.epochs, options.seeds, save)
    elif options.job == "gestures":
        train_gestures(options.epochs, options.seeds, save)
    elif options.job == "finetune":
        finetune(set(options.train_subjects), options.epochs, save=save)
    elif options.job == "webcam":
        webcam()
    else:
        data = hagrid("test")
        for path in (PRETRAINED, FINETUNED):
            if path.is_file():
                report_hagrid(f"HaGRID test, {path.stem}", load_model(path)[0], data)
        if GESTURE_MODEL.is_file():
            test_gestures(load_model(GESTURE_MODEL)[0])


if __name__ == "__main__":
    main()
