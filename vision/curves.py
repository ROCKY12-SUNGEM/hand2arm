"""에포크별 학습 기록을 저장하고 그래프로 그린다. train.py가 학습할 때마다 부른다.

    .\\.venv\\Scripts\\python.exe vision\\curves.py     # 저장된 기록으로 그래프를 다시 그리고 요약한다

기록: data/derived/training/<작업>.csv, 그래프: 같은 이름의 .png
  train_loss, val_loss, train_acc, val_acc : 에포크가 끝난 모델을 드롭아웃과 자료 늘리기 없이 잰 값.
                                             조건이 같아서 두 값의 차이를 과적합 신호로 볼 수 있다.
  batch_loss : 학습 도중의 손실 평균. 드롭아웃과 자료 늘리기가 들어가 train_loss보다 크다.
  selected   : 저장할 모델로 고른 학습이면 1.  best : 그 학습에서 가중치를 고른 에포크면 1.
YOLO는 Ultralytics가 남긴 results.csv를 읽어 같은 모양으로 그린다.
"""

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "data" / "derived" / "training"
YOLO = ROOT / "data" / "derived" / "yolo_runs" / "objects" / "results.csv"
FIELDS = ("group", "seed", "selected", "epoch", "best", "lr", "batch_loss", "train_loss", "val_loss",
          "train_acc", "val_acc", "val_f1")
SMOOTHING = 0.05     # train.py의 label smoothing. 정답을 모두 맞혀도 손실이 0이 되지 않는 이유다
RISE = 1.05          # 검증 손실이 가장 낮을 때보다 이만큼 오르면 과적합을 의심한다

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
TRAIN, VAL, GROUPS = "#257de0", "#f47230", ("#00b894", "#f2a600")


def smoothing_floor(classes, eps=SMOOTHING):
    """label smoothing을 쓸 때 손실이 내려갈 수 있는 최솟값(정답 분포의 엔트로피)."""
    top, rest = 1 - eps + eps / classes, eps / classes
    return -(top * math.log(top) + (classes - 1) * rest * math.log(rest))


def save_history(name, runs, folder=FOLDER):
    """runs: [(묶음 이름, seed, 골랐는지, 에포크별 dict 목록)]. CSV 경로를 돌려준다."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        for group, seed, selected, history in runs:
            best = best_epoch(history)
            for row in history:
                writer.writerow({"group": group, "seed": seed, "selected": int(selected),
                                 "best": int(row["epoch"] == best), **row})
    return path


def best_epoch(history):
    """검증 F1이 처음으로 최고가 된 에포크. fit이 가중치를 고르는 기준과 같다."""
    return max(history, key=lambda r: (r["val_f1"], -r["epoch"]))["epoch"]


def read_history(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [{k: (v if k == "group" else float(v) if v else math.nan) for k, v in r.items()}
                for r in csv.DictReader(f)]
    runs = {}
    for r in rows:
        runs.setdefault((r["group"], int(r["seed"])), []).append(r)
    return runs


def chosen(runs):
    return next(((key, rows) for key, rows in runs.items() if rows[0]["selected"]), next(iter(runs.items())))


def summary(path):
    """고른 학습이 언제 가장 좋았고 그 뒤 나빠졌는지."""
    (group, seed), rows = chosen(read_history(path))
    best = next(r for r in rows if r["best"])
    low, last = min(rows, key=lambda r: r["val_loss"]), rows[-1]
    rising = last["val_loss"] > low["val_loss"] * RISE
    return "\n".join((
        f"{Path(path).stem}: {group}, seed {seed}, {int(last['epoch'])}에포크",
        f"  고른 에포크 {int(best['epoch'])}: 손실 학습 {best['train_loss']:.4f} / 검증 {best['val_loss']:.4f}, "
        f"정확도 학습 {best['train_acc']:.4f} / 검증 {best['val_acc']:.4f}, 검증 F1 {best['val_f1']:.4f}",
        f"  검증 손실 최저 {low['val_loss']:.4f}({int(low['epoch'])}에포크), 마지막 {last['val_loss']:.4f} → "
        + ("최저보다 5% 넘게 올랐다. 과적합을 의심할 것" if rising else "끝까지 뚜렷하게 오르지 않음")))


def _figure(count, title):
    import matplotlib
    if "inline" not in matplotlib.get_backend():  # 노트북에서는 노트북의 출력 방식을 그대로 쓴다
        matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 그린다
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in ("Malgun Gothic", "NanumGothic", "AppleGothic") if f in have][:1]
    plt.rcParams.update({"font.family": [*fonts, "DejaVu Sans"], "axes.unicode_minus": False,
                         "text.color": INK, "font.size": 10})
    fig, axes = plt.subplots(1, count, figsize=(4.9 * count, 4.3), facecolor=SURFACE, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlabel("에포크", color=MUTED)
    return fig, axes


def _title(ax, text):
    ax.set_title(text, loc="left", fontsize=11, color=INK)


def _line(ax, rows, key, color, label=None, x="epoch", **style):
    ax.plot([r[x] for r in rows], [r[key] for r in rows], color=color, label=label,
            **{"linewidth": 2, "solid_capstyle": "round", "solid_joinstyle": "round", **style})


def _zoom(ax, rows, keys):
    """처음 몇 에포크의 급한 변화를 잘라 뒤쪽의 작은 차이가 보이게 한다."""
    late = [r[k] for r in rows for k in keys if r["epoch"] >= rows[-1]["epoch"] * 0.1]
    low, high = min(late), max(late)
    pad = max(1e-3, (high - low) * 0.08)
    ax.set_ylim(low - pad, min(1.0, high) + pad)


def _save(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot(path, classes):
    """손실, 정확도, 여러 번 학습한 결과 비교. PNG 경로를 돌려준다."""
    path = Path(path)
    runs = read_history(path)
    (group, seed), rows = chosen(runs)
    best = next(r for r in rows if r["best"])
    fig, (loss, acc, compare) = _figure(3, f"{path.stem} 학습 과정  ({group}, seed {seed})")

    for ax, train, val in ((loss, "train_loss", "val_loss"), (acc, "train_acc", "val_acc")):
        _line(ax, rows, train, TRAIN, "학습")
        _line(ax, rows, val, VAL, "검증")
        ax.plot(best["epoch"], best[val], "o", color=VAL, markersize=9, markeredgecolor=SURFACE,
                markeredgewidth=2, label=f"고른 모델 ({int(best['epoch'])}에포크)", zorder=5)
    floor = smoothing_floor(classes)
    loss.axhline(floor, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                 label=f"가능한 최솟값 {floor:.3f}")
    loss.set_ylim(bottom=0)
    _title(loss, "손실 (작을수록 좋음)")
    _title(acc, "정확도 (초반 생략, 확대)")
    _zoom(acc, rows, ("train_acc", "val_acc"))
    loss.legend(frameon=False, loc="upper right")
    acc.legend(frameon=False, loc="lower right")

    names = list(dict.fromkeys(g for g, _ in runs))
    for (g, _), other in runs.items():
        first = g not in [t.get_label() for t in compare.lines]
        _line(compare, other, "val_f1", GROUPS[names.index(g) % len(GROUPS)], g if first else None,
              linewidth=2 if other is rows else 1.2, alpha=1 if other is rows else 0.75)
    _title(compare, f"검증 macro F1, 학습 {len(runs)}번 비교 (초반 생략)")
    _zoom(compare, [r for o in runs.values() for r in o], ("val_f1",))
    if len(names) > 1:
        compare.legend(frameon=False, loc="lower right")
    return _save(fig, path.with_suffix(".png"))


def plot_yolo(source=YOLO, folder=FOLDER):
    with open(source, newline="", encoding="utf-8") as f:
        rows = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(f)]
    fig, axes = _figure(3, "YOLO 물체 인식 학습 과정")
    for ax, name, title in ((axes[0], "box_loss", "상자 위치 손실"), (axes[1], "cls_loss", "물체 종류 손실")):
        _line(ax, rows, f"train/{name}", TRAIN, "학습")
        _line(ax, rows, f"val/{name}", VAL, "검증")
        ax.set_ylim(bottom=0)
        _title(ax, title + " (작을수록 좋음)")
        ax.legend(frameon=False, loc="upper right")
    _line(axes[2], rows, "metrics/mAP50(B)", GROUPS[0], "mAP50")
    _line(axes[2], rows, "metrics/mAP50-95(B)", GROUPS[1], "mAP50-95 (더 엄격)")
    _title(axes[2], "검증 정확도 (mAP)")
    axes[2].legend(frameon=False, loc="lower right")
    Path(folder).mkdir(parents=True, exist_ok=True)
    return _save(fig, Path(folder) / "yolo.png")


def record(name, runs, classes, folder=FOLDER):
    """저장, 그래프, 요약을 한 번에. 그래프를 못 그려도 학습 결과는 남도록 오류를 알리기만 한다."""
    path = save_history(name, runs, folder)
    print(f"\n학습 기록: {path}\n{summary(path)}")
    try:
        print(f"그래프: {plot(path, classes)}")
    except Exception as e:
        print(f"그래프를 그리지 못했습니다({type(e).__name__}: {e}). 기록은 저장됐습니다.")
    return path


def main():
    found = sorted(FOLDER.glob("*.csv"))
    for path in found:
        print(f"{summary(path)}\n  그래프: {plot(path, 11 if path.stem == 'gestures' else 4)}")
    if YOLO.is_file():
        print(f"YOLO 그래프: {plot_yolo()}")
    elif not found:
        raise SystemExit("기록이 없습니다. vision/train.py로 학습하면 만들어집니다.")


if __name__ == "__main__":
    main()
