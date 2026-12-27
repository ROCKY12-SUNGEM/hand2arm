"""수집한 웹캠 좌표로 기존 방식과 학습 모델을 비교하는 그래프를 그린다. 가중치와 자료는 바꾸지 않는다.

    .\\.venv\\Scripts\\python.exe -m experiments.plot_webcam_compare

학습 모델은 앱이 실제로 쓰는 판정(손끝 거리 검사와 점수 기준 포함)이다.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vision.classifier import PRETRAINED, TrainedClassifier  # noqa: E402
from vision.curves import FOLDER, GRID, INK, MUTED, TRAIN, VAL  # noqa: E402
from vision.hand_input import LABELS  # noqa: E402
from vision.landmark_csv import read_rows  # noqa: E402
from vision.train import COLLECTED, app_predictions, macro_f1, rule_predictions  # noqa: E402


def compare(rows):
    """(손별 macro F1, 오류 횟수). 각각 {이름: [기존, 학습]}."""
    y = np.array([LABELS.index(r["label"]) for r in rows])
    hand = np.array([r["hand"] for r in rows])
    preds = rule_predictions(rows), app_predictions(TrainedClassifier(PRETRAINED), rows)
    pinch, fist, stop = (LABELS.index(k) for k in ("pinch", "fist", "no_gesture"))
    f1 = {name: [macro_f1(y[hand == h], p[hand == h]) for p in preds]
          for name, h in (("왼손", "left"), ("오른손", "right"))}
    f1["양손"] = [macro_f1(y, p) for p in preds]
    errors = {"정지할 손을\n주먹으로": [int(((y == stop) & (p == fist)).sum()) for p in preds],
              "핀치를\n놓침": [int(((y == pinch) & (p != pinch)).sum()) for p in preds],
              "다른 손을\n핀치로": [int(((y != pinch) & (p == pinch)).sum()) for p in preds]}
    return f1, errors


def panel(ax, data, title, form, top):
    x = np.arange(len(data))
    for k, (name, color) in enumerate((("기존 방식", VAL), ("학습 모델", TRAIN))):
        values = [v[k] for v in data.values()]
        ax.bar(x + (k - 0.5) * 0.34, values, 0.31, color=color, label=name, zorder=2)
        for i, v in enumerate(values):
            ax.text(i + (k - 0.5) * 0.34, v + top * 0.015, form.format(v), ha="center", color=INK, fontsize=11)
    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=12)
    ax.set_xticks(x, data, color=INK, fontsize=11)
    ax.set_ylim(0, top)
    ax.tick_params(length=0, labelcolor=MUTED)
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)


def main():
    rows = read_rows(COLLECTED)
    f1, errors = compare(rows)
    print(f1, errors)
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    panel(axes[0], f1, "인식 정확도 macro F1 (높을수록 좋음)", "{:.3f}", 1.1)
    panel(axes[1], errors, "주요 오류 횟수 (적을수록 좋음)", "{}", 55)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=11)
    fig.suptitle(f"웹캠 손 모양 인식 비교 (한 명, 양손, 표본 {len(rows)}개)", x=0.01, ha="left",
                 color=INK, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97), w_pad=4)
    path = FOLDER / "webcam_compare.png"
    fig.savefig(path, dpi=160, facecolor="white")
    print(path)


if __name__ == "__main__":
    main()
