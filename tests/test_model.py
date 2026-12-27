"""모델, 학습, 파인튜닝, app 연결부 테스트. 저장소의 학습 결과 없이 작은 가짜 자료로 돈다.

    .\\.venv\\Scripts\\python.exe tests\\test_model.py -v
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control.follow import FollowController  # noqa: E402
from test_follow import make_hand  # noqa: E402
from vision import curves  # noqa: E402
from vision import train as T  # noqa: E402
from vision.classifier import TrainedClassifier  # noqa: E402
from vision.hand_input import GESTURES, LABELS  # noqa: E402
from vision.landmark_csv import append_rows, landmark_cells  # noqa: E402
from vision.model import ALL_LABELS, HandMLP, load_model, predict, save_model  # noqa: E402
from vision.preprocess import normalize  # noqa: E402

POSES = ("palm", "pinch", "fist")


def rows(subject="P1", clips=3, hands=("left", "right"), labels=POSES):
    rng, out = np.random.default_rng(0), []
    for hand in hands:
        for label in labels:
            for clip in range(1, clips + 1):
                for frame in range(8):
                    xyz = make_hand(label) + rng.normal(0, 0.003, (21, 3))
                    out.append({"subject": subject, "hand": hand, "label": label, "clip": clip,
                                "frame": frame, "width": 640, "height": 480, "mp_gesture": "",
                                "mp_score": "", "gap_ratio": "0.1", **landmark_cells(xyz)})
    return out


class Fixed(torch.nn.Module):
    """항상 같은 라벨을 내는 모델."""

    def __init__(self, label, logit=9.0, labels=LABELS):
        super().__init__()
        self.labels = labels
        self.out = torch.zeros(1, len(labels))
        self.out[0, labels.index(label)] = logit

    def forward(self, x):
        return self.out


class ModelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_save_load_same_output_and_format_check(self):
        model = HandMLP((16,)).eval()
        save_model(model, self.dir / "m.pt", {"data": "x"})
        back, info = load_model(self.dir / "m.pt")
        self.assertEqual(predict(model, make_hand("palm"), 640, 480),
                         predict(back, make_hand("palm"), 640, 480))
        self.assertEqual(info, {"data": "x"})
        with mock.patch("vision.model.FORMAT", "other"), self.assertRaises(ValueError):
            load_model(self.dir / "m.pt")

    def test_augment_keeps_normalized_form(self):
        x = torch.from_numpy(np.stack([normalize(make_hand(p), 640, 480) for p in POSES * 20]))
        before = x.clone()
        out = T.augment(x, torch.Generator().manual_seed(0)).reshape(-1, 21, 2)
        self.assertTrue(torch.equal(x, before))
        self.assertLess(out[:, 0].abs().max(), 1e-6)
        torch.testing.assert_close(out.norm(dim=-1).amax(dim=1), torch.ones(60))

    def test_open_pinch_moves_only_thumb_and_index(self):
        x = torch.from_numpy(np.stack([normalize(make_hand("pinch"), 640, 480)] * 50))
        before = x.clone()
        out = T.open_pinch(x, 0.4, 0.8, torch.Generator().manual_seed(0)).reshape(-1, 21, 2)
        self.assertTrue(torch.equal(x, before))
        ratio = (out[:, 4] - out[:, 8]).norm(dim=1) / out[:, 9].norm(dim=1)
        self.assertGreaterEqual(ratio.min(), 0.39)
        self.assertLessEqual(ratio.max(), 0.81)
        data = x, torch.full((50,), LABELS.index("pinch"))
        bx, by = T.add_near_pinch(data, 0.5)
        self.assertEqual((len(bx), int((by == LABELS.index("no_gesture")).sum())), (75, 25))

    def test_fit_learns(self):
        data = T.arrays(rows())
        with contextlib.redirect_stdout(io.StringIO()):
            _, score = T.fit(HandMLP((32,)), data, data, 30, 5e-3)
        self.assertGreater(score, 0.74)  # 라벨 4종 중 3종만 있으므로 만점이 0.75

    def test_history_does_not_change_training(self):
        data, log = T.arrays(rows()), []
        torch.manual_seed(0)
        start = HandMLP((16,)).state_dict()
        models = []
        for history in (None, log):
            model = HandMLP((16,))
            model.load_state_dict(start)
            models.append(T.fit(model, data, data, 6, 5e-3, history=history))
        (a, best_a), (b, best_b) = models
        self.assertEqual(best_a, best_b)
        for k, v in a.state_dict().items():
            self.assertTrue(torch.equal(v, b.state_dict()[k]))
        self.assertEqual([r["epoch"] for r in log], list(range(7)))
        self.assertEqual((log[-1]["train_loss"], log[-1]["train_acc"]),
                         (log[-1]["val_loss"], log[-1]["val_acc"]))   # 같은 자료면 두 값이 같아야 한다
        self.assertLess(log[-1]["train_loss"], log[0]["train_loss"])
        # 기록에서 고른 에포크가 실제로 돌려준 모델과 같다.
        best = next(r for r in log if r["epoch"] == curves.best_epoch(log))
        self.assertAlmostEqual(T.measure(b, data, torch.nn.CrossEntropyLoss(
            label_smoothing=curves.SMOOTHING))[0], best["val_loss"], places=6)

    def test_summary_flags_rising_val_loss(self):
        def log(losses):
            return [{"epoch": i, "lr": "", "batch_loss": "", "train_loss": 0.3, "val_loss": v, "train_acc": 0.9,
                     "val_acc": 0.9, "val_f1": 0.9 if i else 0.1} for i, v in enumerate(losses)]
        for losses, flagged in (((1.0, 0.5, 0.4, 0.5), True), ((1.0, 0.5, 0.4, 0.41), False)):
            path = curves.save_history("t", [("a", 0, False, log((1, 1))), ("b", 1, True, log(losses))], self.dir)
            text = curves.summary(path)
            self.assertIn("b, seed 1", text)
            self.assertIn("고른 에포크 1", text)       # 점수가 같으면 먼저 나온 것
            self.assertEqual("과적합을 의심" in text, flagged)
        self.assertAlmostEqual(curves.smoothing_floor(4), 0.2010, places=3)

    def test_split_by_clip_and_person(self):
        train, val, new = T.split_collected(rows("P1") + rows("P2", clips=1), {"P1"})
        self.assertEqual({r["clip"] for r in train}, {1, 2})
        self.assertEqual({r["clip"] for r in val}, {3})
        self.assertEqual({r["subject"] for r in new}, {"P2"})

    def test_finetune_end_to_end_and_missing_label(self):
        data, out = self.dir / "c.csv", self.dir / "f.pt"
        save_model(HandMLP((16,)), self.dir / "h.pt")
        append_rows(data, rows())
        text = io.StringIO()
        run = lambda: T.finetune({"P1"}, 2, data, self.dir / "h.pt", out,
                                 folder=self.dir / "log")  # noqa: E731
        with (contextlib.redirect_stdout(text),
              mock.patch.object(T, "hagrid", lambda split: T.arrays(rows()))):
            with self.assertRaises(SystemExit):       # no_gesture가 없다
                run()
            self.assertFalse(out.exists())
            extra = rows("P2", labels=("palm",)) + rows(labels=("fist",))
            for r in extra[-48:]:
                r["label"] = "no_gesture"
            append_rows(data, extra)
            run()
        self.assertIn("처음 보는 사람 / left", text.getvalue())
        self.assertIn("기존 규칙", text.getvalue())
        load_model(out)
        self.assertTrue((self.dir / "log" / "finetune.png").is_file())
        self.assertEqual(set(curves.read_history(self.dir / "log" / "finetune.csv")),
                         {("파인튜닝", 0), ("내 데이터만", 0)})

    def run_webcam(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            T.webcam(self.dir / "c.csv", self.dir / "h.pt", self.dir / "f.pt")
        return text.getvalue()

    def test_webcam_reports_each_hand_and_missed_frames(self):
        save_model(HandMLP((16,)), self.dir / "h.pt")
        with self.assertRaises(SystemExit):           # 수집한 자료가 없다
            self.run_webcam()
        append_rows(self.dir / "c.csv", rows(clips=1))  # 구간마다 25칸 중 8개만 있다
        before = (self.dir / "c.csv").read_bytes()
        text = self.run_webcam()
        for hand in ("left", "right"):
            self.assertIn(f"P1 / {hand}: 24개, 구간 3개, 손 미검출 51/75 (68.0%)", text)
        self.assertIn("no_gesture 자료가 없어", text)
        self.assertIn("기본 방식: macro F1 0.7500", text)  # 있는 3종을 모두 맞히면 0.75
        self.assertIn("pinch#1", text)
        self.assertEqual((self.dir / "c.csv").read_bytes(), before)
        self.assertFalse((self.dir / "f.pt").exists())

    def test_webcam_skips_model_trained_on_same_person(self):
        save_model(HandMLP((16,)), self.dir / "h.pt", {"data": "hagrid"})
        save_model(HandMLP((16,)), self.dir / "f.pt", {"data": "hagrid+P1"})
        append_rows(self.dir / "c.csv", rows("P1", clips=1) + rows("P2", clips=1))
        p1, p2 = self.run_webcam().split("== P2 / left")
        self.assertIn("f: P1의 자료로 학습한 모델이라", p1)
        self.assertNotIn("f 앱 판정", p1)
        self.assertIn("f 앱 판정", p2)

    def test_app_predictions_use_distance_and_score(self):
        near = rows(hands=("left",), labels=("pinch",), clips=1)
        far = rows(hands=("left",), labels=("palm",), clips=1)
        name = lambda c, r: {LABELS[i] for i in T.app_predictions(c, r)}  # noqa: E731
        sure, weak = self.classifier(Fixed("pinch")), self.classifier(Fixed("pinch", 0.5))
        self.assertEqual(name(sure, near), {"pinch"})
        self.assertEqual(name(sure, far), {"no_gesture"})   # 손끝이 떨어져 있다
        self.assertEqual(name(weak, near), {"no_gesture"})  # 점수가 낮으면 앱이 멈춘다

    def classifier(self, model):
        save_model(HandMLP((16,)), self.dir / "m.pt")
        c = TrainedClassifier(self.dir / "m.pt")
        c.model = model
        return c

    def test_pinch_needs_model_and_distance(self):
        c = self.classifier(Fixed("pinch"))
        self.assertEqual(c.classify(make_hand("pinch"), 0, 640, 480).label, "pinch")
        self.assertEqual(c.classify(make_hand("palm"), 0, 640, 480).label, "no_gesture")
        c = self.classifier(Fixed("fist"))        # 손끝이 붙어 있어도 모델이 아니라면 핀치가 아니다
        self.assertEqual(c.classify(make_hand("pinch"), 0, 640, 480).label, "fist")

    def test_pinch_limit_rejects_almost_touching(self):
        c = self.classifier(Fixed("pinch"))
        for gap, expected in ((0.18, "pinch"), (0.26, "no_gesture")):  # 0.26은 웹캠에서 오인식한 간격이다
            xyz = make_hand("pinch")
            palm = np.linalg.norm((xyz[9, :2] - xyz[0, :2]) * [640, 480])
            xyz[4, :2] = xyz[8, :2] + [gap * palm / 640, 0]
            msg = c.classify(xyz, 0, 640, 480)
            self.assertAlmostEqual(msg.pinch_ratio, gap, places=3)
            self.assertEqual(msg.label, expected)

    def test_extra_gestures_are_named_but_only_stop_robot(self):
        self.assertEqual(ALL_LABELS[:4], LABELS)      # 조작용 라벨의 번호는 바뀌지 않는다
        ctrl, t = FollowController(require_trained=True), 0
        palm = self.classifier(Fixed("palm", labels=ALL_LABELS))
        for name in GESTURES:
            c = self.classifier(Fixed(name, labels=ALL_LABELS))
            for source, pose in ((palm, "palm"), (c, "pinch"), (c, "palm")):
                for _ in range(15):
                    t += 33
                    msg = source.classify(make_hand(pose), t, 640, 480, "Right")
                    cmd = ctrl.step(msg, t)
                    self.assertIsNone(cmd.action)
                if source is c:
                    self.assertEqual((msg.label, msg.gesture), ("no_gesture", name))
                    self.assertTrue(cmd.stop)
                    self.assertEqual((cmd.vx, cmd.vy), (0, 0))

    def test_gesture_model_save_load(self):
        save_model(HandMLP((16,), labels=ALL_LABELS), self.dir / "g.pt")
        model, _ = load_model(self.dir / "g.pt")
        self.assertEqual(model.labels, ALL_LABELS)
        data = torch.load(self.dir / "g.pt", weights_only=True)
        data["labels"] = data["labels"][::-1]         # 순서가 다르면 뜻이 달라지므로 막는다
        torch.save(data, self.dir / "g.pt")
        with self.assertRaises(ValueError):
            load_model(self.dir / "g.pt")
        self.assertEqual(T.to_control([0, 1, 2, 3, 4, 10]).tolist(), [0, 1, 2, 3, 3, 3])

    def test_controller_uses_model_and_stops_when_unsure(self):
        ctrl = FollowController(require_trained=True)
        palm, pinch = self.classifier(Fixed("palm")), self.classifier(Fixed("pinch"))
        weak = self.classifier(Fixed("pinch", 0.5))
        actions, t = [], 0
        for c, pose, n in ((palm, "palm", 5), (weak, "pinch", 20), (pinch, "pinch", 20)):
            for _ in range(n):
                t += 33
                cmd = ctrl.step(c.classify(make_hand(pose), t, 640, 480, "Right"), t)
                if c is weak:
                    self.assertEqual((cmd.status, cmd.action), ("LOW SCORE", None))
                actions += [cmd.action] if cmd.action else []
        self.assertEqual(actions, ["grab"])
        bad = palm.classify(np.zeros((21, 3)), t, 640, 480)
        self.assertEqual(ctrl.step(bad, t).status, "UNCERTAIN")


if __name__ == "__main__":
    unittest.main()
