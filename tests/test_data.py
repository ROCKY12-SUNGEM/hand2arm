"""좌표 수집(collect.py)과 HaGRID 변환 테스트. 카메라와 인터넷 없이 돈다.

    .\\.venv\\Scripts\\python.exe tests\\test_data.py -v
"""

import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.convert_hagrid import jpeg_size, pick  # noqa: E402
from test_follow import make_hand  # noqa: E402
from vision import collect as C  # noqa: E402
from vision.hand_input import HandFrame, from_landmarks  # noqa: E402
from vision.landmark_csv import FIELDS, append_rows, landmark_cells, read_rows  # noqa: E402

HAND = make_hand("pinch")


def found(t):
    return HAND, from_landmarks(HAND, t, 640, 480, "Right", "None", 0.5), "None", 0.5


def empty(t):
    return None, HandFrame(t, False), None, None


class ClipTest(unittest.TestCase):
    def record(self, step, source=lambda t: found(t), until=8000):
        clip = C.Clip(C.clip_info("P1", "right", "pinch", 1), 0)
        for t in range(0, until, step):
            clip.add(t, *source(t), 640, 480)
        return clip

    def test_ready_time_then_25_samples(self):
        clip = self.record(33, until=C.READY_MS)
        self.assertEqual((len(clip.rows), clip.next), (0, 0))   # 준비 시간에는 저장하지 않는다
        clip = self.record(33)
        self.assertTrue(clip.done)
        self.assertEqual([r["frame"] for r in clip.rows], list(range(25)))

    def test_missing_hand_is_counted_not_faked(self):
        clip = self.record(33, lambda t: empty(t) if 3000 <= t < 4000 else found(t))
        self.assertEqual(clip.missed, 5)
        self.assertEqual(len(clip.rows), 20)

    def test_slow_camera_counts_skipped_slots(self):
        clip = self.record(400)
        self.assertTrue(clip.done)
        self.assertEqual(len(clip.rows) + clip.missed, C.SAMPLES)
        self.assertLessEqual(max(r["frame"] for r in clip.rows), 24)


class CsvTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "a" / "landmarks.csv"

    def test_round_trip(self):
        self.assertEqual(len(FIELDS), 14 + 63)
        append_rows(self.path, [{"subject": "P1", **landmark_cells(HAND)}])
        append_rows(self.path, [{"subject": "H1", **landmark_cells(HAND[:, :2])}])
        a, b = read_rows(self.path)                             # 머리글은 한 번만 쓴다
        back = np.array([[float(a[f"{k}{i}"]) for k in "xyz"] for i in range(21)])
        np.testing.assert_allclose(back, HAND, atol=1e-6)
        self.assertEqual((b["x20"], b["z20"]), (a["x20"], ""))  # 없는 z는 0이 아니라 빈칸

    def test_collect_app_saves_and_continues_numbering(self):
        """가짜 카메라와 키로 녹화 → 저장 → 녹화 → 버리기 → 다시 실행."""
        clock, keys = [0], []

        class Cap:
            isOpened = lambda s: True                            # noqa: E731
            read = lambda s: (True, np.zeros((480, 640, 3), np.uint8))  # noqa: E731
            release = lambda s: None                             # noqa: E731

        def tick():
            clock[0] += 100_000_000
            return clock[0]

        def play(script):
            """script: (프레임 번호, 키)"""
            n, table = [0], dict(script)

            def wait(_):
                n[0] += 1
                return ord(table[n[0]]) if n[0] in table else 255

            with (mock.patch.object(C, "make_recognizer", lambda: (None, mock.MagicMock())),
                  mock.patch.object(C, "detect", lambda m, r, f, t: found(t)),
                  mock.patch.object(C, "monotonic_ns", tick), mock.patch("builtins.print"),
                  mock.patch.object(cv2, "VideoCapture", lambda *_: Cap()),
                  mock.patch.object(cv2, "waitKey", wait), mock.patch.object(cv2, "imshow"),
                  mock.patch.object(cv2, "destroyAllWindows"),
                  mock.patch.object(cv2, "getWindowProperty", lambda *_: 1)):
                C.run(0, "P1", "right", self.path)

        play([(1, "2"), (2, " "), (90, "s"), (92, " "), (180, "d"), (182, "q")])
        rows = read_rows(self.path)
        self.assertEqual({(r["label"], r["clip"], r["hand"]) for r in rows}, {("pinch", "1", "right")})
        self.assertEqual(len(rows), 25)
        play([(1, "2"), (2, " "), (90, "s"), (92, "q")])
        self.assertEqual({r["clip"] for r in read_rows(self.path)}, {"1", "2"})
        self.assertEqual(C.count_clips(read_rows(self.path), "P1", "left")["pinch"], 0)


class HagridTest(unittest.TestCase):
    def test_jpeg_size(self):
        data = cv2.imencode(".jpg", np.zeros((40, 30, 3), np.uint8))[1].tobytes()
        self.assertEqual(jpeg_size(data), (30, 40))
        self.assertIsNone(jpeg_size(data[:20]))                 # 아직 덜 읽었으면 None
        with self.assertRaises(ValueError):
            jpeg_size(b"PNG....")

    def test_pick_one_per_person_and_right_hand(self):
        good, other = [[0.1, 0.1]] * 21, [[0.9, 0.9]] * 21
        rec = {f"i{k}": {"user_id": f"u{k // 2}", "labels": ["no_gesture", "ok"],
                         "hand_landmarks": [other, good]} for k in range(10)}
        rec["bad"] = {"user_id": "x", "labels": ["ok"], "hand_landmarks": [[]]}  # 관절 미검출
        chosen = pick(rec, "ok", 100, random.Random(0))
        self.assertEqual(len(chosen), 5)
        self.assertEqual(len({u for _, u, _ in chosen}), 5)
        self.assertTrue(all(p == good for _, _, p in chosen))   # 반대쪽 손을 섞지 않는다


if __name__ == "__main__":
    unittest.main()
