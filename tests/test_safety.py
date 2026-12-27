"""failsafe 테스트. 카메라 끊김, 손 위치 튐, 하강 중 손 놓침, 충돌을 일부러 만들어 넣는다. 카메라와 창 없이 돈다.

    .\\.venv\\Scripts\\python.exe tests\\test_safety.py -v
"""

import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import app  # noqa: E402
from control.follow import Command, FollowController  # noqa: E402
from control.safety import ABORT_MS, REPEAT, SafetyGuard, log_event  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.robot import PandaSim  # noqa: E402
from sim.tasks import DeliveryJudge  # noqa: E402
from test_sim import go_to  # noqa: E402
from vision.camera import CameraStream  # noqa: E402
from vision.hand_input import HandFrame  # noqa: E402

DT = 33


def hand(t, x=0.5, label="palm"):
    return HandFrame(t, True, "Right", label, "trained", 0.95, True, (x, 0.5), 0.1)


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.g, self.t = SafetyGuard(), 0

    def feed(self, x=0.5, ms=DT, label="palm", **kw):
        for _ in range(max(1, round(ms / DT))):
            self.t += DT
            out = self.g.step(hand(self.t, x, label), self.t, **kw)
        return out

    def test_normal_and_fast_hand_passes(self):
        for i in range(12):                       # 초당 화면 2.4개 폭. 빠르지만 정상인 움직임
            self.assertIsNotNone(self.feed(0.05 + 0.08 * i)[0])
        self.assertEqual(self.g.state, "OK")

    def test_jump_holds_then_resumes_with_open_hand(self):
        self.feed()
        self.assertIsNone(self.feed(0.8)[0])
        self.assertEqual(self.g.text, "HOLD HAND JUMP")
        self.assertIsNone(self.feed(0.8, 600, "pinch")[0])   # 핀치로는 풀리지 않는다
        self.assertIsNone(self.feed(0.8, 200)[0])
        self.assertIsNotNone(self.feed(0.8, 300)[0])

    def test_jump_never_moves_robot(self):
        ctrl = FollowController()
        for x, ms in ((0.3, 200), (0.7, 1000)):              # 다른 손으로 넘어간 뒤 그대로 있다
            for _ in range(round(ms / DT)):
                msg, _ = self.feed(x)
                cmd = ctrl.step(msg, self.t)
                self.assertEqual((cmd.vx, cmd.vy), (0.0, 0.0))

    def test_repeated_jumps_lock_until_key(self):
        self.feed(0.2)
        for i in range(REPEAT):
            self.feed(0.8 if i % 2 == 0 else 0.2)
        self.assertEqual(self.g.state, "LOCK")
        self.assertIsNone(self.feed(0.8, 2000)[0])           # 손을 펴고 있어도 풀리지 않는다
        self.g.unlock()
        self.assertIsNone(self.feed(0.8)[0])                 # 키를 눌러도 바로 움직이지 않는다
        self.assertIsNotNone(self.feed(0.8, 500)[0])

    def test_camera_and_fault(self):
        self.feed()
        self.assertIsNone(self.feed(camera_ok=False)[0])
        self.assertEqual(self.g.text, "HOLD CAMERA LOST")
        self.assertIsNotNone(self.feed(ms=500)[0])
        self.assertIsNone(self.feed(fault="HIT TABLE")[0])
        self.assertEqual(self.g.text, "LOCK HIT TABLE  [C]")

    def test_cancel_only_after_hand_is_lost_long_enough(self):
        self.feed(busy=True)
        asked = []
        for ms in range(DT, ABORT_MS + 3 * DT, DT):
            self.t += DT
            asked.append(self.g.step(HandFrame(self.t, False), self.t, busy=True)[1])
        self.assertFalse(any(asked[:ABORT_MS // DT - 1]))
        self.assertTrue(asked[-1])
        self.assertFalse(self.feed(busy=True)[1])

    def test_log(self):
        with tempfile.TemporaryDirectory() as d:
            for e in ("HOLD CAMERA LOST", "LOCK STUCK"):
                log_event(e, "P1", "left", Path(d) / "s.csv")
            lines = (Path(d) / "s.csv").read_text(encoding="utf-8").split()
        self.assertEqual(len(lines), 3 + 3)  # 머리글 1줄과 기록 2줄(기록에는 공백이 있다)
        self.assertEqual(lines[0], "time,player,hand,event")


class FakeCap:
    """mode: live(새 그림) / dead(읽기 실패) / frozen(같은 그림)."""
    mode, opened = "live", 0

    def __init__(self, index=0):
        FakeCap.opened += 1
        self.n = 0

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.01)
        if FakeCap.mode == "dead":
            return False, None
        self.n += FakeCap.mode == "live"
        return True, np.full((48, 64, 3), self.n % 250, np.uint8)

    def release(self):
        pass


def until(test, seconds=3.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


class CameraTest(unittest.TestCase):
    def setUp(self):
        FakeCap.mode, FakeCap.opened = "live", 0
        self.cam = CameraStream(0, FakeCap, retry=0.05)
        self.addCleanup(self.cam.close)

    def test_reconnects_after_unplug(self):
        self.assertIsNotNone(self.cam.wait(1))
        self.assertTrue(self.cam.ok)
        FakeCap.mode = "dead"
        self.assertTrue(until(lambda: not self.cam.ok))
        self.cam.wait(0)                                      # 끊기기 전에 받은 마지막 그림
        start = time.monotonic()
        self.assertIsNone(self.cam.wait(0.05))                # 기다리느라 앱이 멈추지 않는다
        self.assertLess(time.monotonic() - start, 0.5)
        FakeCap.mode = "live"
        self.assertTrue(until(lambda: self.cam.ok))
        self.assertGreater(FakeCap.opened, 1)

    def test_frozen_picture_counts_as_lost(self):
        self.assertIsNotNone(self.cam.wait(1))
        FakeCap.mode = "frozen"
        self.assertTrue(until(lambda: not self.cam.ok))

    def test_missing_camera(self):
        with mock.patch.object(FakeCap, "isOpened", lambda self: False), self.assertRaises(RuntimeError):
            CameraStream(0, FakeCap)


class CollisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = PandaSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        self.sim.manual = False
        self.sim.set_objects(R.DEFAULT_OBJECTS)

    def run_until_idle(self, action):
        sim = self.sim
        st = sim.step(Command(action=action))
        for _ in range(150):
            if not sim.busy:
                break
            st = sim.step(None)
        return st

    def test_hits_basket_stops_and_recovers(self):
        sim, (x, y) = self.sim, R.BASKETS[1][0]
        go_to(sim, (x, y + 0.03))                             # 손가락 하나가 바구니 벽 위에 온다
        st = self.run_until_idle("grab")
        self.assertEqual(st.fault, "HIT BASKET")
        z, grip = sim.target[2], sim.finger
        self.assertLess(abs(st.tip[2] - 0.03), 0.01)          # 벽 높이에서 멈춰 더 누르지 않는다
        st = sim.step(Command(0.2, 0.2, "grab", stop=False), 0.5)   # 잠긴 동안에는 어떤 명령도 듣지 않는다
        self.assertEqual(sim.target[2], z)
        self.assertFalse(st.busy)
        self.assertEqual(sim.finger, grip)                    # 멈춘 뒤 그리퍼를 움직이지 않는다
        sim.recover()
        st = sim.step(None, 1.5)
        self.assertEqual(st.fault, "")
        self.assertAlmostEqual(st.tip[2], R.Z_TRAVEL, delta=0.01)

    def test_reset_clears_fault(self):
        self.sim._freeze("STUCK", self.sim.state().tip)
        self.assertEqual(self.sim.step(Command(reset=True)).fault, "")

    def test_fault_keeps_object_and_recover_does_not_open(self):
        sim = self.sim
        go_to(sim, R.SORT_STARTS[0])
        self.assertTrue(self.run_until_idle("grab").holding)
        sim._freeze("STUCK", sim.state().tip)
        self.assertTrue(sim.step(Command(action="release"), 1.0).holding)
        sim.recover()
        st = sim.step(None, 1.5)
        self.assertTrue(st.holding and not st.gripper_open)

    def test_blocked_arm_is_detected(self):
        sim = self.sim
        with mock.patch.object(sim, "_drive"):               # 모터가 따라오지 못하는 상황
            sim.target[0] += 0.06
            for _ in range(30):
                st = sim.step(None)
        self.assertEqual(st.fault, "STUCK")

    def test_cancel_descent(self):
        sim, judge = self.sim, DeliveryJudge(0.0)
        go_to(sim, R.SORT_STARTS[0])
        sim.step(Command(action="grab"), 0.4)
        self.assertTrue(sim.cancel())
        while sim.busy:
            judge.update(sim.step(None), sim.t)
        st = sim.step(Command(), 0.3)
        self.assertAlmostEqual(st.tip[2], R.Z_TRAVEL, delta=0.01)
        self.assertEqual((judge.grab_misses, judge.problem), (0, "no_grab"))
        sim.step(Command(action="grab"), 1.0)                 # 이미 닫는 중이면 끝까지 집는다
        self.assertFalse(sim.cancel())
        self.assertTrue(sim.step(None, 1.5).holding)
        sim.step(Command(action="release"), 0.4)              # 놓으러 내려가다 취소하면 계속 들고 있다
        self.assertTrue(sim.cancel())
        self.assertTrue(sim.step(None, 1.5).holding)


class AppTest(unittest.TestCase):
    """app.run 전체를 가짜 카메라와 정해 둔 손동작으로 돌린다."""

    def test_unplug_during_run(self):
        FakeCap.mode = "live"
        log, begin, state = [], time.monotonic(), {}
        real_stream = CameraStream

        class Reader:
            def __call__(self, result, t, w, h):
                return hand(t, 0.4 + 0.1 * np.sin(t / 300))

        def show(title, image):
            pass

        def key(ms):
            now = time.monotonic() - begin
            if now > 1.0 and "cut" not in state:
                state["cut"] = FakeCap.mode = "dead"
            if now > 2.5 and "back" not in state:
                state["back"] = FakeCap.mode = "live"
            return ord("q") if now > 4.5 else 255

        class Ctrl(FollowController):
            def step(self, msg, now, **kw):
                cmd = super().step(msg, now, **kw)
                log.append((time.monotonic() - begin, msg is not None, abs(cmd.vx) + abs(cmd.vy)))
                return cmd

        fake = mock.MagicMock()
        out = io.StringIO()
        with mock.patch.object(app, "make_recognizer", lambda: (fake, fake)), \
                mock.patch.object(app, "make_reader", lambda *a: (Reader(), Ctrl(), "test")), \
                mock.patch.object(app, "CameraStream", lambda i: real_stream(i, FakeCap, retry=0.05)), \
                mock.patch.object(app, "read_landmarks", lambda r: None), \
                mock.patch.object(app.cv2, "imshow", show), mock.patch.object(app.cv2, "waitKey", key), \
                mock.patch.object(app.cv2, "getWindowProperty", lambda *a: 1), \
                mock.patch.object(app.cv2, "destroyAllWindows"), contextlib.redirect_stdout(out):
            app.run(0, False, obj="cube")
        moving = lambda a, b: any(v > 0 for t, _, v in log if a < t < b)  # noqa: E731
        self.assertTrue(moving(0.2, 1.0))
        self.assertFalse(moving(1.8, 2.5))                    # 끊긴 동안 정지
        self.assertGreater(sum(1.8 < t < 2.5 for t, *_ in log), 4)  # 앱은 계속 돈다
        self.assertTrue(moving(3.3, 4.5))                     # 다시 꽂으면 이어진다
        self.assertIn("CAMERA LOST", out.getvalue())
        self.assertFalse([t for t in threading.enumerate() if t.name.endswith("(_run)")])


if __name__ == "__main__":
    unittest.main()
