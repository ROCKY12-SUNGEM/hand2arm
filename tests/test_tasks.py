"""sim/tasks.py 단위 테스트. 가짜 상태로 판정 규칙을, DIRECT 시뮬레이터로 실제 운반을 확인한다.

    .\\.venv\\Scripts\\python.exe tests\\test_tasks.py -v
"""

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pybullet as pb  # noqa: E402

from control.follow import Command  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.robot import PandaSim, SimState, zone_cm  # noqa: E402
from sim.tasks import DeliveryJudge, TrialSession, player_code, read_rows, summarize  # noqa: E402
from test_sim import go_to  # noqa: E402

FLOOR, AIR = R.CUBE_HALF, R.Z_TRAVEL


class Script:
    """실제 시간과 시뮬레이션 시간을 따로 흘리며 상태를 판정기에 넣는다."""

    def __init__(self):
        self.now, self.t = 100.0, 0.0
        self.judge = DeliveryJudge(self.now)

    def run(self, seconds, z=FLOOR, phase="", in_zone=False, is_open=True, paused=False):
        for _ in range(round(seconds * 20)):
            self.now += 0.05
            self.t += 0.0 if paused else 0.05
            st = SimState((0, 0, 0), (0, 0, z), z == AIR and not phase, bool(phase), phase,
                          in_zone, is_open, self.t)
            result = self.judge.update(st, self.now)
            if result:
                return result
        return None

    def grab(self, ok=True):
        self.run(1.3, phase="grab:descend")
        self.run(0.8, z=AIR if ok else FLOOR, phase="grab:lift", is_open=False)

    def carry(self, seconds, **kw):
        return self.run(seconds, z=AIR, is_open=False, **kw)

    def release(self, in_zone):
        self.run(0.4, z=AIR, phase="release:descend", is_open=False)
        return self.run(1.6, phase="release:lift", in_zone=in_zone)


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.s = Script()

    def test_success(self):
        self.s.grab()
        self.s.carry(3)
        self.assertIsNone(self.s.release(True))
        self.assertIsNone(self.s.run(1.8, in_zone=True))   # 2초가 되기 전
        r = self.s.run(1, in_zone=True)
        self.assertTrue(r.success)
        self.assertAlmostEqual(r.seconds, 2.1 + 3 + 2 + 2, delta=0.15)

    def test_place_at_59_is_late(self):
        self.s.grab()
        self.s.carry(54.9)
        self.s.release(True)                               # 약 59초에 놓기 완료
        r = self.s.run(3, in_zone=True)
        self.assertEqual((r.success, r.reason), (False, "late_place"))

    def test_short_lift_does_not_count(self):
        self.s.run(1.3, phase="grab:descend")
        self.s.run(0.3, z=AIR, phase="grab:lift", is_open=False)
        self.s.release(True)
        self.assertIsNone(self.s.run(5, in_zone=True))
        self.assertEqual(self.s.judge.problem, "lift_short")

    def test_drop_into_zone_is_not_delivery(self):
        self.s.grab()
        self.s.carry(2)
        self.assertIsNone(self.s.run(5, in_zone=True, is_open=False))
        self.assertEqual((self.s.judge.drops, self.s.judge.lifted), (1, False))
        self.s.grab()                                      # 다시 집어 옮기면 성공할 수 있다
        self.s.carry(2)
        self.s.release(True)
        r = self.s.run(3, in_zone=True)
        self.assertTrue(r.success)
        self.assertEqual(r.drops, 1)

    def test_outside_zone_then_timeout(self):
        self.s.grab()
        self.s.carry(2)
        self.s.release(False)
        r = self.s.run(60)
        self.assertEqual((r.reason, r.zone_misses), ("outside_zone", 1))
        self.assertAlmostEqual(r.seconds, 60, delta=0.1)

    def test_timeout_reasons(self):
        self.assertEqual(self.s.run(61).reason, "no_grab")
        self.s = Script()
        self.s.grab(ok=False)
        r = self.s.run(60)
        self.assertEqual((r.reason, r.grab_misses, r.drops), ("grab_missed", 1, 0))
        self.s = Script()
        self.s.grab()
        self.assertEqual(self.s.carry(60).reason, "still_holding")

    def test_pause_runs_limit_but_not_hold(self):
        self.s.grab()
        self.s.carry(2)
        self.s.release(True)
        self.s.run(0.5, in_zone=True)
        self.assertIsNone(self.s.run(10, in_zone=True, paused=True))  # 멈춘 동안 2초를 채우지 못한다
        self.assertEqual(self.s.run(60, in_zone=True, paused=True).reason, "late_place")


class LogTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "new" / "trials.csv"
        out = contextlib.redirect_stdout(io.StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def test_save_number_and_summary(self):
        a = TrialSession("P1", "left", path=self.path)
        a.begin(0.0)
        a.abort(5.0, "reset")
        a.begin(10.0)
        a._close(a.judge.finish(30.0))
        b = TrialSession("P1", "right", path=self.path)
        b.begin(0.0)
        b.abort(1.0, "quit")
        b.abort(2.0, "quit")                               # 이미 끝난 시도는 다시 남기지 않는다
        rows = read_rows(self.path)
        self.assertEqual([(r["hand"], r["trial"], r["success"]) for r in rows],
                         [("left", "1", "0"), ("left", "2", "1"), ("right", "1", "0")])
        left, right = summarize(rows)
        self.assertEqual(left[1:4], (1, 2, 20.0))
        self.assertEqual(right[1:4], (0, 1, None))

    def test_practice_is_not_saved(self):
        s = TrialSession(path=self.path)
        s.begin(0.0)
        self.assertFalse(s.abort(1.0, "reset").success)
        self.assertFalse(self.path.exists())

    def test_save_failure_does_not_crash(self):
        self.path.mkdir(parents=True)                      # 파일 자리에 폴더를 두어 쓰기를 막는다
        s = TrialSession("P1", "left", path=self.path)
        s.begin(0.0)
        self.assertEqual(s.abort(1.0, "reset").reason, "reset")

    def test_player_code(self):
        self.assertEqual(player_code("P4"), "P4")
        for bad in ("p1", "P0", "doyun", "P1 "):
            with self.assertRaises(ValueError):
                player_code(bad)


class SimJudgeTest(unittest.TestCase):
    def setUp(self):
        self.sim = PandaSim()
        self.addCleanup(self.sim.close)

    def place(self, dx, yaw=0.0):
        pb.resetBasePositionAndOrientation(
            self.sim.cube, [R.ZONE_CENTER[0] + dx, R.ZONE_CENTER[1], R.CUBE_HALF],
            pb.getQuaternionFromEuler((0, 0, yaw)), physicsClientId=self.sim.cid)
        return self.sim.state().in_zone

    def test_whole_cube_must_be_inside(self):
        self.assertTrue(self.place(0.029))
        self.assertFalse(self.place(0.031))                # 중심은 안쪽이지만 모서리가 밖이다
        self.assertFalse(self.place(0.029, math.pi / 4))   # 45도 돌면 모서리가 더 나온다
        self.assertTrue(self.place(0.020, math.pi / 4))

    def test_wider_zone(self):
        self.assertFalse(self.place(0.045))
        self.sim.close()
        self.sim = PandaSim(zone_half=0.07)
        self.addCleanup(self.sim.close)
        self.assertTrue(self.place(0.045))                 # 14cm 구역이면 들어간다
        self.assertFalse(self.place(0.051))
        self.assertEqual(TrialSession(zone_half=0.07).info["zone_cm"], "14")
        self.assertEqual(TrialSession().info["zone_cm"], "10")
        self.assertEqual(zone_cm("14"), 14)
        for bad in ("9", "17", "nan", "x"):
            with self.assertRaises(ValueError):
                zone_cm(bad)

    def deliver(self, xy):
        go_to(self.sim, R.CUBE_START)
        judge = DeliveryJudge(self.sim.t)

        def run(cmd, seconds):
            for i in range(round(seconds * 30)):
                st = self.sim.step(cmd if i == 0 else Command())
                result = judge.update(st, self.sim.t)
                if result:
                    return result
            return None

        run(Command(action="grab"), 3.5)
        go_to(self.sim, xy)
        return run(Command(action="release"), 5), judge

    def test_real_delivery(self):
        result, _ = self.deliver(R.ZONE_CENTER)
        self.assertTrue(result and result.success)

    def test_real_delivery_on_edge_fails(self):
        result, judge = self.deliver((R.ZONE_CENTER[0], R.ZONE_CENTER[1] + 0.04))
        self.assertIsNone(result)
        self.assertEqual(judge.problem, "outside_zone")


if __name__ == "__main__":
    unittest.main()
