"""--lift manual 테스트. 핀치는 그리퍼만, 엄지 위·아래로 높이를 조절한다. 카메라와 창 없이 돈다.

    .\\.venv\\Scripts\\python.exe tests\\test_manual.py -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from control.follow import LIFT_SPEED, THUMB_MS, Command, FollowController  # noqa: E402
from sim import objects  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.detector import Detection  # noqa: E402
from sim.robot import DeliveryCounter, PandaSim  # noqa: E402
from sim.tasks import DeliveryJudge  # noqa: E402
from test_sim import go_to  # noqa: E402
from vision.hand_input import HandFrame  # noqa: E402

DT = 33


def hand(label, t, gesture=None, xy=(0.5, 0.5), score=0.95):
    return HandFrame(t, True, "Right", "no_gesture" if gesture else label, "trained", score, True, xy, 0.1, gesture)


class ControllerTest(unittest.TestCase):
    def setUp(self):
        self.c, self.t = FollowController(require_trained=True, manual_lift=True), 0

    def show(self, name, ms, holding=False, **kw):
        """손 모양 하나를 ms 동안 보여 주고 나온 명령을 모두 돌려준다."""
        out = []
        for _ in range(max(1, round(ms / DT))):
            self.t += DT
            thumb = name if name in ("like", "dislike", "peace") else None
            out.append(self.c.step(hand(name, self.t, thumb, **kw), self.t, holding))
        return out

    def test_thumb_moves_only_height_while_held(self):
        self.show("palm", 100)
        for name, sign in (("like", 1), ("dislike", -1)):
            out = self.show(name, 600)
            self.assertEqual(out[0].vz, 0.0)                    # 바로 움직이지 않는다
            self.assertEqual(out[-1].vz, sign * LIFT_SPEED)
            self.assertFalse(out[-1].stop)
            self.assertTrue(all((c.vx, c.vy, c.action) == (0.0, 0.0, None) for c in out))
        stop = self.show("fist", DT)[0]
        self.assertTrue(stop.stop and stop.vz == 0.0)

    def test_thumb_needs_open_hand_first_and_after_loss(self):
        self.assertTrue(all(c.vz == 0 for c in self.show("dislike", 600)))
        self.show("palm", 100)
        self.assertLess(self.show("dislike", 600)[-1].vz, 0)
        self.t += DT
        lost = self.c.step(HandFrame(self.t, False), self.t)
        self.assertTrue(lost.stop and lost.vz == 0)
        self.assertTrue(all(c.vz == 0 for c in self.show("dislike", 600)))

    def test_short_or_weak_or_other_gesture_is_ignored(self):
        self.show("palm", 100)
        for _ in range(4):                                      # 손 모양을 바꾸다 잠깐 스친 엄지
            self.assertTrue(all(c.vz == 0 for c in self.show("like", THUMB_MS - 2 * DT)))
            self.show("fist", DT)
        self.assertTrue(all(c.vz == 0 for c in self.show("like", 600, score=0.4)))
        self.assertTrue(all(c.vz == 0 and c.stop for c in self.show("peace", 600)))

    def test_pinch_after_thumb_toggles_gripper_once(self):
        self.show("palm", 100)
        self.show("dislike", 600)
        self.assertEqual([c.action for c in self.show("pinch", 1000) if c.action], ["grab"])
        self.show("like", 600, holding=True)
        self.show("palm", 100, holding=True)
        self.assertEqual([c.action for c in self.show("pinch", 1000, holding=True) if c.action], ["release"])

    def test_auto_mode_ignores_thumb(self):
        self.c = FollowController(require_trained=True)
        self.show("palm", 100)
        self.assertTrue(all(c.vz == 0 and c.stop for c in self.show("like", 600)))


def lift(sim, sign, seconds=3.0):
    for _ in range(round(seconds * 30)):
        st = sim.step(Command(vz=sign * LIFT_SPEED, stop=False))
    return st


def grip(sim, action):
    sim.step(Command(action=action))
    while sim.busy:
        sim.step(None)
    return sim.step(Command(), 0.3)


class ManualSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = PandaSim(manual=True)

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        self.sim.set_objects("cube")
        self.sim.seen = None

    def test_pinch_closes_without_moving_arm(self):
        z = self.sim.state().tip[2]
        st = grip(self.sim, "grab")
        self.assertAlmostEqual(st.tip[2], z, delta=0.003)
        self.assertFalse(st.gripper_open or st.holding)
        self.assertTrue(grip(self.sim, "release").gripper_open)  # 빈손이면 높은 곳에서도 연다

    def test_gripper_moves_gradually(self):
        sim = self.sim
        width = lambda: R.pb.getJointState(sim.robot, sim.fingers[0], physicsClientId=sim.cid)[0]  # noqa: E731
        for action, end in (("grab", R.FINGER_CLOSED), ("release", R.FINGER_OPEN)):
            sim.step(Command(action=action))
            seen = [width()]
            while sim.busy:
                sim.step(None)
                seen.append(width())
            self.assertAlmostEqual(len(seen) / 30, R.GRIP_TIME, delta=0.1)
            self.assertLess(max(abs(b - a) for a, b in zip(seen, seen[1:])), 0.003)  # 한 프레임에 3mm 미만
            self.assertAlmostEqual(seen[len(seen) // 2], 0.02, delta=0.004)
            self.assertAlmostEqual(seen[-1], end, delta=0.002)

    def test_height_limits(self):
        sim = self.sim
        st = lift(sim, -1)                                        # 아래에 물체가 없다
        self.assertAlmostEqual(sim.target[2], R.LOW_Z, places=4)
        self.assertEqual(st.notice, "ALIGN FIRST")
        lift(sim, 1)
        self.assertAlmostEqual(sim.target[2], R.Z_TRAVEL, places=4)
        go_to(sim, R.CUBE_START)
        st = lift(sim, -1, 4)                                     # 계속 내려도 잡을 높이에서 멈춘다
        self.assertAlmostEqual(sim.target[2], R.CUBE_HALF, places=4)
        self.assertAlmostEqual(st.cube[2], R.CUBE_HALF, delta=0.002)
        self.assertEqual(st.notice, "LOWEST")

    def test_no_sideways_motion_when_low(self):
        sim = self.sim
        go_to(sim, R.CUBE_START)
        lift(sim, -1)
        before = tuple(sim.target)
        st = sim.step(Command(0.2, 0.2, stop=False), 0.3)
        self.assertEqual(tuple(sim.target), before)
        self.assertEqual(st.notice, "RAISE TO MOVE")
        lift(sim, 1)
        sim.step(Command(0.2, 0.0, stop=False), 0.3)
        self.assertNotAlmostEqual(sim.target[1], before[1], places=2)

    def test_stop_and_reset_end_height_motion(self):
        sim = self.sim
        go_to(sim, R.CUBE_START)
        lift(sim, -1, 0.5)
        z = sim.target[2]
        sim.step(Command(), 0.5)
        self.assertEqual(sim.target[2], z)
        sim.step(Command(vz=-LIFT_SPEED, stop=False))
        sim.step(Command(reset=True))
        sim.step(None, 0.5)
        self.assertEqual(sim.target[2], R.Z_TRAVEL)

    def test_held_object_is_not_dropped_from_height(self):
        sim = self.sim
        go_to(sim, R.CUBE_START)
        lift(sim, -1)
        self.assertTrue(grip(sim, "grab").holding)                # 아직 바닥 높이지만 쥐고 있다
        self.assertGreater(lift(sim, 1).cube[2], 0.15)
        st = sim.step(Command(action="release"))
        self.assertEqual(st.notice, "LOWER FIRST")
        self.assertTrue(st.holding and not st.gripper_open and not st.busy)

    def carry(self, name, start, goal):
        """맞추기 → 내리기 → 닫기 → 올리기 → 이동 → 내리기 → 열기 → 올리기. 채점 결과도 함께 본다."""
        sim, judge, count, results = self.sim, DeliveryJudge(0.0), DeliveryCounter(), []
        step = sim.step

        def judged(cmd=None, dt=1 / 30):
            st = step(cmd, dt)
            count.update(st)
            self.assertEqual(st.fault, "", name)              # 정상 운반을 충돌로 보지 않는다
            results.append(judge.update(st, st.t))
            return st
        sim.step = judged
        try:
            go_to(sim, start)
            lift(sim, -1)
            self.assertTrue(grip(sim, "grab").holding, name)
            self.assertGreater(lift(sim, 1).cube[2], 0.1, name)
            go_to(sim, goal)
            self.assertTrue(lift(sim, -1).holding, name)
            self.assertTrue(grip(sim, "release").gripper_open, name)
            lift(sim, 1)
        finally:
            del sim.step
        done = [r for r in results if r]
        self.assertTrue(done and done[0].success, (name, done))
        self.assertEqual((done[0].grab_misses, done[0].drops, done[0].zone_misses), (0, 0, 0), name)
        self.assertEqual(count.count, 1, name)

    def test_carry_cube_to_zone(self):
        self.carry("cube", R.CUBE_START, R.ZONE_CENTER)

    def test_carry_every_object_to_basket(self):
        for i, (name, start) in enumerate(zip(objects.NAMES, R.SORT_STARTS)):
            with self.subTest(name=name):
                self.sim.set_objects(R.DEFAULT_OBJECTS)
                self.carry(name, start, R.BASKETS[i % 3][0])

    def test_missed_grab_is_counted(self):
        sim, judge = self.sim, DeliveryJudge(0.0)
        sim.step(Command(action="grab"))
        while sim.busy:
            judge.update(sim.step(None), sim.t)
        self.assertEqual((judge.grab_misses, judge.problem), (1, "grab_missed"))

    def test_yolo_keeps_target_when_hand_hides_it(self):
        sim = self.sim
        go_to(sim, R.CUBE_START)
        sim.seen = [Detection("cube", 0.9, (0, 0, 1, 1), R.CUBE_START)]
        sim.step(Command(vz=-LIFT_SPEED, stop=False))
        sim.seen = []                                             # 내려가는 손에 가렸다
        lift(sim, -1)
        self.assertAlmostEqual(sim.target[2], R.CUBE_HALF, places=4)
        self.assertTrue(grip(sim, "grab").holding)
        sim.reset()
        sim.seen = []                                             # 처음부터 못 찾으면 내려가지 않는다
        self.assertEqual(lift(sim, -1).notice, "ALIGN FIRST")
        self.assertAlmostEqual(sim.target[2], R.LOW_Z, places=4)


if __name__ == "__main__":
    unittest.main()
