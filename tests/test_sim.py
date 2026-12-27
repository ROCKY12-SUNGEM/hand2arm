"""sim/robot.py 단위 테스트. PyBullet DIRECT라 창과 카메라 없이 돈다.

    .\\.venv\\Scripts\\python.exe tests\\test_sim.py -v
"""

import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from control.follow import Command  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.robot import DeliveryCounter, PandaSim  # noqa: E402
from sim.sim_keyboard import MAX_SPEED, read_keys  # noqa: E402


def move(sim, vx, vy, seconds):
    st = None
    for _ in range(round(seconds * 30)):
        st = sim.step(Command(vx, vy, stop=False))
    return st


def go_to(sim, xy):
    """손끝을 로봇 좌표 xy로 옮긴다. 화면 속도로만 조종한다(손·키보드와 같은 경로)."""
    for _ in range(300):
        tip = sim.state().tip
        dx, dy = xy[0] - tip[0], xy[1] - tip[1]
        if abs(dx) < 0.002 and abs(dy) < 0.002:
            break
        clip = lambda v: max(-0.25, min(0.25, v * 3))  # noqa: E731
        sim.step(Command(clip(-dy), clip(dx), stop=False))  # 로봇 -y = 화면 +x, 로봇 +x = 화면 +y
    return sim.step(Command(), 0.5)


def run_action(sim, action):
    sim.step(Command(action=action))
    while sim.busy:
        sim.step(None)
    return sim.step(Command(), 0.5)


class PandaSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = PandaSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def setUp(self):
        self.sim.reset()

    def test_view_keys(self):
        with patch.object(R.pb, "resetDebugVisualizerCamera") as camera:
            for key, view in zip("1vv3v2", "121322", strict=True):
                self.sim.view_key(key)
                camera.assert_called_with(*R.VIEWS[view], physicsClientId=self.sim.cid)

    def test_guide(self):
        sim = self.sim
        st = go_to(sim, R.CUBE_START)
        with patch.object(R.pb, "addUserDebugLine", side_effect=[1, 2, 3, 1, 2, 3]) as line, \
                patch.object(R.pb, "removeUserDebugItem") as remove:
            sim._guide(st)
            start, end, color = line.call_args.args[:3]
            self.assertEqual(end, st.tip)
            self.assertAlmostEqual(start[2], 2 * R.CUBE_HALF + 0.003, delta=0.001)
            sim._guide(sim.step(Command(action="grab")))
            self.assertEqual(remove.call_count, 3)
            st = sim.step(Command(), 3.0)
            self.assertTrue(st.holding)
            sim._guide(st)
            self.assertAlmostEqual(line.call_args.args[0][2], 0.003, delta=0.001)
            self.assertNotEqual(line.call_args.args[2], color)
        sim.guide_ids.clear()

    def test_precision_keys(self):
        pb = R.pb
        keys = {pb.B3G_RIGHT_ARROW: pb.KEY_IS_DOWN}
        self.assertEqual(read_keys(keys, False, False)[0].vx, MAX_SPEED)
        keys[pb.B3G_SHIFT] = pb.KEY_IS_DOWN
        self.assertEqual(read_keys(keys, False, False)[0].vx, MAX_SPEED / 5)
        keys[pb.B3G_UP_ARROW] = pb.KEY_IS_DOWN
        cmd = read_keys(keys, False, False)[0]
        self.assertAlmostEqual((cmd.vx**2 + cmd.vy**2)**0.5, MAX_SPEED / 5)
        self.assertTrue(read_keys({pb.B3G_SHIFT: pb.KEY_IS_DOWN}, False, False)[0].stop)

    def test_start_pose(self):
        st = self.sim.step(Command(), 0.5)
        self.assertAlmostEqual(st.tip[0], R.CENTER[0], delta=0.005)
        self.assertAlmostEqual(st.tip[1], R.CENTER[1], delta=0.005)
        self.assertAlmostEqual(st.tip[2], R.Z_TRAVEL, delta=0.005)
        self.assertFalse(st.holding or st.busy or st.in_zone)

    def test_screen_direction(self):
        start = self.sim.state().tip
        right = move(self.sim, 0.1, 0.0, 0.5).tip
        self.assertLess(right[1], start[1] - 0.03)            # 화면 오른쪽 → 로봇 -y
        self.assertAlmostEqual(right[0], start[0], delta=0.01)
        self.sim.reset()
        up = move(self.sim, 0.0, 0.1, 0.5).tip
        self.assertGreater(up[0], start[0] + 0.03)            # 화면 위쪽 → 로봇 앞(+x)
        self.assertAlmostEqual(up[2], R.Z_TRAVEL, delta=0.01)  # 높이는 그대로

    def test_workspace_limit(self):
        move(self.sim, -0.25, 0.25, 3.0)                      # 왼쪽 위 모서리로 계속 민다
        st = self.sim.step(Command(), 0.5)
        self.assertAlmostEqual(st.tip[0], R.CENTER[0] + R.HALF[0], delta=0.01)
        self.assertAlmostEqual(st.tip[1], R.CENTER[1] + R.HALF[1], delta=0.01)

    def test_stop_and_keep_last_velocity(self):
        move(self.sim, 0.1, 0.0, 0.2)
        before = self.sim.step(None).tip                       # 새 명령 없음 → 계속 움직임
        after = self.sim.step(None, 0.3).tip
        self.assertLess(after[1], before[1] - 0.02)
        self.sim.step(Command(0.1, 0.0, stop=True))            # stop이면 속도 무시
        a = self.sim.step(None, 0.3).tip
        b = self.sim.step(None, 0.3).tip
        self.assertAlmostEqual(a[1], b[1], delta=0.002)

    def test_pick_and_place(self):
        go_to(self.sim, R.CUBE_START)
        st = run_action(self.sim, "grab")
        self.assertTrue(st.holding)
        self.assertGreater(st.cube[2], R.CUBE_HALF + R.LIFTED)
        self.assertAlmostEqual(st.cube[1], st.tip[1], delta=0.01)  # 손가락 사이 가운데

        # 운반 중 1초 동안 떨어뜨리지 않는다.
        st = go_to(self.sim, R.ZONE_CENTER)
        st = self.sim.step(Command(), 1.0)
        self.assertTrue(st.holding)
        self.assertFalse(st.in_zone)                           # 공중에 있으면 아직 아님

        counter = DeliveryCounter()
        self.assertFalse(counter.update(st))                   # 들고 있는 중
        st = run_action(self.sim, "release")
        self.assertFalse(st.holding)
        self.assertTrue(st.in_zone)
        self.assertTrue(counter.update(st))                    # 놓은 뒤 구역 안 → 1회
        self.assertFalse(counter.update(st))                   # 같은 운반을 두 번 세지 않는다
        self.assertEqual(counter.count, 1)

    def test_grab_nothing(self):
        st = run_action(self.sim, "grab")                      # 큐브 없는 곳에서 집기
        self.assertFalse(st.holding)
        self.assertAlmostEqual(st.cube[0], R.CUBE_START[0], delta=0.002)

    def test_busy_ignores_motion_and_actions(self):
        st = self.sim.step(Command(action="grab"))
        self.assertTrue(st.busy)
        self.assertEqual(st.phase, "grab:descend")
        x, y = st.tip[0], st.tip[1]
        for _ in range(10):
            st = self.sim.step(Command(0.25, 0.25, action="release", stop=False))
        self.assertTrue(st.phase.startswith("grab"))           # 진행 중 새 동작 무시
        self.assertAlmostEqual(st.tip[0], x, delta=0.005)      # 진행 중 평면 이동 무시
        self.assertAlmostEqual(st.tip[1], y, delta=0.005)

    def test_reset(self):
        go_to(self.sim, R.CUBE_START)
        run_action(self.sim, "grab")
        st = self.sim.step(Command(reset=True))
        self.assertFalse(st.holding or st.busy)
        self.assertAlmostEqual(st.cube[0], R.CUBE_START[0], delta=1e-6)
        self.assertAlmostEqual(st.cube[2], R.CUBE_HALF, delta=1e-6)
        self.assertAlmostEqual(st.tip[1], R.CENTER[1], delta=0.005)

    def test_controller_loop(self):
        """FollowController와 이어서: 시뮬레이터의 busy·holding이 제어기로 돌아간다."""
        from control.follow import FollowController
        from vision.hand_input import from_landmarks
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from test_follow import make_hand

        ctrl, sim = FollowController(), self.sim
        go_to(sim, R.CUBE_START)
        st, t, actions = sim.state(), 0, []
        for pose, frames in (("palm", 5), ("pinch", 15), ("palm", 120)):
            for _ in range(frames):
                t += 33
                frame = from_landmarks(make_hand(pose), t, 1000, 1000, "Right", None, None)
                cmd = ctrl.step(frame, t, holding=st.holding, busy=st.busy)
                st = sim.step(cmd)
                if cmd.action:
                    actions.append(cmd.action)
        self.assertEqual(actions, ["grab"])
        self.assertTrue(st.holding and not st.busy)


if __name__ == "__main__":
    unittest.main()
