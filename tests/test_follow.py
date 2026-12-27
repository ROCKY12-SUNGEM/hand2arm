"""인식 메시지와 추종 제어기 단위 테스트. 웹캠 없이 실행한다.

    .\\.venv\\Scripts\\python.exe tests\\test_follow.py -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from control.follow import FollowController  # noqa: E402
from vision.hand_input import HandFrame, from_landmarks, from_trained  # noqa: E402

W = H = 1000  # 정사각형 화면으로 두면 좌표 계산을 눈으로 확인하기 쉽다.


def make_hand(pose, dx=0.0, dy=0.0):
    """손목이 아래, 손가락이 위를 향한 가짜 관절 21개. pose: palm / pinch / fist / peace."""
    p = np.zeros((21, 3))
    p[0, :2] = (0.50, 0.80)
    p[1:5, :2] = [(0.45, 0.75), (0.41, 0.70), (0.37, 0.66), (0.33, 0.62)]  # 엄지 벌림
    bases = {5: 0.45, 9: 0.50, 13: 0.55, 17: 0.60}
    open_fingers = {"palm": (5, 9, 13, 17), "pinch": (9, 13, 17), "fist": (), "peace": (5, 9)}[pose]
    for mcp, x in bases.items():
        if mcp in open_fingers:   # 편 손가락: 마디가 위로 이어진다
            p[mcp:mcp + 4, :2] = [(x, 0.60), (x, 0.52), (x, 0.47), (x, 0.42)]
        else:                     # 접은 손가락: 손끝이 둘째 마디보다 손목 쪽에 있다
            p[mcp:mcp + 4, :2] = [(x, 0.60), (x, 0.54), (x, 0.60), (x, 0.65)]
    if pose in ("pinch", "fist"):
        p[4, :2] = p[8, :2] + (0.01, 0.0)  # 엄지 끝을 검지 끝에 붙인다
    p[:, 0] += dx
    p[:, 1] += dy
    return p


def frame(pose, t, dx=0.0, dy=0.0, side="Right"):
    return from_landmarks(make_hand(pose, dx, dy), t, W, H, handedness=side)


class HandInputTest(unittest.TestCase):
    def test_rule_labels(self):
        self.assertEqual(frame("palm", 0).label, "palm")
        self.assertEqual(frame("pinch", 0).label, "pinch")
        self.assertEqual(frame("fist", 0).label, "fist")
        self.assertEqual(frame("peace", 0).label, "no_gesture")

    def test_fist_with_close_tips_is_not_pinch(self):
        f = frame("fist", 0)
        self.assertLess(f.pinch_ratio, 0.20)  # 손끝 거리만 보면 핀치 범위
        self.assertEqual(f.label, "fist")    # 나머지 손가락이 접혀 있어 핀치가 아니다

    def test_canned_open_palm_does_not_override_pinch(self):
        f = from_landmarks(make_hand("pinch"), 0, W, H, gesture="Open_Palm", score=0.9)
        self.assertEqual(f.label, "pinch")
        self.assertIsNone(f.score)  # 규칙으로만 정한 핀치는 점수를 비운다

    def test_message_fields(self):
        f = frame("palm", 5)
        self.assertEqual(set(f.to_dict()), {"t_ms", "detected", "handedness", "label", "source",
                                            "score", "valid", "palm_xy", "pinch_ratio", "gesture"})
        self.assertAlmostEqual(f.palm_xy[0], 0.52)

    def test_trained_rejects_unknown_label(self):
        with self.assertRaises(ValueError):
            from_trained(make_hand("palm"), 0, W, H, "like", 0.9)


class FollowTest(unittest.TestCase):
    def setUp(self):
        self.c = FollowController()

    def run_frames(self, frames, holding=False):
        return [self.c.step(f, f.t_ms, holding=holding) for f in frames]

    def test_first_palm_frame_does_not_move(self):
        cmd = self.c.step(frame("palm", 0, dx=0.2), 0)
        self.assertEqual((cmd.vx, cmd.vy, cmd.status), (0.0, 0.0, "ANCHOR"))

    def test_hand_right_and_up_moves_right_and_up(self):
        self.run_frames([frame("palm", 0)])
        cmd = self.c.step(frame("palm", 33, dx=0.005, dy=-0.005), 33)
        self.assertGreater(cmd.vx, 0)
        self.assertGreater(cmd.vy, 0)  # 화면 위쪽(영상 y 감소)이 +y

    def test_speed_is_limited(self):
        self.run_frames([frame("palm", 0)])
        cmd = self.c.step(frame("palm", 33, dx=0.3), 33)
        self.assertAlmostEqual(np.hypot(cmd.vx, cmd.vy), self.c.max_speed)

    def test_small_jitter_is_ignored(self):
        self.run_frames([frame("palm", 0)])
        cmd = self.c.step(frame("palm", 33, dx=0.001), 33)
        self.assertEqual((cmd.vx, cmd.vy), (0.0, 0.0))

    def test_pinch_fires_once_after_hold(self):
        frames = [frame("palm", 0)] + [frame("pinch", t) for t in range(33, 1000, 33)]
        cmds = self.run_frames(frames)
        actions = [c.action for c in cmds if c.action]
        self.assertEqual(actions, ["grab"])           # 1초 동안 유지해도 한 번만
        self.assertTrue(all(c.vx == 0 and c.vy == 0 for c in cmds[1:]))

    def test_short_pinch_is_cancelled(self):
        frames = [frame("palm", 0), frame("pinch", 33), frame("pinch", 100), frame("palm", 133)]
        self.assertFalse(any(c.action for c in self.run_frames(frames)))

    def test_release_when_holding(self):
        frames = [frame("palm", 0)] + [frame("pinch", t) for t in range(33, 500, 33)]
        actions = [c.action for c in self.run_frames(frames, holding=True) if c.action]
        self.assertEqual(actions, ["release"])

    def test_need_open_hand_between_pinches(self):
        pinch_a = [frame("pinch", t) for t in range(33, 500, 33)]
        pinch_b = [frame("pinch", t) for t in range(533, 1000, 33)]
        open_ = [frame("palm", t) for t in range(1033, 1100, 33)]
        pinch_c = [frame("pinch", t) for t in range(1133, 1600, 33)]
        cmds = self.run_frames([frame("palm", 0)] + pinch_a + pinch_b + open_ + pinch_c)
        self.assertEqual(sum(1 for c in cmds if c.action), 2)  # a와 c만

    def test_transition_frames_keep_request_possible(self):
        # 펴기 → 손끝이 가까워지는 중(no_gesture) → 핀치. 전환 구간 때문에 막히면 안 된다.
        frames = [frame("palm", 0), frame("peace", 33)] + [frame("pinch", t) for t in range(66, 500, 33)]
        self.assertEqual([c.action for c in self.run_frames(frames) if c.action], ["grab"])

    def test_no_hand_stops_and_pinch_on_return_does_nothing(self):
        cmds = self.run_frames([frame("palm", 0), frame("palm", 33, dx=0.02)])
        self.assertFalse(cmds[-1].stop)
        lost = self.c.step(HandFrame(t_ms=66, detected=False), 66)
        self.assertTrue(lost.stop)
        self.assertEqual((lost.vx, lost.vy, lost.action), (0.0, 0.0, None))
        back = self.run_frames([frame("pinch", t, dx=0.1) for t in range(100, 800, 33)])
        self.assertFalse(any(c.action for c in back))
        self.assertEqual(back[-1].status, "OPEN HAND FIRST")

    def test_return_after_loss_starts_from_zero(self):
        self.run_frames([frame("palm", 0), frame("palm", 33, dx=0.02)])
        self.c.step(HandFrame(t_ms=66, detected=False), 66)
        cmd = self.c.step(frame("palm", 99, dx=0.3), 99)  # 다른 위치에서 다시 편 손
        self.assertEqual((cmd.vx, cmd.vy, cmd.status), (0.0, 0.0, "ANCHOR"))

    def test_stale_input_stops_without_new_frame(self):
        last = frame("palm", 33, dx=0.02)
        self.run_frames([frame("palm", 0), last])
        self.assertEqual(self.c.step(last, 33 + 100).status, "FOLLOW")
        cmd = self.c.step(last, 33 + 400)  # 카메라가 멈춰 같은 프레임만 남았다
        self.assertEqual((cmd.vx, cmd.vy, cmd.status), (0.0, 0.0, "NO INPUT"))

    def test_hand_change_clears_state(self):
        self.run_frames([frame("palm", 0, side="Right")])
        self.assertEqual(self.c.step(frame("palm", 33, side="Left"), 33).status, "HAND CHANGED")
        self.assertEqual(self.c.step(frame("palm", 66, side="Left"), 66).status, "ANCHOR")

    def test_fist_is_clutch(self):
        self.run_frames([frame("palm", 0), frame("fist", 33, dx=0.1)])
        cmd = self.c.step(frame("palm", 66, dx=0.2), 66)
        self.assertEqual(cmd.status, "ANCHOR")  # 주먹으로 옮긴 거리만큼 움직이지 않는다

    def test_busy_blocks_motion_and_requests(self):
        self.run_frames([frame("palm", 0)])
        cmd = self.c.step(frame("palm", 33, dx=0.05), 33, busy=True)
        self.assertEqual((cmd.vx, cmd.vy, cmd.status), (0.0, 0.0, "BUSY"))

    def test_final_mode_needs_trained_pinch(self):
        c = FollowController(require_trained=True)
        frames = [frame("palm", 0)] + [frame("pinch", t) for t in range(33, 500, 33)]
        self.assertFalse(any(c.step(f, f.t_ms).action for f in frames))
        hand = make_hand("pinch")
        trained = [from_trained(make_hand("palm"), 600, W, H, "palm", 0.95)]
        trained += [from_trained(hand, t, W, H, "pinch", 0.95) for t in range(633, 1100, 33)]
        actions = [c.step(f, f.t_ms).action for f in trained]
        self.assertEqual([a for a in actions if a], ["grab"])

    def test_low_trained_score_stops(self):
        cmd = self.c.step(from_trained(make_hand("palm"), 0, W, H, "palm", 0.4), 0)
        self.assertEqual(cmd.status, "LOW SCORE")

    def test_pause_and_reset(self):
        self.c.toggle_pause()
        self.assertEqual(self.c.step(frame("palm", 0), 0).status, "PAUSED")
        self.c.toggle_pause()
        self.c.reset()
        cmd = self.c.step(frame("palm", 33), 33)
        self.assertTrue(cmd.reset)
        self.assertEqual(self.c.step(frame("palm", 66), 66).status, "ANCHOR")

    def test_command_dict_matches_plan(self):
        self.assertEqual(set(self.c.step(None, 0).to_dict()), {"vx", "vy", "vz", "action", "stop", "reset"})


if __name__ == "__main__":
    unittest.main()
