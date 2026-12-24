"""vision/preprocess.py 테스트.

    .\\.venv\\Scripts\\python.exe tests\\test_preprocess.py -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_follow import make_hand  # noqa: E402
from vision.preprocess import normalize  # noqa: E402

HAND = make_hand("pinch")[:, :2]


class NormalizeTest(unittest.TestCase):
    def same(self, a, b):
        np.testing.assert_allclose(a, b, atol=1e-5)

    def test_shape_and_reference(self):
        out = normalize(HAND, 640, 480)
        self.assertEqual((out.shape, out.dtype), ((42,), np.float32))
        self.same(out[:2], [0, 0])                                # 손목이 원점
        radius = np.linalg.norm(out.reshape(21, 2), axis=1)
        self.assertAlmostEqual(float(radius.max()), 1.0, places=5)  # 가장 먼 관절까지가 1

    def test_position_and_distance_do_not_matter(self):
        base = normalize(HAND, 640, 480)
        self.same(normalize(HAND + [0.1, -0.05], 640, 480), base)
        self.same(normalize(HAND * 0.5 + 0.2, 640, 480), base)

    def test_same_hand_in_portrait_and_landscape(self):
        pixels = HAND * [640, 480]                                # 같은 픽셀 모양을 다른 화면에 놓는다
        self.same(normalize(pixels / [1080, 1920], 1080, 1920), normalize(HAND, 640, 480))
        wrong = normalize(pixels / [1080, 1920], 1, 1)            # 화면 크기를 무시하면 달라진다
        self.assertGreater(np.abs(wrong - normalize(HAND, 640, 480)).max(), 0.1)

    def test_tilted_hand_does_not_blow_up(self):
        tilted = HAND.copy()
        tilted[9] = tilted[0] + 1e-4                              # 손목과 중지 뿌리가 겹쳐 보이는 자세
        self.assertLessEqual(np.abs(normalize(tilted, 640, 480)).max(), 1.0)

    def test_batch_equals_single_and_z_is_ignored(self):
        hands = np.stack([make_hand("palm"), make_hand("fist")])  # (2, 21, 3)
        batch = normalize(hands, np.array([640, 1080]), np.array([480, 1920]))
        self.assertEqual(batch.shape, (2, 42))
        self.same(batch[0], normalize(hands[0, :, :2], 640, 480))
        self.same(batch[1], normalize(hands[1, :, :2], 1080, 1920))

    def test_pose_is_kept_and_input_unchanged(self):
        before = HAND.copy()
        a, b = normalize(HAND, 640, 480), normalize(make_hand("palm"), 640, 480)
        self.assertGreater(np.abs(a - b).max(), 0.1)
        np.testing.assert_array_equal(HAND, before)

    def test_bad_input(self):
        nan = HAND.copy()
        nan[3, 0] = np.nan
        for bad in (np.zeros((21, 2)), nan, HAND[:20]):
            with self.assertRaises(ValueError):
                normalize(bad, 640, 480)


if __name__ == "__main__":
    unittest.main()
