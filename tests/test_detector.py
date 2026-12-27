"""가상 카메라와 물체 인식 테스트. 모델 파일이 없으면 모델이 필요한 테스트만 건너뛴다.

    .\\.venv\\Scripts\\python.exe tests\\test_detector.py -v
"""

import queue
import sys
import time
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from control.follow import Command  # noqa: E402
from sim import objects  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.camera import Camera  # noqa: E402
from sim.detector import MODEL, Detection, DetectorProcess, ObjectDetector  # noqa: E402
from sim.robot import PandaSim  # noqa: E402
from sim.vision_pick import nearest  # noqa: E402
from sim.pick_view import PickView, SCALE, draw_camera  # noqa: E402
import cv2  # noqa: E402
from test_sim import go_to  # noqa: E402

needs_model = unittest.skipUnless(MODEL.is_file(), "models/objects.onnx 없음")


def seen(name, xy):
    return Detection(name, 0.9, (0, 0, 1, 1), xy)


class CameraTest(unittest.TestCase):
    def test_project_and_locate(self):
        camera = Camera()
        for point in ((0.35, -0.2, 0.0), (0.65, 0.2, 0.035), (0.5, 0.0, 0.01)):
            xy = camera.locate(camera.project(point)[0], point[2])
            np.testing.assert_allclose(xy, point[:2], atol=1e-4)

    def test_scene_copy_draws_same_picture(self):
        a, b = PandaSim(obj=("duck", "mug")), PandaSim(obj=("duck", "mug"))
        try:
            go_to(a, R.CUBE_START)
            a.step(Command(action="grab"), 3.0)   # 든 상태까지 같은 사진이 나와야 한다
            b.apply_scene(a.scene())
            np.testing.assert_array_equal(Camera().render(a.cid)[0], Camera().render(b.cid)[0])
        finally:
            a.close()
            b.close()


class PickTest(unittest.TestCase):
    def setUp(self):
        self.sim = PandaSim(obj=("can", "jenga"))
        self.addCleanup(self.sim.close)

    def test_nearest(self):
        found = [seen("can", (0.5, 0.0)), seen("mug", (0.6, 0.0))]
        self.assertEqual(nearest(found, (0.56, 0.0, 0.2), 0.08).name, "mug")
        self.assertIsNone(nearest(found, (0.5, 0.2), 0.08))
        self.assertIsNone(nearest([], (0.5, 0.2), 0.08))

    def test_height_follows_camera(self):
        go_to(self.sim, R.CUBE_START)
        for found, name, z in (([seen("can", R.CUBE_START)], "can", objects.half_height("can")),
                               ([seen("mug", R.CUBE_START)], "mug", objects.half_height("mug")),
                               (None, "can", objects.half_height("can"))):  # None = 인식기를 안 씀
            with self.subTest(name=name):
                self.sim.seen = found
                self.sim._start("grab")
                self.assertEqual((self.sim.picked, self.sim.name), (name, "can"))
                self.assertAlmostEqual(self.sim.steps[0][1], z)
                self.sim.steps = ()

    def test_block_when_missing_far_or_weak(self):
        sim = self.sim
        for found in ([], [seen("can", (0.53, 0))], [Detection("can", 0.4, (0, 0, 1, 1), R.CENTER)]):
            sim.seen = found
            st = sim.step(Command(action="grab"))
            self.assertFalse(st.busy)
            self.assertIsNone(sim.picked)
            self.assertAlmostEqual(sim.target[2], R.Z_TRAVEL)

    def test_lock_and_reset(self):
        sim = self.sim
        sim.seen = [seen("can", R.CENTER), seen("mug", (0.56, 0))]
        sim.lock = seen("can", (0.56, 0))
        self.assertIsNone(sim.selection().item)  # 같은 종류라도 클릭한 위치와 다르다
        self.assertFalse(sim.step(Command(action="grab")).busy)
        sim.reset()
        self.assertIsNone(sim.lock)
        self.assertEqual(sim.seen, [])

    def test_expired_result(self):
        with patch("sim.detector.mp.get_context"):
            eyes = DetectorProcess(path=__file__)
        eyes.replies = queue.Queue()
        eyes.replies.put(("found", (0, [seen("can", R.CENTER)], None, time.monotonic()-1)))
        eyes.update(self.sim)
        self.assertEqual(eyes.found, [])
        self.assertTrue(eyes.stale)


@needs_model
class ModelTest(unittest.TestCase):
    def test_all_seven_click_and_lift(self):
        sim = PandaSim(obj=R.DEFAULT_OBJECTS)
        self.addCleanup(sim.close)
        detector = ObjectDetector()
        with patch("sim.pick_view.DetectorProcess") as make:
            view = PickView(sim)
        eyes = make.return_value
        eyes.stale, eyes.error = False, None

        def refresh():
            eyes.image = detector.camera.render(sim.cid)[0]
            eyes.found = detector(eyes.image)
            view.update()

        for name, xy in zip(R.DEFAULT_OBJECTS, R.SORT_STARTS, strict=True):
            with self.subTest(name=name):
                sim.reset()
                refresh()
                d = next(d for d in eyes.found if d.name == name)
                x, y, x1, y1 = d.box
                view.mouse(cv2.EVENT_LBUTTONDOWN, (x+x1)*SCALE/2, (y+y1)*SCALE/2, 0, None)
                self.assertEqual(sim.lock.name, name)
                self.assertFalse(sim.step(Command(action="grab")).busy)
                go_to(sim, xy)
                refresh()
                self.assertEqual(sum(d.name == "lego" for d in sim.seen), 1)
                self.assertTrue(sim.selection().ready)
                self.assertEqual(sim.selection().item.name, name)
                self.assertEqual(draw_camera(sim, eyes).ndim, 3)
                sim.step(Command(action="grab"))
                sim.seen = []
                self.assertTrue(sim.step(Command(), 3).holding)
                self.assertEqual((sim.picked, sim.name), (name, name))
                self.assertIsNone(sim.lock)
                self.assertTrue(sim.step(Command(action="release")).busy)

    def test_finds_every_object(self):
        """앱의 시작 배치에서 7종을 모두 알아보고 위치 오차가 1cm 안이다."""
        detector, sim = ObjectDetector(), PandaSim()
        self.addCleanup(sim.close)
        for names in (objects.NAMES[:3], objects.NAMES[3:6], objects.NAMES[6:]):
            sim.set_objects(names)
            found = detector(detector.camera.render(sim.cid)[0])
            self.assertEqual(sorted(d.name for d in found), sorted(names))
            for name, spot in zip(names, R.STARTS):
                d = next(d for d in found if d.name == name)
                np.testing.assert_allclose(d.xy, spot, atol=0.01)

    def test_process_drives_grab(self):
        """앱과 같은 방식: 별도 프로세스의 결과로 머그를 골라 집는다. 초기화하면 옛 결과를 버린다."""
        sim, eyes = PandaSim(obj=("duck", "mug")), DetectorProcess()
        self.addCleanup(sim.close)
        self.addCleanup(eyes.close)
        go_to(sim, R.STARTS[1])
        limit = time.monotonic() + 30
        while not eyes.update(sim) and eyes.error is None and time.monotonic() < limit:
            time.sleep(0.01)
        self.assertIsNone(eyes.error)
        self.assertEqual(sorted(d.name for d in eyes.found), ["duck", "mug"])
        sim.seen = eyes.found
        sim.step(Command(action="grab"), 3.0)
        self.assertEqual(sim.picked, "mug")
        self.assertTrue(sim.step(None).holding)
        eyes.clear()
        self.assertEqual(eyes.found, [])


class MissingModelTest(unittest.TestCase):
    def test_message(self):
        for make in (ObjectDetector, DetectorProcess):
            with self.assertRaises(FileNotFoundError):
                make("no_such_model.onnx")


if __name__ == "__main__":
    unittest.main()
