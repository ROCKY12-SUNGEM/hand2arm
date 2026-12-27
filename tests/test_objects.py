"""집을 물체 테스트. 모든 물체를 DIRECT 시뮬레이터에서 실제로 옮겨 본다.

    .\\.venv\\Scripts\\python.exe tests\\test_objects.py -v
"""

import contextlib
import csv
import io
import itertools
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pybullet as pb  # noqa: E402

from control.follow import Command  # noqa: E402
from sim import objects  # noqa: E402
from sim import robot as R  # noqa: E402
from sim.robot import PandaSim  # noqa: E402
from sim.tasks import FIELDS, DeliveryJudge, TrialSession, read_rows  # noqa: E402
from test_sim import go_to  # noqa: E402


class ObjectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim = PandaSim()

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_size_fits_gripper_and_zone(self):
        for name in objects.NAMES:
            with self.subTest(name):
                lo, hi = objects.bounds(name)
                self.assertLessEqual(hi[1] - lo[1], 0.06)
                self.assertLess(max(hi - lo), 2 * R.ZONE_HALF)

    def test_table_scene(self):
        sim = self.sim
        sim.set_objects(R.DEFAULT_OBJECTS)
        sim.step(None, 1.0)
        # 상판과 바닥을 구분하고, 세 물체가 서로 기대지 않고 상판에 놓이는지 확인한다.
        self.assertEqual(len(sim.items), 7)
        self.assertEqual(len(sim.goals), 3)
        for (_, body), xy in zip(sim.items, R.SORT_STARTS, strict=True):
            contacts = pb.getContactPoints(bodyA=body, physicsClientId=sim.cid)
            self.assertEqual({p[2] for p in contacts}, {sim.table})
            self.assertAlmostEqual(contacts[0][6][2], 0, delta=0.001)
            pos = pb.getBasePositionAndOrientation(body, physicsClientId=sim.cid)[0]
            self.assertLess(math.dist(pos[:2], xy), 0.002)
        self.assertFalse(sim._in_zone((*R.ZONE_CENTER, -R.TABLE_HEIGHT),
                                     (*R.ZONE_CENTER, -R.TABLE_HEIGHT + 0.04)))

    def test_table_delivery(self):
        for i, (xy, name) in enumerate(zip(R.SORT_STARTS, R.DEFAULT_OBJECTS, strict=True)):
            with self.subTest(name=name):
                self.sim.set_objects(R.DEFAULT_OBJECTS)
                go_to(self.sim, xy)
                st = self.sim.step(Command(action="grab"), 3.0)
                self.assertTrue(st.holding)
                self.assertEqual(st.name, name)
                goal = i % 3
                go_to(self.sim, self.sim.centers[goal])
                st = self.sim.step(Command(action="release"), 3.0)
                self.assertTrue(st.in_zone and not st.holding)
                self.assertTrue(pb.getContactPoints(self.sim.cube, self.sim.goals[goal],
                                                    physicsClientId=self.sim.cid))

    def test_rests_still(self):
        for name in objects.NAMES:
            with self.subTest(name):
                self.sim.set_objects(name)
                st = self.sim.step(None, 1.0)
                for got, want in zip(st.cube, (*R.CUBE_START, st.rest_z), strict=True):
                    self.assertAlmostEqual(got, want, delta=0.002)

    def test_deliver_every_object(self):
        """가운데와 대각선으로 1cm씩 빗나간 곳을 집어도 판정기가 운반 성공으로 본다."""
        for name, off in itertools.product(objects.NAMES, (0.0, 0.01, -0.01)):
            with self.subTest(name, off=off):
                self.sim.set_objects(name)
                go_to(self.sim, (R.CUBE_START[0] + off, R.CUBE_START[1] + off))
                judge = DeliveryJudge(self.sim.t)

                def run(cmd, seconds):
                    for i in range(round(seconds * 30)):
                        st = self.sim.step(cmd if i == 0 else Command())
                        result = judge.update(st, self.sim.t)
                        if result:
                            return result
                    return None

                run(Command(action="grab"), 3.5)
                self.assertTrue(self.sim.holding)
                go_to(self.sim, R.ZONE_CENTER)
                result = run(Command(action="release"), 5)
                self.assertTrue(result and result.success)

    def test_switch_while_holding(self):
        self.sim.set_objects("cube")
        count = pb.getNumBodies(physicsClientId=self.sim.cid)
        go_to(self.sim, R.CUBE_START)
        self.sim.step(Command(action="grab"), 3.0)
        self.assertTrue(self.sim.step(None).holding)
        self.sim.set_objects("duck")
        st = self.sim.state()
        self.assertFalse(st.holding or st.busy)
        self.assertEqual(st.name, "duck")
        self.assertEqual(pb.getNumBodies(physicsClientId=self.sim.cid), count)  # 이전 물체가 남지 않는다

    def test_two_objects(self):
        """오리와 머그 중 가까운 것만 집고, 다른 하나는 건드리지 않는다. 놓은 뒤 나머지도 집는다."""
        for first, second in ((0, 1), (1, 0)):
            with self.subTest(first=first):
                self.sim.set_objects(("duck", "mug"))
                for k, other in ((first, second), (second, None)):
                    name, _ = self.sim.items[k]
                    go_to(self.sim, R.STARTS[k])
                    before = self.sim.state().boxes
                    self.sim.step(Command(action="grab"), 3.0)
                    st = self.sim.step(None)
                    self.assertTrue(st.holding)
                    self.assertEqual(st.name, name)
                    if other is not None:
                        for a, b in zip(before[other][1:], st.boxes[other][1:], strict=True):
                            self.assertAlmostEqual(a, b, delta=0.002)
                        go_to(self.sim, R.ZONE_CENTER)
                        self.sim.step(Command(action="release"), 3.0)
                        st = self.sim.step(None)
                        self.assertTrue(st.in_zone and not st.holding)
        for bad in ((), ("cube",) * 4):
            with self.assertRaises(ValueError):
                self.sim.set_objects(bad)

    def test_names(self):
        name, seen = objects.NAMES[0], []
        for _ in objects.NAMES:
            seen.append(name)
            name = objects.next_name(name)
        self.assertEqual((tuple(seen), name), (objects.NAMES, objects.NAMES[0]))
        with self.assertRaises(ValueError):
            self.sim.set_objects("banana")

    def test_zone_uses_real_shape(self):
        """공은 돌아가도 차지하는 범위가 같고, 넘어진 캔은 더 넓다."""
        turned = pb.getQuaternionFromEuler((math.pi / 4, 0, math.pi / 4))
        self.assertAlmostEqual(objects.bounds("ball", quat=turned)[1][0], 0.025, places=6)
        lying = pb.getQuaternionFromEuler((0, math.pi / 2, 0))
        self.assertAlmostEqual(objects.bounds("can", quat=lying)[1][0], 0.035, places=6)


class LogTest(unittest.TestCase):
    def test_old_log_is_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trials.csv"
            old = dict.fromkeys(FIELDS[:-1], "1") | {
                "player": "P1", "hand": "left", "mode": "hand", "classifier": "hagrid", "zone_cm": "10"}
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, FIELDS[:-1])
                writer.writeheader()
                writer.writerow(old)
            for obj in ("cube", "duck"):
                session = TrialSession("P1", "left", classifier="hagrid", path=path, obj=obj)
                session.begin(0.0)
                with contextlib.redirect_stdout(io.StringIO()):
                    session.abort(1.0, "reset")
            rows = read_rows(path)
            self.assertEqual(rows[0], old | {"object": "cube"})             # 기존 값은 그대로다
            self.assertEqual([(r["object"], r["trial"]) for r in rows],
                             [("cube", "1"), ("cube", "2"), ("duck", "1")])  # 회차는 물체별로 센다


if __name__ == "__main__":
    unittest.main()
