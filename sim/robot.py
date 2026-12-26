"""PyBullet Panda 장면과 명령 실행기. control/follow.py의 Command를 받아 로봇팔을 움직인다.

장면: 바닥, 원점에 고정한 Franka Panda, 집을 물체 1~3개(기본은 4cm 큐브 하나), 초록 목표 구역.
물체 종류는 sim/objects.py에 있다. 이름이 cube인 변수·필드는 지금 다루는 물체를 뜻한다.
여러 개면 집기를 시작할 때 손끝에서 가장 가까운 것을 고르고, 다음 집기까지 바꾸지 않는다.
한 프레임마다 step(cmd, dt)를 부르면
  1. 화면 속도(vx, vy)를 로봇 좌표로 바꿔 목표 위치에 더하고 작업대 경계로 자른다.
  2. 높이와 그리퍼 방향(아래)은 고정하고, 역기구학으로 관절 각도를 구해 모터에 준다.
  3. action이 오면 내려가기 → 손가락 닫기/열기 → 올라가기를 스스로 진행한다(busy).
  4. 물체 높이로 holding을 판정해 돌려준다. 제어기는 이 값을 다음 step에 넘긴다.

좌표: 로봇 뒤에서 작업대를 내려다보는 시점에 맞췄다.
  화면 오른쪽(+vx) → 로봇 -y,  화면 위쪽(+vy) → 로봇 +x(앞)
"""

import math
from dataclasses import dataclass

import pybullet as pb
import pybullet_data

from sim import objects
from sim.vision_pick import nearest

# ── 장면 크기와 위치 (m). 예비 시험 전 시작값이다. ──
CENTER = (0.50, 0.00)        # 작업대 중심 = 시작 위치
HALF = (0.15, 0.20)          # 중심에서 x, y 방향으로 움직일 수 있는 거리
CUBE_HALF = 0.02             # 기본 물체인 큐브 한 변 4cm
CUBE_START = (0.45, 0.12)
# 여러 개를 놓는 자리. 벌린 손가락(y축)이 옆 물체에 닿지 않게 앞뒤(x)로 떨어뜨린다.
STARTS = (CUBE_START, (0.60, 0.12), (0.40, -0.03))
ZONE_CENTER = (0.55, -0.12)
ZONE_HALF = 0.05             # 목표 구역 한 변 10cm (공식 측정 크기)
ZONE_CM = (10, 16)           # --zone으로 고를 수 있는 한 변. 더 크면 작업대 밖이나 물체 시작 자리에 닿는다
Z_TRAVEL = 0.20              # 평면 이동 높이 (grasptarget 기준)
REACH = 0.08                 # 카메라로 찾은 물체 중 손끝에서 이 거리 안의 것만 집을 대상으로 본다
PLACE_GAP = 0.005            # 놓을 때는 집은 높이보다 이만큼 위에서 손가락을 연다
LIFTED = 0.05                # 물체가 처음보다 이만큼 높으면 들고 있다고 본다

# ── 물리 ──
HZ = 240                     # PyBullet 기본 계산 주기
ARM_FORCE = 200.0
FINGER_FORCE = 20.0          # URDF 손가락 힘 한계와 같은 값
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0
FRICTION = 1.5               # 큐브와 손가락 마찰. 미끄러지면 올린다.
DOWN = pb.getQuaternionFromEuler((math.pi, 0.0, 0.0))  # 손끝이 아래, 손가락은 y축으로 열림
HOME = (0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785)         # 역기구학 시작 자세


def action_steps(action, z_grasp):
    """집기·놓기 순서: (단계 이름, 손끝 목표 높이, 손가락 목표, 시간 s). z_grasp는 물체 중심 높이."""
    if action == "grab":
        return (("descend", z_grasp, FINGER_OPEN, 0.8), ("close", z_grasp, FINGER_CLOSED, 0.5),
                ("lift", Z_TRAVEL, FINGER_CLOSED, 0.8))
    z_place = z_grasp + PLACE_GAP
    return (("descend", z_place, FINGER_CLOSED, 0.8), ("open", z_place, FINGER_OPEN, 0.4),
            ("lift", Z_TRAVEL, FINGER_OPEN, 0.8))


def screen_to_robot(vx, vy):
    """화면 속도(오른쪽 +x, 위쪽 +y)를 로봇 바닥 평면 속도로 바꾼다."""
    return vy, -vx


@dataclass
class SimState:
    """시뮬레이터 → 제어기·화면. 제어기는 holding과 busy만 쓴다."""
    tip: tuple            # 손끝(grasptarget) 위치 x, y, z
    cube: tuple           # 물체 중심 x, y, z
    holding: bool
    busy: bool
    phase: str            # "" / "grab:descend" 같은 진행 단계
    in_zone: bool         # 물체 전체(모서리 포함)가 목표 구역 안 바닥에 있다
    gripper_open: bool    # 손가락을 여는 명령 상태
    t: float              # 시뮬레이션 시간(s)
    rest_z: float = CUBE_HALF  # 바닥에 바로 놓였을 때의 중심 높이. 들렸는지 판정하는 기준
    name: str = "cube"    # 지금 다루는 물체 이름
    zone_half: float = ZONE_HALF  # 목표 구역 한 변의 절반
    boxes: tuple = ()     # 화면 지도용. 물체마다 (이름, 위에서 본 x 최소, y 최소, x 최대, y 최대)


class PandaSim:
    def __init__(self, gui=False, obj="cube", zone_half=ZONE_HALF):
        self.zone_half = zone_half
        self.cid = pb.connect(pb.GUI if gui else pb.DIRECT)
        if self.cid < 0:
            raise RuntimeError("PyBullet 연결 실패")
        self._build_scene(gui)
        self.items = []
        # 카메라로 찾은 물체(sim/detector.py의 Detection 목록). None이면 시뮬레이터의 정답 위치를 쓴다.
        self.seen = None
        self.set_objects(obj)

    # ── 장면 ──
    def _build_scene(self, gui):
        c = self.cid
        pb.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=c)
        pb.setGravity(0, 0, -9.81, physicsClientId=c)
        pb.setTimeStep(1.0 / HZ, physicsClientId=c)
        pb.loadURDF("plane.urdf", physicsClientId=c)
        self.robot = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True, physicsClientId=c)
        joints = [pb.getJointInfo(self.robot, i, physicsClientId=c)
                  for i in range(pb.getNumJoints(self.robot, physicsClientId=c))]
        self.arm = [j[0] for j in joints if j[2] == pb.JOINT_REVOLUTE]
        self.fingers = [j[0] for j in joints if j[2] == pb.JOINT_PRISMATIC]
        self.tip_link = next(j[0] for j in joints if j[12] == b"panda_grasptarget")
        self.movable = [j[0] for j in joints if j[2] != pb.JOINT_FIXED]  # IK 결과 순서
        for f in self.fingers:
            pb.changeDynamics(self.robot, f, lateralFriction=FRICTION, physicsClientId=c)
        # 두 손가락은 따로 움직이는 관절이다. 큐브를 쥐면 힘이 서로 상쇄돼 함께 한쪽으로 밀려가므로
        # 기어 제약(비율 -1)으로 항상 대칭으로 움직이게 묶는다. Bullet의 panda 예제와 같은 방법.
        gear = pb.createConstraint(self.robot, self.fingers[0], self.robot, self.fingers[1],
                                   pb.JOINT_GEAR, [1, 0, 0], [0, 0, 0], [0, 0, 0], physicsClientId=c)
        pb.changeConstraint(gear, gearRatio=-1, erp=0.1, maxForce=50, physicsClientId=c)

        # 목표 구역은 충돌 없는 얇은 판(보이기만 한다).
        zone = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[self.zone_half, self.zone_half, 0.001],
                                    rgbaColor=[0.3, 0.85, 0.35, 0.6], physicsClientId=c)
        pb.createMultiBody(0, -1, zone, [*ZONE_CENTER, 0.001], physicsClientId=c)
        if gui:
            # 로봇 뒤 위쪽에서 앞(+x)을 내려다본다. 화면 방향과 키·손 방향이 맞는다.
            pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0, physicsClientId=c)
            pb.resetDebugVisualizerCamera(0.9, -90, -55, [CENTER[0], CENTER[1], 0.0],
                                          physicsClientId=c)
            x0, x1 = CENTER[0] - HALF[0], CENTER[0] + HALF[0]
            y0, y1 = CENTER[1] - HALF[1], CENTER[1] + HALF[1]
            for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                         ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                pb.addUserDebugLine([*a, 0.002], [*b, 0.002], [0.6, 0.6, 0.6], 1.5,
                                    physicsClientId=c)

    def set_objects(self, names):
        """집을 물체(이름 하나 또는 여러 개)를 바꾸고 장면을 초기화한다."""
        names = (names,) if isinstance(names, str) else tuple(names)
        for name in names:
            if name not in objects.OBJECTS:
                raise ValueError(f"없는 물체: {name}. 가능한 이름: {', '.join(objects.NAMES)}")
        if not 1 <= len(names) <= len(STARTS):
            raise ValueError(f"물체는 1~{len(STARTS)}개까지 놓을 수 있습니다")
        for _, body in self.items:
            pb.removeBody(body, physicsClientId=self.cid)
        self.items = [(name, objects.spawn(name, xy, FRICTION, self.cid))
                      for name, xy in zip(names, STARTS)]
        self.reset()

    def _select(self, item):
        self.name, self.cube = item
        self.rest_z = objects.half_height(self.name)

    def _nearest(self):
        def distance(item):
            pos = pb.getBasePositionAndOrientation(item[1], physicsClientId=self.cid)[0]
            return math.dist(pos[:2], self.target[:2])
        return min(self.items, key=distance)

    def reset(self):
        """로봇 자세, 물체, 진행 중인 동작을 처음으로 되돌린다."""
        c = self.cid
        for joint, angle in zip(self.arm, HOME, strict=True):
            pb.resetJointState(self.robot, joint, angle, physicsClientId=c)
        for f in self.fingers:
            pb.resetJointState(self.robot, f, FINGER_OPEN, physicsClientId=c)
        for (name, body), xy in zip(self.items, STARTS):
            pb.resetBasePositionAndOrientation(body, [*xy, objects.half_height(name)], [0, 0, 0, 1],
                                               physicsClientId=c)
            pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=c)
        self._select(self.items[0])
        self.picked, self.z_grasp = None, self.rest_z
        self.target = [CENTER[0], CENTER[1], Z_TRAVEL]
        self.finger = FINGER_OPEN
        self.v = (0.0, 0.0)
        self.steps, self.step_i, self.step_t, self.action = (), 0, 0.0, None
        self.holding = False
        self.t = 0.0
        # 시작 자세를 목표 위치에 바로 맞춘다(모터 없이 몇 번 반복).
        for _ in range(20):
            for joint, angle in zip(self.arm, self._ik(), strict=True):
                pb.resetJointState(self.robot, joint, angle, physicsClientId=c)
        self._drive()

    def close(self):
        if pb.isConnected(self.cid):
            pb.disconnect(self.cid)

    # ── 한 프레임 ──
    def step(self, cmd=None, dt=1 / 30):
        """명령 하나를 적용하고 dt초 동안 시뮬레이션한다. cmd=None이면 마지막 속도를 유지한다."""
        if cmd is not None:
            if cmd.reset:
                self.reset()
                return self.state()
            self.v = (0.0, 0.0) if cmd.stop else screen_to_robot(cmd.vx, cmd.vy)
            if cmd.action and not self.busy:
                self._start(cmd.action)
        for _ in range(max(1, round(dt * HZ))):
            self._substep(1.0 / HZ)
        return self.state()

    @property
    def busy(self):
        return bool(self.steps)

    def _start(self, action):
        self.action = action
        if action == "grab":
            # 판정(들었는지, 구역 안인지)은 항상 시뮬레이터의 실제 물체로 한다.
            self._select(self._nearest())
            self.picked, self.z_grasp = self.name, self.rest_z
            if self.seen is not None:
                # 로봇이 내려갈 높이는 카메라가 알아본 이름으로 정한다. 못 찾으면 큐브 높이로 내려간다.
                target = nearest(self.seen, self.target, REACH)
                self.picked = target.name if target else None
                self.z_grasp = objects.half_height(target.name) if target else CUBE_HALF
        self.steps = action_steps(action, self.z_grasp)
        self.step_i, self.step_t = 0, 0.0
        self.z_from = self.target[2]
        self.v = (0.0, 0.0)

    def _substep(self, h):
        if self.steps:
            name, z_to, finger, duration = self.steps[self.step_i]
            self.step_t += h
            a = min(1.0, self.step_t / duration)
            self.target[2] = self.z_from + (z_to - self.z_from) * a   # 높이를 천천히 바꾼다
            self.finger = finger
            if a >= 1.0:
                self.step_i, self.step_t, self.z_from = self.step_i + 1, 0.0, z_to
                if self.step_i == len(self.steps):
                    self.steps, self.action = (), None
        else:
            # 평면 이동: 속도 적분 후 작업대 경계로 자른다.
            for k in (0, 1):
                lo, hi = CENTER[k] - HALF[k], CENTER[k] + HALF[k]
                self.target[k] = min(hi, max(lo, self.target[k] + self.v[k] * h))
        self._drive()
        pb.stepSimulation(physicsClientId=self.cid)
        self.t += h
        if not self.steps:
            # 동작이 끝난 뒤에만 판정한다. 물체를 놓치면 holding이 False가 된다.
            self.holding = self._cube()[2] >= self.rest_z + LIFTED

    def _ik(self):
        angles = pb.calculateInverseKinematics(
            self.robot, self.tip_link, self.target, DOWN,
            maxNumIterations=100, residualThreshold=1e-5, physicsClientId=self.cid)
        return angles[:len(self.arm)]

    def _drive(self):
        c = self.cid
        pb.setJointMotorControlArray(self.robot, self.arm, pb.POSITION_CONTROL,
                                     targetPositions=self._ik(), forces=[ARM_FORCE] * len(self.arm),
                                     physicsClientId=c)
        pb.setJointMotorControlArray(self.robot, self.fingers, pb.POSITION_CONTROL,
                                     targetPositions=[self.finger] * len(self.fingers),
                                     forces=[FINGER_FORCE] * len(self.fingers), physicsClientId=c)

    # ── 가상 카메라용 장면 복사 ──
    def scene(self):
        """다른 프로세스가 똑같은 사진을 그리는 데 필요한 값."""
        c = self.cid
        return {"names": tuple(name for name, _ in self.items),
                "joints": [pb.getJointState(self.robot, j, physicsClientId=c)[0] for j in self.movable],
                "poses": [pb.getBasePositionAndOrientation(body, physicsClientId=c)
                          for _, body in self.items]}

    def apply_scene(self, scene):
        c = self.cid
        for joint, angle in zip(self.movable, scene["joints"], strict=True):
            pb.resetJointState(self.robot, joint, angle, physicsClientId=c)
        for (_, body), (pos, quat) in zip(self.items, scene["poses"], strict=True):
            pb.resetBasePositionAndOrientation(body, pos, quat, physicsClientId=c)

    # ── 상태 ──
    def _bounds(self, item):
        pos, quat = pb.getBasePositionAndOrientation(item[1], physicsClientId=self.cid)
        return objects.bounds(item[0], pos, quat)

    def _in_zone(self, lo, hi):
        """물체 전체가 구역 안 바닥에 있는지. 돌아가거나 넘어진 자세에서 실제로 차지하는 범위로 본다."""
        return bool(lo[2] < 0.01 and all(lo[k] >= ZONE_CENTER[k] - self.zone_half and
                                         hi[k] <= ZONE_CENTER[k] + self.zone_half for k in (0, 1)))

    def _cube(self):
        return pb.getBasePositionAndOrientation(self.cube, physicsClientId=self.cid)[0]

    def state(self):
        tip = pb.getLinkState(self.robot, self.tip_link, computeForwardKinematics=True,
                              physicsClientId=self.cid)[4]
        cube = self._cube()
        phase = f"{self.action}:{self.steps[self.step_i][0]}" if self.steps else ""
        bounds = {item: self._bounds(item) for item in self.items}
        boxes = tuple((name, *map(float, lo[:2]), *map(float, hi[:2]))
                      for (name, _), (lo, hi) in bounds.items())
        return SimState(tuple(tip), tuple(cube), self.holding, self.busy, phase,
                        self._in_zone(*bounds[self.name, self.cube]), self.finger == FINGER_OPEN, self.t,
                        self.rest_z, self.name, self.zone_half, boxes)


def zone_cm(text):
    """--zone 값(한 변 cm)을 확인한다."""
    value = float(text)
    if not ZONE_CM[0] <= value <= ZONE_CM[1]:
        raise ValueError(f"구역은 {ZONE_CM[0]}~{ZONE_CM[1]}cm")
    return value


class DeliveryCounter:
    """들고 있던 물체를 놓은 뒤 목표 구역 안 바닥에 있으면 운반 1회로 센다."""

    def __init__(self):
        self.count = 0
        self._was_holding = False

    def update(self, st):
        """SimState를 매 프레임 넣는다. 이번 프레임에 운반이 끝났으면 True."""
        if st.busy:
            return False
        done = self._was_holding and not st.holding and st.in_zone
        self.count += done
        self._was_holding = st.holding
        return done

    def reset(self):
        self.count, self._was_holding = 0, False
