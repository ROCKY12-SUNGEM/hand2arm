"""PyBullet Panda 장면과 명령 실행기. control/follow.py의 Command를 받아 로봇팔을 움직인다.

장면: 테이블 위 Panda와 물체 7종·바구니 3개 또는 물체 1~3개·초록 목표 구역.
물체 종류는 sim/objects.py에 있다. 이름이 cube인 변수·필드는 지금 다루는 물체를 뜻한다.
여러 개면 집기를 시작할 때 손끝에서 가장 가까운 것을 고르고, 다음 집기까지 바꾸지 않는다.
한 프레임마다 step(cmd, dt)를 부르면
  1. 화면 속도(vx, vy)를 로봇 좌표로 바꿔 목표 위치에 더하고 작업대 경계로 자른다.
  2. 높이와 그리퍼 방향(아래)은 고정하고, 역기구학으로 관절 각도를 구해 모터에 준다.
  3. action이 오면 내려가기 → 손가락 닫기/열기 → 올라가기를 스스로 진행한다(busy).
  4. 물체 높이로 holding을 판정해 돌려준다. 제어기는 이 값을 다음 step에 넘긴다.
manual=True(--lift manual)면 3번 대신 action은 손가락만 여닫고, 높이는 Command.vz로 바꾼다.
  - 물체 위에 맞춘 상태에서만 LOW_Z 아래로 내려가고, 물체를 잡을 높이에서 멈춘다.
  - LOW_Z 아래에서는 평면 이동을 막는다. 든 물체는 바닥 가까이 내려야 놓는다.

좌표: 로봇 뒤에서 작업대를 내려다보는 시점에 맞췄다.
  화면 오른쪽(+vx) → 로봇 -y,  화면 위쪽(+vy) → 로봇 +x(앞)
"""

import math
from dataclasses import dataclass

import pybullet as pb
import pybullet_data

from sim import objects
from sim.vision_pick import Selection, select

# ── 장면 크기와 위치 (m). 예비 시험 전 시작값이다. ──
TABLE_HEIGHT = 0.625         # table.urdf 상판 중심 0.60 + 두께 0.05의 절반
TABLE_X = 0.30
DEFAULT_OBJECTS = objects.NAMES
CENTER = (0.50, 0.00)        # 작업대 중심 = 시작 위치
HALF = (0.15, 0.20)          # 중심에서 x, y 방향으로 움직일 수 있는 거리
CUBE_HALF = 0.02             # 기본 물체인 큐브 한 변 4cm
CUBE_START = (0.45, 0.12)
# 여러 개를 놓는 자리. 벌린 손가락(y축)이 옆 물체에 닿지 않게 앞뒤(x)로 떨어뜨린다.
STARTS = (CUBE_START, (0.60, 0.12), (0.40, -0.03))
# 조작 시점 왼쪽 두 열. 손가락이 벌어지는 y 방향으로 13cm 이상 간격을 둔다.
SORT_STARTS = ((0.37, 0.18), (0.455, 0.18), (0.54, 0.18), (0.625, 0.18),
               (0.39, 0.045), (0.485, 0.045), (0.585, 0.045))
BASKET_HALF = 0.065
BASKETS = (((0.355, -0.117), (0.12, 0.58, 0.90)),
           ((0.500, -0.117), (0.12, 0.76, 0.52)),
           ((0.645, -0.117), (0.58, 0.33, 0.84)))
ZONE_CENTER = (0.55, -0.12)
ZONE_HALF = 0.05             # 목표 구역 한 변 10cm (공식 측정 크기)
ZONE_CM = (10, 16)           # --zone으로 고를 수 있는 한 변. 더 크면 작업대 밖이나 물체 시작 자리에 닿는다
Z_TRAVEL = 0.20              # 평면 이동 높이 (grasptarget 기준)
REACH = 0.08                 # 카메라로 찾은 물체 중 손끝에서 이 거리 안의 것만 집을 대상으로 본다
PLACE_GAP = 0.005            # 놓을 때는 집은 높이보다 이만큼 위에서 손가락을 연다
LOW_Z = 0.15                 # manual: 이 아래에서는 평면 이동을 막는다. 든 캔도 다른 물체 위를 지나는 높이
ALIGN = 0.02                 # manual: 카메라 없이 쓸 때 물체 중심과의 거리가 이 안이면 내려갈 수 있다
RELEASE_GAP = 0.03           # manual: 놓을 높이보다 이만큼 넘게 떠 있으면 열지 않는다
GRIP_TIME = 1.2              # manual: 그리퍼를 끝까지 여닫는 시간(s). 늘리면 더 천천히 움직인다
GRIPPED = 0.004              # manual: 닫은 손가락이 이만큼 벌어져 있으면 사이에 물체가 있다
# failsafe. 정상 운반(7종, auto·manual)에서는 대상 말고 아무것도 건드리지 않았고 손끝 오차는 최대 13mm였다.
HIT_FORCE, HIT_TIME = 2.0, 0.05     # 대상이 아닌 것에 이 힘(N) 넘게 이 시간(s) 동안 닿으면 충돌
STUCK_ERROR, STUCK_TIME = 0.03, 0.25  # 손끝이 목표에서 이만큼(m) 벗어난 채 이 시간(s)이 지나면 막힌 것
LIFTED = 0.05                # 물체가 처음보다 이만큼 높으면 들고 있다고 본다

# ── 물리 ──
HZ = 240                     # PyBullet 기본 계산 주기
ARM_FORCE = 200.0
FINGER_FORCE = 20.0          # URDF 손가락 힘 한계와 같은 값
FINGER_OPEN, FINGER_CLOSED = 0.04, 0.0
FRICTION = 1.5               # 큐브와 손가락 마찰. 미끄러지면 올린다.
DOWN = pb.getQuaternionFromEuler((math.pi, 0.0, 0.0))  # 손끝이 아래, 손가락은 y축으로 열림
HOME = (0.0, -0.3, 0.0, -2.2, 0.0, 1.9, 0.785)         # 역기구학 시작 자세

# 거리, 좌우 회전, 상하 회전, 주시점. 물체 인식용 카메라와 독립적이다.
VIEWS = {
    "1": (1.95, -40, -34, (TABLE_X, 0, -0.095)),   # 전체
    "2": (0.64, -90, -128, (*CENTER, 0.0)),         # 조작 방향에 맞춘 확대
    "3": (0.78, -12, -22, (*CENTER, 0.095)),       # 손가락과 물체 높이 확인
}
VIEW_KEYS = {ord(k): k for k in (*VIEWS, "v")}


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
    fault: str = ""       # 충돌·막힘으로 스스로 멈춘 이유. recover나 reset 전까지 남는다
    notice: str = ""      # manual: 요청을 막은 이유. 화면 표시용


def valid_layout(names):
    return 1 <= len(names) <= len(STARTS) or sorted(names) == sorted(DEFAULT_OBJECTS)


def layout_options(parser, options):
    """기존 --zone 단독 명령은 초록 구역 연습으로 유지한다."""
    if options.object is None:
        options.object = DEFAULT_OBJECTS if options.zone is None else ("duck", "can", "cube")
    if not valid_layout(options.object):
        parser.error("물체 1~3개 또는 7종 전체를 선택하세요")
    if len(options.object) == len(SORT_STARTS) and options.zone is not None:
        parser.error("--zone은 물체 1~3개를 놓는 초록 구역에서만 사용합니다")
    if options.zone is None:
        options.zone = ZONE_HALF * 200


def _basket(cid, xy, color):
    """바닥과 네 벽을 하나의 고정 물체로 묶는다. 안쪽 13cm, 벽 높이 3cm."""
    h, t = BASKET_HALF, 0.0025
    parts = [((h, h, 0.0005), (0, 0, 0.0005))]
    for sign in (-1, 1):
        parts.extend([((t, h + 2*t, 0.015), (sign*(h+t), 0, 0.015)),
                      ((h, t, 0.015), (0, sign*(h+t), 0.015))])
    # PyBullet의 배열 API에는 최상위 컨테이너를 반드시 list로 전달한다.
    sizes, offsets = map(list, zip(*parts))
    shapes = [pb.GEOM_BOX] * len(parts)
    collision = pb.createCollisionShapeArray(shapes, halfExtents=sizes,
                                            collisionFramePositions=offsets, physicsClientId=cid)
    light = tuple(0.55 + 0.45*v for v in color)
    visual = pb.createVisualShapeArray(shapes, halfExtents=sizes, visualFramePositions=offsets,
                                       rgbaColors=[(*light, 1)] + [(*color, 1)] * 4, physicsClientId=cid)
    return pb.createMultiBody(0, collision, visual, [*xy, 0], physicsClientId=cid)


class PandaSim:
    def __init__(self, gui=False, obj="cube", zone_half=ZONE_HALF, manual=False):
        self.gui = gui
        self.manual = manual
        self.guide_ids = []
        self.single_zone_half = zone_half
        self.goals = []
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
        # 상판을 z=0에 맞춰 IK, 카메라 역투영, 운반 판정이 모두 같은 높이 기준을 쓴다.
        self.floor = pb.loadURDF("plane.urdf", [0, 0, -TABLE_HEIGHT], physicsClientId=c)
        self.table = pb.loadURDF("table/table.urdf", [TABLE_X, 0, -TABLE_HEIGHT],
                                 useFixedBase=True, physicsClientId=c)
        # 두께 2cm인 젠가를 비껴 집을 때 접촉 오차를 줄인다.
        pb.changeDynamics(self.table, -1, collisionMargin=0.0001, physicsClientId=c)
        pb.changeVisualShape(self.floor, -1, rgbaColor=[0.48, 0.53, 0.60, 1], physicsClientId=c)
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

        if gui:
            pb.configureDebugVisualizer(pb.COV_ENABLE_GUI, 0, physicsClientId=c)
            # C 같은 키가 PyBullet 자체 단축키와 겹치지 않게 한다.
            pb.configureDebugVisualizer(pb.COV_ENABLE_KEYBOARD_SHORTCUTS, 0, physicsClientId=c)
            self.view_key("1")
            x0, x1 = CENTER[0] - HALF[0], CENTER[0] + HALF[0]
            y0, y1 = CENTER[1] - HALF[1], CENTER[1] + HALF[1]
            for a, b in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
                         ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
                pb.addUserDebugLine([*a, 0.002], [*b, 0.002], [0.6, 0.6, 0.6], 1.5,
                                    physicsClientId=c)

    def view_key(self, key):
        """숫자는 마우스로 돌린 시점도 복원한다. 옆에서 V를 누르면 조작 시점으로 돌아간다."""
        if key == "v":
            key = "1" if self.view == "2" else "2"
        self.view = key
        pb.resetDebugVisualizerCamera(*VIEWS[key], physicsClientId=self.cid)

    def _guide(self, st):
        """현재 손끝 바로 아래의 표면에 십자를 표시한다. 물리·YOLO에는 들어가지 않는다."""
        if st.busy or st.tip[2] < 0.11:  # 낮으면 아래로 쏘는 광선이 손가락에 막힌다
            for line in self.guide_ids:
                pb.removeUserDebugItem(line, physicsClientId=self.cid)
            self.guide_ids.clear()
            return
        x, y, tip_z = st.tip
        # 이동 중인 물체 아래, 상판 위 물체보다 높은 곳에서 쏴서 손에 든 물체를 제외한다.
        hit = pb.rayTest((x, y, 0.10), (x, y, -0.005), physicsClientId=self.cid)[0]
        z = hit[3][2] + 0.003
        color = (1, 0.32, 0.05) if st.holding else (0, 0.95, 1)
        r = 0.016
        segments = (((x-r, y, z), (x+r, y, z)), ((x, y-r, z), (x, y+r, z)),
                    ((x, y, z), (x, y, tip_z)))
        for i, (a, b) in enumerate(segments):
            if i == len(self.guide_ids):
                self.guide_ids.append(-1)
            self.guide_ids[i] = pb.addUserDebugLine(
                a, b, color, 3 if i < 2 else 1, replaceItemUniqueId=self.guide_ids[i],
                physicsClientId=self.cid)

    def set_objects(self, names):
        """집을 물체(이름 하나 또는 여러 개)를 바꾸고 장면을 초기화한다."""
        names = (names,) if isinstance(names, str) else tuple(names)
        for name in names:
            if name not in objects.OBJECTS:
                raise ValueError(f"없는 물체: {name}. 가능한 이름: {', '.join(objects.NAMES)}")
        if not valid_layout(names):
            raise ValueError("물체 1~3개 또는 7종 전체를 선택하세요")
        sorting = len(names) == len(SORT_STARTS)
        self.starts = SORT_STARTS if sorting else STARTS
        self.zone_half = BASKET_HALF if sorting else self.single_zone_half
        self.centers = tuple(xy for xy, _ in BASKETS) if sorting else (ZONE_CENTER,)
        if len(self.goals) != len(self.centers):
            for body in self.goals:
                pb.removeBody(body, physicsClientId=self.cid)
            if sorting:
                self.goals = [_basket(self.cid, xy, color) for xy, color in BASKETS]
            else:
                zone = pb.createVisualShape(pb.GEOM_BOX, halfExtents=[self.zone_half, self.zone_half, 0.001],
                                            rgbaColor=[0.3, 0.85, 0.35, 0.6], physicsClientId=self.cid)
                self.goals = [pb.createMultiBody(0, -1, zone, [*ZONE_CENTER, 0.001], physicsClientId=self.cid)]
        for _, body in self.items:
            pb.removeBody(body, physicsClientId=self.cid)
        self.items = [(name, objects.spawn(name, xy, FRICTION, self.cid))
                      for name, xy in zip(names, self.starts)]
        self.reset()

    def _select(self, item):
        self.name, self.cube = item
        self.rest_z = objects.half_height(self.name)

    def _nearest(self, xy):
        def distance(item):
            pos = pb.getBasePositionAndOrientation(item[1], physicsClientId=self.cid)[0]
            return math.dist(pos[:2], xy[:2])
        return min(self.items, key=distance)

    def reset(self):
        """로봇 자세, 물체, 진행 중인 동작을 처음으로 되돌린다."""
        c = self.cid
        for joint, angle in zip(self.arm, HOME, strict=True):
            pb.resetJointState(self.robot, joint, angle, physicsClientId=c)
        for f in self.fingers:
            pb.resetJointState(self.robot, f, FINGER_OPEN, physicsClientId=c)
        for (name, body), xy in zip(self.items, self.starts):
            pb.resetBasePositionAndOrientation(body, [*xy, objects.half_height(name)], [0, 0, 0, 1],
                                               physicsClientId=c)
            pb.resetBaseVelocity(body, [0, 0, 0], [0, 0, 0], physicsClientId=c)
        self._select(self.items[0])
        self.lock = None
        if self.seen is not None:
            self.seen = []
        self.picked, self.z_grasp = None, self.rest_z
        self.target = [CENTER[0], CENTER[1], Z_TRAVEL]
        self.finger = FINGER_OPEN
        self.fault, self.hit_t, self.stuck_t = "", 0.0, 0.0
        self.v, self.vz = (0.0, 0.0), 0.0
        self.aim, self.z_close, self.notice = None, Z_TRAVEL, ""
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
            if self.fault:
                cmd = type(cmd)()  # 잠긴 동안에는 어떤 요청도 듣지 않는다
            self.v = (0.0, 0.0) if cmd.stop else screen_to_robot(cmd.vx, cmd.vy)
            self.vz = 0.0 if cmd.stop else cmd.vz
            if self.manual:
                self._guard()
            if cmd.action and not self.busy:
                (self._start_manual if self.manual else self._start)(cmd.action)
        for _ in range(max(1, round(dt * HZ))):
            self._substep(1.0 / HZ)
        return self.state()

    @property
    def busy(self):
        return bool(self.steps)

    def selection(self):
        if self.seen is None or self.busy or self.holding or (self.manual and self.finger != FINGER_OPEN):
            return Selection()
        return select(self.seen, self.target, REACH, self.lock)

    # ── failsafe ──
    def _watch(self, h):
        """대상이 아닌 것에 닿거나 목표에서 계속 밀리면 그 자리에 멈춘다. 그리퍼는 그대로 둔다."""
        c = self.cid
        tip = pb.getLinkState(self.robot, self.tip_link, computeForwardKinematics=True, physicsClientId=c)[4]
        self.stuck_t = self.stuck_t + h if math.dist(tip, self.target) > STUCK_ERROR else 0.0
        hit = ""
        if self.action != "recover":  # 빠져나오는 중에는 이미 닿아 있을 수 있다
            allowed = {self.robot, self.cube, self.aim[1] if self.aim else self.cube}
            force = {}
            for p in pb.getContactPoints(bodyA=self.robot, physicsClientId=c):
                if p[2] not in allowed:
                    force[p[2]] = force.get(p[2], 0.0) + p[9]
            body = max(force, key=force.get, default=None)
            if body is not None and force[body] > HIT_FORCE:
                hit = next((n for n, b in self.items if b == body), "basket" if body in self.goals else "table")
        self.hit_t = self.hit_t + h if hit else 0.0
        if self.hit_t >= HIT_TIME:
            self._freeze(f"HIT {hit.upper()}", tip)
        elif self.stuck_t >= STUCK_TIME:
            self._freeze("STUCK", tip)

    def _freeze(self, reason, tip):
        self.fault = reason
        self.target = list(tip)  # 더 밀지 않도록 지금 위치를 목표로 삼는다
        self.v, self.vz, self.aim = (0.0, 0.0), 0.0, None
        self.steps, self.action = (), None
        self.hit_t = self.stuck_t = 0.0

    def _rise(self):
        """그리퍼는 그대로 둔 채 이동 높이로 올라간다."""
        self.steps, self.action = (("lift", Z_TRAVEL, self.finger, 0.8),), "recover"
        self.step_i, self.step_t, self.z_from, self.finger_from = 0, 0.0, self.target[2], self.finger
        self.v, self.vz, self.aim = (0.0, 0.0), 0.0, None

    def recover(self):
        """잠금을 풀고 위로 빠져나온다."""
        if self.fault:
            self.fault = ""
            self._rise()

    def cancel(self):
        """자동으로 내려가는 중이면 취소하고 올라간다. 이미 집거나 놓는 중이면 끝까지 둔다. 취소했으면 True."""
        if self.action not in ("grab", "release") or self.steps[self.step_i][0] != "descend":
            return False
        self._rise()
        return True

    # ── --lift manual ──
    def _find_aim(self):
        """지금 바로 아래에 맞춘 물체의 (이름, body). 맞지 않았으면 None."""
        if self.seen is None:
            item = self._nearest(self.target)
            pos = pb.getBasePositionAndOrientation(item[1], physicsClientId=self.cid)[0]
            return item if math.dist(pos[:2], self.target[:2]) <= ALIGN else None
        choice = self.selection()
        # 높이는 YOLO가 찾은 종류로 정한다. 실제 body는 자동 방식처럼 운반 판정에만 쓴다.
        return (choice.item.name, self._nearest(choice.item.xy)[1]) if choice.ready else None

    def _floor(self):
        """지금 내려갈 수 있는 가장 낮은 높이."""
        if self.finger != FINGER_OPEN:
            # 바닥에 있던 물체를 z_close에서 잡았으니, 그 높이로 돌아가면 물체가 바닥에 닿는다.
            return self.z_close + PLACE_GAP if self.holding else self.target[2]
        return objects.half_height(self.aim[0]) if self.aim else LOW_Z

    def _guard(self):
        """이번 프레임의 이동 요청을 검사한다. 막은 것이 있으면 notice에 이유를 남긴다."""
        self.notice = ""
        if self.v != (0.0, 0.0):
            if self.target[2] < LOW_Z - 1e-6:
                self.v, self.notice = (0.0, 0.0), "RAISE TO MOVE"
            else:
                self.aim = None  # 옆으로 움직이면 다시 맞춰야 한다
        if self.vz < 0:
            # 내려가면 손에 가려 카메라가 물체를 놓친다. 내려가기 시작할 때 정하고 그대로 쓴다.
            if self.aim is None and self.finger == FINGER_OPEN and self.target[2] >= LOW_Z - 1e-6:
                self.aim = self._find_aim()
            if self.target[2] <= self._floor() + 1e-6:
                self.vz = 0.0
                if self.finger != FINGER_OPEN:
                    self.notice = "LOWEST" if self.holding else "OPEN GRIPPER FIRST"
                else:
                    self.notice = "LOWEST" if self.aim else "ALIGN FIRST"

    def _start_manual(self, action):
        """손가락만 움직인다. 높이는 그대로다."""
        z = self.target[2]
        if action == "grab":
            self._select(self.aim and next(i for i in self.items if i[1] == self.aim[1])
                         or self._nearest(self.target))
            self.picked = self.aim[0] if self.aim else None
            self.z_close, self.lock = z, None
            self.steps = (("close", z, FINGER_CLOSED, GRIP_TIME),)
        else:
            if self.holding and z > self._floor() + RELEASE_GAP:
                self.notice = "LOWER FIRST"
                return
            self.steps = (("open", z, FINGER_OPEN, GRIP_TIME),)
        self.action, self.step_i, self.step_t, self.z_from = action, 0, 0.0, z
        self.finger_from = self.finger
        self.v, self.vz, self.aim = (0.0, 0.0), 0.0, None

    def _gripping(self):
        """손가락 사이에 물체가 있는지. 바닥 가까이에서도 '들고 있음'을 알아야 한다."""
        if self.finger == FINGER_OPEN:
            return False
        c = self.cid
        gap = sum(pb.getJointState(self.robot, f, physicsClientId=c)[0] for f in self.fingers)
        tip = pb.getLinkState(self.robot, self.tip_link, computeForwardKinematics=True, physicsClientId=c)[4]
        return gap > GRIPPED and math.dist(tip, self._cube()) < 0.04

    def _start(self, action):
        if action == "grab":
            if self.seen is None:
                self._select(self._nearest(self.target))
                self.picked, self.z_grasp = self.name, self.rest_z
            else:
                choice = self.selection()
                if not choice.ready:
                    self.picked = None
                    self.v = (0.0, 0.0)
                    return
                # YOLO가 결정한 대상·높이를 고정한다. 실제 body는 운반 판정에만 사용한다.
                self.picked = choice.item.name
                self.z_grasp = objects.half_height(self.picked)
                self._select(self._nearest(choice.item.xy))
                self.lock = None
        self.action = action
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
            # manual은 목표를 서서히 바꾼다. auto는 측정 기록과 같은 조건을 지키려고 한 번에 바꾼다.
            self.finger = (finger if a >= 1.0 or not self.manual
                           else self.finger_from + (finger - self.finger_from) * a)
            if a >= 1.0:
                self.step_i, self.step_t, self.z_from = self.step_i + 1, 0.0, z_to
                if self.step_i == len(self.steps):
                    self.steps, self.action = (), None
        else:
            # 평면 이동: 속도 적분 후 작업대 경계로 자른다.
            for k in (0, 1):
                lo, hi = CENTER[k] - HALF[k], CENTER[k] + HALF[k]
                self.target[k] = min(hi, max(lo, self.target[k] + self.v[k] * h))
            if self.vz > 0:
                self.target[2] = min(Z_TRAVEL, self.target[2] + self.vz * h)
            elif self.vz < 0:
                self.target[2] = max(min(self._floor(), self.target[2]), self.target[2] + self.vz * h)
        self._drive()
        pb.stepSimulation(physicsClientId=self.cid)
        self.t += h
        if not self.fault:
            self._watch(h)
        if not self.steps:
            # 동작이 끝난 뒤에만 판정한다. 물체를 놓치면 holding이 False가 된다.
            self.holding = self._gripping() if self.manual else self._cube()[2] >= self.rest_z + LIFTED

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
        return abs(float(lo[2])) < 0.01 and any(
            all(lo[k] >= center[k] - self.zone_half and hi[k] <= center[k] + self.zone_half
                for k in (0, 1)) for center in self.centers)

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
        st = SimState(tuple(tip), tuple(cube), self.holding, self.busy, phase,
                        self._in_zone(*bounds[self.name, self.cube]), self.finger == FINGER_OPEN, self.t,
                        self.rest_z, self.name, self.zone_half, boxes, self.fault, self.notice)
        if self.gui:
            self._guide(st)
        return st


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
