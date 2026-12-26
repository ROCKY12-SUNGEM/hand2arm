"""집을 물체 목록. sim/robot.py가 이름으로 골라 장면에 놓는다.

모든 물체를 같은 방식으로 다루기 위해 원점을 물체의 중심에 맞추고, 놓인 방향을 다음처럼 통일한다.
  z = 위,  y = 그리퍼가 쥐는 폭(손가락이 y축으로 열리며 최대 8cm),  x = 나머지 한 방향
새 물체는 OBJECTS에 한 줄 추가하면 된다. 쥐는 폭은 6cm 이하, 바닥 크기는 목표 구역(10cm)보다 작게 한다.
"""

import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pybullet as pb
import pybullet_data

DATA = Path(pybullet_data.getDataPath())
UP_Y = (math.pi / 2, 0.0, 0.0)    # y축이 위인 메시를 세운다
WHITE = (1.0, 1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Item:
    kind: str                     # box / cylinder / sphere / mesh
    size: tuple                   # box: x, y, z 전체 길이, cylinder: 반지름, 높이, sphere: 반지름, mesh: 배율 3개
    color: tuple = WHITE
    mesh: str = ""                # 보이는 모양 (pybullet_data 기준 경로)
    hull: str = ""                # 충돌 모양. 없으면 mesh와 같다
    turn: tuple = (0.0, 0.0, 0.0)  # 메시를 우리 방향으로 돌리는 각도(roll, pitch, yaw)
    keep_axis: bool = False       # 메시의 원래 x, y 원점을 중심으로 쓴다. 손잡이처럼 한쪽이 튀어나온 물체용
    rolling: float = 0.0          # 구름 마찰. 둥근 물체가 놓은 뒤 굴러가지 않게 한다
    mass: float = 0.1


OBJECTS = {
    "cube": Item("box", (0.04, 0.04, 0.04), (0.9, 0.3, 0.2, 1)),
    "can": Item("cylinder", (0.025, 0.07), (0.2, 0.5, 0.9, 1), rolling=0.001),
    "ball": Item("sphere", (0.025,), mesh="soccerball.obj", rolling=0.001),
    "jenga": Item("mesh", (0.07, 0.03, 0.02), mesh="jenga/jenga.obj"),
    "lego": Item("mesh", (0.13,) * 3, (0.95, 0.8, 0.2, 1), "lego/lego.obj", turn=UP_Y),
    "duck": Item("mesh", (0.04,) * 3, (1, 1, 0.4, 1), "duck.obj", "duck_vhacd.obj", UP_Y),
    "mug": Item("mesh", (0.45,) * 3, (0.85, 0.35, 0.6, 1), "objects/mug.obj", "objects/mug_col.obj",
                (0.0, 0.0, -math.pi / 2), keep_axis=True),
}
NAMES = tuple(OBJECTS)


def next_name(name):
    return NAMES[(NAMES.index(name) + 1) % len(NAMES)]


def label(names):
    """기록용 이름. 여러 개면 duck+mug처럼 잇는다."""
    return names if isinstance(names, str) else "+".join(names)


def rotation(quat):
    return np.array(pb.getMatrixFromQuaternion(quat)).reshape(3, 3)


@cache
def _mesh_frame(item):
    """(원점을 중심으로 옮긴 꼭짓점, 옮긴 거리, 회전 쿼터니언)."""
    lines = (DATA / item.mesh).read_text(encoding="utf-8", errors="ignore").splitlines()
    points = np.array([line.split()[1:4] for line in lines if line.startswith("v ")], dtype=float)
    quat = pb.getQuaternionFromEuler(item.turn)
    points = points * item.size @ rotation(quat).T
    shift = -(points.min(axis=0) + points.max(axis=0)) / 2
    if item.keep_axis:
        # 손잡이까지 넣은 중심을 쥐면 둥근 컵의 옆면을 비껴 눌러, 손가락을 열 때 튕겨 넘어진다.
        shift[:2] = 0.0
    return points + shift, shift, quat


@cache
def outline(name):
    """(겉모양을 이루는 점들, 점마다 더할 반지름). 물체가 돌아가도 차지하는 범위를 구할 수 있다."""
    item = OBJECTS[name]
    if item.kind == "sphere":
        return np.zeros((1, 3)), item.size[0]
    if item.kind == "mesh":
        return _mesh_frame(item)[0], 0.0
    if item.kind == "box":
        signs = np.array(np.meshgrid(*[(-1, 1)] * 3)).reshape(3, -1).T
        return signs * np.array(item.size) / 2, 0.0
    radius, height = item.size
    a = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    ring = np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1)
    return np.vstack([np.column_stack([ring, np.full(len(a), z)])
                      for z in (-height / 2, height / 2)]), 0.0


def bounds(name, pos=(0, 0, 0), quat=(0, 0, 0, 1)):
    """그 자세에서 물체가 차지하는 (최솟값 xyz, 최댓값 xyz)."""
    points, pad = outline(name)
    points = points @ rotation(quat).T + np.array(pos)
    return points.min(axis=0) - pad, points.max(axis=0) + pad


def half_height(name):
    return float(bounds(name)[1][2])


def spawn(name, xy, friction, cid):
    """물체를 바닥 위 xy에 만들고 body 번호를 돌려준다."""
    item = OBJECTS[name]
    if item.kind == "box":
        half = [s / 2 for s in item.size]
        shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=half, physicsClientId=cid)
        look = pb.createVisualShape(pb.GEOM_BOX, halfExtents=half, rgbaColor=item.color,
                                    physicsClientId=cid)
    elif item.kind == "cylinder":
        radius, height = item.size
        shape = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=radius, height=height,
                                        physicsClientId=cid)
        look = pb.createVisualShape(pb.GEOM_CYLINDER, radius=radius, length=height,
                                    rgbaColor=item.color, physicsClientId=cid)
    elif item.kind == "sphere":
        radius = item.size[0]
        shape = pb.createCollisionShape(pb.GEOM_SPHERE, radius=radius, physicsClientId=cid)
        look = pb.createVisualShape(pb.GEOM_MESH, fileName=str(DATA / item.mesh),  # 지름 1인 메시
                                    meshScale=[2 * radius] * 3, rgbaColor=item.color,
                                    physicsClientId=cid)
    else:
        _, shift, quat = _mesh_frame(item)
        shape = pb.createCollisionShape(
            pb.GEOM_MESH, fileName=str(DATA / (item.hull or item.mesh)), meshScale=item.size,
            collisionFramePosition=shift, collisionFrameOrientation=quat, physicsClientId=cid)
        look = pb.createVisualShape(
            pb.GEOM_MESH, fileName=str(DATA / item.mesh), meshScale=item.size, rgbaColor=item.color,
            visualFramePosition=shift, visualFrameOrientation=quat, physicsClientId=cid)
    body = pb.createMultiBody(item.mass, shape, look, [*xy, half_height(name)], physicsClientId=cid)
    pb.changeDynamics(body, -1, lateralFriction=friction, rollingFriction=item.rolling,
                      spinningFriction=item.rolling, physicsClientId=cid)
    return body
