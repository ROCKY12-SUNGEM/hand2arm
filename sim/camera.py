"""작업대를 보는 고정 가상 카메라. 물체 인식(sim/detector.py)과 학습 사진 생성이 함께 쓴다.

로봇 맞은편 위에서 비스듬히 내려다본다. 바로 위에서 보면 로봇 손이 물체를 가리기 때문이다.
화면 표시용 PyBullet 창과는 별개이며, 창이 있든 없든 같은 렌더러(TinyRenderer)로 그려 사진이 달라지지 않는다.
"""

from dataclasses import dataclass

import numpy as np
import pybullet as pb

WIDTH, HEIGHT = 416, 320  # YOLO 입력 크기와 같다(32의 배수)
EYE, LOOK_AT, FOV = (1.08, 0.0, 0.62), (0.51, 0.0, 0.0), 30.0
NEAR, FAR = 0.05, 3.0


@dataclass(frozen=True)
class Camera:
    eye: tuple = EYE
    look_at: tuple = LOOK_AT
    fov: float = FOV

    def matrices(self):
        view = pb.computeViewMatrix(self.eye, self.look_at, (0, 0, 1))
        return view, pb.computeProjectionMatrixFOV(self.fov, WIDTH / HEIGHT, NEAR, FAR)

    def render(self, cid, **light):
        """(RGB 사진, 픽셀마다 어느 body인지). 로봇·바닥도 번호가 있고 빈 곳은 -1이다."""
        view, proj = self.matrices()
        _, _, rgba, _, seg = pb.getCameraImage(WIDTH, HEIGHT, view, proj, physicsClientId=cid,
                                               renderer=pb.ER_TINY_RENDERER, **light)
        rgb = np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]
        return rgb, np.asarray(seg).reshape(HEIGHT, WIDTH)

    def _matrix(self):
        view, proj = (np.array(m).reshape(4, 4).T for m in self.matrices())
        return proj @ view

    def project(self, points):
        """로봇 좌표의 점들 → 사진 픽셀."""
        points = np.atleast_2d(points)
        p = np.column_stack([points, np.ones(len(points))]) @ self._matrix().T
        x, y = p[:, 0] / p[:, 3], p[:, 1] / p[:, 3]
        return np.column_stack([(x + 1) / 2 * WIDTH, (1 - y) / 2 * HEIGHT])

    def locate(self, pixel, z):
        """픽셀을 지나는 시선이 높이 z인 평면과 만나는 로봇 좌표 (x, y).

        사진 한 장으로는 거리를 모른다. 물체가 바닥에 있고 중심 높이를 안다는 조건으로 위치를 정한다.
        """
        x, y = pixel[0] / WIDTH * 2 - 1, 1 - pixel[1] / HEIGHT * 2
        far = np.linalg.inv(self._matrix()) @ np.array([x, y, 1.0, 1.0])
        eye, far = np.array(self.eye), far[:3] / far[3]
        t = (z - eye[2]) / (far[2] - eye[2])
        return tuple(map(float, (eye + t * (far - eye))[:2]))
