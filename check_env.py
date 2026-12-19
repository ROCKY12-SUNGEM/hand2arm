"""Hand2Arm 통합 환경 검사. 웹캠, GUI, 학습 데이터 없이 실행한다."""

import math
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_versions():
    print(f"Python {sys.version.split()[0]} | {sys.executable}")
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError(r"Run from the project with .\.venv\Scripts\python.exe check_env.py")
    installed = {pkg.name.lower() for pkg in metadata.distributions() if pkg.name}
    providers = installed & {
        "opencv-python", "opencv-python-headless",
        "opencv-contrib-python", "opencv-contrib-python-headless",
    }
    if providers != {"opencv-contrib-python"}:
        raise RuntimeError(f"Expected only opencv-contrib-python, found {sorted(providers)}")
    for package in ("numpy", "opencv-contrib-python", "mediapipe", "torch", "scikit-learn", "pybullet"):
        print(f"  {package} {metadata.version(package)}")


def check_vision():
    import cv2
    import mediapipe as mp
    import numpy as np
    from vision.landmark_demo import MODEL, annotate

    vision = mp.tasks.vision
    options = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO,
    )
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(cv2.flip(blank, 1), cv2.COLOR_BGR2RGB)
    with vision.GestureRecognizer.create_from_options(options) as recognizer:
        result = recognizer.recognize_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), 0
        )
        if result.hand_landmarks or annotate(blank, result) != "STOP":
            raise RuntimeError("Blank frame should produce NO HAND and STOP")
    print("OK  OpenCV + MediaPipe | NO HAND -> STOP")


def check_data():
    import numpy as np
    import torch
    from sklearn.model_selection import LeaveOneGroupOut

    # 가상 표본 8개는 참가자마다 왼손 1개, 오른손 1개 순서다.
    sample = np.ones((8, 21, 3), dtype=np.float32)
    batch = torch.from_numpy(sample).flatten(1)
    if batch.shape != (8, 63) or batch.sum().item() != 504:
        raise RuntimeError("NumPy to PyTorch CPU tensor test failed")
    people = np.repeat(["P1", "P2", "P3", "P4"], 2)
    hands = np.tile(["L", "R"], 4)
    splits = list(LeaveOneGroupOut().split(sample, groups=people))
    if len(splits) != 4:
        raise RuntimeError("Expected four participant splits")
    for train, test in splits:
        if set(people[train]) & set(people[test]) or set(hands[test]) != {"L", "R"}:
            raise RuntimeError("Both hands of one person must be held out together")
    print("OK  NumPy + PyTorch CPU (8, 63) | scikit-learn 4 splits, both hands held out")


def check_panda():
    import pybullet as pb
    import pybullet_data

    client = pb.connect(pb.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet DIRECT connection failed")
    try:
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())
        robot = pb.loadURDF("franka_panda/panda.urdf", useFixedBase=True)
        joints = [pb.getJointInfo(robot, i) for i in range(pb.getNumJoints(robot))]
        arm = [j[0] for j in joints if j[2] == pb.JOINT_REVOLUTE]
        tip = next(j[0] for j in joints if j[12] == b"panda_grasptarget")
        # 관절값을 즉시 적용해 역기구학 결과만 검증한다. 모터와 집기 시험은 별도다.
        for joint, angle in zip(arm, [0, -0.4, 0, -2.2, 0, 1.8, 0.7], strict=True):
            pb.resetJointState(robot, joint, angle)
        x, y, z = pb.getLinkState(robot, tip, computeForwardKinematics=True)[4]
        target = (x + 0.03, y, z)
        angles = pb.calculateInverseKinematics(
            robot, tip, target, maxNumIterations=150, residualThreshold=1e-6
        )
        for joint, angle in zip(arm, angles[:7], strict=True):
            pb.resetJointState(robot, joint, angle)
        actual = pb.getLinkState(robot, tip, computeForwardKinematics=True)[4]
        error = math.dist(target, actual)
        if not math.isfinite(error) or error > 0.001:
            raise RuntimeError(f"Panda IK error {error} m exceeds 1 mm")
        print(f"OK  PyBullet DIRECT | Panda IK +30 mm | error {error * 1000:.4f} mm")
    finally:
        pb.disconnect(client)


if __name__ == "__main__":
    check_versions()
    check_vision()
    check_data()
    check_panda()
    print("PASS  Hand2Arm environment")
