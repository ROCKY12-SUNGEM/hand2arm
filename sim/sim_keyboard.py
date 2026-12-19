"""카메라 없이 키보드로 Panda를 움직여 큐브를 목표 구역에 옮긴다.

손 추종과 같은 Command(vx, vy, action, stop, reset)를 만들어 PandaSim에 넘긴다.
여기서 운반이 되면 웹캠 통합(app.py)은 입력만 손으로 바꾸면 된다.

    .\\.venv\\Scripts\\python.exe sim\\sim_keyboard.py

PyBullet 창을 클릭해 선택한 뒤 조작한다.
  방향키  평면 이동 (화면 위쪽 = 로봇 앞)
  Space   집기 / 놓기 (들고 있으면 놓기)
  Esc, P  일시정지      R  초기화      Q  종료
"""

import sys
import time
from pathlib import Path

import pybullet as pb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.follow import MAX_SPEED, Command  # noqa: E402
from sim.robot import DeliveryCounter, PandaSim  # noqa: E402

FPS = 30
ARROWS = {pb.B3G_LEFT_ARROW: (-1, 0), pb.B3G_RIGHT_ARROW: (1, 0),
          pb.B3G_UP_ARROW: (0, 1), pb.B3G_DOWN_ARROW: (0, -1)}


def read_keys(keys, holding, busy):
    """눌린 키 → (Command, 일시정지 전환, 종료)."""
    def hit(*codes):
        return any(keys.get(k, 0) & pb.KEY_WAS_TRIGGERED for k in codes)

    vx = vy = 0.0
    for code, (dx, dy) in ARROWS.items():
        if keys.get(code, 0) & pb.KEY_IS_DOWN:
            vx, vy = vx + dx * MAX_SPEED, vy + dy * MAX_SPEED
    action = None
    if hit(ord(" ")) and not busy:
        action = "release" if holding else "grab"
    cmd = Command(vx, vy, action, stop=(vx, vy) == (0.0, 0.0), reset=hit(ord("r")))
    return cmd, hit(27, ord("p")), hit(ord("q"))


def main():
    sim = PandaSim(gui=True)
    paused, label, deliveries = False, None, DeliveryCounter()
    try:
        st = sim.state()
        while pb.isConnected(sim.cid):
            start = time.perf_counter()
            cmd, toggle, quit_ = read_keys(pb.getKeyboardEvents(physicsClientId=sim.cid),
                                           st.holding, st.busy)
            if quit_:
                break
            if toggle:
                paused = not paused
            if not paused or cmd.reset:
                st = sim.step(cmd, 1 / FPS)
                if cmd.reset:
                    paused = False
            if cmd.action:
                print(f"{st.t:7.2f} s  {cmd.action}")
            if deliveries.update(st):
                print(f"{st.t:7.2f} s  운반 성공 {deliveries.count}회")

            status = ("PAUSED" if paused else st.phase.upper() or
                      ("HOLDING" if st.holding else "EMPTY"))
            text = f"{status}   in zone: {'YES' if st.in_zone else 'no'}   delivered: {deliveries.count}"
            label = pb.addUserDebugText(text, [0.25, 0.30, 0.30], [1, 1, 1], 1.3,
                                        replaceItemUniqueId=-1 if label is None else label,
                                        physicsClientId=sim.cid)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - start)))
    except pb.error:
        pass  # 창을 닫으면 연결이 끊긴다.
    finally:
        sim.close()


if __name__ == "__main__":
    main()
