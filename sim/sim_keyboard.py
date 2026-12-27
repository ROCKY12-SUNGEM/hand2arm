"""카메라 없이 키보드로 Panda를 움직여 물체를 목표 구역에 옮긴다.

손 추종과 같은 Command(vx, vy, action, stop, reset)를 만들어 PandaSim에 넘긴다.
여기서 운반이 되면 웹캠 통합(app.py)은 입력만 손으로 바꾸면 된다.

    .\\.venv\\Scripts\\python.exe sim\\sim_keyboard.py

PyBullet 창을 클릭해 선택한 뒤 조작한다.
  V       전체 보기 / 조작용 확대 보기
  1/2/3   전체 / 확대 / 측면 보기 복원
  Shift   방향키를 누르는 동안 미세 이동
  방향키  평면 이동 (확대 보기에서 화면 위쪽 = 로봇 앞)
  Space   집기 / 놓기 (들고 있으면 놓기)
  Esc, P  일시정지      R  초기화      Q  종료
  O       다음 물체 (시도 중에는 바뀌지 않음). 처음 물체는 --object로 고른다
  Enter   시도 시작 (장면 초기화 후 60초). --player P1을 주면 결과를 CSV에 저장한다
"""

import argparse
import sys
import time
from pathlib import Path

import pybullet as pb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.follow import MAX_SPEED, Command  # noqa: E402
from sim import objects  # noqa: E402
from sim.robot import VIEW_KEYS, DeliveryCounter, PandaSim, layout_options, zone_cm  # noqa: E402
from sim.tasks import TrialSession, player_code  # noqa: E402

FPS = 30
ARROWS = {pb.B3G_LEFT_ARROW: (-1, 0), pb.B3G_RIGHT_ARROW: (1, 0),
          pb.B3G_UP_ARROW: (0, 1), pb.B3G_DOWN_ARROW: (0, -1)}


def read_keys(keys, holding, busy):
    """눌린 키 → (Command, 일시정지 전환, 종료)."""
    def hit(*codes):
        return any(keys.get(k, 0) & pb.KEY_WAS_TRIGGERED for k in codes)

    speed = MAX_SPEED / 5 if keys.get(pb.B3G_SHIFT, 0) & pb.KEY_IS_DOWN else MAX_SPEED
    vx = vy = 0.0
    for code, (dx, dy) in ARROWS.items():
        if keys.get(code, 0) & pb.KEY_IS_DOWN:
            vx, vy = vx + dx * speed, vy + dy * speed
    if vx and vy:
        vx, vy = vx / 2**0.5, vy / 2**0.5
    action = None
    if hit(ord(" ")) and not busy:
        action = "release" if holding else "grab"
    cmd = Command(vx, vy, action, stop=(vx, vy) == (0.0, 0.0), reset=hit(ord("r")))
    return cmd, hit(27, ord("p")), hit(ord("q"))


def main():
    parser = argparse.ArgumentParser(description="키보드 운반 시험")
    parser.add_argument("--detector", choices=("none", "yolo"), default="none",
                        help="yolo: 가상 카메라에서 집을 물체를 자동 선택하거나 클릭으로 고정")
    parser.add_argument("--player", help="참가자 코드(P1 등). 주면 시도 결과를 CSV에 저장한다")
    parser.add_argument("--object", nargs="+", choices=objects.NAMES,
                        help="기본 7종과 바구니 3개. 1~3개 지정 시 초록 구역")
    parser.add_argument("--zone", type=zone_cm, metavar="CM",
                        help="목표 구역 한 변 10~16cm. 기본 10(공식 측정), 큰 물체 연습·시연은 14 추천")
    options = parser.parse_args()
    layout_options(parser, options)
    if options.player:
        try:
            player_code(options.player)
        except ValueError as e:
            parser.error(str(e))
    sim = PandaSim(gui=True, obj=options.object, zone_half=options.zone / 200)
    trials = TrialSession(options.player, mode="keyboard", classifier="yolo" if options.detector == "yolo" else "-",
                          obj=objects.label(options.object), zone_half=sim.zone_half)
    paused, label, deliveries = False, None, DeliveryCounter()
    eyes = None
    try:
        if options.detector == "yolo":
            import cv2
            from sim.pick_view import PickView
            eyes = PickView(sim)
        st = sim.state()
        while pb.isConnected(sim.cid):
            start = time.perf_counter()
            keys = pb.getKeyboardEvents(physicsClientId=sim.cid)
            for code, key in VIEW_KEYS.items():
                if keys.get(code, 0) & pb.KEY_WAS_TRIGGERED:
                    sim.view_key(key)
            cmd, toggle, quit_ = read_keys(keys, st.holding, st.busy)
            if cmd.reset:
                trials.abort(start, "reset")
            if keys.get(ord("c"), 0) & pb.KEY_WAS_TRIGGERED:
                sim.recover()  # 충돌로 멈춘 뒤 위로 빠져나온다
            begin = bool(keys.get(pb.B3G_RETURN, 0) & pb.KEY_WAS_TRIGGERED) and not trials.active
            if begin:
                cmd = Command(reset=True)
            if quit_:
                break
            if keys.get(ord("o"), 0) & pb.KEY_WAS_TRIGGERED and not trials.active and not begin:
                sim.set_objects(objects.next_name(sim.name))
                if eyes:
                    eyes.clear()
                trials.info["object"] = sim.name
                trials.info["zone_cm"] = f"{sim.zone_half * 200:g}"
                st, cmd, paused = sim.state(), Command(), False
                deliveries.update(st)  # 들고 있던 물체가 사라진 것을 운반으로 세지 않게 맞춘다
                print(f"물체: {sim.name}")
            if toggle:
                paused = not paused
            if eyes:
                if cmd.reset:
                    eyes.clear()
                else:
                    eyes.update()
            if not paused or cmd.reset:
                st = sim.step(cmd, 1 / FPS)
                if cmd.reset:
                    paused = False
            if begin:
                trials.begin(start)
            trials.update(st, start)
            if cmd.action:
                print(f"{st.t:7.2f} s  {cmd.action}")
            if deliveries.update(st):
                print(f"{st.t:7.2f} s  운반 성공 {deliveries.count}회")

            status = ("PAUSED" if paused else f"LOCK {st.fault} [C]" if st.fault else st.phase.upper() or
                      ("HOLDING" if st.holding else "EMPTY"))
            name = sim.name
            if eyes:
                if not eyes.show() or cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                if not st.holding and not st.busy:
                    item = sim.selection().item
                    name = item.name if item else "-"
            text = f"{name}   {status}   in zone: {'YES' if st.in_zone else 'no'}   delivered: {deliveries.count}   {trials.text(start)}"
            label = pb.addUserDebugText(text, [0.25, 0.30, 0.30], [1, 1, 1], 1.3,
                                        replaceItemUniqueId=-1 if label is None else label,
                                        physicsClientId=sim.cid)
            time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - start)))
    except pb.error:
        pass  # 창을 닫으면 연결이 끊긴다.
    finally:
        trials.abort(time.perf_counter(), "quit")
        if eyes:
            eyes.close()
            cv2.destroyAllWindows()
        sim.close()


if __name__ == "__main__":
    main()
