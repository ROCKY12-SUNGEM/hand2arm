"""Hand2Arm 통합 실행: 웹캠 손동작 → 추종 제어기 → PyBullet Panda.

한 프레임의 흐름
  웹캠 → MediaPipe → HandFrame(hand_input) → FollowController.step → Command → PandaSim.step
                                              ▲                                     │
                                              └──────── holding, busy ◀─────────────┘
follow_demo.py의 가짜 그리퍼 자리에 진짜 시뮬레이터가 들어간 구조다.

    .\\.venv\\Scripts\\python.exe app.py              # 웹캠 + PyBullet 창
    .\\.venv\\Scripts\\python.exe app.py --no-gui     # PyBullet 창 없이 (오른쪽 패널 지도만)
    .\\.venv\\Scripts\\python.exe app.py --classifier trained          # 직접 학습한 모델로 조작
    .\\.venv\\Scripts\\python.exe app.py --player P1 --hand right   # 시도 결과를 CSV로 저장
    .\\.venv\\Scripts\\python.exe app.py --object duck mug   # 집을 물체 1~3개 (실행 중 O로 다음 물체)
    .\\.venv\\Scripts\\python.exe app.py --object duck mug --detector yolo   # 가상 카메라로 물체를 찾아 집기
    .\\.venv\\Scripts\\python.exe app.py --object duck --zone 14     # 목표 구역을 14cm로 넓혀 연습
    .\\.venv\\Scripts\\python.exe app.py --classifier trained --lift manual  # 핀치는 그리퍼만, 엄지로 높이 조절
    .\\.venv\\Scripts\\python.exe app.py --check      # 카메라·창 없이 빈 화면 정지 검사

조작: 손바닥 펴기 = 추종, 핀치 유지 = 집기/놓기, 주먹 = 추종 해제(손 옮기기)
--lift manual: 핀치 = 그리퍼만 닫기/열기, 엄지 위·아래 유지 = 올라가기/내려가기
키(웹캠 창 또는 PyBullet 창): Enter 시도 시작(장면 초기화 후 60초), O 다음 물체, Q 종료, Esc 일시정지, R 초기화,
  C 충돌 등으로 잠긴 뒤 계속
"""

import argparse
from pathlib import Path
from time import monotonic_ns

import cv2
import numpy as np

from control.follow import THUMBS, FollowController
from control.safety import SafetyGuard, log_event
from sim import objects, robot as R
from sim.robot import DeliveryCounter, PandaSim, zone_cm
from sim.tasks import TrialSession, player_code
from vision.camera import CameraStream
from vision.hand_input import from_result
from vision.landmark_demo import MODEL, draw_skeleton, read_landmarks

ROOT = Path(__file__).resolve().parent
MAX_DT = 0.1  # 프레임이 늦게 와도 시뮬레이션을 한 번에 이보다 길게 진행하지 않는다(s)
GREEN, ORANGE, WHITE, GRAY = (150, 230, 85), (55, 190, 255), (245, 245, 245), (110, 110, 110)


def draw_panel(height, msg, cmd, st, deliveries, paused, trial="", seen=()):
    panel = np.full((height, 380, 3), (34, 28, 23), dtype=np.uint8)

    def text(y, s, color=WHITE, scale=0.55):
        cv2.putText(panel, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    text(30, "HAND2ARM", GREEN)
    if msg.detected:
        score = "-" if msg.score is None else f"{msg.score:.0%}"
        ratio = "-" if msg.pinch_ratio is None else f"{msg.pinch_ratio:.2f}"
        text(62, f"Label  {msg.gesture or msg.label}   score {score}")
        text(88, f"Hand   {msg.handedness}   ratio 4-8 {ratio}")
    else:
        text(62, "NO HAND", ORANGE)
    status = "PAUSED" if paused else cmd.status
    text(122, f"Status {status}", ORANGE if cmd.stop else GREEN)
    text(148, f"vx {cmd.vx:+.2f}  vy {cmd.vy:+.2f} m/s   z {st.tip[2] * 100:.0f} cm")
    if st.busy:
        text(174, f"Robot  {st.phase.upper()}", ORANGE)
    else:
        state = "HOLDING" if st.holding else "EMPTY"
        text(174, f"Robot  {state}   {st.notice}", ORANGE if st.holding or st.notice else GREEN)
    text(200, f"Delivered {deliveries}   {st.name} in zone: {'YES' if st.in_zone else 'no'}")

    text(226, trial, GREEN if trial.startswith("SUCCESS") else ORANGE)

    # 위에서 본 작업대. 화면 방향 그대로: 오른쪽 = 로봇 -y, 위쪽 = 로봇 +x.
    top, size = 245, 300
    span = 2 * max(R.HALF) + 0.04
    scale = size / span

    def px(x, y):
        return (int(30 + size / 2 - (y - R.CENTER[1]) * scale),
                int(top + size / 2 - (x - R.CENTER[0]) * scale))

    cv2.rectangle(panel, px(R.CENTER[0] + R.HALF[0], R.CENTER[1] + R.HALF[1]),
                  px(R.CENTER[0] - R.HALF[0], R.CENTER[1] - R.HALF[1]), GRAY, 1)
    zh = st.zone_half
    goals = R.BASKETS if len(st.boxes) == len(R.SORT_STARTS) else ((R.ZONE_CENTER, (0.27, 0.67, 0.31)),)
    for (zx, zy), rgb in goals:
        color = tuple(round(v * 255) for v in reversed(rgb))
        cv2.rectangle(panel, px(zx + zh, zy + zh), px(zx - zh, zy - zh), color, -1)
    for name, x0, y0, x1, y1 in st.boxes:
        cv2.rectangle(panel, px(x1, y1), px(x0, y0), (60, 80, 230), -1)
        if len(st.boxes) > 1:
            left, bottom = px(x0, y1)
            cv2.putText(panel, name, (left, bottom + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, WHITE, 1,
                        cv2.LINE_AA)
    for d in seen:  # 카메라가 찾은 위치. 빨간 칸(실제 위치)과 겹쳐야 정상이다
        cv2.circle(panel, px(*d.xy), 9, (60, 220, 250), 2, cv2.LINE_AA)
    cv2.drawMarker(panel, px(*st.tip[:2]), ORANGE if st.holding else WHITE,
                   cv2.MARKER_CROSS, 26, 2)
    text(top + size + 28, "Enter trial  O object  R reset  C continue  Esc pause  Q quit", scale=0.38)
    return panel


def make_recognizer():
    import mediapipe as mp

    vision = mp.tasks.vision
    config = vision.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO, num_hands=1)
    return mp, vision.GestureRecognizer.create_from_options(config)


def make_reader(classifier, model_path=None, manual=False):
    """(인식 결과 → HandFrame 함수, 제어기, 기록용 이름). 두 방식은 분류만 다르고 제어는 같다."""
    if classifier == "baseline":
        return from_result, FollowController(), "baseline"
    from vision.classifier import TrainedClassifier  # torch는 필요할 때만 불러온다
    if manual and not model_path:
        model_path = ROOT / "models" / "gestures.pt"  # 엄지 위·아래까지 구분하는 11종 모델
    reader = TrainedClassifier(model_path)
    if manual and not set(THUMBS) <= set(reader.model.labels):
        raise SystemExit(f"--lift manual에는 엄지 위·아래를 구분하는 모델이 필요합니다: {reader.path}")
    print(f"학습 모델 사용: {reader.path}")
    return reader, FollowController(require_trained=True, manual_lift=manual), reader.name


def check(classifier="baseline", model_path=None, manual=False):
    """빈 화면 → NO HAND → 정지. 시뮬레이터 손끝이 움직이지 않고 집기도 일어나지 않아야 한다."""
    mp, recognizer = make_recognizer()
    read, ctrl, _ = make_reader(classifier, model_path, manual)
    sim = PandaSim(gui=False, manual=manual)
    try:
        with recognizer:
            start = sim.step(None, 0.5).tip
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            for i in range(30):
                t = i * 33
                result = recognizer.recognize_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=blank), t)
                msg = read(result, t, 320, 240)
                st = sim.state()
                cmd = ctrl.step(msg, t, holding=st.holding, busy=st.busy)
                st = sim.step(cmd, 1 / 30)
                if msg.detected or not cmd.stop or cmd.action or st.busy:
                    raise RuntimeError(f"빈 화면 정지 검사 실패: {cmd.to_dict()}")
            draw_panel(600, msg, cmd, st, 0, False)  # 패널 그리기도 한 번 확인한다
            moved = float(np.linalg.norm(np.subtract(st.tip, start)))
            if moved > 0.002:
                raise RuntimeError(f"손이 없는데 손끝이 {moved * 1000:.1f} mm 움직였습니다")
            print(f"OK: NO HAND -> {cmd.status}, 손끝 이동 {moved * 1000:.2f} mm, holding={st.holding}")
    finally:
        sim.close()


def run(camera, gui, player=None, hand="-", classifier="baseline", model_path=None,
        obj=R.DEFAULT_OBJECTS, detector="none",
        zone_half=R.ZONE_HALF, manual=False):
    import pybullet as pb

    mp, recognizer = make_recognizer()
    read, ctrl, name = make_reader(classifier, model_path, manual)
    eyes = None
    if detector == "yolo":
        name += "+yolo"
    sim, deliveries = PandaSim(gui=gui, obj=obj, zone_half=zone_half, manual=manual), DeliveryCounter()
    trials, start_trial = TrialSession(player, hand, mode="hand_manual" if manual else "hand", classifier=name, obj=objects.label(obj),
                                       zone_half=sim.zone_half), False
    guard, event, cam = SafetyGuard(), "", None
    title = "Hand2Arm"

    def note(text):
        print(f"{now_ms} ms  안전 정지: {text}")
        if player:
            log_event(text, player, hand)

    try:
        if detector == "yolo":
            from sim.pick_view import PickView
            eyes = PickView(sim)
        try:
            cam = CameraStream(camera)
        except RuntimeError as e:
            raise SystemExit(str(e))
        raw = cam.wait(10)
        if raw is None:
            raise SystemExit("웹캠에서 프레임을 받지 못했습니다.")
        with recognizer:
            previous_ms, st, view, msg, xyz = -1, sim.state(), None, None, None
            while True:
                if previous_ms >= 0:
                    raw = cam.wait(0.1)
                # 카메라가 끊겨도 여기서 멈추지 않는다. 새 프레임이 없으면 마지막 화면을 다시 보여 준다.
                if raw is not None:
                    view = cv2.flip(raw, 1)
                frame = view.copy()
                h, w = frame.shape[:2]
                now_ms = max(previous_ms + 1, monotonic_ns() // 1_000_000)
                dt = 1 / 30 if previous_ms < 0 else min(MAX_DT, (now_ms - previous_ms) / 1000)
                previous_ms = now_ms
                if raw is not None:
                    rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
                    result = recognizer.recognize_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), now_ms)
                    msg, xyz = read(result, now_ms, w, h), read_landmarks(result)

                safe, cancel = guard.step(msg, now_ms, cam.ok, st.fault, st.busy)
                if cancel and not ctrl.paused and sim.cancel():
                    note("HAND LOST, 하강 취소")
                if guard.text != event:
                    event = guard.text
                    if event and guard.reason != "UNLOCKED":
                        note(event)
                # manual에서는 물체가 없어도 닫혀 있으면 다음 핀치로 연다.
                closed = not st.gripper_open if manual else st.holding
                cmd = ctrl.step(safe, now_ms, holding=closed, busy=st.busy)
                if guard.text and not cmd.reset:
                    cmd.status = guard.text
                if eyes:
                    if cmd.reset:
                        eyes.clear()
                    else:
                        eyes.update()
                # 일시정지 중에는 시뮬레이션도 멈춘다. 초기화 명령만 통과시킨다.
                if not ctrl.paused or cmd.reset:
                    st = sim.step(cmd, dt)
                if cmd.reset:
                    guard.reset()  # 장면이 초기화된 뒤에 푼다. 먼저 풀면 옛 충돌 상태로 다시 잠긴다
                now_s = now_ms / 1000
                if cmd.reset and start_trial:  # 장면이 초기화된 바로 그 프레임부터 시간을 잰다
                    trials.begin(now_s)
                    start_trial = False
                trials.update(st, now_s)
                if cmd.action:
                    what = f"  {sim.picked or '물체 못 찾음'}" if cmd.action == "grab" else ""
                    print(f"{now_ms} ms  {cmd.action}{what}")
                if deliveries.update(st):
                    print(f"{now_ms} ms  운반 성공 {deliveries.count}회")

                if not cam.ok:
                    frame //= 3
                    cv2.putText(frame, "CAMERA LOST - reconnecting", (20, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, ORANGE, 2, cv2.LINE_AA)
                elif xyz is not None:
                    draw_skeleton(frame, (xyz[:, :2] * [w, h]).astype(np.int32))
                    if msg.palm_xy:
                        cv2.drawMarker(frame, (int(msg.palm_xy[0] * w), int(msg.palm_xy[1] * h)),
                                       GREEN, cv2.MARKER_CROSS, 22, 3)
                panel = draw_panel(max(h, 600), msg, cmd, st, deliveries.count, ctrl.paused,
                                   trials.text(now_s), sim.seen or ())
                if h < len(panel):
                    frame = cv2.copyMakeBorder(frame, 0, len(panel) - h, 0, 0, cv2.BORDER_CONSTANT)
                cv2.imshow(title, np.hstack((frame, panel)))
                if eyes and not eyes.show():
                    break

                # 키는 웹캠 창과 PyBullet 창 어느 쪽에서 눌러도 된다.
                key = cv2.waitKey(1) & 0xFF
                keys = set()
                if key != 255:
                    keys.add({27: "esc", 13: "enter"}.get(key, chr(key).lower()))
                if gui:
                    for code, flag in pb.getKeyboardEvents(physicsClientId=sim.cid).items():
                        if flag & pb.KEY_WAS_TRIGGERED:
                            keys.add({27: "esc", pb.B3G_RETURN: "enter",
                                      ord("q"): "q", ord("r"): "r", ord("o"): "o", ord("c"): "c",
                                      **R.VIEW_KEYS}.get(code, ""))
                    for key in R.VIEW_KEYS.values():
                        if key in keys:
                            sim.view_key(key)
                if "q" in keys or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if "esc" in keys:
                    ctrl.toggle_pause()
                if "c" in keys and guard.state == "LOCK":
                    sim.recover()
                    guard.unlock()
                    st = sim.state()  # 풀린 상태를 바로 반영한다. 옛 상태로 다시 잠기지 않게 한다
                if "r" in keys:
                    trials.abort(now_s, "reset")
                if "enter" in keys and not trials.active:
                    start_trial = True
                change = "o" in keys and not trials.active and not start_trial
                if change:  # 시도 중에는 바꾸지 않는다. 한 시도는 한 물체로 끝낸다
                    sim.set_objects(objects.next_name(sim.name))
                    trials.info["object"] = sim.name
                    trials.info["zone_cm"] = f"{sim.zone_half * 200:g}"
                    if eyes:
                        eyes.clear()
                    st = sim.state()
                    deliveries.update(st)  # 들고 있던 물체가 사라진 것을 운반으로 세지 않게 맞춘다
                    print(f"{now_ms} ms  물체: {sim.name}")
                if "r" in keys or start_trial or change:
                    ctrl.reset()
                    if ctrl.paused:
                        ctrl.toggle_pause()
    except pb.error:
        pass  # PyBullet 창을 닫으면 연결이 끊긴다.
    finally:
        trials.abort(monotonic_ns() / 1e9, "quit")
        if cam:
            cam.close()
        cv2.destroyAllWindows()
        if eyes:
            eyes.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser(description="Hand2Arm 통합 실행")
    parser.add_argument("--check", action="store_true", help="카메라·창 없이 빈 화면 정지 검사")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--no-gui", action="store_true", help="PyBullet 창을 열지 않는다")
    parser.add_argument("--classifier", choices=("baseline", "trained"), default="baseline",
                        help="baseline: 기본 분류 + 거리 규칙, trained: 직접 학습한 모델")
    parser.add_argument("--model", help="가중치 파일. 없으면 finetuned.pt, 그다음 hagrid.pt. "
                                         "models\\gestures.pt는 추가 제스처의 이름도 표시한다")
    parser.add_argument("--lift", choices=("auto", "manual"), default="auto",
                        help="auto: 핀치하면 내려가 집고 올라온다, "
                             "manual: 핀치는 그리퍼만 여닫고 엄지 위·아래로 높이를 조절한다 (--classifier trained 필요)")
    parser.add_argument("--object", nargs="+", choices=objects.NAMES,
                        help="기본 7종과 바구니 3개. 1~3개 지정 시 초록 구역")
    parser.add_argument("--detector", choices=("none", "yolo"), default="none",
                        help="yolo: 가상 카메라 사진에서 물체를 찾아 집을 대상을 정한다")
    parser.add_argument("--zone", type=zone_cm, metavar="CM",
                        help="목표 구역 한 변 10~16cm. 기본 10(공식 측정), 큰 물체 연습·시연은 14 추천")
    parser.add_argument("--player", help="참가자 코드(P1 등). 주면 시도 결과를 CSV에 저장한다")
    parser.add_argument("--hand", choices=("left", "right"), help="실제로 쓰는 손. --player와 함께 쓴다")
    options = parser.parse_args()
    R.layout_options(parser, options)
    manual = options.lift == "manual"
    if manual and options.classifier != "trained":
        parser.error("--lift manual은 --classifier trained와 함께 쓰세요. 기본 방식은 엄지 모양을 구분하지 않습니다")
    if options.player:
        try:
            player_code(options.player)
        except ValueError as e:
            parser.error(str(e))
        if not options.hand:
            parser.error("--player를 쓰면 --hand left 또는 right도 필요합니다")
    if not MODEL.is_file():
        raise SystemExit(f"모델 파일을 내려받아 이 위치에 두세요. {MODEL}")
    if options.check:
        check(options.classifier, options.model, manual)
    else:
        run(options.camera, not options.no_gui, options.player, options.hand or "-",
            options.classifier, options.model, options.object, options.detector, options.zone / 200,
            manual)


if __name__ == "__main__":
    main()
