"""운반 과제(T3 집기, T4 운반) 자동 판정과 시도별 기록.

SimState만 보고 판정하므로 손(app.py)과 키보드(sim_keyboard.py)를 같은 기준으로 잰다.
  T3 집기: 물체 중심이 처음보다 5cm 이상 올라간 상태로 1초 연속 유지
  T4 운반: T3 뒤 그리퍼를 열고 빠진 다음, 물체 전체가 구역 바닥에 2초 연속 머묾. 시작 후 60초 이내

시계를 두 개 쓴다.
  제한 시간 60초 = 실제 시간(now). 일시정지해도 계속 흐른다.
  1초·2초 유지   = 시뮬레이션 시간(st.t). 일시정지로 물리가 멈춘 동안은 유지한 것으로 치지 않는다.

    .\\.venv\\Scripts\\python.exe sim\\tasks.py     # 기록 요약
"""

import csv
import re
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim import robot as R  # noqa: E402

TIME_LIMIT = 60.0   # 시도 제한 시간(s)
LIFT_HOLD = 1.0     # T3 유지 시간(s)
ZONE_HOLD = 2.0     # T4 유지 시간(s)
EPS = 1e-6          # 시뮬레이션 시간을 더하며 생기는 소수 오차

LOG_PATH = ROOT / "data" / "private" / "trials.csv"  # .gitignore 대상
FIELDS = ("time", "player", "hand", "mode", "classifier", "zone_cm", "trial", "success",
          "seconds", "reason", "grab_misses", "drops", "zone_misses", "object")
CONDITION = ("player", "hand", "mode", "classifier", "zone_cm", "object")  # 이 값이 같으면 같은 조건의 반복

REASONS = {
    "no_grab": "집기를 시도하지 않음", "grab_missed": "집기 실패", "lift_short": "1초 유지 전에 놓음",
    "dropped": "운반 중 떨어뜨림", "outside_zone": "구역 밖에 놓음", "still_holding": "든 채로 시간 초과",
    "late_place": "놓았지만 2초 판정 전에 시간 초과", "reset": "R로 초기화", "quit": "도중에 종료",
}


@dataclass
class Result:
    success: bool
    seconds: float
    reason: str         # 성공이면 "", 실패면 REASONS의 키
    grab_misses: int
    drops: int
    zone_misses: int


class DeliveryJudge:
    """시도 한 번을 판정한다. 장면을 초기화한 직후 만들고, 매 프레임 update를 부른다."""

    def __init__(self, now):
        self.start = now
        self.lifted = False       # T3 통과. 떨어뜨리거나 구역 밖에 놓으면 다시 채워야 한다
        self.up_since = None      # 물체가 5cm 이상 올라간 시각(시뮬레이션)
        self.zone_since = None    # 놓기를 마치고 구역 안에 머물기 시작한 시각(시뮬레이션)
        self.prev_phase = ""
        self.problem = "no_grab"  # 시간 초과 때 남길 마지막 문제
        self.grab_misses = self.drops = self.zone_misses = 0

    def finish(self, now, reason=""):
        return Result(not reason, now - self.start, reason,
                      self.grab_misses, self.drops, self.zone_misses)

    def update(self, st, now):
        """끝났으면 Result, 진행 중이면 None."""
        up = st.cube[2] >= st.rest_z + R.LIFTED
        if up:
            if self.up_since is None:
                self.up_since, self.lifted = st.t, False
            if st.t - self.up_since >= LIFT_HOLD - EPS:
                self.lifted = True
        elif self.up_since is not None:
            self.up_since = None
            # --lift manual에서는 쥔 채로 천천히 내린다. 떨어뜨린 것이 아니다.
            lowering = st.holding and not st.phase
            if not lowering and not st.phase.startswith("release"):  # 놓기 동작 없이 내려왔다
                self.lifted = False
                if not st.phase:                    # 집는 도중의 실패는 아래에서 grab_missed로 센다
                    self.drops += 1
                    self.problem = "dropped"

        # 집기·놓기 동작이 막 끝난 프레임에서 결과를 본다.
        if self.prev_phase and not st.phase:
            if self.prev_phase.startswith("grab"):
                if not (up or st.holding):  # manual은 닫기만 하므로 아직 들리지 않았을 수 있다
                    self.grab_misses += 1
                    self.problem = "grab_missed"
            elif not self.prev_phase.startswith("release"):
                pass  # 취소·충돌 뒤 올라오는 동작은 집기도 놓기도 아니다
            elif not self.lifted:
                self.problem = "lift_short"
            elif not st.in_zone:
                self.zone_misses += 1
                self.lifted = False
                self.problem = "outside_zone"
        self.prev_phase = st.phase

        placed = self.lifted and st.in_zone and st.gripper_open and not st.busy
        if not placed:
            self.zone_since = None
        elif self.zone_since is None:
            self.zone_since = st.t

        elapsed = now - self.start
        if placed and elapsed <= TIME_LIMIT and st.t - self.zone_since >= ZONE_HOLD - EPS:
            return self.finish(now)
        if elapsed >= TIME_LIMIT:
            if placed or (self.lifted and st.phase.startswith("release")):
                return self.finish(now, "late_place")
            return self.finish(now, "still_holding" if up or st.holding else self.problem)
        return None


def read_rows(path=LOG_PATH):
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        # 물체를 고를 수 있기 전의 기록에는 object 열이 없다. 그때는 큐브뿐이었다.
        return [{**row, "object": row.get("object") or "cube"} for row in csv.DictReader(f)]


def add_object_column(path):
    """예전 형식의 기록 파일에 object 열을 더한다. 임시 파일에 다 쓴 뒤 바꿔서 도중에 멈춰도 기록이 남는다."""
    with open(path, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if "object" in header:
        return
    rows, temp = read_rows(path), path.with_suffix(".tmp")
    with open(temp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


class TrialSession:
    """시도 시작·판정·저장. player가 없으면 연습으로 보고 판정만 하고 저장하지 않는다."""

    def __init__(self, player=None, hand="-", mode="hand", classifier="baseline", path=LOG_PATH,
                 obj="cube", zone_half=R.ZONE_HALF):
        self.info = {"player": player, "hand": hand, "mode": mode, "classifier": classifier,
                     "zone_cm": f"{zone_half * 200:g}", "object": obj}
        self.path = Path(path)
        self.judge = None
        self.last = None

    @property
    def active(self):
        return self.judge is not None

    def begin(self, now):
        self.judge, self.last = DeliveryJudge(now), None

    def update(self, st, now):
        result = self.judge.update(st, now) if self.active else None
        return self._close(result) if result else None

    def abort(self, now, reason):
        """R 초기화나 종료. 진행 중이던 시도는 실패 1회로 남긴다."""
        return self._close(self.judge.finish(now, reason)) if self.active else None

    def text(self, now):
        """화면 표시용 한 줄. OpenCV 글꼴이 한글을 못 그려 영문으로 쓴다."""
        if self.active:
            return f"TRIAL {max(0.0, TIME_LIMIT - (now - self.judge.start)):4.1f}s left"
        if self.last:
            return (f"SUCCESS {self.last.seconds:.1f}s" if self.last.success
                    else f"FAIL {self.last.reason}")
        return "Enter: start trial" + ("" if self.info["player"] else " (practice)")

    def _close(self, result):
        self.judge, self.last = None, result
        print("시도 결과: " + (f"성공 {result.seconds:.1f}초" if result.success
                           else f"실패 ({REASONS[result.reason]})"))
        if self.info["player"]:
            self._save(result)
        return result

    def _save(self, r):
        row = None
        try:
            same = [x for x in read_rows(self.path)
                    if all(x[k] == self.info[k] for k in CONDITION)]
            row = {**self.info, "time": datetime.now().isoformat(timespec="seconds"),
                   "trial": len(same) + 1, "success": int(r.success), "seconds": f"{r.seconds:.2f}",
                   "reason": r.reason, "grab_misses": r.grab_misses, "drops": r.drops,
                   "zone_misses": r.zone_misses}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = not self.path.exists() or self.path.stat().st_size == 0
            if not new:
                add_object_column(self.path)
            with open(self.path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, FIELDS)
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(f"  {row['player']} {row['hand']} {row['trial']}회차 저장: {self.path}")
        except OSError as e:
            # 엑셀에서 파일을 열어 두면 쓸 수 없다. 앱은 계속 돌리고 결과를 화면에 남긴다.
            print(f"  저장 실패({e}). 파일을 닫고 아래 결과를 직접 적어 두세요.\n  {row or r}")


def player_code(text):
    """실명이 기록되지 않도록 P1 같은 코드만 받는다."""
    if not re.fullmatch(r"P[1-9]\d?", text):
        raise ValueError("P1, P2 같은 참가자 코드를 쓰세요")
    return text


def summarize(rows):
    """조건별 (조건, 성공 수, 시도 수, 성공 시간 중앙값 또는 None, 실패 이유 개수)."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in CONDITION), []).append(row)
    out = []
    for key, items in sorted(groups.items()):
        times = [float(r["seconds"]) for r in items if r["success"] == "1"]
        fails = Counter(r["reason"] for r in items if r["success"] != "1")
        out.append((key, len(times), len(items), median(times) if times else None, fails))
    return out


def main():
    rows = read_rows()
    if not rows:
        raise SystemExit(f"기록이 없습니다: {LOG_PATH}")
    for (player, hand, mode, classifier, zone, obj), ok, n, mid, fails in summarize(rows):
        why = ", ".join(f"{REASONS.get(k, k)} {v}" for k, v in fails.most_common()) or "-"
        print(f"{player} {hand} | {mode}/{classifier} | {obj} | 구역 {zone}cm | 성공 {ok}/{n} | "
              f"중앙값 {'해당 없음' if mid is None else f'{mid:.1f}초'} | 실패: {why}")


if __name__ == "__main__":
    main()
