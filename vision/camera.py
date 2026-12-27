"""웹캠을 별도 스레드에서 읽는다. 카메라가 멈추거나 빠져도 로봇과 화면은 계속 돌고, 다시 꽂으면 이어진다."""

import threading
import time

import cv2
import numpy as np

LOST_S = 0.5    # 새 프레임이 이만큼 없으면 끊긴 것으로 본다
RETRY_S = 1.0   # 다시 열어 보는 간격


class CameraStream:
    def __init__(self, index=0, opener=cv2.VideoCapture, retry=RETRY_S):
        self.index, self.opener, self.retry = index, opener, retry
        self.cap = opener(index)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError("웹캠 열기 실패. 카메라 권한 또는 --camera 1을 확인하세요.")
        self.ready, self.stop = threading.Condition(), threading.Event()
        self.frame, self.fresh, self.time = None, False, time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        previous = None
        while not self.stop.is_set():
            try:
                ok, frame = self.cap.read()
            except cv2.error:
                ok = False
            if not ok:
                self.cap.release()
                if self.stop.wait(self.retry):
                    break
                self.cap = self.opener(self.index)
                continue
            # 완전히 같은 그림이 이어지면 영상이 얼어붙은 것이다. 새 프레임으로 치지 않는다.
            if previous is not None and np.array_equal(frame, previous):
                self.stop.wait(0.005)
                continue
            previous = frame
            with self.ready:
                self.frame, self.fresh, self.time = frame, True, time.monotonic()
                self.ready.notify()
        self.cap.release()

    def wait(self, timeout):
        """아직 쓰지 않은 가장 최근 프레임. timeout초 안에 없으면 None."""
        with self.ready:
            if not self.ready.wait_for(lambda: self.fresh, timeout):
                return None
            self.fresh = False
            return self.frame

    @property
    def ok(self):
        return time.monotonic() - self.time < LOST_S

    def close(self):
        self.stop.set()
        self.thread.join(2.0)  # 드라이버가 read에서 멈춰 있으면 기다리지 않는다(데몬 스레드)
