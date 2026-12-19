# Hand2Arm

> 웹캠 손동작으로 가상 로봇팔(Franka Panda, PyBullet)을 조작해 큐브를 옮기는 SUNGEM 스터디 프로젝트

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks-0097A7?style=flat-square)
![PyBullet](https://img.shields.io/badge/PyBullet-Panda-1F2937?style=flat-square)

## 현재 데모

현재 손 관절 관찰, 기본 제스처 명령 표시, 손 위치 추종과 핀치 집기·놓기(가짜 그리퍼)를 실행할 수 있다. PyBullet 로봇팔 제어는 구현 예정이다.

| 파일 | 역할 |
|---|---|
| `vision/landmark_demo.py` | 손 관절 21개 표시, MediaPipe 기본 제스처 → 명령(LEFT, RIGHT, FORWARD, BACKWARD, STOP). `--lab`은 좌표 관찰 모드 |
| `vision/hand_input.py` | 인식 결과를 제어용 메시지(HandFrame)로 변환. 기본 분류와 좌표 규칙으로 `palm / pinch / fist / no_gesture` 판정 |
| `control/follow.py` | 손 위치 추종 상태기계. 기준점, 주먹 클러치, 핀치 유지 후 집기·놓기 1회, 입력이 끊기면 정지 |
| `vision/follow_demo.py` | 웹캠 + 추종 제어를 PyBullet 없이 가짜 그리퍼로 확인 |
| `app.py` | 통합 실행: 웹캠 손동작 → 추종 제어 → PyBullet Panda. 오른쪽 패널에 인식 상태와 위에서 본 작업대 표시 |
| `sim/robot.py` | PyBullet Panda 장면(큐브, 목표 구역)과 명령 실행. 화면 속도 → 손끝 목표 위치 → 역기구학, 집기·놓기 순서 진행, 큐브 높이로 잡음 판정 |
| `sim/sim_keyboard.py` | 카메라 없이 방향키·Space로 큐브 운반 시험 (손 추종과 같은 명령 형식) |
| `tests/test_follow.py` | 웹캠 없이 도는 단위 테스트 (안전 규칙 24개) |
| `tests/test_sim.py` | 창 없이(DIRECT) 도는 시뮬레이터 테스트 (이동 방향, 경계, 운반, 제어기 연결 9개) |
| `experiments/` | 공개 XR 손 제스처 데이터([travis-moore/egocentric-xr-hand-gestures](https://huggingface.co/datasets/travis-moore/egocentric-xr-hand-gestures), CC BY 4.0) 분석 스크립트. 데이터는 저장소에 없으며 따로 내려받는다 |
| `check_env.py` | 카메라와 GUI 없이 설치 상태 검사 |

## 개발 환경 (Windows PowerShell)

이 PC에서는 프로젝트 루트의 `.venv`를 사용한다. 설치가 끝난 환경에서는 아래 두 명령으로 다시 확인할 수 있다. 활성화 스크립트를 실행할 필요가 없다.

```powershell
Set-Location -LiteralPath <프로젝트 폴더>
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe check_env.py
```

`PASS  Hand2Arm environment`가 나오면 설치 검사를 통과한 것이다. [검사 코드](check_env.py)는 웹캠이나 GUI 창을 열지 않는다.

| 검사 | 통과 기준 |
|---|---|
| 가상환경 | 현재 프로젝트의 Python 사용, OpenCV 배포판은 `opencv-contrib-python` 하나 |
| OpenCV + MediaPipe | 기존 모델을 읽고 빈 영상에서 `NO HAND → STOP` |
| NumPy + PyTorch CPU | 가상 표본 8개를 63개 값씩 묶고 텐서 합계 확인 |
| scikit-learn | 가상 참가자 4명의 양손을 사람 단위로 분리 |
| PyBullet DIRECT | Panda 로드 후 그리퍼 목표를 x축으로 30mm 옮겨 역기구학 계산. 관절값을 적용했을 때 위치 오차 1mm 이하 |

역기구학 검사는 계산한 각도를 즉시 적용한다. 모터를 움직여 큐브를 집는 시험과 실제 손 인식은 별도로 진행한다.

### 다른 PC에서 처음 설치할 때

1. Windows x64와 Python 3.13 x64를 준비한다. 프로젝트가 있는 폴더에서 PowerShell을 연다. `python --version`과 `python -c "import sys; print(sys.executable)"`으로 사용할 Python을 확인한다.
2. 이 구성은 PyBullet 3.2.7을 소스에서 빌드했다. 처음 빌드하는 PC에는 Visual Studio 2022의 C++ 빌드 도구(MSVC x64/x86)와 Windows SDK가 필요하다. 이미 같은 Windows x64·CPython 3.13용 wheel이 있다면 가상환경을 만든 뒤 먼저 그 파일을 설치할 수 있다.
3. 아래 순서로 [패키지 목록](requirements.txt)을 설치한다. 저장소에 포함되지 않은 모델은 없을 때만 내려받는다. 기존 프로젝트나 전역 Python에는 설치하지 않는다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path -LiteralPath '.\gesture_recognizer.task')) {
    Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task" -OutFile "gesture_recognizer.task"
}
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe check_env.py
```

VS Code에서는 `Hand2Arm` 폴더를 열고 **Python: Select Interpreter**에서 `.venv\Scripts\python.exe`를 선택한다. 다른 컴퓨터의 가상환경 폴더는 복사하지 않는다.

## 실행

4단계에서는 `--lab`을 사용한다. 창에서 N은 관절 번호 전환, P는 현재 좌표 21행 출력, Q 또는 Esc는 종료다. 초록 십자선은 손바닥 중심, 주황 선은 두 손끝 간격이다.

```powershell
.\.venv\Scripts\python.exe vision\landmark_demo.py --lab     # 손 좌표 관찰 실습
.\.venv\Scripts\python.exe vision\landmark_demo.py --check   # 카메라 없이 모델 검사
.\.venv\Scripts\python.exe vision\landmark_demo.py           # 웹캠 실행, 종료는 q 또는 Esc
.\.venv\Scripts\python.exe vision\landmark_demo.py --camera 1   # 다른 카메라
.\.venv\Scripts\python.exe vision\follow_demo.py         # 손 위치 추종·핀치 확인 (가짜 그리퍼, Q 종료·Esc 일시정지·R 초기화)
.\.venv\Scripts\python.exe tests\test_follow.py -v      # 인식 메시지·추종 제어 단위 테스트
.\.venv\Scripts\python.exe app.py                     # 통합 실행: 손으로 큐브 운반 (Q 종료·Esc 일시정지·R 초기화, --no-gui는 PyBullet 창 없이)
.\.venv\Scripts\python.exe app.py --check             # 카메라·창 없이 빈 화면 정지 검사
.\.venv\Scripts\python.exe sim\sim_keyboard.py          # 키보드로 큐브 운반 (방향키 이동, Space 집기·놓기, P 일시정지, R 초기화, Q 종료)
.\.venv\Scripts\python.exe tests\test_sim.py -v         # 시뮬레이터 단위 테스트 (창 없음)
```

아래 표는 기존 명령 표시 데모 기준이다. 추종 모드에서는 손을 펴서 기준 위치를 잡는다.

| 손 모양 | 명령 |
|---|---|
| ☝️ 검지 위 | LEFT |
| ✌️ V | RIGHT |
| 👍 엄지 위 | FORWARD |
| 👎 엄지 아래 | BACKWARD |
| ✋ 손바닥 / 그 외 / 손 없음 | STOP |

## 문제 해결

| 증상 | 해결 |
|---|---|
| 화면이 검게 나옴 | Zoom 등 카메라를 쓰는 앱을 끄고 다시 실행, 또는 `--camera 1` |
| `모델 파일을 내려받아 이 위치에 두세요` | `gesture_recognizer.task`가 `vision\` 안이 아니라 폴더 최상위에 있어야 함 |
| mediapipe 설치 실패 | Python 버전 확인 (`python --version`) 후 조원과 같은 버전으로 가상환경 재생성 |
| 사용자 폴더 이름이 한글 | 영문 경로(예: `D:\dev\hand2arm`)에서 작업 |
