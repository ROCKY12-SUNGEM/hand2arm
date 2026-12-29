# Hand2Arm 사용 안내

설치, 조작, 측정, 학습 방법을 자세히 정리한 문서다. 프로젝트 소개와 결과는 [README](README.md)에 있다.

번호 ①~④는 [실행 순서](#실행-순서)의 단계를 뜻한다.

- [설치](#설치)
- [설치 확인](#설치-확인)
- [실행 순서](#실행-순서)
- [손 조작](#손-조작)
- [높이 직접 조절 (--lift manual)](#높이-직접-조절---lift-manual)
- [안전 정지 (failsafe)](#안전-정지-failsafe)
- [키](#키)
- [집을 물체 바꾸기](#집을-물체-바꾸기)
- [운반 기록 측정](#운반-기록-측정)
- [가상 카메라로 물체 찾기 (YOLO)](#가상-카메라로-물체-찾기-yolo)
- [코랩에서 YOLO 학습하기](#코랩에서-yolo-학습하기)
- [학습용 좌표 모으기](#학습용-좌표-모으기)
- [손 모양 모델 학습](#손-모양-모델-학습)
- [카메라 없이 하는 검사](#카메라-없이-하는-검사)
- [초기 명령 표시 데모](#초기-명령-표시-데모)
- [파일별 역할](#파일별-역할)
- [문제 해결](#문제-해결)

## 설치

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

## 설치 확인

프로젝트 루트의 `.venv`를 사용한다. 설치가 끝난 환경에서는 아래 두 명령으로 다시 확인할 수 있다. 활성화 스크립트를 실행할 필요가 없다.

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

역기구학 검사는 계산한 각도를 즉시 적용한다. 모터로 큐브를 집어 옮기는 시험은 `tests\test_sim.py`에서 한다.

## 실행 순서

모든 명령은 프로젝트 폴더에서 실행한다. 다른 카메라는 명령 뒤에 `--camera 1`을 붙인다.

| 단계 | 명령 | 확인할 것 |
|---|---|---|
| ① 손 관절 | `.\.venv\Scripts\python.exe vision\landmark_demo.py --lab` | 관절 21개, 손바닥 중심(초록 십자), 엄지–검지 간격(주황 선) |
| ② 추종 제어 | `.\.venv\Scripts\python.exe vision\follow_demo.py` | 로봇 없이 가짜 그리퍼로 추종·핀치 규칙 확인 |
| ③ 로봇 단독 | `.\.venv\Scripts\python.exe sim\sim_keyboard.py` | 키보드로 물체 운반 |
| ④ 통합 | `.\.venv\Scripts\python.exe app.py` | **손으로 물체 운반.** PyBullet 창이 무거우면 `--no-gui` |

③과 ④는 테이블에 고정한 Panda 앞에 **물체 7종과 바구니 3개**를 놓고 시작한다. **V**로 전체 보기와 확대 보기를 전환한다. 확대 보기에서 왼쪽 두 열은 물체, 오른쪽은 파란색·초록색·보라색 바구니다. 바구니 안쪽은 가로세로 13cm이고 벽 높이는 3cm다. 물체 하나를 어느 바구니에 놓아도 운반으로 인정한다. 색상별 분류 규칙은 없다.

물체를 `--object`로 1~3개 지정하면 기존 초록 목표 구역이 나타난다. `--zone`은 초록 구역 크기만 바꾼다. 물체 없이 이 옵션만 지정하면 오리·캔·큐브를 놓는다.

## 손 조작

| 손 모양 | 동작 |
|---|---|
| ✋ 손바닥 펴기 | 펴는 순간 그 자리가 기준점. 이후 손바닥이 움직인 만큼 그리퍼가 따라감 |
| 🤏 핀치 (엄지·검지 붙이고 나머지 세 손가락 펴기) 0.3초 유지 | 이동 정지 후 집기 또는 놓기 한 번. 들고 있으면 놓기, 아니면 집기 |
| ✊ 주먹 | 추종 해제. 손을 옮긴 뒤 다시 펴면 그 자리에서 이어감 (마우스를 들어 옮기는 것과 같음) |
| 손 없음 / 그 외 모양 | 즉시 정지. 들고 있던 큐브는 놓지 않음 |

- 다음 핀치를 받으려면 손을 한 번 다시 펴야 한다. 핀치를 계속 쥐고 있어도 반복 작동하지 않는다.
- 집기·놓기 동작 중(약 2초)에는 손 입력을 받지 않는다.
- 오른쪽 패널 아래 지도는 위에서 본 작업대다. 화면 오른쪽 = 로봇의 오른쪽, 화면 위 = 로봇의 앞.

## 높이 직접 조절 (`--lift manual`)

핀치는 그리퍼만 여닫고, 엄지 위·아래로 로봇팔을 올리고 내린다. `models\gestures.pt`가 필요하다.

```powershell
.\.venv\Scripts\python.exe app.py --classifier trained --lift manual --object cube
```

| 손 모양 | 동작 |
|---|---|
| 👍 엄지 위 유지 | 올라간다 |
| 👎 엄지 아래 유지 | 내려간다. 물체를 잡을 높이에서 멈춘다 |
| 🤏 핀치 0.3초 유지 | 그 자리에서 그리퍼만 닫거나 연다. 다시 하려면 손을 한 번 편다 |

순서: 손 펴서 맞추기 → 👎 → 🤏 → 👍 → 손 펴서 이동 → 👎 → 🤏. 요청이 막히면 패널의 Robot 줄에 이유가 나온다.

| 표시 | 뜻 |
|---|---|
| `ALIGN FIRST` | 아래에 맞춘 물체가 없어 15cm보다 낮게 내려가지 않는다 |
| `RAISE TO MOVE` | 15cm보다 낮아 옆으로 움직이지 않는다. 먼저 올린다 |
| `LOWER FIRST` | 물체를 든 채 높이 있어 열지 않는다. 먼저 내린다 |
| `OPEN GRIPPER FIRST` | 빈 그리퍼가 닫혀 있다. 손을 폈다가 핀치해 연다 |
| `LOWEST` | 가장 낮은 높이다 |

## 안전 정지 (failsafe)

멈춘 이유가 패널의 Status 줄에 나온다. 어떤 경우에도 그리퍼를 스스로 열지 않는다.

| 표시 | 언제 | 다시 시작하는 방법 |
|---|---|---|
| `HOLD CAMERA LOST` | 0.5초 넘게 새 영상이 없음 | 카메라가 돌아오면 자동 재연결. 손을 0.3초 펴고 있으면 재개 |
| `HOLD HAND JUMP` | 손 위치가 순간적으로 튐 | 손을 0.3초 펴고 있으면 재개 |
| `LOCK HAND UNSTABLE` | 10초 안에 3번 튐 | `C` 또는 `R` |
| `LOCK HIT ...` | 잡을 대상이 아닌 물체, 바구니, 작업대에 닿음 | `C`(위로 빠져나온 뒤 계속) 또는 `R`(초기화) |
| `LOCK STUCK` | 손끝이 목표에서 3cm 넘게 밀림 | `C` 또는 `R` |

자동 방식에서 내려가는 중에 손을 0.5초 넘게 놓치면 하강을 취소하고 올라간다. `--player`를 주면 멈춘 이유가 `data/private/safety.csv`에 남는다. 시뮬레이터용이며 실제 로봇의 비상 정지를 대신하지 않는다.

## 키

| 키 | ① landmark_demo | ② follow_demo | ③ sim_keyboard | ④ app |
|---|---|---|---|---|
| Q | 종료 | 종료 | 종료 | 종료 |
| Esc | 종료 | 일시정지 | 일시정지 (P도 가능) | 일시정지 (로봇도 멈춤) |
| R | | 초기화 | 초기화 | 초기화 (로봇·큐브 원위치) |
| Enter | | | 시도 시작 | 시도 시작 |
| O | | | 다음 물체 | 다음 물체 |
| 1 / 2 / 3 | | | 전체 / 확대 / 측면 | 전체 / 확대 / 측면 |
| V | | | 전체 ↔ 확대 | 전체 ↔ 확대 |
| 방향키 / Space | | | 이동 / 집기·놓기 | |
| Shift + 방향키 | | | 기본 속도의 1/5로 이동 | |
| N / P | 관절 번호 / 좌표 출력 (`--lab`) | | | |

PyBullet 창을 한 번 클릭한 뒤 조작한다. Ctrl + 왼쪽 끌기로 회전하고 휠로 확대할 수 있다. 손이나 방향키와 화면 방향을 다시 맞추려면 **2**를 누른다. **3**은 손가락과 물체 사이의 높이를 확인할 때 쓴다. 측면에서 V를 누르면 확대 보기로 돌아간다.

손끝 아래 십자선은 빈손일 때 하늘색, 물체를 들면 주황색이다. 십자는 그리퍼 중심 바로 아래의 표면을 가리킨다. 물체를 집거나 놓는 자동 동작 중에는 잠시 사라진다. 색은 현재 집은 상태를 표시하므로 집기 성공 가능성을 나타내지는 않는다.

## 집을 물체 바꾸기

```powershell
.\.venv\Scripts\python.exe app.py --classifier trained --object duck
.\.venv\Scripts\python.exe app.py --classifier trained --object duck mug   # 동시에 3개까지
```

| 이름 | 물체 | 크기(앞뒤 × 쥐는 폭 × 높이, cm) |
|---|---|---|
| `cube` | 빨간 큐브 | 4 × 4 × 4 |
| `can` | 파란 캔 | 5 × 5 × 7 |
| `ball` | 축구공 | 5 × 5 × 5 |
| `jenga` | 젠가 블록 | 7 × 3 × 2 |
| `lego` | 레고 블록 | 4.1 × 4.1 × 3 |
| `duck` | 오리 | 6.6 × 4.6 × 6.2 |
| `mug` | 머그컵 | 5.5 × 3.7 × 4.5 |

실행 중에 `O`를 누르면 다음 물체로 바뀌고 장면이 초기화된다. 시도 중에는 바뀌지 않는다. 기록은 물체별로 따로 집계한다.

여러 개를 놓으면 핀치할 때 **그리퍼에서 가장 가까운 물체**를 집는다. 시도는 그중 하나만 운반해도 성공이고 `duck+mug`처럼 기록된다. `O`를 누르면 물체 하나와 초록 구역이 있는 장면으로 바뀐다. 기본 배치로 돌아가려면 옵션 없이 다시 실행한다.

큰 물체는 10cm 구역에 넣기 어렵다. 연습·시연에는 `--zone 14`로 구역을 넓힐 수 있다(10~16cm). 구역 크기는 기록에 남아 10cm 기록과 섞이지 않는다.

## 운반 기록 측정

기존 큐브 단독 기록과 비교하려면 `--object cube`를 붙인다.

```powershell
.\.venv\Scripts\python.exe app.py                          # 연습: 판정만 하고 저장하지 않음
.\.venv\Scripts\python.exe app.py --object cube --player P1 --hand right  # 측정: 시도마다 CSV에 저장
.\.venv\Scripts\python.exe sim\tasks.py                    # 참가자·손별 성공 수, 시간 중앙값, 실패 이유
```

`Enter`를 누르면 장면이 초기화되고 60초가 시작된다. 물체를 5cm 이상 들어 1초 유지한 뒤, 구역에 놓고 그리퍼가 빠진 다음 **물체 전체**가 2초 머물면 성공이다. 측정 중 `R`이나 `Q`는 실패 1회로 남고, 일시정지해도 60초는 계속 흐른다. 기록은 `data/private/trials.csv`에 저장되며 커밋되지 않는다. 이름 대신 `P1` 같은 참가자 코드만 받는다.

## 가상 카메라로 물체 찾기 (YOLO)

로봇 맞은편의 가상 카메라 사진에서 YOLO가 물체를 찾고, 그 결과로 집을 물체와 내려갈 높이를 정한다. 켜지 않으면 시뮬레이터가 아는 위치를 쓴다. 들었는지, 구역 안인지의 판정은 항상 시뮬레이터가 한다.

[릴리스](https://github.com/ROCKY12-SUNGEM/hand2arm/releases/tag/models-v1)에서 `objects.onnx`를 받아 `models` 폴더에 넣고 다음 중 하나로 실행한다.

```powershell
.\.venv\Scripts\python.exe sim\sim_keyboard.py --detector yolo
.\.venv\Scripts\python.exe app.py --classifier trained --detector yolo
```

1. `Robot camera`의 물체 상자를 왼쪽 클릭하면 대상을 고정한다(`LOCK`). 오른쪽 클릭하면 8cm 안에서 가장 가까운 대상을 자동 선택한다(`AUTO`). 클릭만으로 로봇이 이동하지 않는다.
2. PyBullet 창을 클릭하고 **2**를 누른 뒤 주황색 안내에 따라 손이나 방향키로 이동한다. 이동 방향은 2번 시점 기준이다. 키보드에서는 Shift를 함께 누르면 미세 이동한다.
3. 검출 중심에서 12mm 안으로 접근해 초록색 **READY**가 표시되면 핀치 또는 Space로 집는다. 집기 시작 시 선택 고정이 해제된다. 놓기는 기존과 같다. READY는 하강 허용 표시이며 집기 성공을 보장하지 않는다.

고정 중에는 같은 종류가 클릭 당시 위치에서 3cm 이내에 다시 검출되어야 한다. 대상이 사라지거나 점수가 0.50 미만이거나 장면 전송 후 0.5초가 지나면 새 집기를 차단한다. 초기화하거나 물체를 변경하면 이전 검출과 고정을 지운다. 이미 든 물체는 검출이 끊겨도 놓을 수 있다. 선택 창을 닫으면 앱도 종료된다.

모델을 직접 만들려면 아래 학습 절차를 진행한다.

```powershell
# 준비 (한 번만). 학습용 패키지가 앱의 OpenCV와 충돌하지 않게 가상환경을 따로 만든다. NVIDIA GPU 기준
python -m venv .venv-yolo
.\.venv-yolo\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv-yolo\Scripts\python.exe -m pip install ultralytics onnx onnxslim

.\.venv\Scripts\python.exe -m experiments.make_yolo_data          # 학습 사진 3,800장 자동 생성
.\.venv-yolo\Scripts\python.exe experiments\train_yolo.py         # 전이학습 → models/objects.onnx
.\.venv\Scripts\python.exe -m experiments.eval_yolo               # 시험 사진 평가
.\.venv\Scripts\python.exe app.py --classifier trained --object duck mug --detector yolo
```

시험 사진 400장의 물체 954개를 모두 맞게 찾았고 위치 오차는 중앙값 1.3mm, 최대 11mm다. **학습 사진과 같은 가상 장면**에서 잰 값이며 실제 사진에서의 성능이 아니다. `Robot camera` 창은 로봇 맞은편에서 보므로 좌우가 지도와 반대다.

[Ultralytics](https://github.com/ultralytics/ultralytics)와 이것으로 학습한 모델에는 AGPL-3.0이 적용된다. 모델은 릴리스에만 올리고, 사진은 올리지 않는다.

## 코랩에서 YOLO 학습하기

1. 코랩에서 [train_yolo.ipynb](experiments/train_yolo.ipynb)를 열고 GPU 런타임에 연결한다.
2. 왼쪽 파일 탭에서 아래 ZIP **하나**를 `/content`에 올린다. 업로드가 끝나면 **모두 실행**을 누른다. 이미 연결된 Drive에 ZIP이 있으면 2절의 `ZIP_PATH`에 경로를 지정해도 된다.
3. 마지막 셀에서 결과 ZIP을 내려받는다. 최적 가중치, ONNX, 학습 곡선, 에포크별 CSV, 설정과 시험 지표가 들어 있다. 기존 앱 모델은 그대로 유지된다.

| `data/derived/`의 업로드 파일 | 데이터 | 기본 학습 |
|---|---|---|
| `hand2arm_yolo_quick.zip` | 96장 | 1에포크, 실행 확인용 |
| `hand2arm_yolo.zip` | 3,800장 | 40에포크, 배치 32 |

묶음은 PyBullet 합성 이미지, YOLO 정답 파일, COCO 사전학습 가중치만 포함한다. 재생성하려면 위의 로컬 학습에 쓰인 `data/derived/objects/`와 `data/derived/yolo_runs/yolo11n.pt`가 있는 상태에서 다음 명령을 실행한다.

```powershell
.\.venv\Scripts\python.exe -m experiments.make_yolo_colab_zip
```

## 학습용 좌표 모으기

```powershell
.\.venv\Scripts\python.exe vision\collect.py --player P1 --hand right  # 직접 수집
.\.venv\Scripts\python.exe -m experiments.convert_hagrid              # 공개 자료 변환 (인터넷 필요)
```

수집할 때는 `1`~`4`로 라벨을 고르고 `Space`를 누른다. 2초 준비 후 5초 동안 25개를 모으며, `S`로 저장하고 `D`로 버린다. 손마다 라벨별 3구간을 권장한다. 결과는 각각 `data/private/landmarks.csv`와 `data/derived/hagrid/landmarks.csv`에 저장되고 커밋되지 않는다.

- 좌표는 정규화하지 않은 원본(0~1)이다. 거리를 재기 전에 `width`, `height`를 곱해야 한다.
- HaGRID에는 z가 없어 빈칸이다. 두 자료를 함께 쓰려면 x, y만 사용한다.
- 직접 수집한 영상은 좌우 반전 후 인식한 좌표이고, HaGRID는 반전하지 않은 사진이다.
- HaGRID는 CC BY-SA 4.0을 고친 [자체 라이선스](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf)를 쓴다. 가공한 자료를 공개하려면 출처 표시와 동일 조건 공유가 필요하다.

## 손 모양 모델 학습

```powershell
.\.venv\Scripts\python.exe vision\train.py pretrain --epochs 50  # HaGRID 사전학습 → models/hagrid.pt
.\.venv\Scripts\python.exe vision\train.py finetune        # 직접 수집한 자료로 이어 학습 → models/finetuned.pt
.\.venv\Scripts\python.exe vision\train.py test            # HaGRID test 평가
.\.venv\Scripts\python.exe vision\train.py webcam          # 직접 수집한 좌표로 손별 평가 (학습하지 않음)
.\.venv\Scripts\python.exe app.py --classifier trained     # finetuned.pt가 있으면 그것을, 없으면 hagrid.pt를 사용
```

**학습 과정 보기** — 학습하면 에포크별 손실, 정확도, macro F1이 `data/derived/training/`에 CSV와 PNG로 남는다.

```powershell
.\.venv\Scripts\python.exe vision\train.py pretrain --epochs 50 --no-save  # 가중치는 그대로 두고 기록만 남김
.\.venv\Scripts\python.exe vision\curves.py                               # 저장된 기록과 YOLO 기록을 다시 그림
```

`train_loss`와 `val_loss`는 드롭아웃과 자료 늘리기를 끄고 같은 조건에서 잰 값이라 바로 비교할 수 있다. label smoothing 때문에 손실은 0이 아니라 0.201(4종 기준)까지만 내려간다. YOLO의 학습 손실은 자료 늘리기를 켠 채 잰 값이라 검증 손실보다 큰 것이 정상이다.

**노트북으로 분석하기** — VS Code에서 `vision/train.ipynb`를 열고 커널로 `.venv`를 고른다. 노트북은 `models/`의 가중치를 바꾸지 않는다. 처음 한 번만 다음을 설치한다.

```powershell
.\.venv\Scripts\python.exe -m pip install -c requirements.txt ipykernel
```

코랩에서 열 때는 아래 명령으로 묶음을 만들고, 노트북 첫 셀에서 `data/derived/hand2arm_colab.zip`을 올린다. 코드나 모델이 바뀌면 다시 만든다. 직접 수집한 좌표는 들어가지 않는다. HaGRID 좌표가 들어 있으므로 묶음을 공개하지 않는다.

```powershell
.\.venv\Scripts\python.exe -m experiments.make_colab_zip
```

`webcam`은 기본 방식, 학습 모델, `app.py`의 최종 판정(손끝 거리와 점수 검사 포함)을 손별로 비교하고 손 미검출률을 따로 보여 준다. 손이 한 번도 잡히지 않은 구간은 저장되지 않으므로 미검출률에 들어가지 않는다.

HaGRID test(1,600개, 학습에 없는 사람)에서 macro F1은 모델만 재면 0.992, 손끝 거리와 점수 검사까지 하는 앱 판정으로는 0.950이다(핀치 400개 중 72개 놓침). `test`는 모델만 잰 값을 출력한다. 정면 손 사진에서 잰 값이며 웹캠 성능이 아니다. 옆으로 돌린 핀치는 거의 인식하지 못한다. 가중치는 저장소에 없으므로 각자 학습해서 만든다.

**추가 제스처 모델(선택)** — 앞의 기본 변환(`experiments.convert_hagrid`)을 먼저 마쳐야 한다. 조작용 4종에 브이(`peace`), 엄지 위(`like`), 엄지 아래(`dislike`), 검지(`one`), 세 손가락(`three`), 락(`rock`), 전화(`call`)를 더한 11종을 구분한다. 추가 7종은 화면에 이름만 표시하고 **로봇은 정지**한다. 단, `--lift manual`에서는 엄지 위·아래로 높이를 조절한다. HaGRID test(2,720개) macro F1은 0.987이다. 웹캠에서는 조작용 4종만 측정했고(한 명, 900개, macro F1 0.971), 추가 7종의 정확도는 재지 않았다.

```powershell
.\.venv\Scripts\python.exe -m experiments.convert_hagrid --gestures               # 추가 제스처 좌표 변환 (인터넷 필요)
.\.venv\Scripts\python.exe vision\train.py gestures --epochs 50                    # → models/gestures.pt
.\.venv\Scripts\python.exe app.py --classifier trained --model models\gestures.pt
```

## 카메라 없이 하는 검사

```powershell
.\.venv\Scripts\python.exe tests\test_follow.py -v           # 인식 규칙·추종 제어 테스트 24개
.\.venv\Scripts\python.exe tests\test_sim.py -v              # 시뮬레이터 테스트 12개 (창 없음)
.\.venv\Scripts\python.exe tests\test_tasks.py -v            # 운반 판정·기록 테스트 15개
.\.venv\Scripts\python.exe tests\test_objects.py -v          # 물체별 운반 테스트 10개
.\.venv\Scripts\python.exe tests\test_detector.py -v         # 물체 인식 테스트 11개 (모델이 없으면 3개 건너뜀)
.\.venv\Scripts\python.exe tests\test_data.py -v             # 수집·변환 테스트 7개
.\.venv\Scripts\python.exe tests\test_preprocess.py -v       # 정규화 테스트 7개
.\.venv\Scripts\python.exe tests\test_model.py -v            # 모델·학습·평가 테스트 16개
.\.venv\Scripts\python.exe tests\test_manual.py -v           # 수동 높이 조작 테스트 15개
.\.venv\Scripts\python.exe tests\test_safety.py -v           # 안전 정지 테스트 16개
.\.venv\Scripts\python.exe vision\collect.py --check          # 수집 검사: 빈 화면 → 표본 0개
.\.venv\Scripts\python.exe vision\landmark_demo.py --check    # 모델 검사: 빈 화면 → STOP
.\.venv\Scripts\python.exe app.py --check                     # 통합 검사: 빈 화면 → 로봇 정지
```

## 초기 명령 표시 데모

`landmark_demo.py`(--lab 없이)는 MediaPipe 기본 제스처를 명령 글자로 보여 주는 초기 데모다. 로봇 조작과는 연결되어 있지 않다.

| 손 모양 | 명령 |
|---|---|
| ☝️ 검지 위 | LEFT |
| ✌️ V | RIGHT |
| 👍 엄지 위 | FORWARD |
| 👎 엄지 아래 | BACKWARD |
| ✋ 손바닥 / 그 외 / 손 없음 | STOP |

## 파일별 역할

| 파일 | 역할 |
|---|---|
| `vision/landmark_demo.py` | 손 관절 21개 표시, MediaPipe 기본 제스처 → 명령(LEFT, RIGHT, FORWARD, BACKWARD, STOP). `--lab`은 좌표 관찰 모드 |
| `vision/hand_input.py` | 인식 결과를 제어용 메시지(HandFrame)로 변환. 기본 분류와 좌표 규칙으로 `palm / pinch / fist / no_gesture` 판정 |
| `control/follow.py` | 손 위치 추종 상태기계. 기준점, 주먹 클러치, 핀치 유지 후 집기·놓기 1회, 입력이 끊기면 정지 |
| `control/safety.py` | 안전 정지. 멈춘 이유를 모아 일시 정지(HOLD)와 잠금(LOCK)을 판단 |
| `vision/camera.py` | 웹캠을 별도 스레드에서 읽고, 끊기면 자동으로 다시 연결 |
| `vision/follow_demo.py` | 웹캠 + 추종 제어를 PyBullet 없이 가짜 그리퍼로 확인 |
| `app.py` | 통합 실행: 웹캠 손동작 → 추종 제어 → PyBullet Panda. 오른쪽 패널에 인식 상태와 위에서 본 작업대 표시 |
| `sim/objects.py` | 집을 물체 7종의 모양·크기·방향. 한 줄을 추가하면 새 물체가 된다 |
| `sim/robot.py` | PyBullet Panda 장면(물체, 목표 구역)과 명령 실행. 화면 속도 → 손끝 목표 위치 → 역기구학, 집기·놓기 순서 진행, 물체 높이로 잡음 판정 |
| `sim/camera.py`, `sim/detector.py`, `sim/vision_pick.py`, `sim/pick_view.py` | 가상 카메라, YOLO 물체 인식(별도 프로세스), 자동 선택과 클릭 고정 |
| `sim/sim_keyboard.py` | 카메라 없이 방향키·Space로 큐브 운반 시험 (손 추종과 같은 명령 형식) |
| `sim/tasks.py` | 집기·운반 자동 판정, 시도별 CSV 기록과 요약 |
| `vision/collect.py` | 웹캠으로 라벨별 손 좌표 수집 (영상은 저장하지 않음) |
| `vision/landmark_csv.py` | 직접 수집한 자료와 공개 자료가 함께 쓰는 CSV 형식 |
| `vision/preprocess.py` | 좌표 정규화: 픽셀 변환 → 손목 원점 → 손 크기로 나눔 → 42개. 학습과 실시간이 함께 사용 |
| `vision/model.py`, `vision/train.py` | 분류 MLP(42 → 128 → 64 → 4)와 사전학습·파인튜닝·평가 |
| `vision/train.ipynb` | 학습 과정 분석 노트북: 자료, 에포크별 곡선, 설정 비교, 틀린 표본, 기존 규칙과 비교 |
| [`experiments/train_yolo.ipynb`](experiments/train_yolo.ipynb) | 코랩에서 YOLO11n 물체 검출 모델 학습, 시험 평가, ONNX 변환 및 다운로드 |
| `vision/curves.py` | 에포크별 손실·정확도 기록과 그래프 |
| `vision/classifier.py` | 학습한 모델을 `app.py`에 연결. 손끝이 떨어져 있으면 핀치를 받지 않는 보조 검사 포함 |
| `experiments/export_results.py` | 웹캠 측정 결과를 날짜와 손 좌표를 빼고 `results/`로 내보냄 |
| `experiments/convert_hagrid.py` | [HaGRIDv2](https://github.com/hukenovs/hagrid) 손 좌표를 우리 라벨 4종의 CSV로 변환 |
| `tests/test_follow.py` | 웹캠 없이 도는 단위 테스트 (안전 규칙 24개) |
| `tests/test_sim.py` | 창 없이(DIRECT) 도는 시뮬레이터 테스트 (이동, 경계, 운반, 제어기, 시점과 조작 안내 12개) |
| `tests/test_objects.py` | 물체 7종의 실제 운반, 두 물체 골라 집기, 물체 바꾸기, 예전 기록 보존과 테이블 배치 테스트 10개 |
| `tests/test_detector.py` | 가상 카메라, 선택, 검출 만료와 집기 연결 테스트 11개 |
| `tests/test_tasks.py` | 판정 규칙, 구역 크기, 기록 저장, 실제 운반 판정 테스트 15개 |
| `tests/test_data.py` | 좌표 수집, CSV 저장, HaGRID 변환 테스트 7개 |
| `tests/test_model.py` | 모델 저장, 학습, 파인튜닝, 웹캠 평가, 추가 제스처, 학습 기록, 제어 연결 테스트 16개 |
| `tests/test_manual.py` | 수동 높이 조작 테스트 15개 |
| `tests/test_safety.py` | 카메라 끊김, 위치 튐, 충돌·밀림을 일부러 만드는 안전 정지 테스트 16개 |
| `tests/test_preprocess.py` | 정규화 테스트 7개 (위치·거리·화면 비율이 달라도 같은 결과) |
| `experiments/` | 공개 XR 손 제스처 데이터([travis-moore/egocentric-xr-hand-gestures](https://huggingface.co/datasets/travis-moore/egocentric-xr-hand-gestures), CC BY 4.0) 분석 스크립트. 데이터는 저장소에 없으며 따로 내려받는다 |
| `check_env.py` | 카메라와 GUI 없이 설치 상태 검사 |

## 문제 해결

| 증상 | 해결 |
|---|---|
| 화면이 검게 나옴 | Zoom 등 카메라를 쓰는 앱을 끄고 다시 실행, 또는 `--camera 1` |
| `모델 파일을 내려받아 이 위치에 두세요` | `gesture_recognizer.task`가 `vision\` 안이 아니라 폴더 최상위에 있어야 함 |
| mediapipe 설치 실패 | Python 버전 확인 (`python --version`) 후 조원과 같은 버전으로 가상환경 재생성 |
| 사용자 폴더 이름이 한글 | 영문 경로(예: `D:\dev\hand2arm`)에서 작업 |
| `can't open file` | 프로젝트 폴더에서 실행했는지 확인 |
| PyBullet 창에서 키가 안 먹음 | 창을 한 번 클릭. `app.py`는 웹캠 창에서 눌러도 됨 |
| 핀치가 잘 안 잡힘 | 나머지 세 손가락을 확실히 펴고 손바닥을 카메라 쪽으로. 패널의 `ratio 4-8`이 0.20 이하인지 확인 |
| 큐브를 못 집음 | 십자를 큐브 중심 위에 맞춘 뒤 핀치. 큐브가 엉뚱한 곳에 있으면 R |
