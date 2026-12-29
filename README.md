# Hand2Arm

웹캠 앞에서 손을 움직이면 시뮬레이터 속 로봇팔이 따라오고, 엄지와 검지를 맞대면 물체를 집습니다. 장갑이나 센서 없이 **웹캠 한 대**로 조작합니다.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-손_관절-0097A7?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-손_모양_모델-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![YOLO11n](https://img.shields.io/badge/YOLO11n-물체_인식-6D28D9?style=flat-square)
![PyBullet](https://img.shields.io/badge/PyBullet-Franka_Panda-1F2937?style=flat-square)

![테이블 위의 로봇팔, 물체 7종, 바구니 3개](assets/scene.png)

SUNGEM 스터디 프로젝트입니다. 로봇은 PyBullet 시뮬레이터에서만 움직이며, 실물 로봇은 다루지 않습니다.

[조작 방법](#조작-방법) · [동작 원리](#동작-원리) · [결과](#결과) · [빠른 시작](#빠른-시작) · [학습한 모델](#학습한-모델) · [한계](#한계) · [자세한 사용법](USAGE.md)

## 조작 방법

| 손 모양 | 로봇 동작 |
|---|---|
| ✋ 손 펴기 | 손이 움직이는 방향으로 따라감 |
| 🤏 엄지와 검지 맞대기 (핀치) | 0.3초 유지하면 멈춘 뒤 물체를 집거나 놓음 |
| ✊ 주먹 | 따라가기를 멈춤 |
| 그 외 모양, 손이 안 보임 | 바로 정지. 들고 있는 물체는 놓지 않음 |

높이까지 직접 조절하려면 `--lift manual`을 붙입니다. 이때 핀치는 그리퍼만 여닫고, 👍 엄지 위로 올리고 👎 엄지 아래로 내립니다.

### 안전 정지

문제가 생기면 로봇이 스스로 멈춥니다. 어떤 경우에도 들고 있는 물체를 놓지 않습니다.

| 상황 | 다시 시작하는 방법 |
|---|---|
| 카메라 영상이 끊김 | 자동으로 다시 연결된 뒤 손을 펴기 |
| 손 위치가 갑자기 튐 | 손을 다시 펴기. 반복되면 `C`(계속) 또는 `R`(초기화) |
| 다른 물체나 작업대에 부딪히거나 팔이 밀림 | `C` 또는 `R` |

## 동작 원리

```mermaid
flowchart LR
    A[웹캠] --> B[MediaPipe<br/>손 관절 21개]
    B --> C[손 모양 구분<br/>직접 학습한 MLP]
    C --> S[안전 정지 검사]
    S --> D[추종 제어]
    D --> E[PyBullet<br/>로봇팔]
    F[가상 카메라<br/>YOLO, 선택 기능] --> E
```

1. **손 찾기**: MediaPipe가 웹캠 영상에서 손 관절 21개의 위치를 찾습니다.
2. **손 모양 구분**: 직접 학습한 모델이 관절 위치를 보고 손 모양을 판단합니다.
3. **물체 찾기**: YOLO가 시뮬레이터 속 카메라 화면에서 물체의 종류와 위치를 찾습니다. 필요할 때 켜는 기능입니다.
4. **로봇 움직이기**: 손의 움직임과 손 모양에 따라 로봇팔이 이동하고, 집고, 놓습니다.

## 결과

| 항목 | 결과 |
|---|---|
| 웹캠으로 큐브 옮기기 (학습 모델) | 왼손 4/4 (중단 포함 4/6), 오른손 4/4 |
| 손 모양 인식, 모델만 (학습에 없는 763명의 손 1,600개) | macro F1 0.992 (1이 만점), 핀치 400개 중 4개 놓침 |
| 손 모양 인식, 앱 판정 (같은 손 1,600개) | macro F1 0.950, 핀치 400개 중 72개 놓침 |
| 물체 인식 (시뮬레이터 시험 사진 400장) | 물체 954개를 모두 찾음. 없는 물체를 찾은 경우 0개, 종류를 잘못 안 경우 0개. 위치 오차 중앙값 1.3mm |

- **앱 판정**은 모델의 답에 손끝 거리 검사(손 크기의 0.20배 이하만 핀치)와 점수 기준(0.60 이상)을 더한 것으로, 로봇을 실제로 움직이는 값입니다. 손끝이 닿기 직전의 손을 핀치로 받지 않는 대신, 손끝을 덜 붙인 핀치를 놓칩니다.
- **중단**은 도중에 `R`로 초기화하거나 종료한 시도입니다. 기록 프로그램은 실패로 저장하며, 왼손 2번은 조작하던 사람이 스스로 멈춘 것입니다.
- 웹캠 결과는 모두 **한 사람**이 잰 값입니다.
- 물체 인식은 학습 사진과 같은 가상 장면에서 잰 값이라 실제 사진에서의 성능과 다를 수 있습니다. 시험 사진에는 바구니가 없으며, 바구니가 있는 작업대에서는 모서리를 물체로 잘못 찾을 때가 있습니다.
- 웹캠 운반 기록과 손 모양 300개의 판정은 [results/](results/README.md)에 있습니다.

### 기존 방식과 비교

기존 방식은 MediaPipe 기본 분류에 손끝 거리 규칙을 더한 것입니다. 웹캠으로 모은 핀치 150개와 정지 손 모양(`no_gesture`) 150개를 두 방식에 똑같이 넣었습니다. 학습 모델은 앱 판정으로 쟀습니다.

| 항목 | 기존 방식 | 학습 모델 |
|---|---|---|
| 맞힌 수 | 273 / 300 | **294 / 300** |
| 다른 손을 핀치로 오인 | 0 / 150 | 0 / 150 |
| 핀치를 놓침 | 6 / 150 | 6 / 150 |
| 정지 손 모양을 주먹으로 봄 | 21 / 150 | 0 / 150 |
| 주먹과 정지를 하나로 묶어 맞힌 수 | 294 / 300 | 294 / 300 |
| 큐브 옮기기, 왼손 (성공 시간 중앙값) | 4/4, 12.0초 | 4/4 (중단 포함 4/6), 13.1초 |
| 큐브 옮기기, 오른손 (성공 시간 중앙값) | 4/4, 12.3초 | 4/4, 13.0초 |

- 맞힌 수의 차이 21개는 모두 기존 방식이 정지 손 모양을 주먹으로 본 경우입니다. 기본 조작(`--lift auto`)에서는 주먹과 정지 모두 로봇을 멈추므로 **로봇의 동작은 같습니다.** 핀치를 놓친 수도 같습니다.
- 큐브 하나를 옮기는 일에서도 뚜렷한 차이가 없었습니다. 손마다 기존 방식을 먼저 재고 학습 모델을 나중에 재서, 순서의 영향이 섞였을 수 있습니다.
- 학습 모델만으로는 손끝이 닿기 직전의 손과 핀치를 잘 구분하지 못해, 앱에서 손끝 거리를 한 번 더 확인합니다.

## 빠른 시작

Windows x64와 Python 3.13 기준이며 GPU는 필요 없습니다. PyBullet을 빌드하려면 Visual Studio 2022의 C++ 빌드 도구가 필요합니다. 자세한 절차는 [설치 안내](USAGE.md#설치)에 있습니다.

```powershell
git clone https://github.com/ROCKY12-SUNGEM/hand2arm.git
cd hand2arm
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task" -OutFile "gesture_recognizer.task"
.\.venv\Scripts\python.exe check_env.py
```

학습 없이 기존 방식으로 바로 실행할 수 있습니다. 종료는 `Q`, 초기화는 `R`입니다.

```powershell
.\.venv\Scripts\python.exe app.py --object cube
```

웹캠 없이 키보드로도 움직여 볼 수 있습니다. 방향키로 이동하고 `Space`로 집거나 놓습니다.

```powershell
.\.venv\Scripts\python.exe sim\sim_keyboard.py
```

### 학습한 모델로 실행

손 모양 모델은 저장소에 없어 아래 순서로 직접 만들어야 합니다. 물체 인식 모델 `objects.onnx`는 [릴리스](https://github.com/ROCKY12-SUNGEM/hand2arm/releases/tag/models-v1)에서 받아 `models` 폴더에 넣으면 됩니다.

```powershell
.\.venv\Scripts\python.exe -m experiments.convert_hagrid    # 공개 자료 변환 (인터넷 필요)
.\.venv\Scripts\python.exe vision\train.py pretrain --epochs 50   # 학습 → models/hagrid.pt
.\.venv\Scripts\python.exe app.py --classifier trained --object cube
```

| 하고 싶은 것 | 추가할 옵션 | 필요한 모델 |
|---|---|---|
| 높이 직접 조절 | `--classifier trained --lift manual` | [`gestures.pt`](USAGE.md#손-모양-모델-학습) |
| YOLO로 물체 찾기 | `--detector yolo` | [`objects.onnx`](USAGE.md#가상-카메라로-물체-찾기-yolo) |
| 물체 고르기 (3개까지) | `--object duck mug` | 없음 |
| 시도 결과 저장 | `--player P1 --hand right` | 없음 |

`--object`를 빼면 물체 7종과 바구니 3개가 있는 작업대로 시작합니다.

## 학습한 모델

### 손 모양 인식

MediaPipe의 기본 손 모양에는 집기에 쓸 핀치가 없어 모델을 직접 학습했습니다. 사진 대신 관절 좌표만 쓰기 때문에 모델이 작고, GPU 없이도 실행됩니다.

| 항목 | 값 |
|---|---|
| 자료 | [HaGRIDv2](https://github.com/hukenovs/hagrid) 손 좌표 11,200개. 학습·검증·시험에 서로 다른 사람을 사용 |
| 입력 | 관절 21개의 x·y. 손목을 원점으로 옮기고 손 크기로 나눔 |
| 모델 구조 | MLP 42 → 128 → 64 → 손 모양 4종 |
| 학습 | 50에포크, 배치 128, AdamW, 학습률 0.002 (cosine) |
| 자료 늘리기 | 좌우 반전, ±30도 회전, 작은 떨림, 손끝이 닿기 직전의 손 |

![손 모양 모델의 에포크별 손실과 정확도](assets/training-hand.png)

검증 점수가 가장 좋았던 39번째 에포크를 골랐습니다. 정확도는 학습 99.6%, 검증 99.4%로 차이가 작아 과적합 징후가 보이지 않습니다.

### 물체 인식

공개 모델 YOLO11n을 큐브, 캔, 축구공, 젠가, 레고, 오리, 머그컵을 찾도록 추가로 학습했습니다. 사진 3,800장과 정답은 시뮬레이터로 자동 생성했습니다.

![YOLO가 찾은 물체 7종과 집을 대상으로 고른 오리](assets/yolo-select.png)

<details>
<summary>학습 설정, 그래프, 물체별 위치 오차</summary>

| 항목 | 값 |
|---|---|
| 시작 모델 | YOLO11n (COCO로 미리 학습됨) |
| 사진 수 (학습 / 검증 / 시험) | 3,000 / 400 / 400장 |
| 학습 | 40에포크, 배치 32, 입력 크기 416 |
| 앱에서 실행 | ONNX로 변환해 OpenCV로 실행 |

![YOLO의 에포크별 손실과 mAP](assets/training-yolo.png)

| 물체 | 찾은 수 / 정답 | 오차 중앙값 | 95%가 이 값 이내 |
|---|---|---|---|
| 큐브 | 156 / 156 | 0.6mm | 1.3mm |
| 캔 | 135 / 135 | 1.2mm | 3.2mm |
| 축구공 | 128 / 128 | 0.3mm | 0.9mm |
| 젠가 | 138 / 138 | 1.0mm | 1.6mm |
| 레고 | 151 / 151 | 2.7mm | 3.6mm |
| 오리 | 124 / 124 | 4.2mm | 10.4mm |
| 머그컵 | 122 / 122 | 4.0mm | 8.4mm |

오차는 똑바로 놓여 있고 로봇이 들고 있지 않은 물체만 쟀습니다.

</details>

학습 과정은 노트북으로도 볼 수 있습니다: [손 모양 모델](vision/train.ipynb), [YOLO](experiments/train_yolo.ipynb)

## 폴더 구조

| 위치 | 내용 |
|---|---|
| `app.py` | 웹캠, 제어, 시뮬레이터를 합친 실행 파일 |
| `vision/` | 카메라, 손 인식, 좌표 수집, 손 모양 모델 학습 |
| `control/` | 손 추종 제어, 안전 정지 |
| `sim/` | 로봇팔과 물체, YOLO 물체 인식, 운반 자동 채점 |
| `experiments/` | 공개 자료 변환, YOLO 학습과 평가 |
| `results/` | 웹캠 측정 결과 CSV |
| `tests/` | 웹캠 없이 도는 자동 테스트 133개 |

파일별 설명은 [USAGE.md](USAGE.md#파일별-역할)에 있습니다.

## 한계

- 손을 옆으로 기울이면 인식이 잘 안 됩니다.
- 손끝을 확실히 붙이지 않으면 핀치를 놓칠 수 있습니다.
- 바구니 모서리를 물체로 잘못 찾을 때가 있습니다.
- 바구니에 놓을 때 중심에서 좌우로 1cm만 빗나가도, 벌린 손가락이 벽에 닿아 `LOCK HIT BASKET`으로 멈출 수 있습니다. `C`를 누르면 이어서 할 수 있습니다.
- 바구니가 있는 작업대는 웹캠으로 오른손 운반 1회만 기록했습니다.
- 안전 정지 중 웹캠 실행에서 작동이 기록된 것은 바구니 충돌뿐입니다. 카메라 끊김과 손 위치 튐은 자동 테스트로만 확인했습니다.
- 안전 정지는 시뮬레이터용이며 실제 로봇의 비상 정지를 대신하지 않습니다.

## 라이선스

Copyright (C) 2026 dyuun1127

이 저장소의 코드와 문서는 [AGPL-3.0](LICENSE)으로 공개합니다. 누구나 쓰고 고칠 수 있지만, 고친 것을 배포하거나 네트워크 서비스로 제공할 때는 소스 코드도 같은 라이선스로 공개해야 합니다. YOLO 학습 코드가 AGPL-3.0인 Ultralytics를 사용하므로 저장소 전체를 같은 라이선스로 맞췄습니다.

아래 자료는 저장소에 넣지 않았으며 각자의 라이선스를 따릅니다. YOLO로 학습한 `objects.onnx`만 릴리스에 AGPL-3.0으로 올립니다.

| 자료 | 쓰는 곳 | 라이선스 |
|---|---|---|
| [Ultralytics YOLO11n](https://github.com/ultralytics/ultralytics) | 물체 인식 학습. 이것으로 학습한 모델 포함 | AGPL-3.0 |
| [HaGRIDv2](https://github.com/hukenovs/hagrid) | 손 모양 모델의 학습 자료 | [자체 라이선스](https://github.com/hukenovs/hagrid/blob/master/license/en_us.pdf) (CC BY-SA 4.0을 고친 것) |
| [egocentric-xr-hand-gestures](https://huggingface.co/datasets/travis-moore/egocentric-xr-hand-gestures) | 손 모양 분석 실험 | CC BY 4.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | 손 관절 인식 | Apache-2.0 |
| [PyBullet](https://github.com/bulletphysics/bullet3) | 시뮬레이터 | zlib. 함께 설치되는 Franka Panda 모델은 Apache-2.0 |

웹캠 영상은 저장하지 않습니다. 수집한 손 좌표, HaGRID를 변환한 자료, 손 모양 모델은 올리지 않습니다. 측정 결과는 날짜와 좌표를 빼고 공개합니다.
