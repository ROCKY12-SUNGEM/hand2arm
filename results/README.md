# 측정 결과

[README](../README.md#결과)에 적은 웹캠 결과의 원본입니다. 모두 한 사람(`P1`)이 쟀습니다. 측정 날짜와 시각, 손 관절 좌표는 뺐습니다.

## `trials.csv`: 큐브 옮기기

| 열 | 뜻 |
|---|---|
| `order` | 전체 측정 순서 |
| `session` | 측정한 날의 묶음. README의 비교는 2번 |
| `pinch_limit` | 핀치로 인정하는 손끝 거리 기준 (손 크기의 배수) |
| `classifier` | `baseline`은 기존 방식, `hagrid`는 학습 모델 |
| `trial` | 같은 조건에서 몇 번째 시도인지 |
| `success`, `seconds` | 성공이면 1, 걸린 시간(초) |
| `reason` | 실패 이유. `reset`과 `quit`은 도중에 스스로 멈춘 시도 |
| `grab_misses`, `drops`, `zone_misses` | 집기 실패, 떨어뜨림, 구역 밖에 놓은 횟수 |

안전 정지 기능을 넣기 전에 잰 기록입니다.

## `webcam_predictions.csv`: 손 모양 300개

핀치 기준을 0.20으로 정한 뒤 새로 모은 핀치 150개와 정지 손 모양 150개입니다.

| 열 | 뜻 |
|---|---|
| `clip`, `frame` | 녹화 구간과 그 안의 순서. 한 구간의 25개는 서로 비슷한 자세 |
| `label` | 정답 |
| `baseline` | 기존 방식의 판정 |
| `trained_app` | 학습 모델에 손끝 거리와 점수 검사를 더한 앱 판정 |

이 파일들은 [export_results.py](../experiments/export_results.py)로 만들었습니다. 손 좌표를 공개하지 않으므로 판정을 처음부터 다시 계산할 수는 없습니다.
