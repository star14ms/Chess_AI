# 2026-12-23 · Supervised · 256x19-conv73 (resume, LR 1e-5)

| 항목 | 값 |
|---|---|
| 단계 | Supervised. [2026-12-13 run](../2026-12-13_supervised_256x19-conv73/README.md)의 epoch 19 체크포인트에서 이어서 학습 |
| 시작 | 2026-12-23 07:33 (Kaggle, `outputs/supervised_train/2026-12-23/07-33-03`) |
| 코드 | `main` @ `3a56391` 이후 (정확도 지표 수정 `b8984cd`, epoch 버그 수정 `1231a22` 포함) |
| 바꾼 것 | `learning_rate=1e-5`, `resume_reset_training_state=True`, `max_time=42600`. 데이터, 비율, 아키텍처는 이전 run과 같음 |
| 소요 | epoch 20~38 (19 epoch), 11:19:13. epoch당 34.5분 → 37.5분으로 점점 느려짐. `max_time`에 걸려 종료 |
| 최종 체크포인트 | `model_final_epoch_38_val_0.3063_acc_90.77.pth` (Kaggle output, 아직 로컬로 받지 않음) |

## 파일

| 파일 | 내용 |
|---|---|
| `kaggle_log.txt` | Kaggle 노트북 전체 출력 (`kaggle kernels output`이 받은 원본, JSON lines 형식) |
| `metrics.csv` | epoch별 지표. source별 train/val 정확도 포함 |
| `learning_curve.png` | 학습 코드가 그린 곡선. epoch 1~19는 옛 정확도 정의라 epoch 20에서 계단이 생김 |
| `overrides.yaml` | Kaggle 명령의 hydra override |

정확도는 이번 run부터 새 정의를 씁니다. 학습하는 수만 세고, 인정되는 수면 모두 정답입니다. 그래서 `acc by source`의 m1이 `mate-move ok`와 같습니다.

## 결과

| epoch | val loss | val attacker ok | val mate-move ok | train attacker ok | train pol | val pol |
|---:|---:|---:|---:|---:|---:|---:|
| 19 (이전 run, LR 1e-4) | 0.4121 | 97.49 | 99.28 | 96.16 | 0.3686 | 0.4075 |
| 20 | 0.3254 | 98.37 | 99.70 | 97.62 | 0.2965 | 0.3234 |
| 22 | 0.3136 | 98.49 | 99.74 | 98.27 | 0.2665 | 0.3121 |
| 26 | 0.3124 | 98.52 | 99.75 | 98.66 | 0.2479 | 0.3109 |
| 30 | 0.3230 | 98.55 | 99.75 | 98.82 | 0.2383 | 0.3209 |
| 34 | 0.3079 | 98.54 | 99.77 | 98.90 | 0.2321 | 0.3064 |
| 38 | **0.3063** | 98.49 | 99.75 | 98.95 | 0.2278 | 0.3044 |

source별 정확도, train / val (%):

| epoch | m3 | m4 | m5 | m6plus | tactics (endgame) |
|---:|---|---|---|---|---|
| 20 | 94.4 / 93.6 | 92.4 / 89.3 | 92.5 / 86.2 | 92.9 / 81.6 | 78.9 / 79.9 |
| 26 | 96.7 / 94.0 | 96.7 / 89.7 | 97.8 / 85.0 | 97.7 / 81.1 | 81.2 / 81.0 |
| 38 | 97.4 / 93.9 | 97.9 / 89.6 | 98.8 / 83.0 | 98.8 / 80.0 | 82.3 / 81.4 |

해석:
- **LR을 내린 효과는 첫 2 epoch에 다 나왔습니다.** val attacker ok가 97.49 → 98.49%(epoch 22)로 오른 뒤 98.5% 근처에서 멈췄습니다. mate-in-1은 99.75%입니다.
- **epoch 22 이후는 외우는 쪽으로 가고 있습니다.** train은 계속 오르는데(attacker ok 98.27 → 98.95, pol loss 0.267 → 0.228) val은 제자리입니다.
- **m4, m5에서 과적합이 뚜렷합니다.** m4는 train과 val 차이가 8.3%p이고, m5는 차이가 15.8%p인 데다 val이 86.2 → 83.0으로 오히려 떨어졌습니다. 두 소스는 epoch마다 2~4번씩 반복되므로(m5는 두 run을 합쳐 약 150회) 이미 외운 상태입니다.
- m3(차이 3.5%p)와 tactics(0.9%p)는 아직 건강합니다.
- value는 안정적입니다. val value loss가 0.0015 안팎이고, 이전 run에서 보이던 튀는 구간도 사라졌습니다.
- 방어 측 정답률(`defender exact`)은 학습하지 않으므로 train 기준 58 → 48%로 계속 내려갑니다. 예상한 대로입니다.
- LR은 1e-5에서 더 내려가지 않았습니다. val loss가 가끔씩 최저치를 새로 써서(epoch 38) 스케줄러가 움직이지 않았습니다.

## 결론
- **지금 데이터로는 supervised를 더 돌려도 val이 오르지 않습니다.** 이 체크포인트가 이 데이터 구성에서의 최종 결과입니다.
- **history plane 문제는 그대로입니다.** 입력이 FEN 하나뿐이라 history가 비어 있습니다. RL에 쓰기 전에 해결해야 합니다. 자세한 내용: [2026-12-13 이슈 1](../2026-12-13_supervised_256x19-conv73/README.md#1-history-plane이-비어-있는-입력으로만-학습됨)
- 데이터를 바꿔 supervised를 다시 돌린다면 m4/m5 반복 횟수를 줄여야 합니다. 예: `max_epoch_repeats=1`, 또는 m4/m5 weight를 낮춤.
