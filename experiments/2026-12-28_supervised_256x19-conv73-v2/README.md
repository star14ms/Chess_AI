# 2026-12-28 supervised · 256x19-conv73-v2 (입력 표현 v2, 처음부터)

| 항목 | 내용 |
|---|---|
| 단계 | Supervised, 처음부터 학습 (`resume=null`). [2026-12-24 결정](../README.md#2026-12-24-결정-입력-표현-v2--실제-게임-기록)의 첫 run |
| 시작 | 2026-12-28 10:29 (Kaggle, `outputs/supervised_train/2026-12-28/10-29-03`), GPU 2장 DDP |
| 코드 | `main` @ `bd9efb7` (입력 표현 v2 `06cb40d`, history 데이터 `fde883d`, DDP 배치 수 맞춤 `bd9efb7`) |
| 데이터 | `*_history.json` 6개 + `minimal_endgames_value.jsonl`. 퍼즐마다 원래 게임의 직전 수를 실제로 둬서 8장면 history를 채움 |
| 설정 | LR 1e-4, batch 512, AMP, `max_time=42600`. 아키텍처는 19×256, conv 73-plane policy, value FC 256 |
| 소요 | epoch 1~17, 11:40:27. epoch당 약 41분. `max_time`에 걸려 종료 |
| 체크포인트 | `model_final_epoch_17_val_0.3363_acc_90.80.pth` (Kaggle output). `model_best.pth` = epoch 15 (val loss 0.3362) |

이전 체크포인트(v1 입력)와는 호환되지 않습니다. Kaggle Model variation도 새 이름(`256x19-conv73-v2`)으로 올립니다.

## 파일

| 파일 | 내용 |
|---|---|
| `kaggle_log.txt` | Kaggle 노트북 전체 출력 (`kaggle kernels output`이 받은 원본, JSON 형식) |
| `metrics.csv` | epoch별 지표. source별 train/val 정확도, mate 지표 포함 |
| `learning_curve.png` | 학습 코드가 그린 곡선 |
| `overrides.yaml` | Kaggle 명령의 hydra override |

## 데이터 구성 (epoch당)

| source | puzzles | 포지션/퍼즐 | weight | 비중 | value |
|---|---:|---:|---:|---:|---|
| `mate_in_1_history.json` | 300,000 | 1.00 | 0.10 | 11.8% | 학습 |
| `mate_in_2_history.json` | 300,000 | 3.00 | 0.15 | 17.7% | 학습 |
| `mate_in_3_history.json` | 180,872 | 5.00 | 0.20 | 23.6% | 학습 |
| `mate_in_4_history.json` | 26,402 | 7.00 | 0.15 | 8.7% | 학습 |
| `mate_in_5_history.json` | 5,665 | 9.67 | 0.10 | 2.6% | 학습 |
| `endgame_without_mate_history.json` (tactics) | 300,000 | 4.37 | 0.25 | 29.6% | 제외 |
| `minimal_endgames_value.jsonl` | 853,962 | 1.00 | 0.05 | 5.9% | 학습 (policy 없음) |

train 약 402만 포지션, val 약 23만 포지션.

## 결과

| epoch | val loss | val attacker ok | val mate-move ok | train attacker ok | train pol | val pol |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6911 | 91.57 | 95.80 | 86.07 | 0.8763 | 0.6210 |
| 2 | 0.5676 | 93.96 | 97.52 | 93.41 | 0.5018 | 0.5355 |
| 5 | 0.3944 | 96.33 | 98.94 | 96.35 | 0.3482 | 0.3877 |
| 10 | 0.3536 | 96.81 | 99.19 | 97.07 | 0.2996 | 0.3482 |
| 14 | 0.3377 | 97.27 | 99.47 | 97.25 | 0.2873 | 0.3332 |
| 15 (best) | **0.3362** | 96.87 | 99.26 | 97.27 | 0.2852 | 0.3303 |
| 17 (final) | 0.3363 | 97.06 | 99.36 | 97.33 | 0.2816 | 0.3322 |

source별 정확도, train / val (%):

| epoch | m1 | m2 | m3 | m4 | m5 | tactics |
|---:|---|---|---|---|---|---|
| 5 | 98.9 / 98.9 | 95.7 / 95.6 | 91.1 / 90.7 | 85.5 / 84.2 | 80.4 / 80.7 | 75.8 / 75.1 |
| 10 | 99.3 / 99.2 | 96.6 / 96.3 | 92.5 / 91.4 | 87.4 / 85.7 | 83.5 / 79.6 | 78.4 / 77.0 |
| 17 | 99.4 / 99.4 | 96.9 / 96.5 | 93.2 / 91.8 | 88.3 / 86.6 | 83.7 / 81.4 | 79.4 / 78.5 |

## history 입력 검증

`test/eval_history_planes.py --game-history`, val split 퍼즐 1,474개 (m1~m4 각 300, m5 274), `model_best.pth` (epoch 15). 공격 측 수만 셉니다.

| 입력 | mate-move | other attacker | 이전 모델 (2026-12-13 epoch 19) |
|---|---:|---:|---|
| 실제 게임 기록 (RL과 같은 조건) | **99.05%** | **90.13%** | 0.47% / 0.68% |
| 퍼즐 수순만 | 86.43% | 68.71% | 31.62% / 64.86% |
| FEN 하나만 | 49.80% | 39.52% | 99.30% / 95.05% |

## 해석

- **history 문제는 해결됐습니다.** 실제 게임 기록을 넣으면 mate-in-1을 99.05% 찾습니다. 이전 모델은 같은 조건에서 0.5%였습니다.
- FEN 하나만 넣으면 50%로 떨어집니다. history가 빈 입력은 학습 데이터에 없으므로 예상한 결과입니다. 실제 대국에는 늘 이전 포지션이 있어서 문제가 되지 않습니다. 단, 게임 첫 7수는 history가 일부만 찹니다.
- **같은 epoch끼리 비교하면 이전 run과 비슷한 수준입니다.** 2026-12-13 run의 epoch 17은 val attacker ok 97.25%, mate-move ok 99.18%였습니다. 이번 run은 history와 보드 뒤집기까지 읽어야 하는 더 어려운 입력인데도 비슷하게 따라왔습니다. 다만 데이터 구성도 달라서(m1·m2·tactics는 30만 개 상한) 정확히 같은 비교는 아닙니다.
- **과적합은 보이지 않습니다.** train과 val 차이는 1~2%p입니다(m5는 val 퍼즐이 적어 출렁입니다). 2026-12-23 run에서 보였던 m4/m5 과적합(차이 8~16%p)은 `max_epoch_repeats=2`로 줄었습니다.
- **아직 조금씩 오르는 중입니다.** LR은 끝까지 1e-4였습니다. epoch 15 이후 val loss가 제자리라 다음 run을 이어서 돌리면 LR이 내려가며 1%p 안팎 더 오를 수 있습니다(2026-12-23 run 참고).
- value는 안정적입니다. val value loss가 0.004~0.009입니다.
- `defender exact`(학습하지 않는 방어 측 수)는 45~63%로 출렁입니다. 예상한 대로입니다.

## 결론

- RL 시작 기준(실제 history에서 mate-move ok ≥ 99%, attacker ok ≥ 95%)을 충족합니다. 이 체크포인트로 RL을 시작합니다.
- RL에 쓸 체크포인트: `model_final_epoch_17_val_0.3363_acc_90.80.pth` (best epoch 15와 거의 같음).
