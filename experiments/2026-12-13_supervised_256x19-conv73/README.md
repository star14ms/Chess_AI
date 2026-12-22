# 2026-12-13 · Supervised · 256x19-conv73

| 항목 | 값 |
|---|---|
| 단계 | Supervised (mate-in-N + 비메이트 tactics + minimal endgame value) |
| 시작 | 2026-12-13 20:02 (Kaggle, `outputs/supervised_train/2026-12-13/20-02-00`) |
| 코드 | `main` @ `03e64ac` (학습 시점의 최신 커밋. Kaggle이 시작할 때 clone) |
| 환경 | Kaggle 2×GPU, DDP world_size=2, AMP, CPU 4코어 (num_workers=2/rank) |
| 소요 | 19 epoch, 11:01:03 (epoch당 약 34~36분). `max_time=41400`에 걸려 종료 |
| 최종 체크포인트 | `model_final_epoch_19_val_0.4121_acc_83.70.pth` (280MB, git 제외) |
| Kaggle Model | `minseo14/model/pytorch/256x19-conv73/1` |
| 다음 단계 | 같은 체크포인트에서 LR 1e-5로 이어서 학습 → RL. 단 아래 [중요 이슈 1](#1-history-plane이-비어-있는-입력으로만-학습됨) 해결이 먼저 |

## 파일

| 파일 | 내용 |
|---|---|
| `kaggle_log.txt` | Kaggle 노트북 전체 출력 (원본 그대로) |
| `metrics.csv` | 로그에서 뽑은 epoch별 지표 (loss, acc, mate metrics, lr, epoch 시간) |
| `model_final_epoch_19_val_0.4121_acc_83.70.pth` | 최종 체크포인트. Kaggle에서 `.zip`으로 받았지만 내용은 PyTorch `.pth` 그대로 |

## 아키텍처 (AlphaZero chess 기준)

이전 `256x40` 대비 바뀐 점:

| 항목 | 이번 | 이전 `256x40` |
|---|---|---|
| Residual blocks | 19 × 256ch | 40 × 256ch |
| Policy head | conv 3×3 → conv 1×1 → 73 planes (4672 action) | conv 1×1 (2ch) → FC |
| Value head | conv 1×1 (1ch) → FC 256 → 1 | → FC 512 → 1 |
| Dropout (policy/value) | 0.0 | 0.25 |
| 입력 | 119 planes (`history_steps=8`) | 같음 |
| 파라미터 | 23.33M | 약 40M |

불러올 때 필요한 설정: `network.num_residual_layers=19`, `policy_head_type=conv`, `value_head_hidden_size=256`.
지금 커밋된 기본값과 같습니다. 이전 체크포인트를 불러오려면 `policy_head_type=fc`, `value_head_hidden_size=512`, 40 blocks로 바꿔야 합니다.

## 데이터

epoch 하나는 약 500만 포지션입니다(`epoch_samples=5000000`). 소스별 비율은 weight로 정하고, 작은 소스는 `max_epoch_repeats=4`까지만 반복합니다.

| 소스 (Kaggle `lichess-mate-position`) | entries | weight | epoch당 entries | passes | 비중 | value |
|---|---:|---:|---:|---:|---:|---|
| `mate_in_1_flipped_expanded.jsonl` | 1,564,960 | 0.10 | 500,000 | 0.32 | 10.1% | 학습 |
| `mate_in_2_flipped_expanded.jsonl` | 4,456,124 | 0.15 | 750,000 | 0.17 | 15.2% | 학습 |
| `mate_in_3_flipped_expanded.jsonl` | 1,806,300 | 0.20 | 1,000,000 | 0.55 | 20.3% | 학습 |
| `mate_in_4_flipped_expanded.jsonl` | 368,977 | 0.15 | 750,000 | 2.03 | 15.2% | 학습 |
| `mate_in_5_flipped_expanded.jsonl` | 108,480 | 0.10 | 433,920 | 4.00 (상한) | 8.8% | 학습 |
| `endgame_without_mate_flipped_expanded.jsonl` (비메이트 tactics) | 4,855,906 | 0.25 | 1,250,000 | 0.26 | 25.3% | skip |
| `minimal_endgames_value.jsonl` (value 전용) | 853,962 | 0.05 | 250,000 | 0.29 | 5.1% | 학습 (policy 없음) |

- 실제 추정치: train 4,687,224 포지션(9,155 batch), val 700,735 포지션(343 batch). `val_split=0.05`, `seed=1337`. 퍼즐 단위 해시로 나누므로 이어서 학습할 때도 같은 값을 써야 합니다.
- `defender_policy_weight=0.0`: 방어 측 수는 policy loss에서 빠집니다. 정답이 여러 개인 경우가 많고(비메이트 tactics 방어 수의 59%는 100cp 안의 대안이 있음), RL에서 배우게 하기 위해서입니다.
- tactics는 value를 학습하지 않습니다(`skip_value_sources`). 결과가 메이트가 아니라 ±1 value 라벨을 믿기 어렵기 때문입니다.

## 하이퍼파라미터

`batch_size=512`(GPU당), `val_batch_size=2048`, AdamW `lr=1e-4`, `weight_decay=0.01`, ReduceLROnPlateau(`lr_patience=4`, `lr_factor=0.1`), `early_stop_patience=20`, shuffle buffer 50000/4096, `max_time=41400`, `resume=null`(처음부터 학습).

## 결과

`attacker ok` / `mate-move ok` / `defender exact`는 로그의 `mate metrics` 줄입니다. 전체 정의는 `metrics.csv`에 있습니다.

| epoch | val loss | val pol | val value | val attacker ok | val mate-move ok | val defender exact | train attacker ok | lr |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.8476 | 0.7826 | 0.0651 | 91.08 | 94.58 | 47.04 | 83.76 | 1e-4 |
| 2 | 0.6696 | 0.6481 | 0.0216 | 93.22 | 96.35 | 58.53 | 91.64 | 1e-4 |
| 5 | 0.4892 | 0.4750 | 0.0142 | 96.61 | 98.89 | 64.14 | 95.02 | 1e-4 |
| 10 | 0.4986 | 0.4900 | 0.0087 | 97.07 | 99.12 | 53.56 | 95.79 | 1e-4 |
| 15 | 0.4286 | 0.4175 | 0.0111 | 97.47 | 99.32 | 69.09 | 96.04 | 1e-4 |
| 19 | **0.4121** | 0.4075 | 0.0046 | **97.49** | **99.28** | 67.21 | 96.16 | 1e-4 |

해석:
- **공격 측 실력은 거의 수렴했습니다.** epoch 10 이후 `attacker ok`가 epoch당 약 0.05%p씩만 오릅니다. mate-in-1은 99.3%입니다.
- **LR은 한 번도 줄지 않았습니다.** val loss가 4 epoch 안에 계속 최저치를 새로 썼기 때문입니다(epoch 12, 15, 18, 19). 수렴한 상태라 LR을 1e-5로 내리면 조금 더 오를 여지가 있습니다.
- **val 정확도가 출렁이는 건(79~84%) 방어 측 수 때문입니다.** 학습하지 않는 방어 측 수(`defender exact` 52~69%)가 정확도에 섞여 있었습니다. 공격 측 지표는 꾸준히 올랐습니다.
- val의 value loss는 0.005~0.06 사이에서 튑니다(epoch 9, 16). train의 value loss는 0.0044로 안정적입니다.

## 이 로그를 읽을 때 주의할 점

### `acc`, `acc by source`는 실제 실력보다 낮습니다
이 학습의 코드(`03e64ac`)는 학습하지 않는 방어 측 수까지 정확도에 넣었습니다. 또 데이터셋 정답과 똑같은 수만 맞은 것으로 쳤습니다.
- 예: 옛 m1 칸에는 메이트 두는 수와 메이트 직전 방어 측 응수가 함께 들어 있습니다. 방어 측 응수는 m2 이상 퍼즐에서 `moves_to_mate=2`인 수입니다.
- 그래서 epoch 19 val의 m1 칸은 87.01%로 나오지만, 메이트 두는 수만 보면 `mate-move ok` 99.28%입니다.
- `b8984cd`부터는 정확도를 loss와 같은 기준으로 셉니다(학습하는 수만, 인정되는 수면 모두 정답). 그래서 이어서 학습하면 epoch 20부터 그래프의 정확도가 크게 뛰어 보입니다.
- **이 학습의 실력은 `mate metrics` 줄로 보세요.**

## 중요 이슈

### 1. history plane이 비어 있는 입력으로만 학습됨
`*_expanded.jsonl`의 각 행은 FEN 하나로 보드를 만듭니다. 그래서 119 planes 중 이전 7수의 history plane이 항상 비어 있습니다. 반면 RL의 MCTS와 self-play는 수를 둔 기록이 있는 보드로 `get_board_vector(history_steps=8)`를 부르기 때문에 history가 채워집니다.

로컬에서 같은 포지션(mate_in_1~3 각 300퍼즐의 공격 측 수)을 두 방식으로 평가한 결과:

| 입력 | mate-move ok | 그 외 공격 측 수 | value 평균 (메이트 수) |
|---|---:|---:|---:|
| FEN만 (history 비어 있음, 학습과 같은 방식) | 99.00% | 94.80% | +0.975 |
| 퍼즐 수순으로 history를 채움 | **35.22%** | **64.45%** | +0.608 |

→ **이 체크포인트를 그대로 RL에 쓰면 실력이 크게 떨어진 상태로 시작합니다.** 해결 방향(미정):
- (a) supervised 학습 때 history를 채운 샘플을 섞습니다. 원본 퍼즐을 수순대로 펼치거나, expanded 데이터를 만들 때 수순을 같이 저장합니다.
- (b) RL 추론 때 history plane을 0으로 가립니다. 반복수 판단에 필요한 정보가 사라집니다.
- (c) RL 초반 iteration에서 history 입력에 적응하게 둡니다. 출발 이점이 대부분 사라집니다.

평가 스크립트는 세션 scratchpad의 `hist_eval.py`입니다. 필요하면 `test/`로 옮겨야 합니다.

### 2. 최종 체크포인트의 epoch 값이 잘못 저장됨 (수정함)
`model_final_*`이 실제 마지막 epoch(19)가 아니라 설정값 `supervised.epochs`(100)를 `epoch`로 저장했습니다. 이 버그는 예전부터 있었습니다.
- 그대로 이어서 학습하면 epoch 101부터 시작하려다 "Nothing to train"을 띄우고 끝납니다.
- 이제는 실제 epoch를 저장합니다. 이미 저장된 체크포인트는 history 길이(19)를 보고 epoch 20부터 이어 갑니다.
- 로컬에서 이 체크포인트로 epoch 20→21 이어서 학습하는 것을 확인했습니다.

## 이어서 학습하는 방법

```
supervised.resume=<이 체크포인트>
supervised.resume_reset_training_state=True   # 없으면 체크포인트의 LR 1e-4가 그대로 쓰임
supervised.learning_rate=1e-5
supervised.max_time=42600                      # epoch 20개, 약 11시간 35분
```
