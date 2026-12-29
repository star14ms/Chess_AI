# 모델링 히스토리

학습 실행(run) 하나마다 폴더 하나를 둡니다. 이 파일은 전체 타임라인과 주요 결정을 모은 목차입니다.

## 폴더 규칙

```
experiments/
  README.md                                  ← 이 파일 (타임라인 · 결정 · 미해결 이슈)
  YYYY-MM-DD_<단계>_<아키텍처 slug>/          ← 학습 시작 날짜 기준
    README.md                                ← run 기록 (설정 · 데이터 · 결과 · 해석 · 이슈)
    kaggle_log.txt                           ← 원본 로그 (.txt로 저장: *.log는 gitignore 대상)
    metrics.csv                              ← 로그에서 뽑은 epoch별 지표
    *.pth                                    ← 체크포인트 (*.pth는 gitignore 대상, 로컬에만 보관)
```

- `<단계>`: `supervised` 또는 `rl`
- `<아키텍처 slug>`: `채널x블록수-policy head`. 예: `256x19-conv73`. Kaggle Model variation 이름과 같게 맞춥니다.
- 체크포인트 원본은 Kaggle Models에도 올려 두고, run README에 경로를 적습니다.

## 타임라인

| 날짜 | 단계 | 아키텍처 | 내용 | 결과 · 메모 | 기록 |
|---|---|---|---|---|---|
| 2026-01 ~ 02 | supervised | (여러 크기) | 로컬 mate-in-N supervised 실험 | `outputs/supervised_train/`에 hydra 로그만 남음 | — |
| 2026-03-02 ~ 07 | RL | 256x40-fc | mate-in-3/4 시작 포지션에서 RL (iteration 160 → 280) | `checkpoints/model-RL-{160,240,260,280}-m3m4*.pth` | — |
| 2026-03-09 ~ 12 | RL | — | TPU 학습 안정화 (NaN, BN, AMP) | git log `fix(TPU)` 커밋들 | — |
| 2026-03-13 ~ 16 | supervised | 256x40-fc | Kaggle에서 mate, minimalMate, endgame 학습 (epoch 1~8) | mate-in-3/4 정확도가 100%에 못 미친 채 정체 → 12월 분석의 출발점 | git `1a26244` 등 |
| 2026-12-01 ~ 12 | 코드 | → 256x19-conv73 | 데이터 · 지표 · 아키텍처 정비 (아래 "주요 결정") | `d60fea5`, `1baaefb`, `a6d7f01`, `03e64ac` | — |
| **2026-12-13** | **supervised** | **256x19-conv73** | 가중치 기반 데이터 비율, 방어 측 수 제외, 19 epoch / 11h | val attacker ok 97.49%, mate-move ok 99.28%. **history plane 문제 발견** | [run](2026-12-13_supervised_256x19-conv73/README.md) |
| 2026-12-22 | 코드 | — | 정확도 지표 수정, 최종 체크포인트 epoch 버그 수정 | `b8984cd`, `1231a22` | — |
| **2026-12-23** | **supervised** | **256x19-conv73** | 12-13 epoch 19에서 이어서 학습, LR 1e-5, epoch 20~38 | val attacker ok 98.49%, mate-move ok 99.75%. epoch 22 이후 정체, m4/m5 과적합 | [run](2026-12-23_supervised_256x19-conv73-resume/README.md) |
| 2026-12-24 | 코드 · 데이터 | 256x19-conv73 (입력 표현 v2) | **입력 표현을 AlphaZero 방식으로 변경 + 실제 게임 기록 데이터**. 이전 체크포인트 전부 호환 안 됨 → supervised 처음부터 | 아래 "2026-12-24 결정" | — |
| 2026-12-27 | 코드 | — | DDP에서 GPU마다 배치 수가 달라 epoch 1 끝에 NCCL timeout → 모든 rank가 함께 멈추게 수정 | `bd9efb7` | — |
| **2026-12-28** | **supervised** | **256x19-conv73-v2** | 입력 표현 v2 + `*_history.json`으로 처음부터, 17 epoch / 11h40m | val attacker ok 97.06%, mate-move ok 99.36%. **실제 게임 history에서 mate-in-1 99.05%** (이전 모델 0.47%) | [run](2026-12-28_supervised_256x19-conv73-v2/README.md) |

## 주요 결정 (2026-12)

| 결정 | 이유 |
|---|---|
| 정답 라벨 하나짜리 supervised는 mate-in-1~5 + 비메이트 tactics의 공격 측 수로 한정 | Stockfish multipv 측정 결과, 정답이 여러 개인 비율이 Lichess mate 공격 측 수는 0~24%, minimal endgame은 15~73%, tactics 방어 측 수는 59%. 정답이 여러 개인 곳은 cross entropy 라벨이 맞지 않음 |
| 방어 측 수 policy weight = 0 (`defender_policy_weight=0`) | 방어 측 수는 정답이 여럿인 경우가 많음. RL의 MCTS visit 분포로 학습 |
| minimal endgame(K vs KQ/KR/KBB/KBN)은 value만 학습 | 메이트로 가는 길이 너무 많아 policy 라벨이 의미 없음. policy는 RL로 넘김 |
| tactics는 value 학습 제외 | 결과가 메이트가 아니어서 ±1 라벨을 믿기 어려움 |
| 소스별 weight로 epoch 구성 (`epoch_samples=5M`, `max_epoch_repeats=4`) | 작은 소스(m4, m5)가 묻히지 않게 하면서 과하게 반복되지 않게 |
| AlphaZero chess 구조로 변경: 19×256, conv 73-plane policy, value FC 256, dropout 0 | 40 blocks는 바둑용. FC policy head는 AlphaGo Zero(바둑)식 |
| epoch 기준 기본값 조정: `epochs=100`(상한), `val_split=0.05`, `lr_patience=4`, `early_stop_patience=20` | epoch가 약 1500만 → 500만 포지션으로 줄어서 |
| 정확도 = 학습하는 수만, 인정되는 수면 모두 정답 (`b8984cd`) | 학습하지 않는 방어 측 수가 m1 등을 87% 수준으로 깎아내리고 매 epoch 출렁이게 만들었음 |

## 2026-12-24 결정: 입력 표현 v2 + 실제 게임 기록

**원인.** history가 비어 있는 입력으로만 학습한 모델은 실제 게임 기록을 넣으면 무너졌습니다. 이전 칸 조각을 바꿔 가며 원인을 찾았습니다. 반복 표시만 꺼도 99% → 2.5%, 이전 칸에 실제 판을 넣기만 해도 0.8%가 됩니다. 모델이 학습 때의 입력 형태("8장이 똑같고 반복 표시가 켜짐")에 완전히 맞춰져 있었습니다. 목표가 AlphaZero 재현이므로 입력 표현부터 논문과 맞추고 처음부터 다시 학습합니다.

| 항목 | v1 (~2026-12-23) | v2 (AlphaZero) |
|---|---|---|
| 이전 수가 없을 때 | 현재 판 복사본 + "반복됨" 표시 | 0 |
| 이전 칸의 나 / 상대 | 그 칸 시점의 둘 차례 기준 (한 칸마다 뒤바뀜) | 지금 둘 차례인 쪽이 항상 "나" |
| 보드 방향 · 수 인코딩 | 백 기준 고정 | 둘 차례인 쪽 기준 (흑이면 위아래 뒤집음) |
| 캐슬링 칸 | 백 / 흑 | 나 / 상대 |
| 반복 횟수 | 최근 8장면 안에서만 | 되돌릴 수 있는 구간 전체 |

**데이터.**
- Lichess에서 퍼즐의 원래 게임을 받아(`download/_8_fetch_puzzle_games.py`) 퍼즐 직전 수들을 붙입니다(`download/_9_build_history_dataset.py` → `*_history.json`). 학습할 때 그 수들을 실제로 둬서 이전 칸을 채웁니다.
- 색을 뒤집은 `_aug` 퍼즐은 v2에서 원본과 입력이 똑같으므로 뺍니다.
- 받는 속도가 초당 약 25게임이라 우선 m3·m4·m5 전부 + m1·m2·tactics 각 30만 개(약 1.1M 게임, 약 12시간)만 받습니다. 상한 없이 다시 실행하면 나머지 3.72M까지 이어받습니다.

**기타.**
- `max_epoch_repeats` 4 → 2로 낮췄습니다(m4/m5 과적합 방지).
- 검증 스크립트: `test/eval_history_planes.py --game-history`
- 단위 테스트: `test/test_board_representation.py`

## 미해결 이슈

1. ~~supervised 입력에 history가 없음~~ → **해결** ([2026-12-28 run](2026-12-28_supervised_256x19-conv73-v2/README.md)). 실제 게임 기록을 넣었을 때 mate-in-1 정확도가 0.5% → 99.05%가 됐습니다. 대신 history가 빈 입력(FEN 하나)에서는 50%입니다.
2. RL 시작 기준 (잠정): 실제 history 입력에서 mate-move ok ≥ 99%, val attacker ok ≥ 95%. 2026-12-28 run이 충족합니다(99.05%, 97.06%).
3. 아직 구현하지 않은 아이디어: 정답이 여러 개인 경우를 위한 set-marginal loss(`-log Σ_{a∈A} p(a)`), tactics의 Stockfish 기반 soft value.
