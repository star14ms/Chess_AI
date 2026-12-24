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

## 미해결 이슈

1. **supervised 입력에 history가 없음.** expanded 데이터는 FEN 하나씩이라 history plane이 항상 비어 있습니다. 하지만 RL은 history를 채웁니다. history를 채우면 mate-in-1 정확도가 99% → 35%로 떨어집니다. RL에 들어가기 전에 해결해야 합니다. 자세한 내용과 선택지: [2026-12-13 run](2026-12-13_supervised_256x19-conv73/README.md#1-history-plane이-비어-있는-입력으로만-학습됨)
2. RL 시작 기준 (잠정): mate-move ok ≥ 99%, attacker ok ≥ 95%, epoch당 향상 거의 0. 2026-12-13 run은 FEN만 입력할 때는 이 기준을 충족합니다.
3. 아직 구현하지 않은 아이디어: 정답이 여러 개인 경우를 위한 set-marginal loss(`-log Σ_{a∈A} p(a)`), tactics의 Stockfish 기반 soft value.
