# Caution-based Ensemble: Best-of-N Reward Pessimism

LLM의 **Best-of-N(BoN) 응답 선택에서 Reward Model의 과대평가를 완화**하기 위한 연구 코드입니다. 기존 Caution/RND 방식을 바탕으로 NeuBoots 기반 불확실성, Reference Policy likelihood, 후보별 Dummy-Reward Backpropagation 및 독립 predictor ensemble을 비교합니다.

이 저장소는 실험별 브랜치로 구성되어 있습니다. **`main`은 공통 모델·학습·평가 코드이며, 모든 실험이 병합된 브랜치가 아닙니다.** 실행할 연구에 맞는 브랜치로 전환한 뒤 해당 코드와 문서를 사용하세요.

> 이 문서는 2026-12-15에 확인한 원격 브랜치의 코드를 기준으로 작성했습니다. 구현된 기능과 실제 서버에서 얻은 성능 결과는 구분합니다. 대용량 후보, 학습 체크포인트, 최종 실험 결과는 Git에 포함하지 않습니다.

## 1. 연구 개요

문제 $x$에 대해 Generator가 응답 $y_1,\ldots,y_{N_{\max}}$를 생성하고, 첫 $N$개 후보 중 selection score가 가장 높은 응답을 선택합니다.

$$
i^*(N)=\arg\max_{1\le i\le N} S(x,y_i)
$$

RM-only에서는 $S(x,y)=r(x,y)$입니다. 연구의 기본 질문은 후보 수 $N$이 증가할 때 RM의 잘못된 고득점 응답이 선택되는 현상을 불확실성 또는 보수적인 점수 조정으로 완화할 수 있는지입니다.

| 연구 방향 | 접근 | 구현 위치 |
| --- | --- | --- |
| Caution / RND | RND 기반 불확실성을 사용한 선택 및 RM과의 결합 | 공통 코드, Caution 연동 브랜치 |
| NeuBoots | Bootstrap 기반 reward predictor와 불확실성으로 BoN 비교 | `main`, `exp/uncertainty-metrics` |
| Reference likelihood | Generator의 생성 token logprob에서 Sequence/Average NLL 계산 | `exp/reference-likelihood-generation` |
| Dummy Backpropagation | 후보마다 임시 RM 업데이트 후 동일 후보를 재평가 | `exp/baseline6-dummy-backprop` |
| Caution ensemble | 독립 seed로 여러 Caution predictor를 학습 | `exp/caution-ensemble` |

일반적인 reward pessimism은 $r-\lambda U$ 형태로 표현할 수 있습니다. 다만 **실제 결합식과 normalization은 evaluator별로 확인해야 합니다.** 예를 들어 `main`의 `evaluate_fig3_methods.py`는 Caution에 $z(r)-\lambda z(U_{\mathrm{RND}})$를, RM+NeuBoots에 $(1-\lambda)z(r)-\lambda z(U_{\mathrm{NB}})$를 사용합니다.

## 2. 브랜치 안내

아래 링크는 해당 브랜치의 파일을 직접 엽니다. 실험 브랜치의 기능이 현재 `main`에 있다고 가정하지 마세요.

| 브랜치 | 역할과 주요 기능 | 대표 진입점 |
| --- | --- | --- |
| [`main`](https://github.com/sunghoon0126/caution_based_ensemble/tree/main) | 공통 dataset/prompt/API client, RND 및 NeuBoots reward model, predictor 학습, normalization, Figure 3 방식 평가 | `ensemble/training/train_reward_predictor.py`, `ensemble/evaluation/evaluate_fig3_methods.py` |
| [`exp/uncertainty-metrics`](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/uncertainty-metrics) | NeuBoots 불확실성 지표 비교: STD, distance, quantile 계열; calibration/scoring/evaluation 및 alpha 선택·집계 | `scripts/run_uncertainty_metrics_scoring.sh`, `scripts/run_uncertainty_metrics_evaluation.sh` |
| [`exp/checkpoint-dynamics-analysis`](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/checkpoint-dynamics-analysis) | 브랜치명과 별개로, 확인 시점에는 `exp/uncertainty-metrics`와 같은 커밋 `92681bf`를 가리킴 | 별도 dynamics 분석 파일은 아래 archive 브랜치 참조 |
| [`archive/checkpoint-dynamics`](https://github.com/sunghoon0126/caution_based_ensemble/tree/archive/checkpoint-dynamics) | Checkpoint별 예측/불확실성 변화, prompt/response uncertainty 추출 및 trial/lambda 결과 집계 코드 보관 | `ensemble/analysis/`, `scripts/run_checkpoint_eval_all.sh` |
| [`exp/reference-likelihood-generation`](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/reference-likelihood-generation) | 생성 logprob/NLL 저장, DeBERTa/Skywork scalar RM 재채점, 5-method BoN, LogiQA 2.0/ARC-Challenge, held-out calibration/validation | `ensemble/generation/generate_reference_candidates.py`, `ensemble/evaluation/analyze_reference_nll.py` |
| [`exp/baseline6-dummy-backprop`](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/baseline6-dummy-backprop) | Fixed-min dummy 기반 독립 SGD, BoN 비교, SGD/Adam·constant dummy·LR/step ablation, classifier-only feature cache, full-model multi-GPU sweep, 동일 pool Caution 재채점 | `ensemble/evaluation/baseline6/`, `scripts/run_baseline6.sh` |
| [`exp/caution-ensemble`](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/caution-ensemble) | 같은 5,000개 학습 응답에서 seed 42–51의 독립 Caution predictor 학습; GPU별 작업 배분과 완료 검증 | `scripts/prepare_caution_ensemble_data.py`, `scripts/train_caution_ensemble.sh` |

브랜치 관계의 주요 기준점:

- `main`의 공통 코드 위에서 uncertainty/reference 실험이 확장되었습니다.
- Baseline 6와 Caution ensemble은 Reference Likelihood 브랜치의 dataset/RM 경로를 기반으로 확장되었습니다.
- Baseline 6의 최초 구현은 `022f435`이며, 이후 여러 실험 코드가 추가되었습니다. 확인 시점의 tip은 `b9c90c2`입니다.
- `exp/caution-ensemble`의 확인 시점 tip은 `6367f37`입니다.
- 브랜치명만으로 코드를 판단하지 말고 `git log -1`과 해당 파일의 CLI를 확인하세요.

## 3. 파일 구조

### `main`에 있는 공통 코드

```text
caution_based_ensemble/
├── baseline/
│   └── pessimism/
│       ├── datasets/
│       │   ├── base_problem.py         # Dataset/Problem 공통 abstraction
│       │   ├── gsm8k.py                # GSM8K loader / correctness
│       │   ├── mathgsm.py              # MATH 및 MATH-500 adapter
│       │   └── bbh.py                  # BBH loader / correctness
│       ├── models/
│       │   ├── openai_model.py         # OpenAI-compatible 비동기 생성 client
│       │   └── rnd_reward_model.py     # RND 기반 reward/uncertainty
│       └── prompts.py                 # Prompt postprocessing
├── ensemble/
│   ├── models/
│   │   └── neuboots_reward_model.py    # NeuBoots / reward predictor
│   ├── training/
│   │   └── train_reward_predictor.py  # Predictor 학습 및 checkpoint 관리
│   └── evaluation/
│       ├── score_gsm8k_neuboots.py
│       ├── score_normalization_calibration.py
│       ├── build_normalization_stats.py
│       ├── normalization.py
│       ├── evaluate_fig3_methods.py
│       ├── evaluate_gsm8k_comparison.py
│       ├── plot_fig3_methods.py
│       └── smoke_uncertainty.py
├── configs/
│   └── llama32_3b_generation.json
├── requirements.txt
└── README.md
```

### 실험 브랜치에서 추가되는 주요 코드

아래는 여러 브랜치의 기능을 모은 안내이며, `main`의 실제 디렉터리 목록이 아닙니다.

```text
baseline/pessimism/
├── datasets/choice_answers.py          # Strict MC answer extraction / label mapping
├── datasets/reasoning_choice.py        # LogiQA 2.0 / ARC-Challenge
└── models/generation_logprobs.py        # Generator token logprob 집계

ensemble/
├── generation/generate_reference_candidates.py
├── models/scalar_reward_inputs.py      # DeBERTa pair / Skywork chat serialization
├── analysis/                          # Archive: checkpoint / response uncertainty
└── evaluation/
    ├── score_reference_candidates.py
    ├── prepare_reference_selection.py
    ├── evaluate_reference_nll.py
    ├── analyze_reference_nll.py
    ├── aggregate_uncertainty_metrics.py
    ├── select_best_uncertainty_alpha.py
    └── baseline6/
        ├── reward_model_adapter.py
        ├── generate_candidates.py
        ├── score_original_rm.py
        ├── score_dummy_backprop.py
        ├── evaluate_bon.py
        ├── plot_bon.py
        ├── run.py
        ├── smoke_test.py
        ├── run_last_layer_sweep.py
        ├── run_full_model_lr_sweep.py
        ├── run_b2_feature_pipeline.py
        └── score_caution_same_pool.py

scripts/                               # 브랜치별 실행/학습 wrapper
configs/baseline6/experiment.json       # Baseline 6 설정 참고 파일
docs/                                  # 실험별 상세 가이드
tests/                                 # Fixture / mock / autograd 검증
```

## 4. Dataset과 모델

| 구성 | 사용 모델 / 데이터 | 비고 |
| --- | --- | --- |
| Generator | `meta-llama/Llama-3.2-3B-Instruct` | 의도한 checkpoint. 실제 vLLM model alias는 서버에서 확인 |
| 기본 scalar RM | `OpenAssistant/reward-model-deberta-v3-large-v2` | Prompt/response pair tokenizer |
| 추가 scalar RM | `Skywork/Skywork-Reward-V2-Qwen3-1.7B`, `Skywork/Skywork-Reward-V2-Llama-3.2-3B` | Reference 계열 브랜치에서 모델별 chat template 지원 |
| 기존 dataset | GSM8K, MATH-500, BBH | 공통 adapter는 `main`에 존재 |
| 추가 dataset | LogiQA 2.0, ARC-Challenge | Reference 계열 브랜치의 `logiqa2`, `arc_challenge` CLI |

Reference generator의 기본값은 temperature 1.0, 문제당 512 candidates입니다. 생성 길이는 GSM8K 500 tokens, MATH-500/BBH/LogiQA/ARC 1,024 tokens이며 CLI로 변경할 수 있습니다. 기존 JSON config의 500-token 값과 브랜치별 생성기의 override 동작을 구분하세요.

LogiQA 2.0은 공식 영어 MRC `train/dev/test`를 사용하고 `dev`를 CLI `validation`으로 매핑합니다. ARC는 `allenai/ai2_arc`, `ARC-Challenge` configuration을 사용합니다. 객관식 답변은 원본 라벨을 정규화한 뒤 `#### B`처럼 명시된 최종 답변으로 판정합니다.

## 5. 실험 흐름

### 공통 원칙

```text
문제 / prompt 준비
  → 문제별 candidate 생성 또는 기존 pool 재사용
  → RM / uncertainty / adaptation score 저장
  → 원래 순서의 first-N 후보에서 선택
  → correctness 기반 Accuracy–N 및 길이/안정성 분석
```

- 같은 비교 안에서는 응답, candidate 순서, correctness를 동일하게 유지합니다.
- 새로운 RM을 평가할 때 응답을 재생성하지 않고 기존 pool을 재채점합니다.
- 모델별 score를 별도 output에 저장하고 candidate ID/response hash 등으로 정렬을 확인합니다.
- Normalization 통계와 hyperparameter 선택용 데이터는 test와 분리합니다. 과거 test 기반 exploratory sweep을 최종 held-out 성능으로 해석하지 않습니다.
- 브랜치 및 코드에 따라 JSON 상세 응답과 canonical JSONL schema가 다르므로 입력 형식을 확인합니다.

### NeuBoots / uncertainty metrics

`train_reward_predictor.py`로 학습한 predictor/checkpoint를 사용해 reward와 uncertainty를 계산합니다. `main`에는 RM-only, RND-only, RM+RND, NeuBoots-only, RM+NeuBoots 평가가 있습니다.

`exp/uncertainty-metrics`는 STD/distance 및 `median_quantile`, `avg_quantile`, `avg_quantile_avg`를 비교하고 alpha 선택과 여러 trial의 결과를 집계합니다. 기존 스크립트의 dataset/trial/path/grid는 서버 환경에 맞게 확인해야 합니다.

### Reference likelihood

$$
U_{\mathrm{seq}}(x,y)=-\sum_t\log\pi_{\mathrm{ref}}(y_t\mid x,y_{<t}),\qquad
U_{\mathrm{avg}}(x,y)=U_{\mathrm{seq}}(x,y)/T_y
$$

Generator가 **생성 당시 반환한 token logprob**을 저장합니다. 추가 predictor 학습 없이 RM-only, RM+Sequence NLL, RM+Average NLL, Sequence NLL-only, Average NLL-only를 비교합니다.

`prepare_reference_selection.py`는 train calibration 통계와 validation lambda 선택을 지원하고, `analyze_reference_nll.py`는 고정된 설정으로 test accuracy·selected response length·전체 길이 분포·oracle prefix Pass@N 등을 출력합니다.

### Baseline 6: Dummy-Reward Backpropagation

문제별 전체 $N_{\max}$ 후보의 원본 RM 점수에서 dummy를 고정합니다.

$$
r_{\mathrm{dummy}}(x)=\min_{1\le i\le N_{\max}}r_i
$$

각 후보는 동일한 원본 RM $\theta_0$에서 독립적으로 출발하여

$$
\mathcal L_i(\theta)=\tfrac12(f_\theta(x,y_i)-r_{\mathrm{dummy}}(x))^2
$$

에 대한 임시 SGD 업데이트 후 동일 후보를 다시 forward합니다. 업데이트된 reward를 selection score로 사용하며, 원본 checkpoint를 영구 학습하지 않습니다. 기본 구현은 함수형 parameter update이고, 이후 step/LR/optimizer/dummy 방식의 ablation이 별도 모듈로 추가되었습니다.

**Selection budget $N$과 dummy calibration pool $N_{\max}$는 다릅니다.** 작은 $N$의 평가에도 전체 후보로 만든 dummy가 사용되므로 일반적인 $N$-candidate BoN과 정보·계산 예산이 같은 실험은 아닙니다. Reward 감소가 실제 prediction error 감소나 accuracy 향상을 보장하지 않습니다.

최신 확장 모듈의 예:

- `run_last_layer_sweep.py`: classifier weight/bias만 업데이트하는 feature 기반 sweep. Adapter의 pooler까지 포함하는 `head_only`와 범위가 다릅니다.
- `run_full_model_lr_sweep.py`: full-model FP32 SGD의 GPU별 LR 작업, resume 및 평가.
- `run_b2_feature_pipeline.py`: GSM8K/LogiQA2의 feature 추출과 raw A1/B2 점검.
- `score_caution_same_pool.py`: 저장된 Caution predictor로 정확히 같은 GSM8K pool을 재채점. 4-GPU sharding, 진행률, resume, 검증된 merge 지원.

이러한 전용 실험 모듈에는 고정된 문제 수, 후보 수, dataset/RM, 서버 경로 등의 가정이 있을 수 있습니다. 범용 runner와 동일한 CLI라고 가정하지 마세요.

### 독립 Caution predictor ensemble

`exp/caution-ensemble`은 동일 학습 응답 5,000개를 준비하고 seed 42–51로 predictor 10개를 독립 학습하는 스크립트를 제공합니다. 외부 `Caution` checkout의 `train_rnd.py`를 호출하므로 이 저장소만 clone한 상태에서 곧바로 실행되는 구성은 아닙니다. Ensemble 학습 코드의 존재만으로 최종 ensemble 성능 검증이 완료되었다고 해석하지 않습니다.

## 6. 환경 준비와 진입점

GPU 실험 서버의 기존 PyTorch/CUDA 환경을 기준으로 합니다. Python package 버전은 `requirements.txt`를 참고하되, 실제 GPU와 호환되는 환경을 확인하고 설치하세요.

```bash
git clone https://github.com/sunghoon0126/caution_based_ensemble.git
cd caution_based_ensemble
git fetch origin

# 사용할 실험 브랜치로 전환
git switch exp/reference-likelihood-generation

# 활성화한 실험 환경 안에서 의존성 설치
python -m pip install -r requirements.txt
export PYTHONPATH=.
```

일부 평가 경로는 `matplotlib`, `ijson` 등 추가 의존성을 사용합니다. 서버 환경과 선택한 entrypoint를 확인하세요. Caution 연동 스크립트에는 별도 Caution repository와 predictor checkpoint가 필요합니다.

### `main` 공통 모듈 확인

```bash
python -m ensemble.training.train_reward_predictor --help
python -m ensemble.evaluation.score_gsm8k_neuboots --help
python -m ensemble.evaluation.build_normalization_stats --help
python -m ensemble.evaluation.evaluate_fig3_methods --help
```

### Reference generation smoke run

아래 파일은 `exp/reference-likelihood-generation` 및 이를 기반으로 한 브랜치에 있습니다. 미리 띄운 vLLM API가 `logprobs=true`를 지원해야 합니다.

```bash
curl -fsS http://127.0.0.1:8000/v1/models

python -m ensemble.generation.generate_reference_candidates \
  --dataset gsm8k --split test \
  --inference-config configs/llama32_3b_generation_with_logprobs.json \
  --output-dir outputs/reference_generation/gsm8k_smoke \
  --num-samples 2 --limit-problems 2
```

JSON의 model alias와 endpoint는 실제 서버에 맞춰 설정합니다. 여기서 `127.0.0.1`은 생성 명령을 실행하는 실험 서버 자신입니다. 스크립트가 vLLM 서버를 자동 실행하지는 않습니다.

### Baseline 6 진입점

```bash
git switch exp/baseline6-dummy-backprop
python -m ensemble.evaluation.baseline6.run --help
python -m ensemble.evaluation.baseline6.smoke_test --help
```

먼저 작은 pool로 모델 복원, 후보별 독립성, zero-step, non-finite 처리와 실행 비용을 확인합니다. LR은 명시적으로 선택하고, full-model GPU backprop 실험은 pilot 이후 실행하세요.

## 7. 상세 문서와 결과 파일

아래 문서는 `main`에 병합되지 않은 실험 브랜치의 파일로 연결됩니다.

- [Reference 생성과 logprob/NLL 저장](https://github.com/sunghoon0126/caution_based_ensemble/blob/exp/reference-likelihood-generation/docs/reference_likelihood_generation.md)
- [LogiQA/ARC 및 Skywork RM 실행 가이드](https://github.com/sunghoon0126/caution_based_ensemble/blob/exp/reference-likelihood-generation/docs/reference_choice_experiments.md)
- [Baseline 6 기본 알고리즘과 단계별 실행](https://github.com/sunghoon0126/caution_based_ensemble/blob/exp/baseline6-dummy-backprop/docs/baseline6_dummy_backprop.md)
- [Baseline 6 최신 실험 모듈](https://github.com/sunghoon0126/caution_based_ensemble/tree/exp/baseline6-dummy-backprop/ensemble/evaluation/baseline6)
- [Caution ensemble 학습 스크립트](https://github.com/sunghoon0126/caution_based_ensemble/blob/exp/caution-ensemble/scripts/train_caution_ensemble.sh)
- [Archive checkpoint 분석 코드](https://github.com/sunghoon0126/caution_based_ensemble/tree/archive/checkpoint-dynamics/ensemble/analysis)

Baseline 6 상세 문서의 초기 설명과 이후 추가 모듈의 지원 범위가 다를 수 있습니다. 최신 확장 기능은 해당 모듈의 소스와 `--help`를 함께 확인하세요.

대표 결과물은 candidate/scored JSONL, normalization·selection JSON, accuracy/length curve CSV, summary CSV, PNG/PDF plot입니다. 파일명과 출력 경로는 실험별로 다릅니다. `outputs/`, `checkpoints/`, `logs/`와 모델 가중치는 `.gitignore`로 제외되어 있으므로 **GitHub에 결과 파일이 없다는 사실이 서버에서 실험하지 않았다는 뜻은 아닙니다.** 반대로 코드나 실행 스크립트만으로 실험 성공과 성능 향상을 주장하지 않습니다.

## 8. 평가 시 주의사항

- 동일 pool의 candidate ID, response hash, sample 순서와 correctness를 확인하세요. 점수 동률에서는 각 evaluator의 tie-breaking 규칙을 확인하며, Reference/Baseline 6는 앞선 후보를 유지합니다.
- Calibration/validation/test를 분리하고, 여러 trial에서는 평균 방식과 peak 계산 순서를 명시하세요. Baseline 6 evaluator는 N별 trial accuracy를 평균한 뒤 peak를 계산합니다.
- 모델별 tokenization, chat template, truncation/max length, dtype, checkpoint revision을 기록하세요. RM 입력 잘림과 Generator 출력 잘림은 별개입니다.
- `finish_reason="length"` 비율과 selected response length를 함께 살펴보세요. Sequence NLL은 응답 길이에 영향을 받으므로 평균 NLL과 구분합니다.
- **기존 BBH 결과에는 숫자 전용 prompt 오적용, 첫 subset 위주 선택, 엄격한 문자열 checker 문제가 보고되었습니다.** Reference 브랜치에 prompt 수정이 있지만 과거 산출물과 subset/checker 문제가 자동으로 복구되는 것은 아닙니다. 검증 전 결과를 최종 성능 근거로 사용하지 마세요.
- 일부 서버 실행 스크립트는 `~/workplace/caution_based_ensemble`, `~/workplace/Caution`, 특정 GPU 수와 기존 output 경로를 가정합니다. 실행 전 경로·GPU·source manifest를 확인하세요.
- 실험을 이어갈 때 브랜치와 commit, 사용한 pool, RM/predictor checkpoint, normalization, LR/lambda 설정, 실제 실행 완료 여부를 함께 기록하세요.
