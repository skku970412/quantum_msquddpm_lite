# MSQuDDPM-lite · 4큐비트 양자 상태 복원

탈분극 잡음을 다섯 단계로 더한 뒤 세 가지 모델이 원본 상태를 얼마나 잘 복원하는지 비교했습니다. 핵심 질문은 **잡음 단계 정보를 모델에 넣으면 복원 결과가 얼마나 달라지는가**입니다.

[모델별 결과 CSV](results_compare/variant_comparison.csv) · [단일 모델 학습 기록](results/run_summary.json) · [학습 코드](train.py)

## 1. 비교 조건

[데이터 생성기](datasets.py)가 만든 4큐비트 상태 128개에 [탈분극 채널](noise.py)을 적용합니다. 한 단계가 지날 때마다 기존 상태에 균일 혼합 상태를 더합니다. 세 모델에 같은 잡음 단계 수, 배치 크기 64, 120에포크를 적용했습니다.

- `quddpm_baseline`은 상태의 진폭을 직접 다룹니다.
- `msquddpm_lite`와 `t_msquddpm_lite`는 구조화된 생성기이며 후자는 시간 단계 정보도 사용합니다.

## 2. 가장 강한 잡음에서의 결과

잡음만 적용한 입력의 fidelity는 **0.6106**입니다. 표의 마지막 열은 같은 입력에 복원 모델을 적용한 값입니다.

| Variant | Params | Best Val Fidelity | Strongest-noise Recon Fidelity |
| --- | ---: | ---: | ---: |
| `quddpm_baseline` | 210,560 | 0.9967 | 0.9967 |
| `t_msquddpm_lite` | 540,016 | 0.7352 | 0.7353 |
| `msquddpm_lite` | 222,816 | 0.7086 | 0.7239 |

두 구조화된 생성기 중 시간 정보를 쓴 모델의 fidelity가 0.0114 높았습니다. 파라미터 수도 222,816개에서 540,016개로 달라서 이 차이를 시간 정보 하나의 효과로 해석하기는 어렵습니다. 이 데이터에서는 진폭을 직접 다루는 기준 모델의 값이 가장 높았습니다.

![모델별 복원 성능](results_compare/variant_comparison.png)

## 3. 세 모델 비교 실행

저장소 루트에서 실행합니다. `--results-dir`에 새 경로를 지정해 함께 제공된 실험 자료를 보존합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --compare-variants --epochs 120 --dataset-size 128 --batch-size 64 --noise-steps 5 --results-dir compare_local
```

`compare_local/variant_comparison.csv`에서 각 모델의 최고 검증 fidelity와 마지막 잡음 단계의 복원 fidelity를 구분해 읽습니다. [metrics.py](metrics.py)에서 fidelity, MMD와 Wasserstein 거리의 계산 방식을 확인할 수 있습니다.

## 4. 단일 모델 학습 기록

별도 200에포크 실행에서는 172번째 에포크의 검증 fidelity가 0.7226으로 가장 높았습니다. 가장 강한 잡음의 복원 fidelity는 0.7198이었습니다. 학습 길이가 다르므로 이 기록은 앞의 120에포크 비교표와 분리했습니다.

```sh
python main.py --model-variant msquddpm_lite --epochs 200 --dataset-size 128 --batch-size 64 --noise-steps 5 --results-dir single_local
```

[학습 손실](results/loss_curve.png) · [잡음 단계별 fidelity](results/fidelity_vs_noise.png) · [실험 진입점](main.py) · [모델 구현](models.py)

모든 수치는 시뮬레이션 결과입니다. 생성 분포까지 비교하려면 [6큐비트 실험](https://github.com/skku970412/quantum_msquddpm_proj)의 평가 방법을 참고하세요.
