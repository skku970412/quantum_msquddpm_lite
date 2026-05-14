# MSQuDDPM-lite Benchmark for 4-Qubit Quantum State Ensembles

4-qubit quantum state ensemble에 대해 depolarizing noise 기반의 **resource-efficient QuDDPM-lite experiment**를 수행하는 순수 시뮬레이션 프로젝트다. 논문 전체 재현이 아니라, 지원서와 GitHub 포트폴리오에 바로 올릴 수 있는 **MSQuDDPM-lite benchmark** 형태로 정리했다.

## 핵심 내용

- 4-qubit statevector / density matrix를 직접 다룬다.
- forward process는 depolarizing channel `rho_t = (1 - beta_t) * rho_(t-1) + beta_t * I / dim`를 사용한다.
- reverse model은 세 가지 variant를 비교한다.
  - `quddpm_baseline`
  - `msquddpm_lite`
  - `t_msquddpm_lite`
- 평가는 fidelity, fidelity-kernel MMD, Wasserstein distance로 수행한다.

## Result Preview

| Training loss | Fidelity vs noise |
| --- | --- |
| ![Training loss](results/loss_curve.png) | ![Fidelity vs noise](results/fidelity_vs_noise.png) |

![Variant comparison](results_compare/variant_comparison.png)

## 최신 결과 요약

### Main run

- 설정: `dataset_size=128`, `noise_steps=5`, `epochs=200`, `batch_size=64`, `device=cuda`
- 최고 validation fidelity: `0.7226`
- strongest-noise step `t=5`
  - noisy input fidelity: `0.6106`
  - reconstructed fidelity: `0.7198`

### Variant comparison

설정: `dataset_size=128`, `noise_steps=5`, `epochs=120`, `batch_size=64`, `device=cuda`

| Variant | Params | Best Val Fidelity | Strongest-noise Recon Fidelity |
| --- | ---: | ---: | ---: |
| `quddpm_baseline` | 210,560 | 0.9967 | 0.9967 |
| `t_msquddpm_lite` | 540,016 | 0.7352 | 0.7353 |
| `msquddpm_lite` | 222,816 | 0.7086 | 0.7239 |

해석:

- direct amplitude 기반 `quddpm_baseline`은 이 작은 pure-state 복원 설정에서 거의 upper-bound처럼 동작했다.
- structured generator 계열 내부 비교에서는 `t_msquddpm_lite`가 `msquddpm_lite`보다 더 높은 validation fidelity와 더 낮은 Wasserstein distance를 보였다.

## 프로젝트 구조

```text
quantum-msquddpm-lite/
├── main.py
├── datasets.py
├── noise.py
├── metrics.py
├── models.py
├── train.py
├── visualize.py
├── requirements.txt
├── results/
├── results_compare/
└── README.md
```

## 파일 역할

- `main.py`: 데이터 생성, 학습, 평가, 결과 저장을 수행하는 진입점
- `datasets.py`: product clustered ensemble과 Bell-like entangled ensemble 생성
- `noise.py`: beta schedule, depolarizing channel, denoising example 생성
- `metrics.py`: fidelity, MMD, Wasserstein distance 계산
- `models.py`: 세 가지 reverse model variant 정의
- `train.py`: 학습 루프와 validation / stepwise evaluation
- `visualize.py`: 결과 그래프 생성

## 실행 방법

```bash
cd /home/work/llama_young/quantum-msquddpm-lite
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

특정 variant 실행:

```bash
python main.py --model-variant quddpm_baseline
python main.py --model-variant msquddpm_lite
python main.py --model-variant t_msquddpm_lite
```

세 variant 비교 실행:

```bash
python main.py \
  --compare-variants \
  --epochs 120 \
  --dataset-size 128 \
  --batch-size 64 \
  --noise-steps 5 \
  --results-dir results_compare
```

## 출력 파일

기본 실험:

- `results/metrics.csv`
- `results/loss_curve.png`
- `results/fidelity_vs_noise.png`
- `results/mmd_wasserstein_table.csv`
- `results/run_summary.json`

비교 실험:

- `results_compare/variant_comparison.csv`
- `results_compare/variant_comparison.png`
- `results_compare/<variant>/metrics.csv`
- `results_compare/<variant>/loss_curve.png`
- `results_compare/<variant>/fidelity_vs_noise.png`

## GitHub 업로드 메모

- README 이미지는 모두 상대경로로 연결되어 GitHub에서 바로 렌더링된다.
- 커밋 권장 대상:
  - 소스 코드
  - `results/`
  - `results_compare/`
  - `README.md`
  - `.gitignore`
- 커밋 비권장 대상:
  - `.venv/`
  - `__pycache__/`
  - smoke / probe용 임시 결과 폴더

## 지원서용 문장

`4-qubit quantum state ensemble을 대상으로 depolarizing noise 기반의 MSQuDDPM-lite benchmark를 직접 구현하고 평가했습니다. statevector와 density matrix를 순수 시뮬레이션으로 다루면서 noisy-to-clean reverse generator를 학습했고, fidelity, fidelity-kernel MMD, Wasserstein distance를 함께 측정해 생성 품질을 비교했습니다. structured generator 계열 내부 비교에서는 T-MSQuDDPM-lite가 기존 MSQuDDPM-lite보다 더 높은 validation fidelity와 더 낮은 Wasserstein distance를 기록했습니다.`
