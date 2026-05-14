from __future__ import annotations

import numpy as np
import torch

try:
    import ot
except ModuleNotFoundError:  # pragma: no cover - handled at runtime
    ot = None


def _hermitian_part(matrix: np.ndarray) -> np.ndarray:
    return 0.5 * (matrix + matrix.conjugate().T)


def _matrix_sqrt_psd(matrix: np.ndarray) -> np.ndarray:
    hermitian = _hermitian_part(matrix)
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    clipped = np.clip(eigenvalues.real, 0.0, None)
    sqrt_diag = np.sqrt(clipped)
    return (eigenvectors * sqrt_diag[np.newaxis, :]) @ eigenvectors.conjugate().T


def density_matrix_fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sqrt_rho = _matrix_sqrt_psd(rho)
    middle = _hermitian_part(sqrt_rho @ sigma @ sqrt_rho)
    sqrt_middle = _matrix_sqrt_psd(middle)
    fidelity = float(np.square(np.trace(sqrt_middle).real))
    return float(np.clip(fidelity, 0.0, 1.0))


def pure_to_density_fidelity(statevector: np.ndarray, rho: np.ndarray) -> float:
    fidelity = np.vdot(statevector, rho @ statevector)
    return float(np.clip(fidelity.real, 0.0, 1.0))


def mean_pure_to_density_fidelity(
    statevectors: np.ndarray,
    density_matrices: np.ndarray,
) -> float:
    values = [
        pure_to_density_fidelity(statevector, density_matrix)
        for statevector, density_matrix in zip(statevectors, density_matrices, strict=True)
    ]
    return float(np.mean(values))


def torch_pure_to_density_fidelity(
    statevectors: torch.Tensor,
    density_matrices: torch.Tensor,
) -> torch.Tensor:
    bra = statevectors.conj().unsqueeze(1)
    ket = statevectors.unsqueeze(-1)
    values = torch.matmul(torch.matmul(bra, density_matrices), ket).squeeze(-1).squeeze(-1)
    return values.real.clamp(0.0, 1.0)


def pairwise_fidelity_matrix(
    ensemble_a: np.ndarray,
    ensemble_b: np.ndarray,
) -> np.ndarray:
    matrix = np.zeros((ensemble_a.shape[0], ensemble_b.shape[0]), dtype=np.float64)
    for i, rho in enumerate(ensemble_a):
        for j, sigma in enumerate(ensemble_b):
            matrix[i, j] = density_matrix_fidelity(rho, sigma)
    return matrix


def mmd_fidelity(
    ensemble_a: np.ndarray,
    ensemble_b: np.ndarray,
) -> float:
    k_xx = pairwise_fidelity_matrix(ensemble_a, ensemble_a)
    k_yy = pairwise_fidelity_matrix(ensemble_b, ensemble_b)
    k_xy = pairwise_fidelity_matrix(ensemble_a, ensemble_b)
    mmd_sq = k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()
    return float(max(mmd_sq, 0.0))


def wasserstein_fidelity_distance(
    ensemble_a: np.ndarray,
    ensemble_b: np.ndarray,
    sinkhorn_reg: float = 0.05,
    use_sinkhorn: bool = True,
) -> float:
    if ot is None:
        raise RuntimeError("POT is not installed. Install it with `pip install POT`.")

    cost = 1.0 - pairwise_fidelity_matrix(ensemble_a, ensemble_b)
    a = np.full(ensemble_a.shape[0], 1.0 / ensemble_a.shape[0], dtype=np.float64)
    b = np.full(ensemble_b.shape[0], 1.0 / ensemble_b.shape[0], dtype=np.float64)

    if use_sinkhorn:
        value = ot.sinkhorn2(a, b, cost, reg=sinkhorn_reg)
    else:
        value = ot.emd2(a, b, cost)
    return float(value)
