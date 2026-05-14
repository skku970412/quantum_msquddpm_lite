from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass
class QuantumEnsemble:
    statevectors: np.ndarray
    density_matrices: np.ndarray
    labels: np.ndarray


def normalize_statevector(statevector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(statevector)
    if norm == 0:
        raise ValueError("Statevector norm must be non-zero.")
    return statevector / norm


def statevector_to_density_matrix(statevector: np.ndarray) -> np.ndarray:
    return np.outer(statevector, np.conjugate(statevector))


def kron_all(states: Iterable[np.ndarray]) -> np.ndarray:
    iterator = iter(states)
    result = next(iterator)
    for state in iterator:
        result = np.kron(result, state)
    return result


def single_qubit_state(theta: float, phi: float) -> np.ndarray:
    return np.array(
        [
            np.cos(theta / 2.0),
            np.exp(1j * phi) * np.sin(theta / 2.0),
        ],
        dtype=np.complex128,
    )


def sample_product_clustered_state(
    num_qubits: int,
    rng: np.random.Generator,
    theta_std: float = 0.18,
    phi_std: float = 0.28,
) -> np.ndarray:
    cluster_centers = [
        (0.35 * np.pi, 0.15 * np.pi),
        (0.65 * np.pi, 0.85 * np.pi),
        (0.90 * np.pi, 1.40 * np.pi),
        (0.20 * np.pi, 1.75 * np.pi),
    ]
    base_theta, base_phi = cluster_centers[int(rng.integers(0, len(cluster_centers)))]
    local_states = []
    for _ in range(num_qubits):
        theta = np.clip(base_theta + rng.normal(0.0, theta_std), 0.0, np.pi)
        phi = (base_phi + rng.normal(0.0, phi_std)) % (2.0 * np.pi)
        local_states.append(single_qubit_state(theta, phi))
    return normalize_statevector(kron_all(local_states))


def sample_bell_like_entangled_state(
    rng: np.random.Generator,
    phase_std: float = 0.20,
    amplitude_std: float = 0.14,
) -> np.ndarray:
    theta_1 = np.clip(np.pi / 4.0 + rng.normal(0.0, amplitude_std), 0.0, np.pi / 2.0)
    theta_2 = np.clip(np.pi / 4.0 + rng.normal(0.0, amplitude_std), 0.0, np.pi / 2.0)
    phi_1 = rng.normal(0.0, phase_std)
    phi_2 = rng.normal(0.0, phase_std)

    bell_1 = np.array(
        [
            np.cos(theta_1),
            0.0,
            0.0,
            np.exp(1j * phi_1) * np.sin(theta_1),
        ],
        dtype=np.complex128,
    )
    bell_2 = np.array(
        [
            np.cos(theta_2),
            0.0,
            0.0,
            np.exp(1j * phi_2) * np.sin(theta_2),
        ],
        dtype=np.complex128,
    )
    return normalize_statevector(np.kron(bell_1, bell_2))


def build_state_ensemble(
    num_qubits: int = 4,
    dataset_size: int = 128,
    entangled_fraction: float = 0.25,
    seed: int = 7,
) -> QuantumEnsemble:
    if num_qubits != 4:
        raise ValueError("This MVP targets 4-qubit experiments.")
    if not 0.0 <= entangled_fraction <= 1.0:
        raise ValueError("entangled_fraction must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    entangled_count = int(round(dataset_size * entangled_fraction))
    product_count = dataset_size - entangled_count

    statevectors = []
    labels = []
    for _ in range(product_count):
        statevectors.append(sample_product_clustered_state(num_qubits, rng))
        labels.append("product_clustered")
    for _ in range(entangled_count):
        statevectors.append(sample_bell_like_entangled_state(rng))
        labels.append("bell_like")

    permutation = rng.permutation(dataset_size)
    shuffled_states = [statevectors[idx] for idx in permutation]
    shuffled_labels = [labels[idx] for idx in permutation]

    state_array = np.asarray(shuffled_states, dtype=np.complex64)
    density_array = np.asarray(
        [statevector_to_density_matrix(state) for state in state_array],
        dtype=np.complex64,
    )
    label_array = np.asarray(shuffled_labels)

    return QuantumEnsemble(
        statevectors=state_array,
        density_matrices=density_array,
        labels=label_array,
    )


def split_ensemble(
    ensemble: QuantumEnsemble,
    test_ratio: float = 0.2,
    seed: int = 7,
) -> tuple[QuantumEnsemble, QuantumEnsemble]:
    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    total = ensemble.statevectors.shape[0]
    indices = rng.permutation(total)
    split_idx = int(total * (1.0 - test_ratio))
    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    def _select(selected: np.ndarray) -> QuantumEnsemble:
        return QuantumEnsemble(
            statevectors=ensemble.statevectors[selected],
            density_matrices=ensemble.density_matrices[selected],
            labels=ensemble.labels[selected],
        )

    return _select(train_idx), _select(test_idx)
