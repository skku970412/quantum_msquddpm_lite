from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from datasets import QuantumEnsemble


@dataclass
class DenoisingExamples:
    noisy_density_matrices: np.ndarray
    target_statevectors: np.ndarray
    target_density_matrices: np.ndarray
    timesteps: np.ndarray
    labels: np.ndarray


def linear_beta_schedule(
    num_steps: int,
    beta_start: float = 0.02,
    beta_end: float = 0.18,
) -> np.ndarray:
    if num_steps < 1:
        raise ValueError("num_steps must be positive.")
    return np.linspace(beta_start, beta_end, num_steps, dtype=np.float32)


def depolarize_density_matrix(rho: np.ndarray, beta: float) -> np.ndarray:
    dim = rho.shape[-1]
    identity = np.eye(dim, dtype=np.complex64)
    return ((1.0 - beta) * rho + beta * identity / dim).astype(np.complex64)


def depolarize_density_matrix_torch(rho: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    dim = rho.shape[-1]
    identity = torch.eye(dim, dtype=rho.dtype, device=rho.device)
    beta = beta.view(-1, 1, 1)
    return (1.0 - beta) * rho + beta * identity.unsqueeze(0) / dim


def build_forward_trajectory(rho: np.ndarray, betas: np.ndarray) -> list[np.ndarray]:
    states = [rho.astype(np.complex64)]
    current = rho.astype(np.complex64)
    for beta in betas:
        current = depolarize_density_matrix(current, float(beta))
        states.append(current)
    return states


def build_denoising_examples(
    ensemble: QuantumEnsemble,
    betas: np.ndarray,
) -> DenoisingExamples:
    noisy_density_matrices = []
    target_statevectors = []
    target_density_matrices = []
    timesteps = []
    labels = []

    for statevector, density_matrix, label in zip(
        ensemble.statevectors,
        ensemble.density_matrices,
        ensemble.labels,
        strict=True,
    ):
        trajectory = build_forward_trajectory(density_matrix, betas)
        for timestep, noisy_rho in enumerate(trajectory):
            noisy_density_matrices.append(noisy_rho)
            target_statevectors.append(statevector)
            target_density_matrices.append(density_matrix)
            timesteps.append(timestep)
            labels.append(label)

    return DenoisingExamples(
        noisy_density_matrices=np.asarray(noisy_density_matrices, dtype=np.complex64),
        target_statevectors=np.asarray(target_statevectors, dtype=np.complex64),
        target_density_matrices=np.asarray(target_density_matrices, dtype=np.complex64),
        timesteps=np.asarray(timesteps, dtype=np.int64),
        labels=np.asarray(labels),
    )


class QuantumDenoisingDataset(Dataset):
    def __init__(self, examples: DenoisingExamples) -> None:
        self.noisy_density_matrices = torch.from_numpy(examples.noisy_density_matrices)
        self.target_statevectors = torch.from_numpy(examples.target_statevectors)
        self.target_density_matrices = torch.from_numpy(examples.target_density_matrices)
        self.timesteps = torch.from_numpy(examples.timesteps)
        self.labels = examples.labels

    def __len__(self) -> int:
        return int(self.timesteps.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        return {
            "noisy_density_matrix": self.noisy_density_matrices[index],
            "target_statevector": self.target_statevectors[index],
            "target_density_matrix": self.target_density_matrices[index],
            "timestep": self.timesteps[index],
            "label": self.labels[index],
        }
