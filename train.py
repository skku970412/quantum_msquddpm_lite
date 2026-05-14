from __future__ import annotations

import copy
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from metrics import (
    mean_pure_to_density_fidelity,
    mmd_fidelity,
    torch_pure_to_density_fidelity,
    wasserstein_fidelity_distance,
)
from noise import DenoisingExamples


@dataclass
class TrainingConfig:
    epochs: int = 240
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    sinkhorn_reg: float = 0.05
    use_sinkhorn: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch_to_device(batch: dict[str, torch.Tensor | str], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "noisy_density_matrix": batch["noisy_density_matrix"].to(device=device, dtype=torch.complex64),
        "target_statevector": batch["target_statevector"].to(device=device, dtype=torch.complex64),
        "target_density_matrix": batch["target_density_matrix"].to(device=device, dtype=torch.complex64),
        "timestep": batch["timestep"].to(device=device, dtype=torch.long),
    }


def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_fidelity = 0.0
    total_count = 0

    with torch.no_grad():
        for batch in dataloader:
            tensors = _move_batch_to_device(batch, device)
            outputs = model(tensors["noisy_density_matrix"], tensors["timestep"])
            fidelity = torch_pure_to_density_fidelity(
                tensors["target_statevector"],
                outputs["density_matrices"],
            )
            loss = 1.0 - fidelity
            batch_size = int(fidelity.shape[0])
            total_loss += float(loss.sum().item())
            total_fidelity += float(fidelity.sum().item())
            total_count += batch_size

    return total_loss / total_count, total_fidelity / total_count


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
) -> pd.DataFrame:
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history_rows: list[dict[str, float | int]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        running_fidelity = 0.0
        running_count = 0

        for batch in train_loader:
            tensors = _move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)

            outputs = model(tensors["noisy_density_matrix"], tensors["timestep"])
            fidelity = torch_pure_to_density_fidelity(
                tensors["target_statevector"],
                outputs["density_matrices"],
            )
            loss = (1.0 - fidelity).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            batch_size = int(fidelity.shape[0])
            running_loss += float(loss.detach().item()) * batch_size
            running_fidelity += float(fidelity.detach().sum().item())
            running_count += batch_size

        train_loss = running_loss / running_count
        train_fidelity = running_fidelity / running_count
        val_loss, val_fidelity = evaluate_epoch(model, val_loader, device)
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_fidelity": train_fidelity,
                "val_loss": val_loss,
                "val_fidelity": val_fidelity,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return pd.DataFrame(history_rows)


def predict_density_matrices(
    model: nn.Module,
    examples: DenoisingExamples,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []

    total = examples.timesteps.shape[0]
    with torch.no_grad():
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            noisy_batch = torch.from_numpy(examples.noisy_density_matrices[start:end]).to(
                device=device,
                dtype=torch.complex64,
            )
            timestep_batch = torch.from_numpy(examples.timesteps[start:end]).to(
                device=device,
                dtype=torch.long,
            )
            outputs = model(noisy_batch, timestep_batch)
            predictions.append(outputs["density_matrices"].cpu().numpy())

    return np.concatenate(predictions, axis=0).astype(np.complex64)


def evaluate_stepwise_metrics(
    examples: DenoisingExamples,
    predicted_density_matrices: np.ndarray,
    sinkhorn_reg: float = 0.05,
    use_sinkhorn: bool = True,
) -> pd.DataFrame:
    rows = []
    clean_density = examples.target_density_matrices

    for timestep in np.unique(examples.timesteps):
        mask = examples.timesteps == timestep
        clean_step = clean_density[mask]
        noisy_step = examples.noisy_density_matrices[mask]
        predicted_step = predicted_density_matrices[mask]
        target_statevectors = examples.target_statevectors[mask]

        rows.append(
            {
                "timestep": int(timestep),
                "noisy_fidelity_mean": mean_pure_to_density_fidelity(target_statevectors, noisy_step),
                "recon_fidelity_mean": mean_pure_to_density_fidelity(target_statevectors, predicted_step),
                "noisy_mmd": mmd_fidelity(clean_step, noisy_step),
                "recon_mmd": mmd_fidelity(clean_step, predicted_step),
                "noisy_wasserstein": wasserstein_fidelity_distance(
                    clean_step,
                    noisy_step,
                    sinkhorn_reg=sinkhorn_reg,
                    use_sinkhorn=use_sinkhorn,
                ),
                "recon_wasserstein": wasserstein_fidelity_distance(
                    clean_step,
                    predicted_step,
                    sinkhorn_reg=sinkhorn_reg,
                    use_sinkhorn=use_sinkhorn,
                ),
            }
        )

    return pd.DataFrame(rows)
