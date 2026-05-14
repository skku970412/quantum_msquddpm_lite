from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from datasets import build_state_ensemble, split_ensemble
from models import MODEL_VARIANTS, build_model
from noise import QuantumDenoisingDataset, build_denoising_examples, linear_beta_schedule
from train import TrainingConfig, evaluate_stepwise_metrics, predict_density_matrices, set_seed, train_model
from visualize import plot_fidelity_vs_noise, plot_loss_curve, plot_variant_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MSQuDDPM-lite benchmark for 4-qubit state ensembles.")
    parser.add_argument("--qubits", type=int, default=4)
    parser.add_argument("--dataset-size", type=int, default=128)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--entangled-fraction", type=float, default=0.25)
    parser.add_argument("--noise-steps", type=int, default=5)
    parser.add_argument("--beta-start", type=float, default=0.02)
    parser.add_argument("--beta-end", type=float, default=0.18)
    parser.add_argument("--epochs", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--generator-layers", type=int, default=2)
    parser.add_argument("--time-embedding-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--sinkhorn-reg", type=float, default=0.05)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model-variant", choices=MODEL_VARIANTS, default="msquddpm_lite")
    parser.add_argument("--compare-variants", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_dataloaders(
    train_dataset: QuantumDenoisingDataset,
    test_dataset: QuantumDenoisingDataset,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    pin_memory = device.type == "cuda"
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader


def save_run_outputs(
    output_dir: Path,
    history: pd.DataFrame,
    step_metrics: pd.DataFrame,
    run_summary: dict[str, object],
) -> None:
    history.to_csv(output_dir / "metrics.csv", index=False)
    step_metrics.to_csv(output_dir / "mmd_wasserstein_table.csv", index=False)
    plot_loss_curve(history, str(output_dir / "loss_curve.png"))
    plot_fidelity_vs_noise(step_metrics, str(output_dir / "fidelity_vs_noise.png"))
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as file:
        json.dump(run_summary, file, ensure_ascii=False, indent=2)


def _json_safe(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()
    return value


def run_variant_experiment(
    variant: str,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    betas: torch.Tensor | pd.Series | list[float],
    train_dataset: QuantumDenoisingDataset,
    test_dataset: QuantumDenoisingDataset,
    train_examples,
    test_examples,
    train_size: int,
    test_size: int,
) -> dict[str, object]:
    set_seed(args.seed)
    train_loader, test_loader = build_dataloaders(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        batch_size=args.batch_size,
        device=device,
        seed=args.seed,
    )

    model = build_model(
        variant=variant,
        num_qubits=args.qubits,
        num_timesteps=args.noise_steps,
        hidden_dim=args.hidden_dim,
        generator_layers=args.generator_layers,
        time_embedding_dim=args.time_embedding_dim,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    train_config = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        sinkhorn_reg=args.sinkhorn_reg,
    )
    history = train_model(model, train_loader, test_loader, train_config, device)

    predicted_test_density = predict_density_matrices(
        model,
        test_examples,
        batch_size=args.batch_size,
        device=device,
    )
    step_metrics = evaluate_stepwise_metrics(
        test_examples,
        predicted_test_density,
        sinkhorn_reg=args.sinkhorn_reg,
        use_sinkhorn=True,
    )

    final_row = history.iloc[-1].to_dict()
    best_row = history.loc[history["val_loss"].idxmin()].to_dict()
    strongest_noise_row = step_metrics.loc[step_metrics["timestep"].idxmax()].to_dict()
    run_summary = {
        "model_variant": variant,
        "parameter_count": int(parameter_count),
        "device": str(device),
        "betas": [float(beta) for beta in betas],
        "train_size": train_size,
        "test_size": test_size,
        "final_epoch_metrics": {key: float(value) for key, value in final_row.items()},
        "best_epoch_metrics": {key: float(value) for key, value in best_row.items()},
        "strongest_noise_metrics": {
            key: _json_safe(value)
            for key, value in strongest_noise_row.items()
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    save_run_outputs(output_dir, history, step_metrics, run_summary)

    summary_snapshot = pd.DataFrame(
        [
            {
                "model_variant": variant,
                "best_val_epoch": int(best_row["epoch"]),
                "best_val_loss": float(best_row["val_loss"]),
                "best_val_fidelity": float(best_row["val_fidelity"]),
                "last_recon_fidelity": float(strongest_noise_row["recon_fidelity_mean"]),
                "last_noisy_fidelity": float(strongest_noise_row["noisy_fidelity_mean"]),
                "parameter_count": int(parameter_count),
            }
        ]
    )
    summary_snapshot.to_csv(output_dir / "summary_snapshot.csv", index=False)

    return {
        "model_variant": variant,
        "parameter_count": int(parameter_count),
        "best_val_epoch": int(best_row["epoch"]),
        "best_val_loss": float(best_row["val_loss"]),
        "best_val_fidelity": float(best_row["val_fidelity"]),
        "final_val_loss": float(final_row["val_loss"]),
        "final_val_fidelity": float(final_row["val_fidelity"]),
        "tmax_noisy_fidelity": float(strongest_noise_row["noisy_fidelity_mean"]),
        "tmax_recon_fidelity": float(strongest_noise_row["recon_fidelity_mean"]),
        "tmax_noisy_mmd": float(strongest_noise_row["noisy_mmd"]),
        "tmax_recon_mmd": float(strongest_noise_row["recon_mmd"]),
        "tmax_noisy_wasserstein": float(strongest_noise_row["noisy_wasserstein"]),
        "tmax_recon_wasserstein": float(strongest_noise_row["recon_wasserstein"]),
        "output_dir": str(output_dir),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    project_root = Path(__file__).resolve().parent
    results_dir = (project_root / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    betas = linear_beta_schedule(args.noise_steps, args.beta_start, args.beta_end)
    full_ensemble = build_state_ensemble(
        num_qubits=args.qubits,
        dataset_size=args.dataset_size,
        entangled_fraction=args.entangled_fraction,
        seed=args.seed,
    )
    train_ensemble, test_ensemble = split_ensemble(
        full_ensemble,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    train_examples = build_denoising_examples(train_ensemble, betas)
    test_examples = build_denoising_examples(test_ensemble, betas)
    train_dataset = QuantumDenoisingDataset(train_examples)
    test_dataset = QuantumDenoisingDataset(test_examples)

    if args.compare_variants:
        variants = list(MODEL_VARIANTS)
        comparison_rows = []
        for variant in variants:
            variant_dir = results_dir / variant
            comparison_rows.append(
                run_variant_experiment(
                    variant=variant,
                    args=args,
                    device=device,
                    output_dir=variant_dir,
                    betas=betas,
                    train_dataset=train_dataset,
                    test_dataset=test_dataset,
                    train_examples=train_examples,
                    test_examples=test_examples,
                    train_size=int(train_ensemble.statevectors.shape[0]),
                    test_size=int(test_ensemble.statevectors.shape[0]),
                )
            )

        comparison_df = pd.DataFrame(comparison_rows).sort_values(
            by=["best_val_fidelity", "tmax_recon_fidelity"],
            ascending=False,
        )
        comparison_df.to_csv(results_dir / "variant_comparison.csv", index=False)
        plot_variant_comparison(comparison_df, str(results_dir / "variant_comparison.png"))

        print(f"Device: {device}")
        print(f"Compared variants: {', '.join(variants)}")
        print(f"Train/Test size: {train_ensemble.statevectors.shape[0]}/{test_ensemble.statevectors.shape[0]}")
        print(f"Saved comparison to: {results_dir / 'variant_comparison.csv'}")
        print(f"Saved comparison plot to: {results_dir / 'variant_comparison.png'}")
        return

    summary = run_variant_experiment(
        variant=args.model_variant,
        args=args,
        device=device,
        output_dir=results_dir,
        betas=betas,
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        train_examples=train_examples,
        test_examples=test_examples,
        train_size=int(train_ensemble.statevectors.shape[0]),
        test_size=int(test_ensemble.statevectors.shape[0]),
    )

    print(f"Device: {device}")
    print(f"Model variant: {args.model_variant}")
    print(f"Train/Test size: {train_ensemble.statevectors.shape[0]}/{test_ensemble.statevectors.shape[0]}")
    print(f"Best validation fidelity: {summary['best_val_fidelity']:.4f}")
    print(f"Saved outputs to: {results_dir}")


if __name__ == "__main__":
    main()
