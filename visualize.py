from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PALETTE = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "gray": "#6e7781",
    "border": "#d0d7de",
    "text": "#24292f",
}

VARIANT_LABELS = {
    "quddpm_baseline": "Baseline",
    "msquddpm_lite": "MSQuDDPM-lite",
    "t_msquddpm_lite": "T-MSQuDDPM-lite",
}


def _styled_axis(figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])
    ax.tick_params(colors=PALETTE["text"], labelsize=10)
    ax.grid(axis="y", color=PALETTE["border"], alpha=0.4, linewidth=0.8)
    return fig, ax


def plot_loss_curve(history: pd.DataFrame, output_path: str) -> None:
    fig, ax = _styled_axis((8.2, 4.8))
    ax.plot(
        history["epoch"],
        history["train_loss"],
        label="Train loss",
        linewidth=2.2,
        color=PALETTE["blue"],
    )
    ax.plot(
        history["epoch"],
        history["val_loss"],
        label="Validation loss",
        linewidth=2.2,
        color=PALETTE["orange"],
    )
    ax.set_xlabel("Epoch", color=PALETTE["text"])
    ax.set_ylabel("Loss", color=PALETTE["text"])
    ax.set_title("Training Loss", color=PALETTE["text"], fontsize=13, pad=10)
    ax.margins(x=0.02)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_fidelity_vs_noise(step_metrics: pd.DataFrame, output_path: str) -> None:
    fig, ax = _styled_axis((8.2, 4.8))
    ax.plot(
        step_metrics["timestep"],
        step_metrics["noisy_fidelity_mean"],
        marker="o",
        markersize=5.5,
        linewidth=2.2,
        color=PALETTE["gray"],
        label="Noisy input",
    )
    ax.plot(
        step_metrics["timestep"],
        step_metrics["recon_fidelity_mean"],
        marker="s",
        markersize=5.5,
        linewidth=2.2,
        color=PALETTE["green"],
        label="Reconstructed",
    )
    ax.set_xlabel("Noise timestep", color=PALETTE["text"])
    ax.set_ylabel("Mean fidelity", color=PALETTE["text"])
    ax.set_title("Fidelity vs Noise", color=PALETTE["text"], fontsize=13, pad=10)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks(step_metrics["timestep"].tolist())
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_variant_comparison(comparison: pd.DataFrame, output_path: str) -> None:
    fig, ax = _styled_axis((9.2, 5.0))
    labels = [VARIANT_LABELS.get(name, name) for name in comparison["model_variant"]]
    x_positions = range(len(comparison))
    width = 0.34

    bars_best = ax.bar(
        [position - width / 2 for position in x_positions],
        comparison["best_val_fidelity"],
        width=width,
        color=PALETTE["blue"],
        label="Best validation fidelity",
    )
    bars_tmax = ax.bar(
        [position + width / 2 for position in x_positions],
        comparison["tmax_recon_fidelity"],
        width=width,
        color=PALETTE["green"],
        label="Strongest-noise recon fidelity",
    )

    for bars in (bars_best, bars_tmax):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.014,
                f"{height:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=PALETTE["text"],
            )

    ax.set_xticks(list(x_positions), labels)
    ax.set_ylabel("Fidelity", color=PALETTE["text"])
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Variant Comparison", color=PALETTE["text"], fontsize=13, pad=10)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
