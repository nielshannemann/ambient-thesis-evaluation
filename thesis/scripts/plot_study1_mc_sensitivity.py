from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PATH = REPO_ROOT / "thesis" / "graphics" / "study1_mc_sensitivity.png"
DIFFUSION_STEPS = [2, 4, 8, 16, 32, 64, 128]
MC_SAMPLES = [2, 4, 8, 16, 32, 64, 128, 256]
METRIC_SECTION = "Normalized_Cleaned (Original Script Baseline)"
METRIC_NAME = "Ranking Accuracy (All valid < distractor)"


def load_accuracy(path: Path) -> float:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return float(payload[METRIC_SECTION][METRIC_NAME])


def main() -> None:
    colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#6B6B6B",
    ]
    markers = ["o", "s", "^", "D", "v", "P", "X"]

    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    for step_count, color, marker in zip(
        DIFFUSION_STEPS, colors, markers, strict=True
    ):
        values = [
            load_accuracy(
                REPO_ROOT
                / "results"
                / f"llada8b-n10-d{step_count}"
                / f"metrics_summary_mc{sample_count}.json"
            )
            for sample_count in MC_SAMPLES
        ]
        ax.plot(
            MC_SAMPLES,
            values,
            color=color,
            marker=marker,
            linewidth=1.8,
            markersize=4.5,
            label=fr"LLaDA $T={step_count}$",
        )

    llama_full = load_accuracy(
        REPO_ROOT / "results" / "llama8b-n100" / "metrics_summary.json"
    )
    ax.axhline(
        llama_full,
        color="#111111",
        linestyle="--",
        linewidth=1.7,
        label=fr"LLaMA $N=100$ ({llama_full:.3f})",
    )

    matched_mean = 0.704
    matched_low = 0.676
    matched_high = 0.729
    ax.axhspan(
        matched_low,
        matched_high,
        color="#777777",
        alpha=0.14,
        zorder=0,
    )
    ax.axhline(
        matched_mean,
        color="#555555",
        linestyle=":",
        linewidth=1.5,
        label=r"LLaMA subsampled to $N=10$ (0.704)",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks(MC_SAMPLES)
    ax.set_xticklabels([str(value) for value in MC_SAMPLES])
    ax.set_ylim(0.35, 0.79)
    ax.set_xlabel(r"Monte Carlo masking patterns $K$")
    ax.set_ylabel("All-readings ranking accuracy")
    ax.grid(axis="both", color="#D9D9D9", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=3,
        frameon=False,
        fontsize=8.2,
        handlelength=2.6,
        columnspacing=1.3,
    )

    fig.tight_layout(rect=(0, 0.13, 1, 1))
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
