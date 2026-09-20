from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = (
    REPO_ROOT
    / "results"
    / "task5"
    / "temporal_semantic_commitment_comparison.csv"
)
OUTPUT_PATH = (
    REPO_ROOT
    / "thesis"
    / "graphics"
    / "task5_semantic_entropy_profiles.png"
)


def main() -> None:
    series: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    with INPUT_PATH.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            series[row["series"]].append(
                (
                    float(row["progress_pct"]),
                    float(row["mean_entropy"]),
                    float(row["band_entropy"]),
                )
            )

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    specifications = [
        ("llama_gold", "LLaMA", "#0072B2"),
        ("llada_gold", "LLaDA", "#D55E00"),
    ]
    for key, label, color in specifications:
        rows = sorted(series[key])
        progress = [row[0] for row in rows]
        means = [row[1] for row in rows]
        lower = [max(row[1] - row[2], 0.0) for row in rows]
        upper = [min(row[1] + row[2], 1.0) for row in rows]
        ax.plot(progress, means, color=color, linewidth=2.0, label=label)
        ax.fill_between(progress, lower, upper, color=color, alpha=0.15)

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.42)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Normalized profile progress (%)")
    ax.set_ylabel("Mean reading-preference entropy (bits)")
    ax.grid(color="#D9D9D9", linewidth=0.7, alpha=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
