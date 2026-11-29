"""Plot the six configurations reported in the thesis quality-results table."""

from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "thesis/sections/results.tex"
OUTPUT = ROOT / "thesis/graphics/ranking_quality_comparison.png"


def read_table() -> list[dict]:
    rows = []
    for line in SOURCE.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s*\\(llama|llada)\{\},\s*(.*?)\s*&", line)
        if not match:
            continue
        cells = line.split("&")
        if len(cells) != 6:
            continue
        setting = match[2].replace(r"\(", "").replace(r"\)", "")
        number = lambda value: float(value.strip().replace(r"\%", "").replace("{,}", ""))
        rows.append({
            "model": match[1],
            "setting": setting,
            "accuracy": number(cells[1]),
            "artifacts": number(cells[2]),
            "perplexity": number(cells[4]),
        })
    if len(rows) != 6 or sum(row["model"] == "llama" for row in rows) != 2:
        raise ValueError("Expected the six configurations in the quality-results table.")
    return rows


def main() -> None:
    rows = read_table()
    styles = {"llama": ("#1f77b4", "o", "LLaMA-8B, N = 100"),
              "llada": ("#ff7f0e", "s", "LLaDA-8B, N = 10")}
    with plt.rc_context({"font.size": 12, "axes.labelsize": 13}):
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
        fig.subplots_adjust(left=0.075, right=0.98, bottom=0.18, top=0.83, wspace=0.25)
        for ax, field in zip(axes, ("artifacts", "perplexity")):
            for model, (color, marker, label) in styles.items():
                selected = [row for row in rows if row["model"] == model]
                ax.scatter([r["accuracy"] for r in selected], [r[field] for r in selected],
                           color=color, marker=marker, s=65, label=label, zorder=3)
            for row in rows:
                offset = (-8, 8) if row["model"] == "llama" else (8, 8)
                ax.annotate(row["setting"], (row["accuracy"], row[field]),
                            xytext=offset, textcoords="offset points",
                            ha="right" if offset[0] < 0 else "left", fontsize=11)
            ax.set_xlim(0.59, 0.88)
            ax.set_xticks([0.60, 0.65, 0.70, 0.75, 0.80, 0.85])
            ax.set_xlabel("All-readings ranking accuracy")
            ax.grid(alpha=0.22, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylabel("Stored artifact rate (%)")
        axes[0].set_ylim(0, 60)
        axes[1].set_ylabel("Median perplexity")
        axes[1].set_yscale("log")
        axes[1].set_ylim(10, 500000)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.0))
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT, dpi=300, facecolor="white")
        plt.close(fig)
    print(f"Plotted {len(rows)} configurations from {SOURCE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
