from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ambient.visualization.task4_layerwise import extract_metric_series, load_json, safe_std_series


INPUT_PATH = REPO_ROOT / "results/task4/layerwise_probe_results_with_vne_controls.json"
OUTPUT_DIR = REPO_ROOT / "thesis/graphics"
PANEL_FILES = {
    "side_reconstructed": "task4_single_side_disambiguated_accuracy.png",
    "fully_disambiguated": "task4_fully_disambiguated_accuracy.png",
}


def plot_panel(results: dict, out_path: Path, limits: tuple[float, float]) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    # Fixed margins keep both exported panels aligned and their labels inside the canvas.
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.20, top=0.97)
    for model, label, color in (
        ("llama", "LLaMA-8B", "tab:blue"),
        ("llada", "LLaDA-8B", "tab:orange"),
    ):
        layers, values = extract_metric_series(results[model], "mean_accuracy")
        std = safe_std_series(results[model], "mean_accuracy")
        ax.plot(layers, values, marker="o", color=color, label=label)
        if std is not None:
            ax.fill_between(layers, values - std, values + std, color=color, alpha=0.18)
    ax.set(xlabel="Layer", ylabel="Held-out accuracy", xlim=(0, 33), ylim=limits)
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_yticks([tick / 10 for tick in range(5, 10) if limits[0] <= tick / 10 <= limits[1]])
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]:
        bounds = text.get_window_extent(renderer)
        if not (0 <= bounds.x0 <= bounds.x1 <= fig.bbox.width and
                0 <= bounds.y0 <= bounds.y1 <= fig.bbox.height):
            raise RuntimeError(f"Plot label lies outside the canvas: {text.get_text()}")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    results = load_json(INPUT_PATH)["results"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lower, upper = 1.0, 0.0
    for mode in PANEL_FILES:
        for model in ("llama", "llada"):
            _, values = extract_metric_series(results[mode][model], "mean_accuracy")
            std = safe_std_series(results[mode][model], "mean_accuracy")
            lower = min(lower, float((values - std).min()))
            upper = max(upper, float((values + std).max()))
    limits = (lower - 0.02, upper + 0.02)
    # Each 10-inch plot is reduced to roughly 3.4 inches in the thesis panel.
    with plt.rc_context(
        {
            "font.size": 24,
            "axes.labelsize": 24,
            "xtick.labelsize": 22,
            "ytick.labelsize": 22,
            "legend.fontsize": 22,
        }
    ):
        for mode, filename in PANEL_FILES.items():
            plot_panel(results[mode], OUTPUT_DIR / filename, limits)


if __name__ == "__main__":
    main()
