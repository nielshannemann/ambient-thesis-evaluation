from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ambient.visualization.task4_layerwise import load_json, plot_two_model_curves


INPUT_PATH = REPO_ROOT / "results/task4/layerwise_probe_results_with_vne_controls.json"
OUTPUT_DIR = REPO_ROOT / "thesis/graphics"
PANEL_FILES = {
    "side_reconstructed": "task4_single_side_disambiguated_accuracy.png",
    "fully_disambiguated": "task4_fully_disambiguated_accuracy.png",
}


def main() -> None:
    results = load_json(INPUT_PATH)["results"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
            plot_two_model_curves(
                out_path=OUTPUT_DIR / filename,
                title="",
                ylabel="Held-out accuracy",
                llama_results=results[mode]["llama"],
                llada_results=results[mode]["llada"],
                metric_key="mean_accuracy",
                show_error_band=True,
            )


if __name__ == "__main__":
    main()
