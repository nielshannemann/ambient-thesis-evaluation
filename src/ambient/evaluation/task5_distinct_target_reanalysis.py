"""Reaggregate archived profiles after excluding identical gold targets.

No generation, model loading, or rescoring is performed. The same gold-derived
item subset is used for both models and all controls; source files are read-only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from ambient.evaluation.task5_compute_decay_metrics import (
    METRIC_ORDER,
    _trajectory_to_instance_metrics,
    bootstrap_confidence_intervals,
    paired_bootstrap_differences,
    summarize_instance_metrics,
)


SOURCE_FILES = {
    "gold": {"llama": "llama.json", "llada": "llada.json"},
    "distractor": {
        "llama": "llama8b_distractor_rewrite.json",
        "llada": "llada8b_distractor_rewrite.json",
    },
    "cross_instance": {
        "llama": "llama8b_random_matched_rewrite.json",
        "llada": "llada8b_random_matched_rewrite.json",
    },
}


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_shared_distinct_ids(
    records: dict[str, dict[str, dict[str, Any]]],
) -> tuple[list[str], list[str]]:
    """Choose using gold input identity only, never model outcomes."""
    llama, llada = records["llama"], records["llada"]
    if set(llama) != set(llada):
        raise ValueError("The two gold archives must contain the same item IDs.")
    retained, excluded = [], []
    for item_id in sorted(llama):
        for field in ("target_a", "target_b", "prompt", "ambiguity_side"):
            if llama[item_id].get(field) != llada[item_id].get(field):
                raise ValueError(f"Gold inputs differ between models: {item_id}/{field}")
        a = llama[item_id].get("target_a", "").strip()
        b = llama[item_id].get("target_b", "").strip()
        if not a or not b:
            raise ValueError(f"Empty gold target: {item_id}")
        (excluded if a == b else retained).append(item_id)
    if not retained:
        raise ValueError("No distinct gold target pairs remain.")
    return retained, excluded


def validate_archives(archives: dict[str, dict[str, dict[str, Any]]]) -> None:
    reference = set(archives["gold"]["llama"])
    for condition, models in archives.items():
        for model, records in models.items():
            if set(records) != reference:
                raise ValueError(f"Missing or additional IDs in {condition}/{model}")
            for item_id, record in records.items():
                trajectory = record.get("trajectory", [])
                if [p.get("step") for p in trajectory] != list(range(21)):
                    raise ValueError(f"Expected states 0..20: {condition}/{model}/{item_id}")
                values = np.asarray([p["entropy"] for p in trajectory], dtype=float)
                if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                    raise ValueError(f"Invalid entropy: {condition}/{model}/{item_id}")
        for item_id in reference:
            for field in ("prompt", "ambiguity_side", "target_a", "target_b"):
                if models["llama"][item_id].get(field) != models["llada"][item_id].get(field):
                    raise ValueError(f"Unpaired control inputs: {condition}/{item_id}/{field}")


def summarize_subset(
    records: dict[str, dict[str, dict[str, Any]]],
    ids: set[str],
    reps: int,
    ci_level: float,
    seed: int,
) -> dict[str, Any]:
    maps = {}
    output: dict[str, Any] = {"models": {}}
    for model, items in records.items():
        # Preserve source order for the existing individual-model bootstrap.
        metrics = {
            item_id: _trajectory_to_instance_metrics(record["trajectory"])
            for item_id, record in items.items()
            if item_id in ids
        }
        if any(value is None for value in metrics.values()):
            raise ValueError(f"Invalid archived trajectory in {model}")
        maps[model] = metrics
        rows = list(metrics.values())
        output["models"][model] = {
            "num_items": len(rows),
            "metrics": summarize_instance_metrics(rows),
            "confidence_intervals": bootstrap_confidence_intervals(rows, reps, ci_level, seed),
        }
    delta, intervals, n = paired_bootstrap_differences(
        maps["llama"], maps["llada"], reps, ci_level, seed
    )
    output["paired_differences"] = {
        "definition": "LLaDA - LLaMA",
        "num_items": n,
        "metrics": delta,
        "confidence_intervals": intervals,
    }
    return output


def interpolated_curves(records: dict[str, Any], ids: set[str]) -> np.ndarray:
    grid = np.linspace(0, 1, 101)
    curves = []
    for item_id, record in records.items():
        if item_id in ids:
            trajectory = record["trajectory"]
            steps = np.asarray([p["step"] for p in trajectory], dtype=float)
            curves.append(np.interp(grid, steps / steps.max(), [p["entropy"] for p in trajectory]))
    return np.asarray(curves)


def save_curve_summary(archives: dict[str, Any], ids: set[str], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "model", "progress_percent", "mean_entropy", "std_entropy", "ci95_half_width", "num_items"])
        for condition, models in archives.items():
            for model, records in models.items():
                curves = interpolated_curves(records, ids)
                means, stds = curves.mean(axis=0), curves.std(axis=0)
                for t, (mean, std) in enumerate(zip(means, stds)):
                    writer.writerow([condition, model, t, mean, std, 1.96 * std / np.sqrt(len(curves)), len(curves)])


def save_gold_figure(records: dict[str, Any], ids: set[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 3.5), constrained_layout=True)
    for model, color, label in [("llama", "#1f77b4", "LLaMA-8B"), ("llada", "#ff7f0e", "LLaDA-8B")]:
        curves = interpolated_curves(records[model], ids)
        mean = curves.mean(axis=0)
        band = 1.96 * curves.std(axis=0) / np.sqrt(len(curves))
        ax.plot(range(101), mean, color=color, label=label, linewidth=2)
        ax.fill_between(range(101), np.maximum(0, mean - band), np.minimum(1, mean + band), color=color, alpha=0.15)
    ax.set(xlim=(0, 100), ylim=(0, 0.42), xlabel="Model-specific progress (%)", ylabel="Mean entropy of reading weights (bits)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("results/task5"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/robustness/task5_distinct_targets"))
    parser.add_argument("--figure-path", type=Path)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    parser.add_argument("--ci-level", type=float, default=95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output_dir.resolve() == args.source_dir.resolve():
        raise ValueError("Use a separate output directory; archives must remain unchanged.")

    archives, sources = {}, {}
    for condition, files in SOURCE_FILES.items():
        archives[condition], sources[condition] = {}, {}
        for model, filename in files.items():
            path = args.source_dir / filename
            archives[condition][model] = json.loads(path.read_text(encoding="utf-8"))["results"]
            sources[condition][model] = {"path": path.as_posix(), "sha256": file_sha256(path)}
    validate_archives(archives)
    retained, excluded = select_shared_distinct_ids(archives["gold"])
    retained_set = set(retained)
    all_ids = set(archives["gold"]["llama"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "selection_rule": "Exclude gold target_a == target_b after stripping surrounding whitespace; apply these IDs to every condition and model.",
        "num_archived_items": len(all_ids),
        "num_primary_items": len(retained),
        "excluded_ids": excluded,
        "retained_ids": retained,
        "bootstrap_reps": args.bootstrap_reps,
        "ci_level": args.ci_level,
        "seed": args.seed,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "matplotlib": version("matplotlib") if args.figure_path else None,
        "analysis_script_sha256": file_sha256(Path(__file__)),
        "metric_implementation_sha256": file_sha256(Path(_trajectory_to_instance_metrics.__code__.co_filename)),
        "sources": sources,
        "excluded_gold_profiles": {
            model: {
                "all_entropies_equal_one": all(
                    point["entropy"] == 1.0
                    for item_id in excluded
                    for point in records[item_id]["trajectory"]
                )
            }
            for model, records in archives["gold"].items()
        },
    }
    (args.output_dir / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for condition, records in archives.items():
        payload = {
            "metadata": {"selection_manifest": "selection_manifest.json", "condition": condition},
            "primary_distinct_targets": summarize_subset(records, retained_set, args.bootstrap_reps, args.ci_level, args.seed),
            "archived_all_items": summarize_subset(records, all_ids, args.bootstrap_reps, args.ci_level, args.seed),
        }
        (args.output_dir / f"{condition}_metrics.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(condition)
        for metric in METRIC_ORDER:
            primary = payload["primary_distinct_targets"]
            delta = primary["paired_differences"]
            print(metric, "LLaMA", primary["models"]["llama"]["metrics"][metric], "LLaDA", primary["models"]["llada"]["metrics"][metric], "delta", delta["metrics"][metric], "CI", delta["confidence_intervals"][metric])
    save_curve_summary(archives, retained_set, args.output_dir / "profile_curves.csv")
    if args.figure_path:
        save_gold_figure(archives["gold"], retained_set, args.figure_path)
    for models in sources.values():
        for source in models.values():
            if file_sha256(Path(source["path"])) != source["sha256"]:
                raise RuntimeError("A source archive changed during analysis.")
    print(f"Retained {len(retained)}; excluded {len(excluded)}. Source hashes unchanged.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
