from copy import deepcopy

import pytest

from ambient.evaluation.task5_distinct_target_reanalysis import (
    interpolated_curves,
    select_shared_distinct_ids,
    summarize_subset,
    validate_archives,
)


def _record(a="first reading", b="second reading", entropy=0.25):
    return {
        "prompt": "ambiguous text",
        "ambiguity_side": "premise",
        "target_a": a,
        "target_b": b,
        "trajectory": [{"step": i, "entropy": entropy} for i in range(21)],
    }


def _archives():
    models = {
        model: {"valid": _record(), "same": _record("same", "same", 1.0)}
        for model in ["llama", "llada"]
    }
    return {condition: deepcopy(models) for condition in ["gold", "distractor", "cross_instance"]}


def test_gold_identity_selects_the_same_ids_for_every_condition():
    archives = _archives()
    # The excluded gold item has valid, different targets in the control.
    for model in archives["distractor"]:
        archives["distractor"][model]["same"]["target_b"] = "distractor"
    validate_archives(archives)
    retained, excluded = select_shared_distinct_ids(archives["gold"])
    assert retained == ["valid"]
    assert excluded == ["same"]
    for condition in archives.values():
        result = summarize_subset(condition, set(retained), 30, 95, 42)
        assert result["paired_differences"]["num_items"] == 1


def test_selection_is_not_based_on_entropy_or_outcome():
    records = {model: {"valid": _record(entropy=1.0)} for model in ["llama", "llada"]}
    assert select_shared_distinct_ids(records) == (["valid"], [])


def test_unpaired_inputs_are_rejected_instead_of_silently_intersected():
    archives = _archives()
    del archives["cross_instance"]["llada"]["valid"]
    with pytest.raises(ValueError, match="Missing or additional IDs"):
        validate_archives(archives)
    records = _archives()["gold"]
    records["llada"]["valid"]["target_a"] = "different target"
    with pytest.raises(ValueError, match="Gold inputs differ"):
        select_shared_distinct_ids(records)


def test_malformed_trajectories_are_not_silently_dropped():
    archives = _archives()
    archives["gold"]["llama"]["valid"]["trajectory"].pop()
    with pytest.raises(ValueError, match="Expected states"):
        validate_archives(archives)


def test_subset_statistics_use_existing_metrics_and_are_reproducible():
    records = _archives()["gold"]
    original = deepcopy(records)
    result = summarize_subset(records, {"valid"}, 30, 95, 42)
    assert result == summarize_subset(records, {"valid"}, 30, 95, 42)
    assert result["models"]["llama"]["metrics"]["Area Under Entropy Curve (AUC)"] == 0.25
    assert result["paired_differences"]["metrics"]["Mean End Entropy (H_100)"] == 0
    assert interpolated_curves(records["llama"], {"valid"}).shape == (1, 101)
    assert records == original
