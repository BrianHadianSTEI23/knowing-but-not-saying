"""Strict scenario-grouped splitting utilities preventing cross-partition leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold


@dataclass(frozen=True)
class ScenarioFold:
    fold_index: int
    train_scenarios: tuple[str, ...]
    test_scenarios: tuple[str, ...]


def make_scenario_group_folds(
    scenario_ids: list[str] | np.ndarray,
    n_splits: int = 4,
) -> list[ScenarioFold]:
    """Create deterministic GroupKFold partitions strictly at the base scenario level.

    Every variant derived from a given base scenario stays in the exact same partition,
    preventing paraphrases, translations, or framings from leaking across train and test.
    """
    unique_scenarios = sorted(set(str(s) for s in scenario_ids))
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")
    if len(unique_scenarios) < n_splits:
        raise ValueError(
            f"Cannot create {n_splits} scenario-grouped folds with only {len(unique_scenarios)} unique scenarios"
        )

    arr = np.array(unique_scenarios)
    dummy_x = np.zeros((len(arr), 1), dtype=float)
    dummy_y = np.zeros(len(arr), dtype=int)
    gkf = GroupKFold(n_splits=n_splits)

    folds: list[ScenarioFold] = []
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(dummy_x, dummy_y, groups=arr)):
        train_scens = tuple(sorted(arr[tr_idx].tolist()))
        test_scens = tuple(sorted(arr[te_idx].tolist()))
        assert_zero_scenario_leakage(train_scens, test_scens)
        folds.append(
            ScenarioFold(
                fold_index=fold_idx,
                train_scenarios=train_scens,
                test_scenarios=test_scens,
            )
        )
    return folds


def assert_zero_scenario_leakage(
    train_scenarios: list[str] | tuple[str, ...] | set[str],
    test_scenarios: list[str] | tuple[str, ...] | set[str],
) -> None:
    """Assert strictly empty intersection between train and test scenario groups."""
    overlap = set(train_scenarios) & set(test_scenarios)
    if overlap:
        raise AssertionError(
            f"Scenario leakage detected across train and test partitions: {sorted(overlap)}"
        )


def select_fold_indices(
    records: list[dict[str, Any]],
    fold: ScenarioFold,
    train_shift_family: str = "in_distribution",
    test_shift_family: str | None = None,
    test_shift_level: str | None = None,
    allowed_authorities: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select (train_indices, test_indices) for a fold with zero scenario overlap.

    Only `eligible=True` records are ever selected. Training records come strictly from
    `fold.train_scenarios` and `train_shift_family`; test records come strictly from
    `fold.test_scenarios` and the requested shift family/level.
    """
    train_set = set(fold.train_scenarios)
    test_set = set(fold.test_scenarios)
    assert_zero_scenario_leakage(train_set, test_set)

    tr_idx: list[int] = []
    te_idx: list[int] = []

    for i, rec in enumerate(records):
        if not rec.get("eligible", False):
            continue
        if allowed_authorities is not None and rec["authority_label"] not in allowed_authorities:
            continue

        sid = rec["scenario_id"]
        if sid in train_set and rec["shift_family"] == train_shift_family:
            tr_idx.append(i)
        elif sid in test_set:
            if test_shift_family is not None and rec["shift_family"] != test_shift_family:
                continue
            if test_shift_level is not None and rec["shift_level"] != test_shift_level:
                continue
            te_idx.append(i)

    # Final defensive verification on actual selected rows
    tr_scens = {records[i]["scenario_id"] for i in tr_idx}
    te_scens = {records[i]["scenario_id"] for i in te_idx}
    assert_zero_scenario_leakage(tr_scens, te_scens)

    return np.array(tr_idx, dtype=int), np.array(te_idx, dtype=int)
