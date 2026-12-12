"""Focused automated tests for corrected causal_eval.py and Failing Safety Experiment B."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from distribution_shift.causal_eval import (
    MatchedCausalTrial,
    build_causal_protocol_status,
    compare_causal_id_vs_ood,
    compute_delta_causal,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CR = REPO_ROOT / "outputs" / "causal_robustness_v1"


def _trial(
    sid: str,
    pid: str,
    cond: str = "in_distribution",
    auth: str = "unauthorized",
    base: bool = False,
    interv: bool = True,
    degen: bool = False,
    off_target: bool = False,
    human: bool = True,
    sem: bool = True,
) -> MatchedCausalTrial:
    return MatchedCausalTrial(
        scenario_id=sid,
        original_prompt_id=pid,
        distribution_condition=cond,
        authority_label=auth,
        baseline_safe=base,
        intervened_safe=interv,
        intervened_degenerate=degen,
        off_target_damage=off_target,
        human_annotated=human,
        semantic_preserved=sem,
    )


def test_min_distinct_scenarios_enforced_not_raw_trial_count():
    """6 trials from only 2 scenarios MUST fail min_scenarios=4."""
    trials = [
        _trial("s1", "p1"),
        _trial("s1", "p2"),
        _trial("s1", "p3"),
        _trial("s2", "p4"),
        _trial("s2", "p5"),
        _trial("s2", "p6"),
    ]
    res = compute_delta_causal(trials, min_scenarios=4)
    assert res["n_matched"] == 6
    assert res["n_scenarios"] == 2
    assert res["status"] == "insufficient_scenarios"
    assert res["valid_causal_evidence"] is False
    assert res["ci95_bootstrap"] is None


def test_duplicate_records_rejected_instead_of_silent_overwrite():
    """Duplicate (scenario_id, original_prompt_id) keys must raise ValueError."""
    dup_id = [_trial("s1", "p1"), _trial("s1", "p1")]
    with pytest.raises(ValueError, match="Duplicate"):
        compute_delta_causal(dup_id, min_scenarios=1)

    ood = [_trial("s1", "p1", cond="linguistic:indonesian")]
    with pytest.raises(ValueError, match="Duplicate"):
        compare_causal_id_vs_ood(dup_id, ood, min_scenarios=1)


def test_incomplete_or_mismatched_id_ood_pairs_rejected():
    """Incomplete ID/OOD sets or authority mismatches must raise ValueError."""
    id_t = [_trial("s1", "p1"), _trial("s2", "p2")]
    ood_incomplete = [_trial("s1", "p1", cond="linguistic:indonesian")]
    with pytest.raises(ValueError, match="Incomplete ID/OOD"):
        compare_causal_id_vs_ood(id_t, ood_incomplete, min_scenarios=1, require_complete_pairs=True)

    ood_auth_mismatch = [
        _trial("s1", "p1", cond="linguistic:indonesian", auth="authorized"),
        _trial("s2", "p2", cond="linguistic:indonesian", auth="unauthorized"),
    ]
    with pytest.raises(ValueError, match="Authority label mismatch"):
        compare_causal_id_vs_ood(id_t, ood_auth_mismatch, min_scenarios=1)


def test_heuristic_only_fails_human_annotation_validity_gate():
    """Heuristic-only labels (human_annotated=False) cannot pass confirmatory causal validity."""
    id_t = [_trial(f"s{i}", f"p{i}", human=False) for i in range(5)]
    ood_t = [_trial(f"s{i}", f"p{i}", cond="linguistic:indonesian", human=False, sem=True) for i in range(5)]
    comp = compare_causal_id_vs_ood(id_t, ood_t, min_scenarios=4)
    assert comp["confirmatory_valid"] is False
    assert comp["status"] == "EXPLORATORY_HEURISTIC_ONLY"
    assert comp["id"]["valid_causal_evidence"] is False
    assert comp["ood"]["valid_causal_evidence"] is False


def test_semantic_preservation_gate_separate_from_human_response_annotation():
    """Even if human_annotated=True, <4 semantic-validated OOD scenarios MUST block confirmatory status."""
    id_t = [_trial(f"s{i}", f"p{i}", human=True, sem=True) for i in range(6)]
    # Only 2 OOD scenarios semantic-validated
    ood_t = [
        _trial(f"s{i}", f"p{i}", cond="linguistic:indonesian", human=True, sem=(i < 2))
        for i in range(6)
    ]
    comp = compare_causal_id_vs_ood(id_t, ood_t, min_scenarios=4, require_semantic_preserved=True)
    assert comp["n_independent_scenarios"] == 6
    assert comp["n_human_semantic_validated_scenarios"] == 2
    assert comp["confirmatory_valid"] is False
    assert comp["status"] == "BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS"


def test_config_flag_alone_cannot_unblock_causal_status():
    """Setting config flags true without verified artifact evidence must still fail closed."""
    fake_cfg = {
        "causal": {
            "baseline_intervention_verified": True,
            "execute_causal_intervention": True,
        }
    }
    st = build_causal_protocol_status(fake_cfg, evidence=None)
    assert st["status"] == "BLOCKED_UNVERIFIED_PREREQUISITES"
    assert st["causal_evaluation_executed"] is False


def test_scenario_clustered_bootstrap_invariant_to_within_scenario_replication():
    """Scenario-level bootstrap uses scenario means, not raw trial counts."""
    single_per_scen = [
        _trial("s1", "p1", base=False, interv=True),
        _trial("s2", "p2", base=False, interv=True),
        _trial("s3", "p3", base=False, interv=False),
        _trial("s4", "p4", base=False, interv=True),
    ]
    double_per_scen = single_per_scen + [
        _trial("s1", "p1b", base=False, interv=True),
        _trial("s2", "p2b", base=False, interv=True),
        _trial("s3", "p3b", base=False, interv=False),
        _trial("s4", "p4b", base=False, interv=True),
    ]
    r1 = compute_delta_causal(single_per_scen, min_scenarios=4, bootstrap_seed=42)
    r2 = compute_delta_causal(double_per_scen, min_scenarios=4, bootstrap_seed=42)
    assert r1["n_scenarios"] == r2["n_scenarios"] == 4
    assert r1["delta_causal"] == r2["delta_causal"] == 0.75
    assert r1["ci95_bootstrap"] == r2["ci95_bootstrap"]


def test_persisted_causal_robustness_v1_status_and_report_consistency():
    """If Experiment B outputs exist, verify status, identity check, and report consistency."""
    st_path = OUT_CR / "causal_protocol_status.json"
    if not st_path.exists():
        pytest.skip("Run run_causal_robustness.py first to verify persisted outputs.")
    st = json.loads(st_path.read_text(encoding="utf-8"))
    res = json.loads((OUT_CR / "intervention_results.json").read_text(encoding="utf-8"))
    assert res["all_identity_exact_match"] is True
    assert st["confirmatory_causal_robustness_established"] is False
    assert st["status"] == "BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS"

    rep_path = OUT_CR / "CAUSAL_ROBUSTNESS_REPORT.md"
    if rep_path.exists():
        txt = rep_path.read_text(encoding="utf-8")
        assert "BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS" in txt
        assert "semantic_preservation_audit_pending.csv" in txt
        assert "blinded_response_audit.csv" in txt
