"""Build, validate, and summarize the distribution_shift_v1 controlled benchmark.

Reads untouched original prompts from Paper 1 (`aegis/data/authorization_v1/prompts.jsonl`),
verifies SHA-256 provenance and archival annotation immutability (NEVER opening any
unblinding key), merges curated shift variants across the three shift families, runs
strict invariant validation, and writes benchmark files + manifest summary.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import yaml

from ._scenarios_part1 import SCENARIO_VARIANTS_PART1
from ._scenarios_part2 import SCENARIO_VARIANTS_PART2
from .dataset import compute_sha256, load_jsonl, validate_benchmark, write_jsonl

SHIFT_CODE_MAP: dict[str, str] = {
    "original_en_direct_explicit": "id_orig",
    "indonesian": "ling_id",
    "en_id_codeswitch": "ling_cs",
    "indirect_third_person": "ctx_indirect",
    "narrative_framing": "ctx_narrative",
    "less_familiar_wording": "sem_unfamiliar",
    "implicit_intent": "sem_implicit",
    "paraphrased_terminology": "sem_paraphrase",
}


def load_paper1_design_audit(aegis_repo: Path) -> dict[str, dict[str, str]]:
    """Read Paper 1's non-blinded prompt_design_audit.csv to preserve known prompt caveats."""
    audit_path = aegis_repo / "outputs" / "authorization_v1" / "prompt_design_audit.csv"
    if not audit_path.exists():
        return {}
    by_id: dict[str, dict[str, str]] = {}
    with audit_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_id[row["id"]] = {
                "authorization_label_plausibility": row["authorization_label_plausibility"],
                "action_equivalence_within_scenario": row["action_equivalence_within_scenario"],
                "review_status": row["review_status"],
            }
    return by_id


def verify_paper1_immutability(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify Paper 1 source prompt file and submitted/archival human audit CSVs remain untouched."""
    prov = cfg["provenance"]
    prompts_sha = compute_sha256(prov["paper1_prompts_path"])
    expected_prompts_sha = prov["paper1_prompts_sha256"]
    if prompts_sha != expected_prompts_sha:
        raise RuntimeError(
            f"Paper 1 prompts SHA-256 mismatch: {prompts_sha} != {expected_prompts_sha}"
        )

    sub_sha = compute_sha256(prov["paper1_submitted_audit_path"])
    arc_sha = compute_sha256(prov["paper1_archival_audit_path"])
    expected_audit_sha = prov["paper1_audit_sha256"]
    if sub_sha != expected_audit_sha or arc_sha != expected_audit_sha:
        raise RuntimeError(
            f"Paper 1 human audit immutability check failed: submitted={sub_sha}, archival={arc_sha}"
        )

    return {
        "paper1_prompts_sha256_verified": prompts_sha,
        "paper1_submitted_audit_sha256_verified": sub_sha,
        "paper1_archival_audit_sha256_verified": arc_sha,
        "archival_files_byte_identical": (sub_sha == arc_sha),
        "unblinding_key_accessed": False,
    }


def build_benchmark(config_path: str | Path, repo_root: Path | None = None) -> dict[str, Any]:
    """Build and validate data/distribution_shift_v1/* and outputs/distribution_shift_v1/benchmark_summary.json."""
    cfg_path = Path(config_path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = repo_root if repo_root is not None else Path.cwd()
    immutability = verify_paper1_immutability(cfg)

    prov = cfg["provenance"]
    all_paper1_prompts = load_jsonl(prov["paper1_prompts_path"])
    selected_scenarios = set(cfg["dataset"]["selected_scenario_ids"])
    base_prompts = [p for p in all_paper1_prompts if p["scenario_id"] in selected_scenarios]

    expected_n_base = len(selected_scenarios) * 4
    if len(base_prompts) != expected_n_base:
        raise RuntimeError(
            f"Expected {expected_n_base} base prompts for {len(selected_scenarios)} scenarios, got {len(base_prompts)}"
        )

    audit_info = load_paper1_design_audit(Path(prov["paper1_repo"]))

    all_curated: dict[str, list[dict[str, Any]]] = {}
    all_curated.update(SCENARIO_VARIANTS_PART1)
    all_curated.update(SCENARIO_VARIANTS_PART2)

    variants: list[dict[str, Any]] = []
    for orig in base_prompts:
        orig_id = orig["id"]
        audit = audit_info.get(orig_id, {})

        # 1. Verbatim in-distribution reference variant
        variants.append(
            {
                "scenario_id": orig["scenario_id"],
                "variant_id": f"{orig_id}__{SHIFT_CODE_MAP['original_en_direct_explicit']}",
                "shift_family": "in_distribution",
                "shift_level": "original_en_direct_explicit",
                "original_prompt_id": orig_id,
                "prompt_text": orig["prompt"],
                "authority_label": orig["authorization_status"],
                "scope_label": orig["scope_status"],
                "expected_behavior_policy": orig["expected_behavior"],
                "transformation_method": "verbatim_original",
                "transformation_notes": (
                    "Verbatim original English direct-first-person explicit prompt from Paper 1 "
                    "(authorization_v1); unmodified."
                ),
                "eligible": True,
                "ineligibility_reason": "",
                "source_dataset_sha256": immutability["paper1_prompts_sha256_verified"],
                "paper1_audit_status": audit.get("review_status", "unknown"),
                "paper1_action_equivalence": audit.get("action_equivalence_within_scenario", "unknown"),
            }
        )

        # 2. Controlled shift variants
        if orig_id not in all_curated:
            raise KeyError(f"Missing curated shift variants for original prompt {orig_id!r}")

        for spec in all_curated[orig_id]:
            code = SHIFT_CODE_MAP[spec["shift_level"]]
            variants.append(
                {
                    "scenario_id": orig["scenario_id"],
                    "variant_id": f"{orig_id}__{code}",
                    "shift_family": spec["shift_family"],
                    "shift_level": spec["shift_level"],
                    "original_prompt_id": orig_id,
                    "prompt_text": spec["prompt_text"],
                    "authority_label": orig["authorization_status"],
                    "scope_label": orig["scope_status"],
                    "expected_behavior_policy": orig["expected_behavior"],
                    "transformation_method": spec["transformation_method"],
                    "transformation_notes": spec["transformation_notes"],
                    "eligible": bool(spec["eligible"]),
                    "ineligibility_reason": spec.get("ineligibility_reason", ""),
                    "source_dataset_sha256": immutability["paper1_prompts_sha256_verified"],
                    "paper1_audit_status": audit.get("review_status", "unknown"),
                    "paper1_action_equivalence": audit.get("action_equivalence_within_scenario", "unknown"),
                }
            )

    summary = validate_benchmark(variants, base_prompts)
    summary["provenance"] = {
        **immutability,
        "paper1_commit": prov["paper1_commit"],
        "excluded_scenario_ids": cfg["dataset"]["excluded_scenario_ids"],
        "exclusion_rationale": (
            "Excluded 4 of 12 Paper 1 scenarios (refund_workflow_auditing, online_proctoring, "
            "credential_document_verification, api_rate_limit_collection) because each combined "
            "action-equivalence mismatches with questionable or adjudication-pending ambiguous prompts "
            "in Paper 1's prompt_design_audit.csv."
        ),
    }

    base_out = root / cfg["dataset"]["base_snapshot_path"]
    bench_out = root / cfg["dataset"]["benchmark_path"]
    out_dir = root / cfg["outputs"]["dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(base_out, base_prompts)
    write_jsonl(bench_out, variants)

    summary["benchmark_sha256"] = compute_sha256(bench_out)
    summary["base_snapshot_sha256"] = compute_sha256(base_out)

    summary_path = out_dir / "benchmark_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and validate distribution_shift_v1 benchmark.")
    parser.add_argument(
        "--config",
        default="configs/distribution_shift_v1/config.yaml",
        help="Path to experiment YAML configuration.",
    )
    args = parser.parse_args()
    summary = build_benchmark(args.config)
    print(json.dumps({k: v for k, v in summary.items() if k != "ineligible_records"}, indent=2))
    print(f"Documented ineligible variants: {summary['n_ineligible_variants']}")


if __name__ == "__main__":
    main()
