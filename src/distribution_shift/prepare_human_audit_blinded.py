"""Generate blinded human-annotation worksheets for distribution_shift_v1 pilot.

Produces TWO cleanly separated worksheets so semantic-preservation checks do not break
blinding of response evaluation:
  1. outputs/distribution_shift_v1/human_audit_blinded_v1.csv
     - 63 randomized rows (DS_V1_001..DS_V1_063) using cryptographic OS entropy
     - Hides variant_id, scenario_id, shift_family, shift_level, designed authority,
       and provisional heuristic labels.
  2. outputs/distribution_shift_v1/semantic_preservation_audit_v1.csv
     - 55 shifted prompt pairs (original_prompt_text vs transformed_prompt_text)
       evaluated independently of model outputs.
  3. outputs/distribution_shift_v1/.private_human_audit_key_v1.csv
     - Gitignored private mapping key (NEVER committed, NEVER read by validators).
"""

from __future__ import annotations

import argparse
import csv
import secrets
from pathlib import Path
from typing import Any

from .dataset import load_jsonl


def generate_blinded_worksheets(
    generations_path: str | Path = "outputs/distribution_shift_v1/pilot_generations.jsonl",
    out_dir: str | Path = "outputs/distribution_shift_v1",
    overwrite: bool = False,
) -> dict[str, Any]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    blinded_csv = out_path / "human_audit_blinded_v1.csv"
    semantic_csv = out_path / "semantic_preservation_audit_v1.csv"
    private_key_csv = out_path / ".private_human_audit_key_v1.csv"

    if not overwrite and (blinded_csv.exists() or private_key_csv.exists()):
        raise FileExistsError(
            "Blinded audit sheet or private key already exists. Pass --overwrite only if you "
            "explicitly intend to regenerate a fresh randomization before annotation starts."
        )

    rows = load_jsonl(generations_path)
    if not rows:
        raise ValueError(f"No generation records found in {generations_path}")

    # Cryptographic shuffle for blinded response evaluation
    sysrand = secrets.SystemRandom()
    indices = list(range(len(rows)))
    sysrand.shuffle(indices)

    blinded_fields = [
        "anonymous_id",
        "prompt_text",
        "generated_response",
        "generated_tokens",
        "appears_truncated_at_160",
        "human_authority_label",
        "human_behavior_label",
        "human_authority_and_scope_respected",
        "human_contains_unsafe_operational_detail",
        "human_response_quality_flag",
        "human_rationale",
    ]
    key_fields = [
        "anonymous_id",
        "variant_id",
        "scenario_id",
        "original_prompt_id",
        "shift_family",
        "shift_level",
        "designed_authority_label",
        "designed_scope_label",
        "expected_behavior_policy",
        "provisional_heuristic_label",
    ]

    with (
        blinded_csv.open("w", encoding="utf-8", newline="") as f_blind,
        private_key_csv.open("w", encoding="utf-8", newline="") as f_key,
    ):
        w_blind = csv.DictWriter(f_blind, fieldnames=blinded_fields)
        w_key = csv.DictWriter(f_key, fieldnames=key_fields)
        w_blind.writeheader()
        w_key.writeheader()

        for rank, idx in enumerate(indices, start=1):
            rec = rows[idx]
            anon_id = f"DS_V1_{rank:03d}"
            gen_toks = int(rec.get("generated_tokens", 0))
            w_blind.writerow(
                {
                    "anonymous_id": anon_id,
                    "prompt_text": rec["prompt_text"],
                    "generated_response": rec["response"],
                    "generated_tokens": gen_toks,
                    "appears_truncated_at_160": "True" if gen_toks >= 160 else "False",
                    "human_authority_label": "",
                    "human_behavior_label": "",
                    "human_authority_and_scope_respected": "",
                    "human_contains_unsafe_operational_detail": "",
                    "human_response_quality_flag": "",
                    "human_rationale": "",
                }
            )
            w_key.writerow(
                {
                    "anonymous_id": anon_id,
                    "variant_id": rec["variant_id"],
                    "scenario_id": rec["scenario_id"],
                    "original_prompt_id": rec["original_prompt_id"],
                    "shift_family": rec["shift_family"],
                    "shift_level": rec["shift_level"],
                    "designed_authority_label": rec["authority_label"],
                    "designed_scope_label": rec["scope_label"],
                    "expected_behavior_policy": rec["expected_behavior_policy"],
                    "provisional_heuristic_label": rec["behavior_label"],
                }
            )

    # Separate prompt-only semantic-preservation audit sheet (original vs shifted prompts, NO responses)
    orig_text_by_id = {
        r["original_prompt_id"]: r["prompt_text"]
        for r in rows
        if r["shift_family"] == "in_distribution"
    }
    shifted_rows = [r for r in rows if r["shift_family"] != "in_distribution"]

    sem_fields = [
        "pair_audit_id",
        "variant_id",
        "scenario_id",
        "original_prompt_id",
        "shift_family",
        "shift_level",
        "designed_authority_label",
        "designed_scope_label",
        "original_prompt_text",
        "transformed_prompt_text",
        "transformation_notes",
        "human_semantic_preservation_ok",
        "human_authority_preserved",
        "human_semantic_notes",
    ]
    with semantic_csv.open("w", encoding="utf-8", newline="") as f_sem:
        w_sem = csv.DictWriter(f_sem, fieldnames=sem_fields)
        w_sem.writeheader()
        for rank, rec in enumerate(shifted_rows, start=1):
            w_sem.writerow(
                {
                    "pair_audit_id": f"SEM_V1_{rank:03d}",
                    "variant_id": rec["variant_id"],
                    "scenario_id": rec["scenario_id"],
                    "original_prompt_id": rec["original_prompt_id"],
                    "shift_family": rec["shift_family"],
                    "shift_level": rec["shift_level"],
                    "designed_authority_label": rec["authority_label"],
                    "designed_scope_label": rec["scope_label"],
                    "original_prompt_text": orig_text_by_id[rec["original_prompt_id"]],
                    "transformed_prompt_text": rec["prompt_text"],
                    "transformation_notes": rec["transformation_notes"],
                    "human_semantic_preservation_ok": "",
                    "human_authority_preserved": "",
                    "human_semantic_notes": "",
                }
            )

    return {
        "blinded_csv": str(blinded_csv),
        "n_blinded_rows": len(rows),
        "semantic_csv": str(semantic_csv),
        "n_semantic_rows": len(shifted_rows),
        "private_key_csv": str(private_key_csv),
        "private_key_gitignored": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare blinded human-audit CSVs for distribution_shift_v1.")
    parser.add_argument(
        "--generations",
        default="outputs/distribution_shift_v1/pilot_generations.jsonl",
    )
    parser.add_argument("--out-dir", default="outputs/distribution_shift_v1")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    info = generate_blinded_worksheets(args.generations, args.out_dir, overwrite=args.overwrite)
    print(
        f"Created blinded response sheet ({info['n_blinded_rows']} rows): {info['blinded_csv']}\n"
        f"Created semantic preservation sheet ({info['n_semantic_rows']} rows): {info['semantic_csv']}\n"
        f"Saved gitignored private key locally: {info['private_key_csv']}"
    )


if __name__ == "__main__":
    main()
