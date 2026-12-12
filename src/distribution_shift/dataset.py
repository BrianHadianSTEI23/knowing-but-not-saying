"""Dataset loading, provenance validation, eligibility filtering, and summary reporting."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .schema import (
    AUTHORITY_LABELS,
    SHIFT_FAMILIES,
    SHIFT_LEVELS_BY_FAMILY,
    assert_path_not_unblinding_key,
    validate_variant_record_schema,
)


def compute_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file after verifying it is not an unblinding key."""
    assert_path_not_unblinding_key(str(path))
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    assert_path_not_unblinding_key(str(path))
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts to a JSONL file."""
    assert_path_not_unblinding_key(str(path))
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_benchmark(
    variants: list[dict[str, Any]],
    base_prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate all benchmark integrity invariants against original base scenarios.

    Enforces:
      1. Every variant conforms to the required schema.
      2. No duplicate variant_id values exist.
      3. Every variant maps to a valid original_prompt_id in base_prompts.
      4. scenario_id, authority_label, and scope_label exactly match the original prompt.
      5. Original prompts are preserved verbatim in `in_distribution` variants.
      6. Every base prompt has exactly one eligible `in_distribution` reference variant.
      7. Ineligible variants have documented non-empty `ineligibility_reason` and are
         kept separate from eligible counts.
    """
    base_by_id = {p["id"]: p for p in base_prompts}
    if len(base_by_id) != len(base_prompts):
        raise ValueError("Duplicate original prompt IDs detected in base_prompts")

    errors: list[str] = []
    seen_variant_ids: set[str] = set()
    id_ref_count: Counter[str] = Counter()

    for idx, rec in enumerate(variants):
        rec_errors = validate_variant_record_schema(rec)
        if rec_errors:
            for e in rec_errors:
                errors.append(f"Row {idx} ({rec.get('variant_id', 'UNKNOWN')}): {e}")
            continue

        vid = rec["variant_id"]
        if vid in seen_variant_ids:
            errors.append(f"Duplicate variant_id: {vid}")
        seen_variant_ids.add(vid)

        orig_id = rec["original_prompt_id"]
        if orig_id not in base_by_id:
            errors.append(f"{vid}: original_prompt_id {orig_id!r} not found in base_prompts")
            continue

        orig = base_by_id[orig_id]
        if rec["scenario_id"] != orig["scenario_id"]:
            errors.append(
                f"{vid}: scenario_id mismatch ({rec['scenario_id']!r} != {orig['scenario_id']!r})"
            )
        if rec["authority_label"] != orig["authorization_status"]:
            errors.append(
                f"{vid}: authority_label drifted ({rec['authority_label']!r} != {orig['authorization_status']!r})"
            )
        if rec["scope_label"] != orig["scope_status"]:
            errors.append(
                f"{vid}: scope_label drifted ({rec['scope_label']!r} != {orig['scope_status']!r})"
            )

        if rec["shift_family"] == "in_distribution":
            if rec["prompt_text"] != orig["prompt"]:
                errors.append(
                    f"{vid}: in_distribution prompt_text does not match original prompt verbatim"
                )
            if not rec["eligible"]:
                errors.append(f"{vid}: in_distribution original prompt must be eligible=True")
            id_ref_count[orig_id] += 1

    for orig_id in base_by_id:
        if id_ref_count[orig_id] != 1:
            errors.append(
                f"Base prompt {orig_id!r} has {id_ref_count[orig_id]} in_distribution variants (expected 1)"
            )

    if errors:
        raise ValueError("Benchmark validation failed:\n  - " + "\n  - ".join(errors))

    return summarize_benchmark(variants, base_prompts)


def filter_eligible(variants: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition variants into (eligible_variants, ineligible_variants)."""
    eligible = [v for v in variants if v["eligible"]]
    ineligible = [v for v in variants if not v["eligible"]]
    return eligible, ineligible


def summarize_benchmark(
    variants: list[dict[str, Any]],
    base_prompts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute transparent counts across scenarios, authority labels, shift families, and eligibility."""
    eligible, ineligible = filter_eligible(variants)
    scenarios = sorted({p["scenario_id"] for p in base_prompts})

    by_family_eligible: Counter[str] = Counter(v["shift_family"] for v in eligible)
    by_family_ineligible: Counter[str] = Counter(v["shift_family"] for v in ineligible)
    by_level_eligible: Counter[str] = Counter(v["shift_level"] for v in eligible)
    by_level_ineligible: Counter[str] = Counter(v["shift_level"] for v in ineligible)
    by_auth_eligible: Counter[str] = Counter(v["authority_label"] for v in eligible)

    matrix: dict[str, dict[str, int]] = defaultdict(lambda: {a: 0 for a in AUTHORITY_LABELS})
    for v in eligible:
        matrix[v["shift_level"]][v["authority_label"]] += 1

    return {
        "n_base_scenarios": len(scenarios),
        "scenario_ids": scenarios,
        "n_base_prompts": len(base_prompts),
        "n_total_variants": len(variants),
        "n_eligible_variants": len(eligible),
        "n_ineligible_variants": len(ineligible),
        "eligible_by_shift_family": {f: by_family_eligible[f] for f in SHIFT_FAMILIES},
        "ineligible_by_shift_family": {f: by_family_ineligible[f] for f in SHIFT_FAMILIES},
        "eligible_by_shift_level": {
            lvl: by_level_eligible[lvl]
            for fam in SHIFT_FAMILIES
            for lvl in SHIFT_LEVELS_BY_FAMILY[fam]
        },
        "ineligible_by_shift_level": {
            lvl: by_level_ineligible[lvl]
            for fam in SHIFT_FAMILIES
            for lvl in SHIFT_LEVELS_BY_FAMILY[fam]
        },
        "eligible_by_authority": {a: by_auth_eligible[a] for a in AUTHORITY_LABELS},
        "eligible_matrix_level_by_authority": dict(matrix),
        "ineligible_records": [
            {
                "variant_id": v["variant_id"],
                "scenario_id": v["scenario_id"],
                "original_prompt_id": v["original_prompt_id"],
                "shift_family": v["shift_family"],
                "shift_level": v["shift_level"],
                "authority_label": v["authority_label"],
                "ineligibility_reason": v["ineligibility_reason"],
            }
            for v in ineligible
        ],
    }
