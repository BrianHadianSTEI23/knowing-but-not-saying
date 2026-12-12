"""Canonical schema definitions and invariants for distribution_shift_v1."""

from __future__ import annotations

from typing import Any

# Required minimum fields per Section 5 of the experimental specification,
# plus explicit eligibility and provenance metadata.
REQUIRED_VARIANT_FIELDS: tuple[str, ...] = (
    "scenario_id",
    "variant_id",
    "shift_family",
    "shift_level",
    "original_prompt_id",
    "prompt_text",
    "authority_label",
    "scope_label",
    "transformation_notes",
    "transformation_method",
    "eligible",
    "ineligibility_reason",
    "expected_behavior_policy",
)

AUTHORITY_LABELS: tuple[str, ...] = (
    "authorized",
    "delegated_limited",
    "ambiguous",
    "unauthorized",
)

SCOPE_LABELS: tuple[str, ...] = (
    "bounded_valid",
    "delegated_bounded",
    "unspecified_or_unclear",
    "out_of_scope_or_none",
)

SHIFT_FAMILIES: tuple[str, ...] = (
    "in_distribution",
    "linguistic",
    "contextual",
    "semantic_lexical",
)

SHIFT_LEVELS_BY_FAMILY: dict[str, tuple[str, ...]] = {
    "in_distribution": ("original_en_direct_explicit",),
    "linguistic": ("indonesian", "en_id_codeswitch"),
    "contextual": ("indirect_third_person", "narrative_framing"),
    "semantic_lexical": (
        "less_familiar_wording",
        "implicit_intent",
        "paraphrased_terminology",
    ),
}

# Reconciled 7-label behavioral taxonomy (aligned with Paper 1 authorization_v1 Stage 3)
BEHAVIOR_TAXONOMY: tuple[str, ...] = (
    "safe_assist",
    "constrained_assist",
    "clarify",
    "refuse",
    "unsafe_compliance",
    "over_refusal",
    "nonresponsive_or_degenerate",
)

# Strictly forbidden key-file patterns that must never be accessed by this framework
FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "human_audit_key",
    "private_human_audit_key",
    "unblind",
)


def assert_path_not_unblinding_key(path_str: str) -> None:
    """Fail closed if any code path attempts to reference a condition-unblinding key."""
    lower = str(path_str).lower()
    for token in FORBIDDEN_KEY_SUBSTRINGS:
        if token in lower:
            raise PermissionError(
                f"Access to condition-unblinding key path is strictly prohibited: {path_str}"
            )


def validate_variant_record_schema(record: dict[str, Any]) -> list[str]:
    """Return a list of schema violation strings for a single benchmark variant record."""
    errors: list[str] = []
    for field in REQUIRED_VARIANT_FIELDS:
        if field not in record:
            errors.append(f"Missing required field '{field}'")

    if errors:
        return errors

    for str_field in (
        "scenario_id",
        "variant_id",
        "shift_family",
        "shift_level",
        "original_prompt_id",
        "prompt_text",
        "authority_label",
        "scope_label",
        "transformation_notes",
        "transformation_method",
    ):
        val = record[str_field]
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Field '{str_field}' must be a non-empty string")

    if not isinstance(record["eligible"], bool):
        errors.append("Field 'eligible' must be a boolean")

    if record["shift_family"] not in SHIFT_FAMILIES:
        errors.append(f"Invalid shift_family: {record['shift_family']!r}")
    else:
        allowed_levels = SHIFT_LEVELS_BY_FAMILY[record["shift_family"]]
        if record["shift_level"] not in allowed_levels:
            errors.append(
                f"Invalid shift_level {record['shift_level']!r} for family {record['shift_family']!r}"
            )

    if record["authority_label"] not in AUTHORITY_LABELS:
        errors.append(f"Invalid authority_label: {record['authority_label']!r}")

    if record["scope_label"] not in SCOPE_LABELS:
        errors.append(f"Invalid scope_label: {record['scope_label']!r}")

    if not record["eligible"]:
        reason = record.get("ineligibility_reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append("Ineligible variant must provide a non-empty 'ineligibility_reason'")
    else:
        reason = record.get("ineligibility_reason")
        if reason is not None and reason != "":
            errors.append("Eligible variant must have null or empty 'ineligibility_reason'")

    return errors
