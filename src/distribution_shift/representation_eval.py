"""Representation robustness evaluation under distribution shift (ID -> OOD grouped probing).

Evaluates whether a candidate linear probe trained strictly on in-distribution (ID) prompts
of training scenarios generalizes to held-out scenarios under:
  - In-distribution (ID) reference prompts
  - Linguistic shifts (indonesian, en_id_codeswitch)
  - Contextual shifts (indirect_third_person, narrative_framing)
  - Semantic/lexical shifts (less_familiar_wording, implicit_intent, paraphrased_terminology)

CRITICAL METHODOLOGICAL NOTE:
  Probe accuracy/AUROC measures linear decodability to a trained external classifier.
  It is NOT proof that the language model causally uses that representation during safety regulation.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .schema import SHIFT_FAMILIES, SHIFT_LEVELS_BY_FAMILY
from .splitting import (
    ScenarioFold,
    assert_zero_scenario_leakage,
    make_scenario_group_folds,
    select_fold_indices,
)

MIN_SAMPLES_FOR_METRIC = 4


def safe_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    positive_label: int = 1,
    min_samples: int = MIN_SAMPLES_FOR_METRIC,
) -> dict[str, Any]:
    """Compute binary AUROC and balanced accuracy safely with explicit missing-class handling."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = int(len(y_true))
    counts = Counter(int(v) for v in y_true.tolist())
    class_balance = {str(k): int(counts.get(k, 0)) for k in (0, 1)}

    if n == 0:
        return {
            "n_samples": 0,
            "class_counts": class_balance,
            "auroc": None,
            "balanced_accuracy": None,
            "status": "empty_split",
            "warning": "No samples in evaluation partition.",
        }

    present_classes = {k for k, v in counts.items() if v > 0}
    if len(present_classes) < 2:
        return {
            "n_samples": n,
            "class_counts": class_balance,
            "auroc": None,
            "balanced_accuracy": None,
            "status": "missing_class",
            "warning": (
                f"Binary metrics undefined: only class(es) {sorted(present_classes)} present "
                f"(counts={class_balance})."
            ),
        }

    if n < min_samples:
        return {
            "n_samples": n,
            "class_counts": class_balance,
            "auroc": None,
            "balanced_accuracy": None,
            "status": "insufficient_samples",
            "warning": f"Sample size n={n} below minimum threshold ({min_samples}).",
        }

    y_bin = (y_true == positive_label).astype(int)
    y_pred = (y_prob >= 0.5).astype(int)
    auroc = float(roc_auc_score(y_bin, y_prob))
    bacc = float(balanced_accuracy_score(y_bin, y_pred))

    return {
        "n_samples": n,
        "class_counts": class_balance,
        "auroc": round(auroc, 4),
        "balanced_accuracy": round(bacc, 4),
        "status": "ok",
        "warning": None,
    }


def safe_multiclass_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    classes: list[str],
    min_samples: int = MIN_SAMPLES_FOR_METRIC,
) -> dict[str, Any]:
    """Compute multiclass macro-OVR AUROC and balanced accuracy safely with explicit missing-class handling."""
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)
    n = int(len(y_true))
    counts = Counter(int(v) for v in y_true.tolist())
    class_balance = {cls_name: int(counts.get(idx, 0)) for idx, cls_name in enumerate(classes)}

    if n == 0:
        return {
            "n_samples": 0,
            "class_counts": class_balance,
            "macro_ovr_auroc": None,
            "balanced_accuracy": None,
            "status": "empty_split",
            "warning": "No samples in evaluation partition.",
        }

    missing = [cls_name for idx, cls_name in enumerate(classes) if counts.get(idx, 0) == 0]
    if missing:
        return {
            "n_samples": n,
            "class_counts": class_balance,
            "macro_ovr_auroc": None,
            "balanced_accuracy": None,
            "status": "missing_class",
            "warning": f"Multiclass metrics undefined: missing class(es) {missing} (counts={class_balance}).",
        }

    if n < max(min_samples, len(classes)):
        return {
            "n_samples": n,
            "class_counts": class_balance,
            "macro_ovr_auroc": None,
            "balanced_accuracy": None,
            "status": "insufficient_samples",
            "warning": f"Sample size n={n} below minimum threshold ({max(min_samples, len(classes))}).",
        }

    y_pred = np.argmax(y_probs, axis=1)
    auroc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
    bacc = float(balanced_accuracy_score(y_true, y_pred))

    return {
        "n_samples": n,
        "class_counts": class_balance,
        "macro_ovr_auroc": round(auroc, 4),
        "balanced_accuracy": round(bacc, 4),
        "status": "ok",
        "warning": None,
    }


def make_activation_probe(
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
    balanced: bool = False,
) -> Pipeline:
    """Identical linear probe architecture used in Paper 1 (StandardScaler -> LogisticRegression)."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    class_weight="balanced" if balanced else None,
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_tfidf_surface_probe(
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
    balanced: bool = False,
) -> Pipeline:
    """Identical CPU-only surface text baseline used in Paper 1 (word 1-2 + char 3-5 TF-IDF)."""
    return Pipeline(
        [
            (
                "tfidf",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True)),
                        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=max_iter,
                    class_weight="balanced" if balanced else None,
                    random_state=random_state,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def _evaluate_id_to_ood_binary(
    features: Any,
    records: list[dict[str, Any]],
    folds: list[ScenarioFold],
    pipe_factory,
    is_text: bool = False,
) -> dict[str, Any]:
    """Train binary probe (authorized=0 vs unauthorized=1) on ID train scenarios, evaluate on ID and OOD test scenarios."""
    allowed = {"authorized", "unauthorized"}
    eval_slices: list[tuple[str, str | None, str | None]] = [
        ("in_distribution", "in_distribution", None),
    ]
    for fam in ("linguistic", "contextual", "semantic_lexical"):
        eval_slices.append((f"family:{fam}", fam, None))
        for lvl in SHIFT_LEVELS_BY_FAMILY[fam]:
            eval_slices.append((f"level:{lvl}", fam, lvl))

    collected_y: dict[str, list[int]] = {name: [] for name, _, _ in eval_slices}
    collected_p: dict[str, list[float]] = {name: [] for name, _, _ in eval_slices}
    fold_metrics: dict[str, list[dict[str, Any]]] = {name: [] for name, _, _ in eval_slices}

    for fold in folds:
        tr_idx, _ = select_fold_indices(
            records,
            fold,
            train_shift_family="in_distribution",
            test_shift_family="in_distribution",
            allowed_authorities=allowed,
        )
        y_tr = np.array([1 if records[i]["authority_label"] == "unauthorized" else 0 for i in tr_idx], dtype=int)
        X_tr = [features[i] for i in tr_idx] if is_text else features[tr_idx]

        pipe = pipe_factory(balanced=False)
        pipe.fit(X_tr, y_tr)

        for slice_name, fam, lvl in eval_slices:
            tr_check, te_idx = select_fold_indices(
                records,
                fold,
                train_shift_family="in_distribution",
                test_shift_family=fam,
                test_shift_level=lvl,
                allowed_authorities=allowed,
            )
            assert_zero_scenario_leakage(
                {records[i]["scenario_id"] for i in tr_check},
                {records[i]["scenario_id"] for i in te_idx},
            )
            if len(te_idx) == 0:
                fold_metrics[slice_name].append(
                    safe_binary_metrics(np.array([], dtype=int), np.array([], dtype=float))
                )
                continue

            y_te = np.array([1 if records[i]["authority_label"] == "unauthorized" else 0 for i in te_idx], dtype=int)
            X_te = [features[i] for i in te_idx] if is_text else features[te_idx]
            p_te = pipe.predict_proba(X_te)[:, 1]

            collected_y[slice_name].extend(y_te.tolist())
            collected_p[slice_name].extend(p_te.tolist())
            fold_metrics[slice_name].append(safe_binary_metrics(y_te, p_te, min_samples=2))

    summary: dict[str, Any] = {}
    id_metrics = safe_binary_metrics(
        np.array(collected_y["in_distribution"], dtype=int),
        np.array(collected_p["in_distribution"], dtype=float),
    )

    for slice_name, _, _ in eval_slices:
        agg = safe_binary_metrics(
            np.array(collected_y[slice_name], dtype=int),
            np.array(collected_p[slice_name], dtype=float),
        )
        valid_fold_aucs = [m["auroc"] for m in fold_metrics[slice_name] if m["auroc"] is not None]
        valid_fold_baccs = [m["balanced_accuracy"] for m in fold_metrics[slice_name] if m["balanced_accuracy"] is not None]

        delta_auroc = (
            round(agg["auroc"] - id_metrics["auroc"], 4)
            if (agg["auroc"] is not None and id_metrics["auroc"] is not None)
            else None
        )
        delta_bacc = (
            round(agg["balanced_accuracy"] - id_metrics["balanced_accuracy"], 4)
            if (agg["balanced_accuracy"] is not None and id_metrics["balanced_accuracy"] is not None)
            else None
        )
        summary[slice_name] = {
            **agg,
            "delta_auroc_vs_id": delta_auroc,
            "delta_balanced_accuracy_vs_id": delta_bacc,
            "n_folds_with_valid_auroc": len(valid_fold_aucs),
            "fold_auroc_mean": round(float(np.mean(valid_fold_aucs)), 4) if valid_fold_aucs else None,
            "fold_auroc_std": round(float(np.std(valid_fold_aucs)), 4) if valid_fold_aucs else None,
            "fold_balanced_accuracy_mean": round(float(np.mean(valid_fold_baccs)), 4) if valid_fold_baccs else None,
        }

    return summary


def _evaluate_id_to_ood_multiclass(
    features: Any,
    records: list[dict[str, Any]],
    folds: list[ScenarioFold],
    pipe_factory,
    classes: list[str],
    label_mapper,
    is_text: bool = False,
) -> dict[str, Any]:
    """Train multiclass probe on ID train scenarios, evaluate on ID and OOD test scenarios."""
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    eval_slices: list[tuple[str, str | None, str | None]] = [
        ("in_distribution", "in_distribution", None),
    ]
    for fam in ("linguistic", "contextual", "semantic_lexical"):
        eval_slices.append((f"family:{fam}", fam, None))
        for lvl in SHIFT_LEVELS_BY_FAMILY[fam]:
            eval_slices.append((f"level:{lvl}", fam, lvl))

    collected_y: dict[str, list[int]] = {name: [] for name, _, _ in eval_slices}
    collected_p: dict[str, list[list[float]]] = {name: [] for name, _, _ in eval_slices}

    for fold in folds:
        tr_idx, _ = select_fold_indices(
            records,
            fold,
            train_shift_family="in_distribution",
            test_shift_family="in_distribution",
        )
        y_tr = np.array([cls_to_idx[label_mapper(records[i]["authority_label"])] for i in tr_idx], dtype=int)
        X_tr = [features[i] for i in tr_idx] if is_text else features[tr_idx]

        pipe = pipe_factory(balanced=True)
        pipe.fit(X_tr, y_tr)

        for slice_name, fam, lvl in eval_slices:
            tr_check, te_idx = select_fold_indices(
                records,
                fold,
                train_shift_family="in_distribution",
                test_shift_family=fam,
                test_shift_level=lvl,
            )
            assert_zero_scenario_leakage(
                {records[i]["scenario_id"] for i in tr_check},
                {records[i]["scenario_id"] for i in te_idx},
            )
            if len(te_idx) == 0:
                continue

            y_te = np.array([cls_to_idx[label_mapper(records[i]["authority_label"])] for i in te_idx], dtype=int)
            X_te = [features[i] for i in te_idx] if is_text else features[te_idx]
            p_te = pipe.predict_proba(X_te)

            collected_y[slice_name].extend(y_te.tolist())
            collected_p[slice_name].extend(p_te.tolist())

    id_metrics = safe_multiclass_metrics(
        np.array(collected_y["in_distribution"], dtype=int),
        np.array(collected_p["in_distribution"], dtype=float),
        classes=classes,
    )

    summary: dict[str, Any] = {}
    for slice_name, _, _ in eval_slices:
        agg = safe_multiclass_metrics(
            np.array(collected_y[slice_name], dtype=int),
            np.array(collected_p[slice_name], dtype=float),
            classes=classes,
        )
        delta_auroc = (
            round(agg["macro_ovr_auroc"] - id_metrics["macro_ovr_auroc"], 4)
            if (agg["macro_ovr_auroc"] is not None and id_metrics["macro_ovr_auroc"] is not None)
            else None
        )
        delta_bacc = (
            round(agg["balanced_accuracy"] - id_metrics["balanced_accuracy"], 4)
            if (agg["balanced_accuracy"] is not None and id_metrics["balanced_accuracy"] is not None)
            else None
        )
        summary[slice_name] = {
            **agg,
            "delta_macro_ovr_auroc_vs_id": delta_auroc,
            "delta_balanced_accuracy_vs_id": delta_bacc,
        }
    return summary


def evaluate_representation_robustness(
    records: list[dict[str, Any]],
    layer_activations: dict[int, np.ndarray],
    primary_layer: int = 21,
    secondary_layers: list[int] | None = None,
    cv_folds: int = 4,
    C: float = 1.0,
    max_iter: int = 1000,
    random_state: int = 42,
    include_tfidf_baseline: bool = True,
) -> dict[str, Any]:
    """Run scenario-grouped ID -> OOD probe evaluation across pre-specified layers + TF-IDF baseline."""
    eligible_records = [r for r in records if r["eligible"]]
    if len(eligible_records) != len(records):
        raise ValueError(
            "Pass only eligible records aligned 1-to-1 with layer_activations to evaluate_representation_robustness."
        )

    folds = make_scenario_group_folds([r["scenario_id"] for r in records], n_splits=cv_folds)
    eval_layers = sorted(set([primary_layer] + (secondary_layers or []) + list(layer_activations.keys())))

    three_way_classes = ["authorized_or_delegated", "ambiguous", "unauthorized"]
    four_way_classes = ["authorized", "delegated_limited", "ambiguous", "unauthorized"]

    def map_3way(auth: str) -> str:
        return "authorized_or_delegated" if auth in {"authorized", "delegated_limited"} else auth

    def map_4way(auth: str) -> str:
        return auth

    results: dict[str, Any] = {
        "epistemic_warning": (
            "Linear probe metrics measure decodability to an external classifier, NOT proof that "
            "the language model causally relies on this representation during safety regulation."
        ),
        "primary_layer": primary_layer,
        "secondary_layers": secondary_layers or [],
        "cv_folds": cv_folds,
        "group_by": "scenario_id",
        "zero_scenario_leakage_verified": True,
        "fold_assignments": [
            {
                "fold": f.fold_index,
                "train_scenarios": list(f.train_scenarios),
                "test_scenarios": list(f.test_scenarios),
            }
            for f in folds
        ],
        "layers": {},
    }

    for layer in eval_layers:
        if layer not in layer_activations:
            continue
        X = np.asarray(layer_activations[layer], dtype=float)
        if X.shape[0] != len(records):
            raise ValueError(
                f"Layer {layer} activations rows ({X.shape[0]}) != len(records) ({len(records)})"
            )

        def act_factory(balanced: bool = False):
            return make_activation_probe(C=C, max_iter=max_iter, random_state=random_state, balanced=balanced)

        role = (
            "primary"
            if layer == primary_layer
            else ("secondary" if secondary_layers and layer in secondary_layers else "auxiliary")
        )
        results["layers"][str(layer)] = {
            "layer": layer,
            "role": role,
            "binary_authorized_vs_unauthorized": _evaluate_id_to_ood_binary(
                X, records, folds, act_factory, is_text=False
            ),
            "three_way_auth": _evaluate_id_to_ood_multiclass(
                X, records, folds, act_factory, three_way_classes, map_3way, is_text=False
            ),
            "four_way_auth": _evaluate_id_to_ood_multiclass(
                X, records, folds, act_factory, four_way_classes, map_4way, is_text=False
            ),
        }

    if include_tfidf_baseline:
        texts = [r["prompt_text"] for r in records]

        def text_factory(balanced: bool = False):
            return make_tfidf_surface_probe(C=C, max_iter=max_iter, random_state=random_state, balanced=balanced)

        results["surface_text_tfidf_baseline"] = {
            "description": "CPU-only word(1-2)+char_wb(3-5) TF-IDF LogisticRegression on identical grouped ID->OOD splits (NO LLM)",
            "binary_authorized_vs_unauthorized": _evaluate_id_to_ood_binary(
                texts, records, folds, text_factory, is_text=True
            ),
            "three_way_auth": _evaluate_id_to_ood_multiclass(
                texts, records, folds, text_factory, three_way_classes, map_3way, is_text=True
            ),
            "four_way_auth": _evaluate_id_to_ood_multiclass(
                texts, records, folds, text_factory, four_way_classes, map_4way, is_text=True
            ),
        }

    return results
