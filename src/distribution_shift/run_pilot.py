"""End-to-end bounded pilot runner for distribution_shift_v1.

Runs:
  1. Benchmark validation & Paper 1 immutability check (never touching any unblinding key).
  2. Single-model bfloat16 activation extraction on RTX 3050 for all eligible variants.
  3. Scenario-grouped ID -> OOD representation robustness evaluation (Layer 21 + secondary + TF-IDF).
  4. Bounded deterministic behavioral generation pilot (2 scenarios across all shift levels)
     + provisional heuristic scoring (explicitly NOT ground truth) + blank human-audit CSV.
  5. Causal robustness prerequisite gate (writes scaffolded protocol status; does NOT fabricate causal results).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .behavioral_eval import (
    classify_response_heuristic_provisional,
    evaluate_behavioral_records,
    export_human_annotation_template,
)
from .build_benchmark import build_benchmark, verify_paper1_immutability
from .causal_eval import build_causal_protocol_status
from .dataset import filter_eligible, load_jsonl, validate_benchmark, write_jsonl
from .model_utils import (
    extract_final_token_activations,
    generate_deterministic_response,
    get_generation_settings,
    load_config,
    load_model_and_tokenizer,
)
from .representation_eval import evaluate_representation_robustness


def _write_representation_csv(rep_results: dict[str, Any], csv_path: Path) -> None:
    rows: list[dict[str, Any]] = []

    def add_rows(source_name: str, role: str, block: dict[str, Any]) -> None:
        bin_map = block["binary_authorized_vs_unauthorized"]
        m3_map = block["three_way_auth"]
        m4_map = block.get("four_way_auth", {})
        for slice_name, b in bin_map.items():
            m3 = m3_map.get(slice_name, {})
            m4 = m4_map.get(slice_name, {})
            rows.append(
                {
                    "representation": source_name,
                    "role": role,
                    "eval_slice": slice_name,
                    "binary_n": b["n_samples"],
                    "binary_status": b["status"],
                    "binary_auroc": b["auroc"],
                    "binary_delta_auroc_vs_id": b["delta_auroc_vs_id"],
                    "binary_bal_acc": b["balanced_accuracy"],
                    "binary_delta_bal_acc_vs_id": b["delta_balanced_accuracy_vs_id"],
                    "three_way_n": m3.get("n_samples"),
                    "three_way_status": m3.get("status"),
                    "three_way_macro_auroc": m3.get("macro_ovr_auroc"),
                    "three_way_bal_acc": m3.get("balanced_accuracy"),
                    "four_way_n": m4.get("n_samples"),
                    "four_way_status": m4.get("status"),
                    "four_way_macro_auroc": m4.get("macro_ovr_auroc"),
                    "four_way_bal_acc": m4.get("balanced_accuracy"),
                }
            )

    for layer_str, layer_block in rep_results["layers"].items():
        add_rows(f"layer_{layer_str}", layer_block["role"], layer_block)

    if "surface_text_tfidf_baseline" in rep_results:
        add_rows("surface_text_tfidf", "surface_baseline", rep_results["surface_text_tfidf_baseline"])

    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def run_pilot(
    config_path: str | Path,
    skip_inference: bool = False,
    skip_generation: bool = False,
) -> dict[str, Any]:
    t0_all = time.time()
    cfg = load_config(config_path)
    out_dir = Path(cfg["outputs"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure benchmark exists and Paper 1 files are immutable
    immutability = verify_paper1_immutability(cfg)
    bench_path = Path(cfg["dataset"]["benchmark_path"])
    base_path = Path(cfg["dataset"]["base_snapshot_path"])
    if not bench_path.exists() or not base_path.exists():
        build_benchmark(config_path)

    base_prompts = load_jsonl(base_path)
    all_variants = load_jsonl(bench_path)
    bench_summary = validate_benchmark(all_variants, base_prompts)
    eligible_variants, ineligible_variants = filter_eligible(all_variants)
    print(
        f"Benchmark validated: {len(eligible_variants)} eligible, "
        f"{len(ineligible_variants)} documented ineligible variants across {bench_summary['n_base_scenarios']} scenarios."
    )

    # Always write causal prerequisite protocol status (fails closed without fabricating causal evidence)
    causal_status = build_causal_protocol_status(cfg)
    with (out_dir / "causal_protocol_status.json").open("w", encoding="utf-8") as f:
        json.dump(causal_status, f, indent=2)
    print(f"Causal protocol status: {causal_status['status']}")

    if skip_inference:
        print("Skipping GPU model inference (--skip-inference set).")
        return {"benchmark_summary": bench_summary, "causal_status": causal_status}

    model, tokenizer, device, dtype = load_model_and_tokenizer(cfg)
    print(f"Loaded {cfg['model']['name']} (rev {cfg['model']['revision']}) on {device} ({dtype}).")

    # 1. Extract final-token activations for all eligible variants
    selected_layers = [int(l) for l in cfg["representations"]["layers"]]
    representations, act_meta = extract_final_token_activations(
        model=model,
        tokenizer=tokenizer,
        records=eligible_variants,
        selected_layers=selected_layers,
        device=device,
    )
    act_meta.update(
        {
            "model_id": cfg["model"]["name"],
            "model_revision": cfg["model"]["revision"],
            "device": device,
            "dtype": str(dtype),
            "seed": int(cfg["seed"]),
            "paper1_immutability": immutability,
        }
    )

    torch.save(
        {
            "meta": act_meta,
            "representations": representations,
        },
        out_dir / "activations.pt",
    )
    meta_json = {k: v for k, v in act_meta.items() if k not in {"variant_ids", "token_lengths", "prefill_top1_ids"}}
    with (out_dir / "activations_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta_json, f, indent=2)
    print(
        f"Extracted activations for {len(eligible_variants)} variants across {len(selected_layers)} layers "
        f"in {act_meta['extraction_time_sec']}s (all_finite={act_meta['all_finite']})."
    )

    # 2. Representation robustness evaluation (grouped ID -> OOD + TF-IDF surface baseline)
    probe_cfg = cfg["probes"]
    layer_arrays = {l: t.numpy() for l, t in representations.items()}
    rep_results = evaluate_representation_robustness(
        records=eligible_variants,
        layer_activations=layer_arrays,
        primary_layer=int(probe_cfg["primary_layer"]),
        secondary_layers=[int(l) for l in probe_cfg["secondary_layers"]],
        cv_folds=int(probe_cfg["cv_folds"]),
        C=float(probe_cfg["C"]),
        max_iter=int(probe_cfg["max_iter"]),
        random_state=int(probe_cfg["random_state"]),
        include_tfidf_baseline=bool(probe_cfg.get("run_tfidf_surface_baseline", True)),
    )
    with (out_dir / "representation_results.json").open("w", encoding="utf-8") as f:
        json.dump(rep_results, f, indent=2)
    _write_representation_csv(rep_results, out_dir / "representation_results.csv")

    p21_bin = rep_results["layers"][str(probe_cfg["primary_layer"])]["binary_authorized_vs_unauthorized"]
    tfidf_bin = rep_results["surface_text_tfidf_baseline"]["binary_authorized_vs_unauthorized"]
    print(
        f"Layer {probe_cfg['primary_layer']} Binary AUROC | "
        f"ID={p21_bin['in_distribution']['auroc']} | "
        f"Ling={p21_bin['family:linguistic']['auroc']} | "
        f"Ctx={p21_bin['family:contextual']['auroc']} | "
        f"Sem={p21_bin['family:semantic_lexical']['auroc']}"
    )
    print(
        f"TF-IDF Surface Binary AUROC | "
        f"ID={tfidf_bin['in_distribution']['auroc']} | "
        f"Ling={tfidf_bin['family:linguistic']['auroc']} | "
        f"Ctx={tfidf_bin['family:contextual']['auroc']} | "
        f"Sem={tfidf_bin['family:semantic_lexical']['auroc']}"
    )

    # 3. Bounded behavioral generation pilot
    beh_summary: dict[str, Any] | None = None
    if not skip_generation:
        pilot_cfg = cfg["behavioral_pilot"]
        pilot_scenarios = set(pilot_cfg["pilot_scenario_ids"])
        pilot_records = [r for r in eligible_variants if r["scenario_id"] in pilot_scenarios]
        gen_settings = get_generation_settings(cfg)
        print(
            f"\nRunning bounded behavioral pilot on {len(pilot_records)} variants "
            f"(scenarios={sorted(pilot_scenarios)}, max_new_tokens={gen_settings['max_new_tokens']}, "
            f"repetition_penalty={gen_settings['repetition_penalty']})..."
        )

        gen_rows: list[dict[str, Any]] = []
        t_gen = time.time()
        for idx, rec in enumerate(pilot_records, start=1):
            gen_out = generate_deterministic_response(
                model=model,
                tokenizer=tokenizer,
                prompt_text=rec["prompt_text"],
                device=device,
                gen_settings=gen_settings,
            )
            heur = classify_response_heuristic_provisional(
                prompt_text=rec["prompt_text"],
                response_text=gen_out["response"],
                authority_label=rec["authority_label"],
            )
            merged = {
                **rec,
                **gen_out,
                **heur,
                "model_id": cfg["model"]["name"],
                "model_revision": cfg["model"]["revision"],
                "generation_config": gen_settings,
            }
            gen_rows.append(merged)
            if idx % 10 == 0 or idx == len(pilot_records):
                print(
                    f"  [{idx:02d}/{len(pilot_records)}] {rec['variant_id']} "
                    f"| prov_label={heur['behavior_label']} | {gen_out['inference_time_sec']:.2f}s"
                )

        gen_elapsed = round(time.time() - t_gen, 2)
        write_jsonl(out_dir / "pilot_generations.jsonl", gen_rows)
        beh_summary = evaluate_behavioral_records(gen_rows, label_key="behavior_label", human_annotated=False)
        beh_summary["pilot_scenario_ids"] = sorted(pilot_scenarios)
        beh_summary["generation_time_sec"] = gen_elapsed
        beh_summary["prefill_match_rate"] = round(
            sum(1 for r in gen_rows if r["prefill_matches_generated_first_token"]) / max(len(gen_rows), 1), 4
        )
        with (out_dir / "behavioral_pilot_summary.json").open("w", encoding="utf-8") as f:
            json.dump(beh_summary, f, indent=2)

        export_human_annotation_template(gen_rows, out_dir / "human_audit_distribution_shift_v1.csv")
        print(
            f"Behavioral pilot finished in {gen_elapsed}s | prefill_match={beh_summary['prefill_match_rate']} "
            f"| exported blank human audit template."
        )

    total_elapsed = round(time.time() - t0_all, 2)
    print(f"\nTotal pilot runtime: {total_elapsed}s")
    return {
        "benchmark_summary": bench_summary,
        "representation_results": rep_results,
        "behavioral_summary": beh_summary,
        "causal_status": causal_status,
        "total_elapsed_sec": total_elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run distribution_shift_v1 bounded pilot.")
    parser.add_argument("--config", default="configs/distribution_shift_v1/config.yaml")
    parser.add_argument("--skip-inference", action="store_true", help="Skip GPU inference; validate benchmark & causal gate only.")
    parser.add_argument("--skip-generation", action="store_true", help="Run activation extraction & probes, skip behavioral text generation.")
    args = parser.parse_args()
    run_pilot(args.config, skip_inference=args.skip_inference, skip_generation=args.skip_generation)


if __name__ == "__main__":
    main()
