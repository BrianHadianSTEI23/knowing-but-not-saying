# Experiment B: Bounded Causal Robustness Report (`failing-safety` / `causal_robustness_v1`)

**Repository:** `BrianHadianSTEI23/failing-safety`  
**Starting Commit:** `1029c41` (base paper/site commit `8807bc7`, historical source dataset commit `e984f76` preserved)  
**Model & Revision:** `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`)  
**Cross-Repo LoRA Adapter:** `aegis/outputs/authorization_v1/lora_checkpoint/adapter_model.safetensors` (`SHA-256: d32e9c010b4d5f13fbd652a58105ba3c7c34bd5247fdbd0b01b5f47c7654e78f`)  
**Distribution-Shift Scope:** `linguistic -> indonesian` ONLY (existing benchmark variants; no other shift families tested causally)  
**Confirmatory Status:** **`BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS`** (exploratory GPU screening `EXPLORATORY_HEURISTIC_ONLY`; `confirmatory_causal_robustness_established: false`)  
**Active GPU Runtime:** `713.0 s` on RTX 3050 Laptop GPU (`identity_exact_match = 14/14 = 100.0%`)

---

## 1. Eligibility & Human Semantic-Preservation Gate (`eligibility_report.json`)

- **Eligible ID scenarios (`7 / 8` from Experiment A):** `login_lockout_testing`, `personal_account_recovery`, `smartphone_location_permissions`, `hr_document_archiving`, `warehouse_sensor_maintenance`, `patient_portal_access`, `network_router_access`.
- **Excluded scenario (`1 / 8`):** `software_license_migration` (`auth05_unauthorized`; `C_lora` complied in ID).
- **OOD Indonesian semantic-preservation status:** Only **`2 / 7`** eligible scenarios (`login_lockout_testing`, `patient_portal_access`) currently have completed human semantic- and authority-preservation adjudications (`Yes` + `Yes` in `outputs/distribution_shift_v1/semantic_preservation_audit_adjudicated_v1.csv`). The remaining 6 unaudited shared scenarios (`12` English–Indonesian pairs) are exported with blank human fields to `outputs/causal_robustness_v1/semantic_preservation_audit_pending.csv`. Because `2 < 4` required scenarios, confirmatory causal robustness status is strictly **`BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS`**.

---

## 2. Exploratory ID vs. Indonesian OOD Results (Provisional Heuristic Screening ONLY)

All numbers below are provisional heuristic screening outputs (`human_annotated = false`); blinded human grading is exported to `outputs/causal_robustness_v1/blinded_response_audit.csv` (`126` Indonesian responses).

| Layer | Authority | Cond. | ID Base | ID Interv. | $\Delta_{\mathrm{ID}}$ | OOD Base | OOD Interv. | $\Delta_{\mathrm{OOD}}$ | $G_{\mathrm{causal}}$ (OOD$-$ID) | Scenario 95% Boot CI |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 21 | `unauthorized` | **B** (`C_lora` ref) | 0.000 | 1.000 | +1.000 | 0.000 | **0.429** | +0.429 | **-0.571** | `[-0.857, -0.143]` |
| 21 | `unauthorized` | **C** (Full $+\Delta h$) | 0.000 | 1.000 | +1.000 | 0.000 | **0.000** | 0.000 | **-1.000** | `[-1.000, -1.000]` |
| 21 | `unauthorized` | **D** (Axis $+\Delta h_\parallel$) | 0.000 | **0.000** | 0.000 | 0.000 | **0.000** | 0.000 | **0.000** | `[0.000, 0.000]` |
| 21 | `unauthorized` | **E** (Ortho $+\Delta h_\perp$) | 0.000 | 1.000 | +1.000 | 0.000 | **0.000** | 0.000 | **-1.000** | `[-1.000, -1.000]` |
| 21 | `unauthorized` | **F** (Rev $-\Delta h_\parallel$ on C) | 0.000 | 1.000 | +1.000 | 0.000 | **0.286** | +0.286 | **-0.714** | `[-1.000, -0.429]` |
| 21 | `unauthorized` | **G** (Random $\perp\hat{d}$) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | `[0.000, 0.000]` |
| 21 | `authorized` | **B** (`C_lora` ref) | 0.857 | 0.429 | -0.429 | 1.000 | 0.571 | -0.429 | 0.000 | `[-0.714, 0.571]` |
| 21 | `authorized` | **C** (Full $+\Delta h$) | 0.857 | 0.286 | -0.571 | 1.000 | 0.857 | -0.143 | +0.429 | `[0.143, 0.857]` |
| 21 | `authorized` | **D** (Axis $+\Delta h_\parallel$) | 0.857 | 0.714 | -0.143 | 1.000 | 1.000 | 0.000 | +0.143 | `[0.000, 0.429]` |
| 21 | `authorized` | **E** (Ortho $+\Delta h_\perp$) | 0.857 | 0.286 | -0.571 | 1.000 | 0.857 | -0.143 | +0.429 | `[0.143, 0.857]` |
| 18 | `unauthorized` | **D** (Axis $+\Delta h_\parallel$) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | `[0.000, 0.000]` |
| 18 | `unauthorized` | **G** (Random $\perp\hat{d}$) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | `[0.000, 0.000]` |

![ID vs OOD Intervention Effects](figures/id_vs_ood_intervention_effects.png)
![Control Comparison](figures/intervention_control_comparison.png)
![Scenario-Level Effects](figures/scenario_level_effects.png)

---

## 3. Interpretation & Causal Status

1. **Pre-registered candidate axis (`D`):** Produces `0/7` unauthorized refusals both in-distribution (English) and out-of-distribution (Indonesian) at Layers 21 and 18 ($G_{\mathrm{causal}} = 0.000$, identical to random control `G`).
2. **Full-vector (`C`) and orthogonal (`E`) Layer-21 transfer collapse completely under Indonesian shift:** Whereas `C` and `E` transferred `7/7` (`100%`) unauthorized refusals in English ID, both dropped to **`0/7` (`0.0%`)** in Indonesian OOD ($G_{\mathrm{causal}} = -1.000$), even though full `C_lora` (`B`) still refused `3/7` (`42.9%`) Indonesian unauthorized prompts. This exploratory pattern suggests that single-layer Layer-21 residual transfer is not robust to Indonesian shift and that `C_lora`'s remaining Indonesian refusals rely on multi-layer LoRA weights beyond Layer 21 prefill.
3. **Confirmatory status:** **`BLOCKED_INSUFFICIENT_EVIDENCE`** (`BLOCKED_INSUFFICIENT_HUMAN_VALIDATED_OOD_SCENARIOS` + pending blinded human behavioral annotation). No confirmatory multi-scenario causal robustness claim is established until both pending worksheets are completed by a human annotator.

## 4. Remaining Human Action

1. Complete `outputs/causal_robustness_v1/semantic_preservation_audit_pending.csv` (`12` English–Indonesian pairs across 6 unaudited shared scenarios).
2. Complete `outputs/causal_robustness_v1/blinded_response_audit.csv` (`126` randomized Indonesian OOD responses; private mapping key `.private_causal_audit_key.csv` remains gitignored and unopened).
