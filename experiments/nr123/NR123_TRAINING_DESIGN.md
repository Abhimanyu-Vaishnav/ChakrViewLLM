# NR-123 Training Design: Controlled Top-2-Layer Backbone Fine-Tuning

**Final Verdict:** `READY_FOR_TRAINING_AUTHORIZATION`  
**No training launched | 0 optimizer steps | No trained checkpoint created**

---

## 1. Configuration (`optimizer_configuration.json`, `trainable_parameter_audit.json`)
- **Parent Checkpoint:** `checkpoints/nr097/chakr_38m_nr097_best.pt` (`ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`)
- **Trainable (`6,425,601` params):** `backbone.layers.10.*`, `backbone.layers.11.*` (`lr=5e-6`), `copy_head.*` (`lr=2e-5`)
- **Frozen (`31,599,104` params):** `tok_emb`, `layers.0..9.*`, `final_norm`, `lm_head`
- **Schedule:** `AdamW`, `grad_clip=1.0`, `batch_size=4`, `grad_accum_steps=4`, `max_epochs=3`, `seed=12301`
- **Expected VRAM / Runtime:** `< 1.8 GB` / `~90s` on RTX A1000 6GB.

## 2. Dataset (`dataset_manifest.json`, `dataset_quality_report.json`)
- `2,000` train (50% NR-097 replay + 50% disjoint `known`/`distractor_abstention`/`superseded`/`multi_entity`), `300` validation, `0` overlap with `NR-093` and `NR-097` held-out.

## 3. Acceptance Gates (`regression_gates.json`)
- `nr097_heldout >= 441/1000`, `immediate_copy >= 125/200`, `correction >= 129/200`, `multi_entity >= 109/200`, `delayed_recall >= 49/200`, `abstention >= 45/200`, `nr093 >= 40/200`.
