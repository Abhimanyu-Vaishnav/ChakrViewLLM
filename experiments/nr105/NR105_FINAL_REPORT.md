# NR-105 Final Report

**Verdict:** `RECOVERY_PARTIAL`  
**Branch:** `exp/cbr-01-conversational-breakthrough`

## 1. Preflight & Architecture
- `model.backbone` frozen (`requires_grad=False`); only `model.copy_head` (`PointerCopyGateHead`) trained at `lr=2e-5`, `gate_loss_weight=0.25`, `max_epochs=3`, `seed=10501`.
- EOS `[2]` explicitly assigned `target_p_gen = 1.0`.
- `experiments/nr105/tests/test_nr105_preflight.py`: `2/2` passed (`OK`).

## 2. Dataset (`data/sft/nr105/`)
- `train.jsonl`: `2,000` (50% NR-097 replay + 50% NR-102 disjoint recovery)
- `validation.jsonl`: `300` | `test.jsonl`: `300`
- Leakage: `0` overlap with `NR-093` and `NR-097` held-out test.

## 3. Training Run (`logs/nr105/NR105_TRAINING_LOG.jsonl`)
- 1 controlled run, 3 epochs, `375` optimizer steps, `peak_vram_mb = 696.51 MB`, `elapsed_sec = 39.55s`.
- `val_loss`: `3.7906` (Ep1) -> `3.3721` (Ep2) -> `3.1089` (Ep3).
- Best checkpoint: `checkpoints/nr105/chakr_38m_nr105_best.pt` (`ef849a0c82248b224995992fc2d54227546cb815937d8b24bf13b646dcae6cfb`).

## 4. Canonical Evaluation (NR-100 Evaluator, FactStore Disabled)

| Suite | Metric | `nr097_best` | `nr102_best` | `nr105_best` |
|---|---|---:|---:|---:|
| NR-093 (200) | Overall | `40/200` | `52/200` | `40/200` |
| NR-093 (200) | `exact_match` | `0/160` | `12/160` | `0/160` |
| NR-093 (200) | `abstention` | `15/15` | `15/15` | `15/15` |
| NR-097 (1000) | Overall | `441/1000` | `130/1000` | `400/1000` |
| NR-097 (1000) | `delayed_recall` | `12/200` | `5/200` | `26/200` |
| NR-097 (1000) | `immediate_copy` | `129/200` | `4/200` | `139/200` |
| NR-097 (1000) | `multi_entity` | `126/200` | `29/200` | `132/200` |
| NR-097 (1000) | `correction` | `129/200` | `41/200` | `98/200` |
| NR-097 (1000) | `abstention` | `45/200` | `51/200` | `5/200` |

## 5. Hugging Face Private Archive
- **Blocked:** `hf` CLI is not installed on PATH and `huggingface_hub` is not installed in `.venv_gpu`. Local checkpoints and manifests remain intact and SHA-256 verified.
