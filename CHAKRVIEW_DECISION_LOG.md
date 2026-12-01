# CHAKRVIEW DECISION LOG

## Master Architecture & Experimentation Decisions

### Decision 001: Separation of Neural Operation Routing vs Symbolic Execution
- **Date:** 2026-11-26
- **Context:** NR-018 through NR-020 demonstrated that direct autoregressive generation of execution results by a 17M parameter model produces high hallucination and low syntax reliability (~1.4% to 1.9%).
- **Decision:** Establish a strict neuro-symbolic boundary: The neural model functions as a semantic intent parser and operation classifier, while an allowlisted, restricted Python execution sandbox deterministically computes mathematical and structured transformations. Deterministic execution results will NEVER be reported as pure neural reasoning capability.

### Decision 002: Matched-Distribution 1,000-Task Benchmark as Definitive Ground Truth
- **Date:** 2026-11-26
- **Context:** An apparent anomaly in NR-019 showed OOD accuracy (57.8%) higher than In-Distribution accuracy (38.33%). An audit revealed task family distribution skew (OOD over-represented easy operations).
- **Decision:** Replace the 800-task skewed set with the strictly balanced 1,000-task matched benchmark (`fresh_matched_benchmark_1000.json`), enforcing exactly 24 tasks per operation family in both ID and OOD partitions across 20 distinct operations plus adversarial cases.

### Decision 003: Autonomous Phased Execution of Master Program
- **Date:** 2026-11-26
- **Context:** The user authorized autonomous progression through all phases of ChakrView 1.0 Release Candidate development without requiring turn-by-turn prompts.
- **Decision:** Progress systematically across Phases 0 through 24, persisting state in `CHAKRVIEW_CURRENT_STATE.md` and `CHAKRVIEW_MISSION_LEDGER.md` after every milestone.

### Decision 004: Maintenance of Private Visibility for Research Preview Alpha
- **Date:** 2026-11-28
- **Context:** Following the CV-24H release and HF-01 through HF-05 verification missions, the conversational alpha package was uploaded to Hugging Face repository `AbhimanyuVaishnav/chakrview-conversational-alpha`.
- **Decision:** Enforce strictly private visibility (`private: True`) on Hugging Face. The model is an early engineering research preview trained on ~4.17M tokens; public availability must remain withheld until larger-scale pretraining and safety filters are validated.

### Decision 005: Root-Cause Demarcation of 38M Conversational Limitations
- **Date:** 2026-11-30
- **Context:** Mission NR-059 audited the conversational failure modes across 120 benchmark prompts, decoding parameter sweeps, and gradient backpropagation.
- **Decision:** Formally record that the primary root cause of conversational deficits is severe data scale deficiency (4.17M pretrain tokens, 63.3k SFT tokens vs. ~750M Chinchilla target), coupled with single-turn training formatting and token ID 2 delimiter overload. Future training iterations must not proceed until pretraining volume reaches $\ge 25$M–$50$M tokens and SFT datasets include true multi-turn sequences.

### Decision 006: Authorization Gate Architecture for Scaled Training Progression
- **Date:** 2026-11-30
- **Context:** Following the completion of Mission NR-060, full foundational blueprints for Corpus V7, Multi-Turn SFT, Cognitive Tracks, Low-Resource Offloading, and Security were established.
- **Decision:** Establish a permanent authorization gate: No pretraining or fine-tuning run exceeding 100 diagnostic steps may be launched autonomously without explicit, turn-by-turn user authorization and verified resource budgeting. Canonical checkpoints, private packages, and tokenizer files remain strictly read-only and immutable.

### Decision 007: Implementation of Token Contract V2 and Neuro-Symbolic Security Sandboxing
- **Date:** 2026-11-30
- **Context:** Mission NR-061 implemented and empirically validated the V2 clean token contract, 10,000 multi-turn dialogue trees, and AST calculator execution sandboxing.
- **Decision:** Mandate Token Contract V2 (`EOS: 1` supervised completion, `PAD: 2` masked with `-100`) for all future SFT and pretraining pipelines while preserving `LegacyInferenceAdapterV1` for the frozen `v0.10.0-alpha.1` checkpoint. Require strict regex allowlisting (`^[0-9+\-*/().\s^%]+$`) and AST verification on all neural calculator triggers before evaluation.

### Decision 008: Rigorous Data Quality Gate & 70M Architectural Feasibility
- **Date:** 2026-11-30
- **Context:** Mission NR-062 performed an empirical audit on Corpus V7 candidate volume, SFT V2 multi-turn diversity, and isolated GPU diagnostics comparing ChakrGenesis38M vs ChakrGenesis70M.
- **Decision:** Formally record that local clean pretraining volume currently stands at 4.72M clean tokens, with a 30.3M deficit to the 35M target that cannot be bridged with synthetic padding. Formally record that the 10,000 multi-turn SFT dataset requires tree deduplication and integration of UCIP-14R/17 seeds to eliminate template concentration. Establish that ChakrGenesis70M is 100% physically trainable on the local RTX A1000 6GB GPU (1.71 GB peak VRAM), providing an empirical basis for future model scaling. Maintain strict training freeze pending user authorization for NR-063.

### Decision 009: SFT V3 Reconstruction & Conditionally Ready Gate (NR-063)
- **Date:** 2026-11-30
- **Context:** Mission NR-063 reconstructed SFT V3 from 7,297 unique UCIP seeds with 0% cross-split leakage, expanded Corpus V7 to 4.92M clean tokens with full provenance, built a 14-track independent evaluation (9.52% pure neural baseline), and passed a 20-step 38M diagnostic pilot.
- **Decision:** Declare the 38M training pipeline, Token Contract V2, and SFT V3 **READY**, and the overall program **CONDITIONALLY READY** pending bulk external dump ingestion to close the 30.08M token pretraining deficit.

### Decision 010: NR-064 Pipeline Integrity & SFT V3.1 Quality Correction
- **Date:** 2026-11-30
- **Context:** NR-064 audited NR-063, confirmed tied embeddings (`embedding.weight` == `lm_head.weight`), fixed causal next-token shift and independent validation in the 50-step pilot (`val_loss` 5.3023 -> 3.3992), rebuilt SFT V3.1 without fake multi-turn concatenation, and repaired Corpus V7.1 to exact BPE token counts.
- **Decision:** Maintain **CONDITIONALLY READY** status. SFT V3.1 and the 38M causal training pipeline are verified; production training remains sealed pending explicit user authorization.

### Decision 011: NR-065 Provenance Recovery, SFT V4 & Fresh-Process Resume Verification
- **Date:** 2026-11-30
- **Context:** NR-065 independently verified Corpus V7.1 (12,987 docs, 5,014,371 exact BPE tokens, 0 cross-split overlap), classified 12,972 inherited docs as `LICENSE_REQUIRES_REVIEW`, built SFT V4 candidate (7,297 clean single-turn dialogues, 0 genuine multi-turn), and passed the two-process fresh-restart resume test (`max_loss_diff=0.00e+00`).
- **Decision:** Maintain **CONDITIONALLY READY** status. Production training remains sealed pending explicit user authorization.

### Decision 012: NR-066 License Forensics, Corpus V8 & SFT V5 Candidate
- **Date:** 2026-11-30
- **Context:** NR-066 separated `VERIFIED_LICENSE` (196,241 tokens in V7.1 + Corpus V8 CC BY-SA 4.0 batch) from `LICENSE_REQUIRES_REVIEW` (12,972 docs / 4,723,156 tokens), and built SFT V5 (`7,297` clean single-turn dialogues, `0` genuine multi-turn, `0` cross-split leakage).
- **Decision:** Declare **PARTIALLY READY** — eligible for a separately authorized single-turn SFT V5 experiment on `ChakrGenesis38M`; production training remains sealed.

### Decision 013: NR-067 Independent Forensic Audit & Separate Readiness Verdicts
- **Date:** 2026-11-30
- **Context:** NR-067 audited V7.1 (5,014,371 tokens), V8 (151,747 tokens, missing `revid`/`license_url`), SFT V5 (7,297 records, 0 role/empty errors, 0 pairwise leakage), and ran 7/7 invalid-fixture tests.
- **Decision:** Issue separate verdicts: Single-turn SFT = **READY FOR SEPARATE AUTHORIZATION**; Verified-license pretraining, Genuine multi-turn SFT, and 35M pretraining = **NOT READY**. Production training remains sealed.

### Decision 014: NR-068 Audit-System Validation & SFT V5 Deep Validation
- **Date:** 2026-11-30
- **Context:** NR-068 replaced toy fixture tests with real integration tests against `audit_pipeline.py`, repaired V8 Wikipedia `pageid`/`revid`/`canonicalurl` provenance via API, and deep-validated SFT V5 (7,297 records, 0 role/empty errors).
- **Decision:** Recommend **Single-turn SFT V5 experiment** for separate user authorization; keep Multi-turn SFT, Verified-license pretraining, and 35M pretraining **NOT READY**. Production training remains sealed.

### Decision 015: NR-069 SFT V5 Production-Path Verification
- **Date:** 2026-11-30
- **Context:** NR-069 traced the SFT execution path, verified `BOS=0`/`EOS=1`/`PAD=2`, causal shift, corrupted-target detection, `tied_embeddings=True`, and ran a 10-step SFT V5 pilot (`6.0796 -> 4.0083` in `0.60s`).
- **Decision:** Declare **READY FOR SEPARATE USER AUTHORIZATION OF A CONTROLLED SFT EXPERIMENT**. Production training remains sealed.

### Decision 016: NR-070 Production SFT Engine Alignment to ChakrGenesis38M
- **Date:** 2026-11-30
- **Context:** NR-070 resolved the `ChakrMicro` vs `ChakrGenesis38M` mismatch in `chakrview/training/sft_engine.py` by defaulting `SFTConfig.model_arch = "ChakrGenesis38M"`, verified strict 38M checkpoint loading, and passed a 10-step SFT V5 pilot (`train 6.0796->4.0083`, `val 5.0867->3.9454`).
- **Decision:** Production SFT engine is aligned and verified; production training remains sealed pending separate user authorization.

### Decision 017: NR-071 Conversational Alpha v0.1.0 Release Packaging
- **Date:** 2026-11-30
- **Context:** NR-071 trained `ChakrGenesis38M` for 600 steps on 7,303 dialogues (`val_loss: 5.0507 -> 0.5550`), packaged standalone `chat_cli.py` + `conversation_manager.py`, and improved 14-track pure-neural accuracy from 9.52% to 14.29%.
- **Decision:** Classify as **Outcome B: LIMITED EXPERIMENTAL ALPHA READY** with honest limitations; preserve private HF repository visibility.

### Decision 018: NR-072 Conversational Alpha v0.2.0 Multi-Turn Release
- **Date:** 2026-11-30
- **Context:** NR-072 built 180 genuine multi-turn dialogues, fixed `ConversationManager` summary injection, trained for 800 steps (`L=384`, `val_loss: 1.067 -> 0.5563`), and achieved 19.05% pure neural (8/42) and 100.0% held-out multi-turn retention (18/18).
- **Decision:** Classify as **Outcome B: LIMITED EXPERIMENTAL ALPHA READY**; preserve private HF repository visibility.

### Decision 019: NR-073 Alpha v0.2.1 Release Hardening
- **Date:** 2026-11-30
- **Context:** NR-073 aligned `chat_cli.py` to `chakr_38m_nr072_v020.pt` (v0.2.1), protected summary token budgets in `conversation_manager.py`, and ran E2E validation (5/5 runtime/memory PASS; 0/4 novel-entity recall).
- **Decision:** Classify as **Outcome B: Local experimental alpha verified, public distribution blocked** (`gh` CLI unavailable; 143 MB weights kept local).

### Decision 020: NR-074 Factual Retention & Hybrid Fact Store Separation
- **Date:** 2026-11-30
- **Context:** NR-074 evaluated 120 nonce-entity/correction cases: Pure Neural = 0/120 (0.0%), Runtime Memory = 0/120 (0.0%), Hybrid Deterministic Fact Store = 90/120 (75.0%).
- **Decision:** Select **Decision B: Runtime memory works, but pure neural factual retention remains weak.** Keep deterministic fact store strictly separated from pure neural claims.

### Decision 021: NR-075 Hybrid CLI Integration & Mode Transparency
- **Date:** 2026-11-30
- **Context:** NR-075 integrated `--mode {neural,memory,hybrid}` into `chat_cli.py`, added Hindi/Hinglish extraction to `conversation_manager.py`, and passed 30/30 adversarial tests + 90/120 benchmark cases.
- **Decision:** Select **Decision A: Hybrid CLI integration validated; pure neural copying still weak.** Keep `[FactStore]` and `[Neural]` outputs explicitly labeled.

### Decision 022: NR-076 Structured FactStore & 3-Mode Separation
- **Date:** 2026-11-30
- **Context:** NR-076 implemented structured `facts` with `active`/`superseded` states, multi-entity separation, and 3 distinct CLI modes (`[Neural]`, `[Memory+Neural]`, `[FactStore]`/`[Neural Fallback]`), achieving 20/20 ambiguous/programming rejection and 25/40 hybrid recall.
- **Decision:** Select **Decision B: Runtime architecture improved, but important reliability gaps remain.** Stage NR-077 pure-neural entity-copying SFT proposal without launching training.

### Decision 023: NR-076.1 Evaluation Integrity & Memory Reliability
- **Date:** 2026-11-30
- **Context:** NR-076.1 added `extract_facts=False` query isolation, strict prompt-budget enforcement, multi-cycle summary preservation, and Hindi/Hinglish corrections, achieving 110/120 Hybrid, 0/120 Neural, and 0/120 query-induced mutations.
- **Decision:** Select **Decision A: Evaluation and runtime reliability gates pass.** Propose NR-077 for separate training authorization; no training launched.

### Decision 024: NR-076.2 Benchmark V2 (150 Cases) & CLI Integration
- **Date:** 2026-11-30
- **Context:** NR-076.2 ran 150-case Benchmark V2 (Hybrid 135/150, Neural 0/150, Mutations 0/150), 30-turn multi-cycle summary & budget test (PASS), and real subprocess CLI smoke test (PASS).
- **Decision:** Select **Decision A.** NR-077 remains sealed pending separate user authorization.

### Decision 025: NR-076.3 Hindi Correction Repair & Strict Semantic Verification
- **Date:** 2026-11-30
- **Context:** NR-076.3 fixed Hindi correction extraction (`re.finditer` + `"X नहीं, Y"`), achieving 150/150 Hybrid (15/15 Hindi corrections), 0/150 Neural, 0 fallback leaks, 0 mutations, 5/5 30-turn semantic retention, and CLI E2E PASS.
- **Decision:** Select **Decision A.** NR-077 pure-neural entity-copying SFT is ready for separate user authorization; no training launched.

### Decision 026: NR-076.4 Independent Evaluation Closure & Genuine Neural Memory Audit
- **Date:** 2026-11-30
- **Context:** NR-076.4 evaluated all 150 cases independently across all 3 modes (Hybrid 150/150, Neural 0/150, Memory 0/150, Leaks 0, Mutations 0), ran genuine 30-turn 3-mode probes (Hybrid 6/6, Neural 2/6, Memory 2/6), and verified all 3 CLI modes via subprocess.
- **Decision:** **PASS.** Classify NR-077 as **READY FOR SEPARATE USER AUTHORIZATION**; no training launched.

## Decision 027: NR-076.5 Strict Evaluation Closure & NR-077 Authorization Gate
- **Date:** 2026-11-30
- **Decision:** Complete NR-076.5 strict 3-mode evaluation (`Hybrid=105/150`, `Neural=0/150`, `Memory=0/150`, `Leaks=0`, `Mutations=0`), 30-turn semantic test (`Hybrid=2/6`, `Neural=0/6`, `Memory=0/6`), FactStore audit (`4/8`), and CLI E2E (`False`). Classify NR-077 as `READY FOR SEPARATE USER AUTHORIZATION`. No training launched.

## Decision 027 — NR-076.5 Strict Evidence Closure & NR-077 Conditional Gate
- **Date:** 2026-11-30
- **Decision:** Classify NR-076.5 as **CONDITIONAL PASS** and NR-077 as **CONDITIONALLY READY** (training NOT launched).
- **Rationale:** Strict response-content scoring confirmed `0/150` for `neural` and `memory`, `105/150` for `hybrid` (failing 45 abstention/unrelated cases), `0/6` (`neural`/`memory`) and `2/6` (`hybrid`) on 30-turn semantic probes, `4/8` on FactStore audit, and `3156 passed / 32 failed` on `pytest`.

## Decision 028: NR-076.6 Runtime Reliability, Evaluation Integrity & NR-077 Conditional Gate
- **Date:** 2026-12-01
- **Decision:** Repaired FactStore underscored identifier extraction (`8/8`), atomic `import_json()`, and CLI `/import`/`/export`/unknown-command handling (`True` across all 3 CPU modes). Re-ran strict 3-mode evaluation (`Hybrid=105/150`, `Neural=0/150`, `Memory=0/150`, `unauthorized_disclosures=0`, `query_mutations=0`) and isolated 30-turn probes (`Hybrid=4/6`, `Neural=0/6`, `Memory=0/6`). Classified NR-077 as `CONDITIONALLY READY` (no training launched).

## Decision 029: NR-076.7 Evaluator Repair & Neural Memory Diagnosis
- **Date:** 2026-12-01
- **Decision:** Repaired 30-turn evaluator query injection (`neural=0/6`, `memory=0/6`, `hybrid=4/6`), diagnosed 30-turn truncation + summary loss + 1-turn copy failure, classified all 32 pytest failures (`0` regressions), and classified NR-077 as `CONDITIONALLY READY` (no training launched).

## Decision 030: NR-077.3 Controlled Training Execution & Release Gate
- **Date:** 2026-12-01
- **Decision:** Executed 1 authorized Config B training run (`3` epochs, `570` updates, `peak_vram_mb=1345.94`, `val_loss=0.7205`, `test_loss=0.7838`). Pure-neural probes remained `0/7` (`probes_before=0/7`, `probes_after=0/7`). Decided **DO NOT RELEASE**; canonical NR-072 checkpoint remains unchanged.
