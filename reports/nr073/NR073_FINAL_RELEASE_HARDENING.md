# CHAKRVIEW — NR-073 FINAL RELEASE HARDENING REPORT
## ChakrView Conversational Alpha v0.2.1

**Mission:** NR-073  
**Date:** 2026-11-30  
**Branch:** `exp/cbr-01-conversational-breakthrough`  
**Final Outcome:** **B. Local experimental alpha verified, public distribution blocked**  

---

## 1. Release Package & Checkpoint Consistency
- **Package:** `release/chakrview-conversational-alpha-v0.2.0/` (Version **v0.2.1**)
- **Checkpoint:** `chakr_38m_nr072_v020.pt` (SHA-256: `805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`)
- **CLI (`chat_cli.py`):** Updated to load `chakr_38m_nr072_v020.pt`, display `v0.2.1`, and support `/import`, `/export`, `/context`, `/memory`, `/reset`, `/quit`.
- **Conversation Memory (`conversation_manager.py`):** Updated to protect `System: [Context Summary: ...]` token budget before trimming recent turns.
- **Clean SHA-256 Manifest:** 18 files hashed in `SHA256_MANIFEST.json` (excluding `__pycache__` and `.pyc`).

## 2. End-to-End Validation (`reports/nr073/NR073_RUNTIME_VALIDATION.json`)
- **Runtime & Memory (5/5 PASS):** `load_and_gen_cpu`, `load_and_gen_cuda`, `summary_overflow_protected`, `export_import`, `reset`.
- **Novel Entity Recall (0/4):** `english_conv`, `user_correction`, `hindi_conv`, `hinglish_conv` produced fluent responses in the target language but hallucinated training-distribution entities (e.g., `Delhi`/`Hyderabad`) rather than copying novel prompt entities.

## 3. Public Distribution Status
- `gh` CLI is not installed in this environment, and `chakr_38m_nr072_v020.pt` (~143 MB) exceeds GitHub's 100 MB push limit. Private HF repository visibility was preserved.
- **Verdict:** **B. Local experimental alpha verified, public distribution blocked.**
