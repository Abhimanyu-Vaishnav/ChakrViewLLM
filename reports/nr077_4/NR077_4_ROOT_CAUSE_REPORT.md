# NR-077.4 Root-Cause Report: Neural Recall Failure Investigation

## 1. Confirmed Root Causes
1. **Model-Level Copying Deficit (Confirmed):** Both `nr072` and `nr077_3` receive the complete identifier in `build_prompt_ids()` (`identifier_present_in_prompt = True`), yet next-token logits and greedy generation fail to copy novel nonce identifiers (`0/7` probes).
2. **Low Nonce-Identifier Supervision Density (Confirmed):** Only `15.59%` of `nr077_1_1` training targets contain `_` or `-` identifiers; the remaining `84.41%` optimize general conversational/abstention fluency, allowing `train_loss` (`1.4729 -> 0.6146`) and `val_loss` (`0.7205`) to drop without teaching pointer-like exact entity copying.

## 2. Strongly Supported Hypotheses
1. **Prompt-Format Mismatch Between SFT & Inference:** `train_nr077_3.py` formatted prompts as `user: ...\nassistant: ...`, whereas `ConversationManager.build_prompt_ids()` uses `User: ...\nAssistant:` (or its own turn format), diluting zero-shot copy transfer.
2. **38M Capacity & 3-Epoch Budget:** 570 optimizer updates at `lr=2e-5` on 38M parameters is insufficient to induce generalizable copy-head attention over unseen subword-split identifiers.

## 3. Unverified Hypotheses
- Whether increasing sequence-level copy-task curriculum to >60% with matching `ConversationManager` prompt formatting is sufficient at 38M scale.

## 4. Issues NOT Responsible
- **Tokenizer Exact Reconstruction:** `9/9` (`100%`) exact character-for-character round-trip (`NR077_4_TOKENIZER_DIAGNOSTICS.json`).
- **Short-Context Prompt Flow:** `identifier_present_in_prompt = True` (`NR077_4_PROMPT_FLOW_AUDIT.json`).
- **Canonical Artifact Integrity:** NR-072 checkpoint and `vocab_4096` hashes are unchanged.

## Recommended Next Experiment (Requires Separate Authorization)
- **NR-077.5 (Proposed):** Format-aligned (`ConversationManager` exact prompt template) high-density (`>=60%` novel nonce-identifier copy + explicit abstention) SFT experiment, evaluated on the proposed 60-case (`NR077_4_EVALUATION_PROPOSAL.json`) neural-only suite.
