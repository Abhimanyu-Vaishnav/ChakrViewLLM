# NR-086 Final Report: Generalization Failure & Local Inference Forensic Investigation

- **Inference Path Equivalence:** Confirmed identical across NR-084 (`60/100`), NR-085 challenge (`1/100`), and NR-085 local (`0/20`).
- **Phrasing-Invariance Suite (`NR086_PHRASING_DIVERSITY.json`):** **`7/100`**
- **Tokenizer Audit (`NR086_TOKENIZER_AUDIT.json`):** Unseen words (`serial`, `token`, `locker`) and prefixes (`LOC-400`, `ZX-482-11`) tokenize cleanly without UNK/corruption.
- **Root Cause (`NR086_FAILURE_ROOT_CAUSES.json`):** Template and prefix memorization in NR-084 training data, not inference-path or tokenizer failure.
- **Constraints:** Diagnostic-only; no training launched, canonical NR-072 & `vocab_4096` unchanged, no GitHub release or Hugging Face publication.
