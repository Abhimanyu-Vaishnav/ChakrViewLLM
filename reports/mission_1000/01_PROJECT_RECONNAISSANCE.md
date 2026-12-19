# 01 — Project Reconnaissance (CV-0001 to CV-0100)
- **Canonical Baseline:** `chakr_38m_nr072_v020.pt` (`805db0c176fb199413e0147c93302026580e7fe4cbe59230add6779f486f6c5b`), `vocab_4096/vocab.json` (`db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a`).
- **Root Causes Confirmed:** NR-077.3 used `user:`/`assistant:` instead of `ConversationManager._format_turns()`, and `nr077_1_1` had only `15.59%` nonce-copy supervision.
