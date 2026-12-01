# 03 — Conversation Engine Report (CV-0201 to CV-0300)
- **Production Serializer:** `ConversationManager._format_turns()` + `[0]` BOS prefix.
- **Reliability:** FactStore underscored identifier extraction (`8/8`), atomic `import_json()`, and CPU CLI E2E (`True` across `neural`, `memory`, `hybrid`) verified in NR-076.6.
- **Separation:** All neural-only benchmarks run with `FactStore` disabled.
