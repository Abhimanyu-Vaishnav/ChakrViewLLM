# NR-103 Release Readiness

**Status:** `NR103_COMPLETED — MODEL_NOT_YET_RELEASE_READY`

- Public inference package (`chakrview/`), `examples/`, `tests/test_public_inference.py` (`1/1` passed on CPU), and documentation (`README.md`, `MODEL_CARD.md`, `docs/`) are complete and runnable offline.
- However, `chakr_38m_nr102_best.pt` missed the NR-102 acceptance thresholds (`delayed_recall = 5/200 < 100/200`, `nr093_exact_match = 12/160 < 40/160`), so it is marked as an experimental research candidate rather than release-ready.
