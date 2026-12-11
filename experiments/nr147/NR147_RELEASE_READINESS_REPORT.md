# NR-147 Release Readiness Report

**Final Status:** `VERIFIED`  
**Classification:** `EXPERIMENTAL_RESEARCH_RELEASE_READY`  
**No training | 0 optimizer steps | No checkpoint modification | No public upload**

- `nr097_best` (`ca2a6702fd3c8fbe58c0b45709b65f9ab58bc91b6fc6216acca4bc426baaca6f`) is the strongest validated checkpoint (`441/1000` held-out, `12/200` delayed recall, `40/200` NR-093, `25/25` natural conversation).
- Public inference smoke test (`tests/test_public_inference.py`) passes (`1/1` `OK`).
- Note: `chakrview/config.py` defaults to `chakr_38m_nr102_best.pt` unless overridden; `InferenceConfig(checkpoint_path=...)` supports `nr097_best` cleanly.
