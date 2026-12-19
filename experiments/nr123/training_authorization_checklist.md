# NR-123 Training Authorization Checklist

- [x] Parent checkpoint `chakr_38m_nr097_best.pt` SHA-256 verified
- [x] Trainable/frozen parameter split verified (`6,425,601` trainable / `31,599,104` frozen)
- [x] Backward-only gradient flow verified (`2/2` tests `OK`)
- [x] Zero leakage against `NR-093` and `NR-097` held-out verified
- [ ] Explicit user authorization for NR-123 training run
