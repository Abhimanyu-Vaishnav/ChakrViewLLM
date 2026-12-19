# NR-103 Evaluation Report (NR-102 Best vs NR-097 Best)

- **NR-093 (200):** `nr102_best` improved to `52 / 200` (`26.0%`) vs `40 / 200` (`20.0%`) for `nr097_best`, breaking `0/160` -> `12/160` on `exact_match`.
- **NR-097 Held-Out (1000):** `nr102_best` scored `130 / 1000` (`13.0%`) vs `441 / 1000` (`44.1%`) for `nr097_best`, missing `delayed_recall >= 100/200` and regressing on `immediate_copy`/`correction`/`multi_entity`.
