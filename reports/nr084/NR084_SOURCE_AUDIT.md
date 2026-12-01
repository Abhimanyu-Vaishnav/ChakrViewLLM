# NR-084 Source Audit
- **Starting Checkpoint:** `experiments/nr082/checkpoints/chakr_38m_nr082_best.pt` (`38,024,705` params, `115/200` on locked benchmark, `15/100` on NR-083).
- **Formatting:** `ConversationManager._format_turns()` + `[0]` BOS prefix is consistent between training and inference.
- **Gap:** NR-082 training data used narrow `My code is ...` / `Project A/B` templates, causing `0/10` on `5turn_retention`, `10turn_retention`, `delayed_recall`, `multi_entity`, `correction`, `instruction_constraint`, and `abstention` in NR-083.
