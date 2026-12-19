# NR-149 Architecture Diagnostic

- `ChakrGenesis38M` + `PointerCopyGateHead` (`38,024,705` params) generates fluent conversational responses (`100%` structural), but `PointerCopyGateHead` fails to generalize exact-entity retrieval across unseen phrasing (`1/100` `context_retention`, `0/160` NR-093 `exact_match`).
