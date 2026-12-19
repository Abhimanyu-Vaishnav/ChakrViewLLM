# ChakrView Next Roadmap
1. Improve `delayed_recall` (`1/40`) with longer-range filler-turn copy-attention supervision.
2. Improve `correction` (`16/40`) and `immediate_copy` (`21/40`) from `57.5%` toward `85%+` before public release.
3. Integrate `ChakrCopyAwareModel` (`nr082_best`) into `chat_cli.py` behind an experimental flag, keeping `FactStore` optional.
