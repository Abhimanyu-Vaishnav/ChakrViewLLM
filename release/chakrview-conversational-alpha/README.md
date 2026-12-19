# ChakrView Conversational Alpha v0.1.0

**ChakrView** is an independently developed, low-resource, CPU-first neural language model (`ChakrGenesis38M`, 37,499,392 unique parameters) with a custom 4,096-token Byte-Level BPE tokenizer.

## Quick Start
```powershell
python chat_cli.py --device cpu
```
Use `--device cuda` if an NVIDIA GPU is available.

## Architecture & Context
- **Parameters:** 37,499,392 (`d_model=512`, `n_layers=12`, `n_q_heads=8`, `n_kv_heads=4`, `hidden_dim=1408`)
- **Context Window:** 512 tokens, managed by `conversation_manager.py` with safe truncation and `/context`, `/reset`, `/export` commands.
- **Languages:** English, Hindi (Devanagari), Hinglish.

## Limitations
This is an **alpha** 38M-parameter model trained on a modest dataset. Expect limited factual recall, basic arithmetic, and occasional repetition. Do not use for critical or production decisions.
