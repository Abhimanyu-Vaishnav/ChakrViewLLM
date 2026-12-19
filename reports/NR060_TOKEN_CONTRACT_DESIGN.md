# MISSION NR-060: TOKEN CONTRACT AND CONVERSATION SERIALIZATION SPECIFICATION

**Mission Reference:** NR-060  
**Phase:** 1 — Special Token and Conversation Contract  
**Document Status:** Sealed Engineering Specification  
**Canonical Tokenizer SHA-256:** `db4d6119feddbcc08d0ca8c580965bfc2b6d9729aed741e83044181307e7218a`  
**Vocabulary Size:** 4,096 Byte-Level BPE  

---

## 1. Executive Summary & Root-Cause Remediation

In Mission NR-059, forensic investigation revealed that **Token ID `2` was overloaded** across training pipelines:
- In `train_stage1.py` and `train_conversational_sft.py`, Token ID `2` was appended to conclude assistant responses (`tokens.append(2)  # EOS`).
- Simultaneously, sequence padding was executed using Token ID `2` (or `0`) with a target loss mask of `-100`.
- In `special_tokens.py` and `vocab_4096/config.json`, Token ID `2` is officially designated `<PAD>`, while Token ID `1` is `<EOS>`.

This collision caused:
1. Stopping ambiguity: 46.7% of greedy benchmark completions failed to terminate before `max_new_tokens`.
2. Prefix vulnerability: Any prompt containing Token ID `2` inside padding could falsely trigger generation halting unless manually bypassed.
3. Attention mask noise: The model learned that Token ID `2` was both an active loss-bearing completion target and an ignorable padding position.

This document establishes the **Clean Separation Contract** for ChakrView going forward.

---

## 2. Explicit Special Token Contract

### 2.1 Canonical Special Token Mappings
The 4,096-token Byte-Level BPE tokenizer defines 3 reserved special tokens at indices 0, 1, and 2:

| Token ID | Canonical String | Designated Semantic Role | Training Target Status | Inference Behavior |
| :---: | :---: | :--- | :--- | :--- |
| **`0`** | `<BOS>` | **Beginning of Sequence** | Masked (`-100`) when in prompt; active only if predicting document start | Sequence initiator; does not halt generation |
| **`1`** | `<EOS>` | **End of Turn / Message Completion** | **Supervised Target** at the exact end of every assistant response | **Hard Generation Stop** (`next_token == 1 -> break`) |
| **`2`** | `<PAD>` | **Tensor Sequence Padding** | **Strictly Masked (`-100`)**; zero gradient contribution | Ignored by attention mask; never stops generation |
| `3` – `258` | Raw Bytes | Individual byte values `0x00` through `0xFF` | Normal vocabulary | Standard text generation |
| `259` – `4095`| Merges | BPE merged subwords | Normal vocabulary | Standard text generation |

---

## 3. Multi-Turn Conversation Serialization Format

To eliminate prompt formatting brittleness (where NR-059 proved non-standard formats caused 100% degradation), ChakrView standardizes on an unambiguous, clean textual delimiter grammar that does not require expanding the physical vocabulary:

### 3.1 Turn Structure Grammar
```text
<BOS>User: {user_message_1}
Assistant: {assistant_message_1}<EOS>
User: {user_message_2}
Assistant: {assistant_message_2}<EOS>
User: {user_message_3}
Assistant:
```

### 3.2 Key Serialization Invariants:
1. **Explicit Role Headers:**
   - Every user turn begins with the exact literal string: `"User: "`
   - Every assistant turn begins with the exact literal string: `"Assistant: "`
   - Turn transitions are separated by a newline (`\n`).
2. **Turn Termination (`<EOS>`):**
   - Every assistant response is terminated by **Token ID `1` (`<EOS>`)**.
   - User messages do **NOT** append `<EOS>` during multi-turn prompting; they are terminated by the newline leading into `"Assistant: "`.
3. **Generation Trigger:**
   - During inference, the prompt always concludes with `"Assistant:"` (with no trailing space or with a single trailing space), priming the autoregressive model to predict the assistant's tokens immediately followed by `<EOS>`.

---

## 4. Loss Masking & Attention Mask Rules

To ensure that 63.4% of compute is not wasted on unmasked padding, data loaders must follow these strict rules:

```python
# SFT Example Tensor Construction
# p_tokens: List[int] (User prompt tokens)
# r_tokens: List[int] (Assistant response tokens)
# EOS_TOKEN_ID = 1
# PAD_TOKEN_ID = 2

input_ids = p_tokens + r_tokens + [EOS_TOKEN_ID]
labels    = [-100] * len(p_tokens) + r_tokens + [EOS_TOKEN_ID]

# Apply Sequence Padding
pad_len = max_seq_len - len(input_ids)
if pad_len > 0:
    input_ids = input_ids + [PAD_TOKEN_ID] * pad_len
    labels    = labels + [-100] * pad_len
    # Binary Attention Mask (1 for active, 0 for padded)
    attention_mask = [1] * (len(input_ids) - pad_len) + [0] * pad_len
```

### Invariants:
1. **Zero Prompt Loss:** All tokens belonging to `"User: ...\nAssistant:"` are assigned label `-100`.
2. **Supervised `<EOS>`:** The final token of the assistant's response is supervised as Token `1` (`<EOS>`), ensuring the model learns to stop deliberately.
3. **Zero Padding Loss:** Every position containing Token `2` (`<PAD>`) is assigned label `-100`.
4. **Attention Causal Masking:** Padded positions (`attention_mask == 0`) are masked in self-attention so they cannot attend to or be attended by active tokens.

---

## 5. Tokenizer Compatibility & Migration Analysis

### Can We Add Dedicated `<turn_end>` or `<user>` Tokens?
- In `Genesis38MConfig`, `vocab_size: 4096` is hardcoded across model layers, embedding weights (`[4096, 512]`), and tied `lm_head` weights (`[4096, 512]`).
- Adding even 1 token (e.g., resizing to 4097 or 4100):
  - Breaks weight tying tensor shapes.
  - Requires re-initializing or expanding the embedding matrix, which destroys backward compatibility with existing checkpoints (`chakr_chakrgenesis38m_stage1_final.pt`).
- **Conclusion:** Modifying token IDs or vocabulary size on the frozen 38M architecture is rejected.
- **Migration Strategy:** The clean disentanglement of Token `1` (`<EOS>`) and Token `2` (`<PAD>`) fully resolves the stopping defect **within the existing 4,096 vocabulary**, preserving 100% binary compatibility with canonical checkpoints.
