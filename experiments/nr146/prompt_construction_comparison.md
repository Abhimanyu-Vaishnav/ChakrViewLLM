# NR-146 Prompt Construction, Inference Parity & Scoring Audit

- Prompt construction (`[0] + tok.encode(r["serialized_prompt"])`), `model.generate_greedy(..., max_new_tokens=24)`, and `exact_match` scoring are identical between NR-097, NR-100, and NR-143.
