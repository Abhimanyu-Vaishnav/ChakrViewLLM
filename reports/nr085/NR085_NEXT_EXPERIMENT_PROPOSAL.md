# NR-085 Next Experiment Proposal (Requires Separate Authorization)
- **Primary Intervention:** **Phrasing-Invariant Paraphrase & Slot-Randomization Copy-Gate Training**
- **Evidence:** NR-084 scored `60/100` on NR-083 phrasings and `142/200` on the locked benchmark, but `1/100` on unseen `NR-085` challenge phrasings (`serial`, `token`, `locker`, `backup`) and `0/20` on `LOC-400..419`.
- **Recommendation:** Train with randomized natural paraphrases and unseen entity/slot nouns so the copy gate triggers on semantic intent rather than memorized template keywords.
