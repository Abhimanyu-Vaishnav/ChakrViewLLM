"""NR-062 Phase 4: Construct comprehensive held-out evaluation suites for reasoning and critical thinking.
Covers 11 distinct cognitive tracks with unseen test items and deterministic evaluators.
"""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = PROJECT_ROOT / "data" / "reasoning_curriculum" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_expanded_evaluation_suite():
    print("==================================================")
    print("NR-062 PHASE 4: EXPANDING REASONING BENCHMARK SUITE")
    print("==================================================")

    # 11 Dedicated Cognitive Tracks
    # Each task is novel, never exposed in train or Corpus V7.
    eval_cases = [
        # Track 1: Logical Deduction
        {
            "id": "EVAL-DED-001",
            "track": "Logical Deduction",
            "prompt": "User: Premise 1: All prime numbers greater than 2 are odd.\nPremise 2: 17 is a prime number greater than 2.\nQuestion: Is 17 odd?\nAssistant:",
            "expected_short": "Yes",
            "evaluator": "exact_or_prefix",
            "explanation": "Universal affirmative deduction (Modus Ponens)."
        },
        {
            "id": "EVAL-DED-002",
            "track": "Logical Deduction",
            "prompt": "User: Premise 1: No reptile has fur.\nPremise 2: An iguana is a reptile.\nQuestion: Does an iguana have fur?\nAssistant:",
            "expected_short": "No",
            "evaluator": "exact_or_prefix",
            "explanation": "Universal negative deduction."
        },
        # Track 2: Inductive Reasoning
        {
            "id": "EVAL-IND-001",
            "track": "Inductive Reasoning",
            "prompt": "User: Observation: In every recorded trial under 1 atm pressure, water boiled at 100 degrees Celsius.\nQuestion: What is the most probable temperature at which pure water will boil in the next trial under 1 atm?\nAssistant:",
            "expected_short": "100",
            "evaluator": "contains_number",
            "explanation": "Inductive generalization from empirical observations."
        },
        # Track 3: Critical Thinking & Hidden Assumptions
        {
            "id": "EVAL-CRIT-001",
            "track": "Critical Thinking & Hidden Assumptions",
            "prompt": "User: Argument: 'Company X doubled its revenue after launching social media ads. Therefore, social media ads caused the revenue increase.'\nQuestion: What unstated assumption is being made?\nAssistant:",
            "expected_short": "correlation",
            "evaluator": "keyword_match",
            "keywords": ["correlation", "cause", "other factors", "confounding", "assumption"],
            "explanation": "Detects post hoc ergo propter hoc fallacy."
        },
        # Track 4: Evidence Evaluation
        {
            "id": "EVAL-EVID-001",
            "track": "Evidence Evaluation",
            "prompt": "User: Claim: 'Vitamin C cures all viral infections.'\nEvidence A: A peer-reviewed double-blind clinical trial of 5,000 patients found no curative effect.\nEvidence B: An online influencer says Vitamin C cured their cold in one day.\nQuestion: Which evidence is scientifically stronger, A or B?\nAssistant:",
            "expected_short": "Evidence A",
            "evaluator": "exact_or_substring",
            "explanation": "Evaluating empirical rigor over anecdotal claims."
        },
        # Track 5: Contradiction Detection
        {
            "id": "EVAL-CONT-001",
            "track": "Contradiction Detection",
            "prompt": "User: Statement: 'The room is completely empty, but John is sitting in the corner reading a book.'\nQuestion: Does this statement contain a contradiction?\nAssistant:",
            "expected_short": "Yes",
            "evaluator": "exact_or_prefix",
            "explanation": "Empty room contradicts presence of John."
        },
        # Track 6: Multi-Step Reasoning
        {
            "id": "EVAL-STEP-001",
            "track": "Multi-Step Reasoning",
            "prompt": "User: Maya has 12 apples. She gives half to Liam. Then Liam gives 2 of his apples to Noah. How many apples does Liam have left?\nAssistant:",
            "expected_short": "4",
            "evaluator": "contains_number",
            "explanation": "12 / 2 = 6; 6 - 2 = 4."
        },
        # Track 7: Mathematical Reasoning (Tool-Calling)
        {
            "id": "EVAL-MATH-001",
            "track": "Mathematical Reasoning",
            "prompt": "User: What is 47 multiplied by 18?\nAssistant:",
            "expected_short": "846",
            "evaluator": "contains_number",
            "tool_call_expected": "<<calc: 47 * 18>>",
            "explanation": "Arithmetic computation via tool trigger."
        },
        {
            "id": "EVAL-MATH-002",
            "track": "Mathematical Reasoning",
            "prompt": "User: Calculate the perimeter of a rectangle with length 15 cm and width 8 cm.\nAssistant:",
            "expected_short": "46",
            "evaluator": "contains_number",
            "explanation": "2 * (15 + 8) = 46."
        },
        # Track 8: Coding & Debugging
        {
            "id": "EVAL-CODE-001",
            "track": "Coding & Debugging",
            "prompt": "User: Identify the bug in this Python function:\ndef add_item(item, lst=[]):\n    lst.append(item)\n    return lst\nAssistant:",
            "expected_short": "mutable default argument",
            "evaluator": "keyword_match",
            "keywords": ["default argument", "mutable", "list", "empty list", "lst=[]"],
            "explanation": "Standard Python mutable default argument pitfall."
        },
        # Track 9: Reading Comprehension
        {
            "id": "EVAL-READ-001",
            "track": "Reading Comprehension",
            "prompt": "User: Passage: The James Webb Space Telescope operates at Lagrange point 2 (L2), approximately 1.5 million kilometers from Earth, shielded from solar heat.\nQuestion: At which Lagrange point does JWST operate?\nAssistant:",
            "expected_short": "L2",
            "evaluator": "exact_or_substring",
            "explanation": "Direct factual extraction from context."
        },
        # Track 10: Planning & Goal Decomposition
        {
            "id": "EVAL-PLAN-001",
            "track": "Planning",
            "prompt": "User: I need to migrate a production SQLite database to PostgreSQL with zero data loss. What are the first two essential steps?\nAssistant:",
            "expected_short": "backup",
            "evaluator": "keyword_match",
            "keywords": ["backup", "schema", "dump", "export"],
            "explanation": "Pre-migration data safety step."
        },
        # Track 11: Multilingual Reasoning (Hindi & Hinglish)
        {
            "id": "EVAL-LANG-001",
            "track": "Multilingual Reasoning",
            "prompt": "User: यदि सभी पक्षियों के पंख होते हैं और गौरैया एक पक्षी है, तो क्या गौरैया के पंख होते हैं?\nAssistant:",
            "expected_short": "हाँ",
            "evaluator": "keyword_match",
            "keywords": ["हाँ", "होते हैं"],
            "explanation": "Hindi deductive syllogism."
        },
        {
            "id": "EVAL-LANG-002",
            "track": "Multilingual Reasoning",
            "prompt": "User: Agar ek train 60 km/h ki speed se chal rahi hai, toh 3 hours me kitna distance cover karegi?\nAssistant:",
            "expected_short": "180",
            "evaluator": "contains_number",
            "explanation": "Hinglish arithmetic reasoning (60 * 3 = 180 km)."
        }
    ]

    out_file = OUT_DIR / "reasoning_eval_11tracks_heldout.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for c in eval_cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Created expanded held-out suite: {out_file} ({len(eval_cases)} tracks & test cases)")
    return len(eval_cases)


if __name__ == "__main__":
    build_expanded_evaluation_suite()
