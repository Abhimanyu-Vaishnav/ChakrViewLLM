import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "chakr_300m"))

from chat_300m import (
    detect_language,
    extract_summary_extractive,
    normalize_user_query,
    search_memory,
    try_safe_math,
)


def test_math_and_word_math():
    assert "198" in try_safe_math("what is 99 + 99")
    assert "5" in try_safe_math("what is seven minus 2")
    assert "61" in try_safe_math("what is 99 minus 40 plus two")


def test_typo_normalizer():
    assert normalize_user_query("waht is photosystesis?") == "what is photosynthesis?"
    assert normalize_user_query("tel me hw r u") == "tell me how are you"


def test_memory_no_false_positive():
    items = [{"q": "Who is AI?", "a": ".ai"}, {"q": "tell me about CPU", "a": "CPU"}]
    assert search_memory(items, "who am i ?") is None
    assert search_memory(items, "what is computer") is None
    assert search_memory(items, "Who is AI?") is not None


def test_extractive_summary():
    out = extract_summary_extractive("Artificial intelligence is transforming low-resource computing.")
    assert "Artificial intelligence" in out


def test_language_detection():
    assert detect_language("muje cpu ke bare me batao") == "hinglish"
    assert detect_language("what is cpu") == "en"
