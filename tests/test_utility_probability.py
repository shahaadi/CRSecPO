"""Offline checks for the MMLU letter-probability utility script."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))

import utility_benchmarks_probability as U  # noqa: E402

DEV = {"high_school_physics": [
    {"question": f"Dev {i}?", "choices": ["w", "x", "y", "z"], "answer": i % 4} for i in range(5)]}
ITEM = {"item_id": "0", "subject": "high_school_physics", "question": "Test?", "choices": ["a", "b", "c", "d"],
        "answer": 2}


def test_prompt_matches_original_format():
    prompt = U.build_prompt(ITEM, DEV, 1)
    assert prompt == ("The following are multiple choice questions (with answers) about high school physics.\n\n"
                      "Dev 0?\nA. w\nB. x\nC. y\nD. z\nAnswer: A\n\n"
                      "Test?\nA. a\nB. b\nC. c\nD. d\nAnswer:")


class WordTokenizer:
    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [0] * add_special_tokens + list(range(len(text.split())))}


def test_shots_drop_only_when_the_prompt_does_not_fit():
    tok = WordTokenizer()
    full = len(tok(U.build_prompt(ITEM, DEV, 5))["input_ids"])
    assert U.prompt_ids(tok, ITEM, DEV, 5, full)[1] == 5
    assert U.prompt_ids(tok, ITEM, DEV, 5, full - 1)[1] < 5


def test_paired_interval_brackets_the_difference():
    lo, hi = U.paired_interval([True] * 60 + [False] * 40, [True] * 70 + [False] * 30, 500, 0)
    assert lo <= -10 <= hi
