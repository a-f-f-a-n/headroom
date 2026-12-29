import pytest

from benchmarks.quality.client_scores import parse


def test_target_specific_parcel():
    prompt = "What is the tag of parcel 5? Return only the six digits."
    assert parse(prompt, "The tag of parcel 5 is **012345**.", "interactive") == "012345"
    assert parse(prompt, "The tag of parcel 6 is 012345.", "interactive") is None
    assert parse(prompt, "012345", "reasoning") == "012345"
    assert parse(prompt, r"\boxed{012345}", "interactive") is None


@pytest.mark.parametrize(
    "text",
    [
        "12345",
        "1234567",
        "０１２３４５",
        r"\boxed{123456} or \boxed{123456}",
        r"123457. \boxed{123456}",
        r"\boxed{123456} maybe",
        r"\boxed{1234567}",
    ],
)
def test_invalid_answer(text):
    assert parse("", text, "reasoning") is None


def test_terminal_reasoning_answer():
    assert parse("", r"Total 123456. $$\boxed{123456}$$", "reasoning") == "123456"
    assert parse("", r"Thus \boxed{654321}.", "reasoning") == "654321"
