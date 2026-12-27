"""Tests how the tokens of a reply become text."""

import pytest

from llm_inference.server.backends import ByteTokenizer
from llm_inference.server.text import ReplyText


def pieces(text: str, reasoning: bool = False, stop: tuple[str, ...] = ()):
    """Every byte is one token. Returns all pieces, and whether a stop text ended the reply."""
    reply = ReplyText(ByteTokenizer().decode, reasoning, stop)
    result = []
    for token in text.encode():
        result.append(reply.add(token))
        if reply.stopped:
            break
    result.append(reply.finish())
    return result, reply.stopped


def joined(*args, **options) -> tuple[str, str, bool]:
    parts, stopped = pieces(*args, **options)
    return "".join(p.reasoning for p in parts), "".join(p.content for p in parts), stopped


def test_characters_of_several_tokens_arrive_complete():
    parts, _ = pieces("aé🤖b")
    assert [part.content for part in parts if part.content] == ["a", "é", "🤖", "b"]


def test_bytes_that_never_become_a_character_do_not_block_the_reply():
    reply = ReplyText(ByteTokenizer().decode, False, ())
    tokens = [0x80] * 6 + list(b"abc")
    text = "".join(reply.add(token).content for token in tokens) + reply.finish().content
    assert text == "\ufffd" * 6 + "abc"


def in_parts(data: bytes, sizes: list[int]) -> str:
    """Tokens of several bytes, which do not end where a character ends."""
    tokens = []
    while data:
        size = sizes[len(tokens) % len(sizes)]
        tokens.append(data[:size])
        data = data[size:]
    reply = ReplyText(
        lambda chosen: b"".join(tokens[i] for i in chosen).decode(errors="replace"), False, ()
    )
    return "".join(reply.add(i).content for i in range(len(tokens))) + reply.finish().content


@pytest.mark.parametrize("sizes", [[2, 3], [1, 3], [4, 2], [2], [5, 1, 3]])
def test_tokens_that_contain_parts_of_two_characters(sizes):
    text = "왒웼듄깡홤휠킄촬쥪🤖é漢字🤖🤖a" * 5
    assert in_parts(text.encode(), sizes) == text


def test_invalid_bytes_do_not_destroy_the_next_character():
    data = bytes([0x80] * 4) + "🤖ok".encode()
    assert in_parts(data, [1]) == "\ufffd" * 4 + "🤖ok"


def test_an_unfinished_character_at_the_end_is_shown_as_such():
    assert in_parts("a🤖".encode()[:-1], [1]) == "a\ufffd"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I think.\n</think>\n\nHello\n", ("I think.", "Hello\n")),
        ("one\n\ntwo</think>three", ("one\n\ntwo", "three")),
        ("a < b, </thin, </think>x</think>", ("a < b, </thin, ", "x</think>")),
        ("never finished\n", ("never finished\n", "")),
        ("cut in the mark </thi", ("cut in the mark </thi", "")),
        ("</think>\n\n", ("", "")),
    ],
)
def test_reasoning_and_answer_are_separated(text, expected):
    assert joined(text, reasoning=True) == (*expected, False)


def test_without_reasoning_the_mark_is_ordinary_text():
    assert joined("a</think>b") == ("", "a</think>b", False)


@pytest.mark.parametrize(
    ("text", "stop", "expected"),
    [
        ("one two three", ("two",), ("one ", True)),
        ("one two three", ("three", "two"), ("one ", True)),
        ("aab", ("ab",), ("a", True)),
        ("aaab", ("aab",), ("a", True)),
        ("one tw", ("two",), ("one tw", False)),
        ("stop", ("stop",), ("", True)),
        ("a🤖b", ("🤖",), ("a", True)),
    ],
)
def test_a_stop_text_ends_the_answer_and_is_not_part_of_it(text, stop, expected):
    assert joined(text, stop=stop) == ("", *expected)


def test_no_part_of_a_stop_text_is_sent_early():
    parts, _ = pieces("x STOP", stop=("STOP",))
    assert "S" not in "".join(part.content for part in parts)


def test_stop_texts_do_not_count_in_the_reasoning():
    text = "do not end here</think>but end here, not later"
    assert joined(text, reasoning=True, stop=("end",)) == ("do not end here", "but ", True)
