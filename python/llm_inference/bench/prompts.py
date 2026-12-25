"""Builds prompts of an exact length from the texts in benchmarks/prompts/."""

from collections.abc import Callable
from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parents[3] / "benchmarks" / "prompts"


def prompt_sets() -> list[str]:
    return sorted(path.stem for path in PROMPT_DIR.glob("*.txt"))


def build_prompt(name: str, length: int, encode: Callable[[str], list[int]]) -> list[int]:
    """Return exactly `length` tokens: the text, repeated as often as needed, then cut.

    Repeating is fine for measuring speed: without speculative decoding, an engine does the same
    work for every token, whatever the text says.
    """
    if length < 1:
        raise ValueError("a prompt needs at least one token")
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    tokens = encode(text)
    # Repeat the text and not the tokens: this is what the tokenizer would give a real user.
    copies = -(-length // len(tokens))
    while len(tokens) < length:
        tokens = encode(text * copies)
        copies += 1
    return tokens[:length]
