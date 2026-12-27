"""Turns the tokens of a reply into text, piece by piece, while they are generated."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

END_OF_REASONING = "</think>"
_UNFINISHED = "\ufffd"  # what a tokenizer returns for a part of a character


@dataclass(frozen=True)
class Piece:
    reasoning: str = ""
    content: str = ""


class _Decoder:
    """A character can consist of several tokens. This returns it when it is complete.

    A token can also have the end of one character and the start of the next. So the text may end in
    the middle of a character many times in a row, although all of it is valid.
    """

    def __init__(self, decode: Callable[[Sequence[int]], str]) -> None:
        self._decode = decode
        self._tokens: list[int] = []
        self._start = 0  # some tokens before the new ones: the text of a token depends on them
        self._done = 0  # tokens whose text was returned completely
        self._sent = 0  # characters returned after that

    def add(self, token: int) -> str:
        self._tokens.append(token)
        return self._new_text(last=False)

    def finish(self) -> str:
        return self._new_text(last=True)

    def _new_text(self, last: bool) -> str:
        before = self._decode(self._tokens[self._start : self._done])
        text = self._decode(self._tokens[self._start :])[len(before) :]
        if text.endswith(_UNFINISHED) and not last:
            # Only the last character can still change.
            new = text[self._sent : -1]
            self._sent = len(text) - 1
            return new
        new = text[self._sent :]
        self._start, self._done, self._sent = self._done, len(self._tokens), 0
        return new


class ReplyText:
    """Separates the reasoning from the answer, and ends the reply at a stop text.

    Text that could be the start of a mark or of a stop text is held back until that is clear. So a
    client never gets a part of one. Stop texts count only in the answer, not in the reasoning.
    """

    def __init__(
        self, decode: Callable[[Sequence[int]], str], reasoning: bool, stop: Sequence[str]
    ) -> None:
        self._decoder = _Decoder(decode)
        self._stop = stop
        self._held = ""
        self._at_start = True  # of the answer: the empty lines there belong to the template
        self.in_reasoning = reasoning
        self.stopped = False

    def add(self, token: int) -> Piece:
        return self._take(self._decoder.add(token))

    def finish(self) -> Piece:
        """The rest, when no more tokens follow."""
        if self.stopped:
            return Piece()
        piece = self._take(self._decoder.finish())
        rest, self._held = self._held, ""
        if self.in_reasoning:
            return Piece(piece.reasoning + rest, piece.content)
        return Piece(piece.reasoning, piece.content + ("" if self.stopped else rest))

    def _take(self, text: str) -> Piece:
        self._held += text
        reasoning = ""
        if self.in_reasoning:
            before, mark, after = self._held.partition(END_OF_REASONING)
            if not mark:
                return Piece(reasoning=self._release([END_OF_REASONING], also_newlines=True))
            reasoning, self._held = before.rstrip("\n"), after
            self.in_reasoning = False
        return Piece(reasoning, self._answer())

    def _answer(self) -> str:
        if self._at_start:
            self._held = self._held.lstrip("\n")
            if not self._held:
                return ""
            self._at_start = False
        places = [place for text in self._stop if (place := self._held.find(text)) >= 0]
        if places:
            answer, self._held = self._held[: min(places)], ""
            self.stopped = True
            return answer
        return self._release(self._stop)

    def _release(self, marks: Sequence[str], also_newlines: bool = False) -> str:
        """Everything except an end that could be the start of one of `marks`."""
        keep = 0
        for mark in marks:
            for length in range(min(len(mark) - 1, len(self._held)), keep, -1):
                if self._held.endswith(mark[:length]):
                    keep = length
                    break
        end = len(self._held) - keep
        if also_newlines:  # before the mark, they belong to the template
            end = len(self._held[:end].rstrip("\n"))
        released, self._held = self._held[:end], self._held[end:]
        return released
