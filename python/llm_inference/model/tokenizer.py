"""Converts between text and tokens, and formats chat messages the way the model expects."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import jinja2
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class ChatTokenizer:
    def __init__(self, model_dir: Path) -> None:
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        template = (model_dir / "chat_template.jinja").read_text(encoding="utf-8")
        self._template = _template_environment().from_string(template)
        self.stop_tokens = self._read_stop_tokens(model_dir)

    def encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text).ids

    def decode(self, tokens: Sequence[int], skip_special_tokens: bool = False) -> str:
        """Special tokens are markers such as <|im_end|>. They are not part of the reply's text."""
        return self._tokenizer.decode(list(tokens), skip_special_tokens=skip_special_tokens)

    def format_chat(self, messages: Sequence[Mapping[str, Any]], **options: Any) -> str:
        """Turn chat messages into the text that the model continues with its reply.

        `options` go to the model's own template, for example enable_thinking=False.
        """
        return self._template.render(messages=messages, add_generation_prompt=True, **options)

    def _read_stop_tokens(self, model_dir: Path) -> frozenset[int]:
        """Find the tokens that end a reply: end of message, and end of text."""
        generation_config = model_dir / "generation_config.json"
        if generation_config.exists():
            return _as_set(_read_json(generation_config)["eos_token_id"])

        # The small models do not have that file, and their config.json lists only the end of text.
        # The end of a chat message is named by the tokenizer.
        config = _read_json(model_dir / "config.json")
        end_of_message = _read_json(model_dir / "tokenizer_config.json")["eos_token"]
        token = self._tokenizer.token_to_id(end_of_message)
        if token is None:
            raise ValueError(f"the tokenizer does not know its own end token {end_of_message!r}")
        return _as_set(config.get("text_config", config)["eos_token_id"]) | {token}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_set(tokens: int | list[int]) -> frozenset[int]:
    return frozenset([tokens] if isinstance(tokens, int) else tokens)


class _GenerationTag(Extension):
    """Accepts {% generation %} ... {% endgeneration %} and outputs what is inside.

    Training tools use this tag to find the parts written by the model. It is not standard Jinja,
    and the 27B's template does not load without support for it.
    """

    tags = {"generation"}  # noqa: RUF012 - Jinja defines this as a plain set

    def parse(self, parser: jinja2.parser.Parser) -> list[jinja2.nodes.Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def _template_environment() -> jinja2.Environment:
    """Create a Jinja environment with the same settings as Hugging Face.

    A template is code that comes with the model files, so it runs in a sandbox.
    """

    def raise_exception(message: str) -> None:
        raise jinja2.TemplateError(message)

    def tojson(value: Any, **options: Any) -> str:
        # Jinja's own version escapes characters for HTML, which would change the prompt.
        return json.dumps(value, **{"ensure_ascii": False, **options})

    environment = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationTag, loopcontrols]
    )
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = raise_exception
    environment.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
    return environment
