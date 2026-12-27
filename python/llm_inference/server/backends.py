"""Creates the engine that the server uses, together with its tokenizer."""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_inference.api import FakeEngine
from llm_inference.energy.gpu import measure_idle_watts, open_gpu
from llm_inference.energy.meter import EnergyMeter
from llm_inference.server.chat import Chat, Defaults

BACKENDS = ("fake", "cuda", "reference")

_THOUGHTS = "The user wants an answer.\n</think>\n\n"
_ANSWER = "Hello! I am a fake engine 🤖 and always say the same."


class ByteTokenizer:
    """For the fake engine: every byte of the text is a token, and 0 ends the reply."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode())

    def decode(self, tokens: Sequence[int], skip_special_tokens: bool = False) -> str:
        return bytes(tokens).decode(errors="replace")

    def format_chat(self, messages: Sequence[Mapping[str, Any]], **options: Any) -> str:
        lines = [f"{message['role']}: {message['content']}\n" for message in messages]
        thinking = options.get("enable_thinking", True)
        return "".join(lines) + ("<think>\n" if thinking else "<think>\n\n</think>\n\n")


class FakeChatEngine(FakeEngine):
    """Replies with a fixed text. Without reasoning, it starts at the answer."""

    def __init__(self) -> None:
        super().__init__(reply=(_THOUGHTS + _ANSWER).encode(), stop_token=0, vocab_size=256)

    def prefill(self, tokens: Sequence[int]) -> None:
        super().prefill(tokens)
        if bytes(tokens).endswith(b"</think>\n\n"):
            self._reply_index = len(_THOUGHTS.encode())


def load_chat(backend: str, model: str, max_context: int) -> Chat:
    if backend == "fake":
        engine = FakeChatEngine()
        engine.load(Path(), max_context)
        return Chat(engine, ByteTokenizer(), "fake", max_context, Defaults())

    # Loading PyTorch takes seconds, so only the backends that need it do so.
    from llm_inference.model.tokenizer import ChatTokenizer

    if "ENGINE_MODELS_DIR" not in os.environ:
        raise SystemExit("Set ENGINE_MODELS_DIR to the folder with the downloaded models.")
    model_dir = Path(os.environ["ENGINE_MODELS_DIR"]) / model
    if not model_dir.is_dir():
        raise SystemExit(f"{model_dir} does not exist")
    gpu = open_gpu()
    meter = EnergyMeter(gpu, measure_idle_watts(gpu) if gpu else None)
    if not meter.has_energy:
        print("The GPU's energy counter is not available: replies will not show their energy.")
    if backend == "cuda":
        from llm_inference.cuda import CudaEngine

        engine = CudaEngine()
    else:
        from llm_inference.reference.model import ReferenceEngine

        engine = ReferenceEngine()
    engine.load(model_dir, max_context)
    defaults = read_defaults(model_dir)
    return Chat(engine, ChatTokenizer(model_dir), model, max_context, defaults, meter)


def read_defaults(model_dir: Path) -> Defaults:
    """The settings that the makers of the model recommend, if there are any."""
    path = model_dir / "generation_config.json"
    if not path.exists():
        return Defaults()
    config = json.loads(path.read_text(encoding="utf-8"))
    names = ("temperature", "top_k", "top_p")
    return Defaults(**{name: config[name] for name in names if config.get(name) is not None})
