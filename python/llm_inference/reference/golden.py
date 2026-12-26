"""Saves what the PyTorch model calculates, so that later engines can be compared with it.

    uv run python -m llm_inference.reference.golden save
    uv run python -m llm_inference.reference.golden check

"save" runs the 27B once and writes two files:

- a large one with every layer's output, the state and the scores, in ENGINE_MODELS_DIR/golden
- a small one with the tokens and checksums, in tests/golden. Only this one is in git.

"check" calculates everything again and prints how far the new numbers are from the saved ones. It
fails if one of them is above the limit.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import platform
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from llm_inference.bench.prompts import build_prompt
from llm_inference.model.config import FULL_ATTENTION, load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.quant.checkpoint import open_checkpoint
from llm_inference.reference.model import DecoderLayer, Model, _copy_layer_state

MODEL = "Qwen3.8-27B-INT4"
PROMPT_TOKENS = 64
GENERATED_TOKENS = 32
SUMMARY_DIR = Path(__file__).resolve().parents[3] / "tests" / "golden"

# Largest accepted relative error of every kind of result, after all layers before it.
# docs/steps/07-start-speed.md explains how it was chosen.
LIMIT = 0.0003

Tensors = dict[str, torch.Tensor]


@dataclass(frozen=True)
class Outputs:
    """One run: a prompt processed at once, then the most likely token, one at a time.

    The names in `tensors`:

    - layers.N.output: [prompt tokens, hidden_size]
    - layers.N.memory and .conv_inputs, or .keys and .values: the state after the prompt
    - prompt_scores: [prompt tokens, vocab_size]
    - last_scores: [vocab_size], after the last generated token
    """

    prompt: list[int]
    generated: list[int]
    # How far the chosen token's score was above the second best. An engine that rounds differently
    # may choose another token where this is tiny, without being wrong.
    leads: list[float]
    tensors: Tensors


@dataclass(frozen=True)
class Summary:
    """The small file in git. It says which weights and which large file belong together."""

    model: str
    weights_sha256: str
    outputs_sha256: str
    prompt: list[int]
    generated: list[int]
    leads: list[float]
    torch: str
    device: str


@torch.no_grad()
def calculate(model: Model, prompt: Sequence[int], count: int) -> Outputs:
    """Run the model and keep everything on the CPU. `count` is the number of new tokens."""
    state = model.new_state(len(prompt) + count)
    tensors: Tensors = {}

    def recorded(index: int, layer: DecoderLayer):
        def run(*args) -> torch.Tensor:
            output = layer(*args)
            tensors[f"layers.{index}.output"] = output.cpu()
            return output

        return run

    layers = model.layers
    model.layers = [recorded(i, layer) for i, layer in enumerate(layers)]
    try:
        hidden = model(prompt, 0, state)
    finally:
        model.layers = layers

    for index, (kind, layer_state) in enumerate(zip(model.config.layer_types, state, strict=True)):
        names = ("keys", "values") if kind == FULL_ATTENTION else ("memory", "conv_inputs")
        parts = _copy_layer_state(layer_state, model.config)
        for name, part in zip(names, parts, strict=True):
            tensors[f"layers.{index}.{name}"] = part.cpu().contiguous()

    scores = model.output(hidden)
    tensors["prompt_scores"] = scores.cpu()
    last, generated, leads = scores[-1], [], []
    for position in range(len(prompt), len(prompt) + count):
        best, second = last.topk(2).values.tolist()
        leads.append(best - second)
        generated.append(int(last.argmax()))
        last = model.output(model(generated[-1:], position, state))[0]
    tensors["last_scores"] = last.cpu()
    return Outputs(list(prompt), generated, leads, tensors)


def worst_errors(ours: Tensors, saved: Tensors) -> dict[str, float]:
    """The largest relative error of each kind of result, over all layers.

    error = length(ours - saved) / length(saved)
    """
    if ours.keys() != saved.keys():
        raise ValueError(f"different results: {sorted(ours.keys() ^ saved.keys())[:5]}")
    worst: dict[str, float] = {}
    for name, expected in saved.items():
        if ours[name].shape != expected.shape:
            raise ValueError(f"{name} has shape {ours[name].shape}, expected {expected.shape}")
        difference = (ours[name].double() - expected.double()).norm()
        error = 0.0 if difference == 0 else (difference / expected.double().norm()).item()
        kind = name.rpartition(".")[2]
        if math.isnan(error):  # comparing with NaN is always false, so it would get lost
            error = math.inf
        worst[kind] = max(error, worst.get(kind, 0.0))
    return worst


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def weights_sha256(model_dir: Path) -> str:
    """One checksum for all weight files of a model."""
    paths = sorted(model_dir.glob("*.safetensors"))
    if not paths:
        raise FileNotFoundError(f"no weights in {model_dir}")
    with ThreadPoolExecutor(8) as pool:  # hashing does not hold Python's lock
        digests = zip(paths, pool.map(sha256, paths), strict=True)
        lines = [f"{path.name} {digest}\n" for path, digest in digests]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def outputs_path(models_dir: Path, name: str = MODEL) -> Path:
    return models_dir / "golden" / f"{name}.safetensors"


def summary_path(name: str = MODEL) -> Path:
    return SUMMARY_DIR / f"{name}.json"


def save(outputs: Outputs, model_dir: Path, target: Path, summary: Path, device: str) -> None:
    """Write both files. Existing files are never replaced."""
    for path in (target, summary):
        if path.exists():
            raise FileExistsError(f"{path} exists. Delete it first if you want a new one.")
    target.parent.mkdir(parents=True, exist_ok=True)
    save_file(outputs.tensors, target)
    content = Summary(
        model=model_dir.name,
        weights_sha256=weights_sha256(model_dir),
        outputs_sha256=sha256(target),
        prompt=outputs.prompt,
        generated=outputs.generated,
        leads=[round(lead, 4) for lead in outputs.leads],
        torch=torch.__version__,
        device=device,
    )
    summary.write_text(json.dumps(dataclasses.asdict(content), indent=1) + "\n", "utf-8")


def load(target: Path, summary: Path) -> tuple[Outputs, Summary]:
    """Read saved outputs. A large file that does not belong to the small one is an error."""
    info = Summary(**json.loads(summary.read_text(encoding="utf-8")))
    if sha256(target) != info.outputs_sha256:
        raise ValueError(f"{target} does not belong to {summary.name}: the checksum is different")
    return Outputs(info.prompt, info.generated, info.leads, load_file(target)), info


def main() -> None:
    parser = argparse.ArgumentParser(description="Save or check the outputs of the PyTorch model.")
    parser.add_argument("what", choices=["save", "check"])
    args = parser.parse_args()
    if "ENGINE_MODELS_DIR" not in os.environ:
        parser.error("set ENGINE_MODELS_DIR to the folder with the downloaded models")
    models_dir = Path(os.environ["ENGINE_MODELS_DIR"])
    model_dir, target, summary = models_dir / MODEL, outputs_path(models_dir), summary_path()

    saved = None
    if args.what == "check":
        saved, info = load(target, summary)
        if weights_sha256(model_dir) != info.weights_sha256:
            parser.error("the weights are not the ones that the saved outputs were made with")
    elif target.exists() or summary.exists():
        # Before the calculation, not after it.
        parser.error(f"delete {target} and {summary} first if you want new ones")

    model = Model(open_checkpoint(model_dir, load_config(model_dir)), "cuda")
    tokenizer = ChatTokenizer(model_dir)
    if saved is None:
        prompt = build_prompt("prose", PROMPT_TOKENS, tokenizer.encode)
        outputs = calculate(model, prompt, GENERATED_TOKENS)
        device = f"{torch.cuda.get_device_name()}, {platform.system()}"
        save(outputs, model_dir, target, summary, device)
        print(f"Saved {target.stat().st_size / 1e6:.0f} MB in {target}")
        print(f"Saved {summary}")
    else:
        outputs = calculate(model, saved.prompt, len(saved.generated))
        errors = worst_errors(outputs.tensors, saved.tensors)
        for kind, error in errors.items():
            print(f"{kind:14} worst error {error:.7f}, limit {LIMIT}")
        same = outputs.generated == saved.generated
        print(f"generated tokens: {'the same' if same else 'DIFFERENT'}")
        if not same or not all(error <= LIMIT for error in errors.values()):
            sys.exit("The outputs are not the saved ones.")
    print(f"The model continues with: {tokenizer.decode(outputs.generated)!r}")


if __name__ == "__main__":
    main()
