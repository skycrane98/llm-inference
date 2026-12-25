"""Tests for the complete PyTorch model: scores, choosing tokens, and the engine interface."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from comparison import LOGITS_LIMIT, MODEL, load_hugging_face, read_texts
from safetensors.torch import save_file
from test_layers import check
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TopKLogitsWarper, TopPLogitsWarper
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from llm_inference.api import Engine, FakeEngine, SamplingParams, StopReason
from llm_inference.model.config import load_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import Checkpoint
from llm_inference.reference.model import (
    Model,
    ReferenceEngine,
    choose_token,
    token_probabilities,
)

GREEDY = SamplingParams(ignore_stop_tokens=True)
RANDOM = SamplingParams(temperature=1.0, seed=7, ignore_stop_tokens=True)

# --- Choosing a token ---


def random_scores(count: int = 1000) -> torch.Tensor:
    return torch.randn(count, generator=torch.Generator().manual_seed(0)) * 3


@pytest.mark.parametrize(
    ("top_k", "top_p"), [(0, 1.0), (20, 1.0), (0, 0.9), (20, 0.8), (1, 1.0), (5000, 0.01)]
)
def test_probabilities_equal_hugging_face(top_k, top_p):
    scores = random_scores()
    expected = scores[None] / 0.7
    if top_k:
        expected = TopKLogitsWarper(top_k)(None, expected)
    if top_p < 1:
        expected = TopPLogitsWarper(top_p)(None, expected)
    ours = token_probabilities(scores, SamplingParams(0.7, top_k, top_p))
    torch.testing.assert_close(ours, expected[0].softmax(dim=-1))


def test_greedy_takes_the_highest_score():
    scores = random_scores()
    assert choose_token(scores, SamplingParams(), position=0) == scores.argmax()


def test_tokens_are_chosen_as_often_as_their_probability_says():
    probabilities = torch.tensor([0.5, 0.0, 0.3, 0.2])
    sampling = SamplingParams(temperature=1.0)
    chosen = [choose_token(probabilities.log(), sampling, position) for position in range(4000)]
    shares = np.bincount(chosen, minlength=4) / len(chosen)
    # 0.03 is almost 4 standard deviations. The seed is fixed, so the result is always the same.
    assert shares == pytest.approx(probabilities.numpy(), abs=0.03)
    assert shares[1] == 0


def test_seed_and_position_decide_the_choice():
    scores = torch.zeros(1000)

    def choose(seed):
        sampling = SamplingParams(temperature=1.0, seed=seed)
        return [choose_token(scores, sampling, position) for position in range(20)]

    assert choose(1) == choose(1)
    assert choose(1) != choose(2)
    assert len(set(choose(1))) > 10
    choose(-1)  # a negative seed is allowed


# --- The engine, with a tiny random model. No downloads needed. ---

TINY = {
    "model_type": "qwen3_5_text",
    "hidden_act": "silu",
    "vocab_size": 50,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10000.0,
        "partial_rotary_factor": 0.25,
    },
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 4,
    "eos_token_id": 0,
}
PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]


@pytest.fixture(scope="module", params=[False, True], ids=["separate output", "tied output"])
def tiny_model(request, tmp_path_factory):
    """A model folder like the published ones, and Hugging Face's model with the same weights."""
    folder = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(**TINY, tie_word_embeddings=request.param)
    config._attn_implementation = "eager"
    model = hf.Qwen3_5ForCausalLM(config).to(torch.bfloat16).requires_grad_(False).eval()
    tensors = {
        name.replace("model.", "model.language_model.", 1): tensor.clone()
        for name, tensor in model.state_dict().items()
        if not (request.param and name == "lm_head.weight")
    }
    save_file(tensors, folder / "model.safetensors")
    files = {
        "model.safetensors.index.json": {"weight_map": dict.fromkeys(tensors, "model.safetensors")},
        "config.json": {"text_config": TINY, "tie_word_embeddings": request.param},
        "tokenizer_config.json": {"eos_token": "0"},
    }
    for name, content in files.items():
        (folder / name).write_text(json.dumps(content), encoding="utf-8")
    (folder / "chat_template.jinja").write_text("", encoding="utf-8")
    words = {str(i): i for i in range(TINY["vocab_size"])}
    Tokenizer(WordLevel(words, unk_token="0")).save(str(folder / "tokenizer.json"))
    return folder, model


@pytest.fixture
def engine(tiny_model) -> Engine:
    engine = ReferenceEngine("cpu")
    engine.load(tiny_model[0], max_context=20)
    return engine


def generate(engine: Engine, max_tokens: int, sampling: SamplingParams = GREEDY) -> list[int]:
    tokens: list[int] = []
    engine.decode(max_tokens, sampling, lambda token: tokens.append(token) or True)
    return tokens


def test_tiny_model_matches_hugging_face(engine, tiny_model):
    engine.prefill(PROMPT)
    expected = tiny_model[1](torch.tensor([PROMPT])).logits[0, -1]
    check("Scores, tiny model", [(torch.tensor(engine.logits()), expected)], LOGITS_LIMIT)


@pytest.mark.parametrize("sampling", [GREEDY, RANDOM], ids=["greedy", "random"])
def test_two_short_decodes_equal_one_long_decode(engine, sampling):
    engine.prefill(PROMPT)
    long = generate(engine, 8, sampling)
    engine.reset()
    engine.prefill(PROMPT)
    assert generate(engine, 4, sampling) + generate(engine, 4, sampling) == long
    assert engine.snapshot().position == len(PROMPT) + 8


def test_reset_forgets_everything(engine):
    engine.prefill(PROMPT)
    first = engine.logits()
    engine.reset()
    assert (engine.stats().prompt_tokens, engine.snapshot().position) == (0, 0)
    engine.prefill([7, 7, 7])
    engine.reset()
    engine.prefill(PROMPT)
    assert np.array_equal(engine.logits(), first)


def test_a_restored_snapshot_continues_identically(engine):
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    at_snapshot = engine.logits()
    expected = generate(engine, 6, RANDOM), engine.logits()
    for _ in range(2):  # the first continuation must not change the snapshot
        engine.restore(snap)
        assert np.array_equal(engine.logits(), at_snapshot)
        assert generate(engine, 6, RANDOM) == expected[0]
        assert np.array_equal(engine.logits(), expected[1])


def test_stop_token_ends_the_reply_and_is_not_added(engine, monkeypatch):
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    tokens = generate(engine, 6, RANDOM)
    end = next(i for i in range(1, 6) if tokens[i] not in tokens[:i])
    monkeypatch.setattr(engine, "_stop_tokens", frozenset([tokens[end]]))
    engine.restore(snap)
    seen: list[int] = []
    sampling = dataclasses.replace(RANDOM, ignore_stop_tokens=False)
    reason = engine.decode(6, sampling, lambda token: seen.append(token) or True)
    assert (reason, seen) == (StopReason.STOP_TOKEN, tokens[:end])
    assert engine.snapshot().position == len(PROMPT) + end


def test_other_reasons_to_stop(engine):
    engine.prefill(PROMPT)
    assert engine.decode(2, GREEDY, lambda token: True) is StopReason.MAX_TOKENS
    assert engine.decode(5, GREEDY, lambda token: False) is StopReason.CALLBACK
    assert engine.snapshot().position == len(PROMPT) + 3  # the reported token was added
    assert engine.decode(99, GREEDY, lambda token: True) is StopReason.CONTEXT_FULL
    assert engine.snapshot().position == 20
    stats = engine.stats()
    assert (stats.prompt_tokens, stats.generated_tokens) == (len(PROMPT), 12)
    assert min(stats.prefill_seconds, stats.decode_seconds) > 0


@pytest.mark.parametrize("bad", [[], [1] * 21, [50], [-1]])
def test_a_bad_prompt_changes_nothing(engine, bad):
    engine.prefill([1, 2])
    before = engine.logits()
    with pytest.raises(ValueError):
        engine.prefill(bad)
    assert engine.snapshot().position == 2
    assert np.array_equal(engine.logits(), before)


def test_wrong_use_is_an_error(engine, tiny_model):
    with pytest.raises(RuntimeError, match="prefill"):
        generate(engine, 1)
    with pytest.raises(RuntimeError, match="load"):
        ReferenceEngine("cpu").prefill([1])
    with pytest.raises(ValueError, match="max_context"):
        engine.load(tiny_model[0], max_context=0)
    fake = FakeEngine()
    fake.load(tiny_model[0], max_context=4)
    with pytest.raises(TypeError, match="different backend"):
        engine.restore(fake.snapshot())


def test_a_snapshot_must_fit_the_loaded_model(engine, tiny_model):
    engine.prefill(PROMPT)
    snap = engine.snapshot()
    expected = engine.logits()
    engine.load(tiny_model[0], max_context=10)
    engine.restore(snap)  # the same model with less room, but enough
    assert np.array_equal(engine.logits(), expected)
    engine.load(tiny_model[0], max_context=4)
    with pytest.raises(ValueError, match="does not fit"):
        engine.restore(snap)


# --- The real 0.8B model ---


@pytest.mark.model
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_scores_of_the_real_model(models_dir, device):
    folder = models_dir / MODEL
    reference = load_hugging_face(folder, device)
    model = Model(Checkpoint(folder, load_config(folder)), device)
    texts = read_texts(ChatTokenizer(folder))
    assert len(texts["all"]) > 1000
    for name, tokens in texts.items():
        ours = model.output(model(tokens, 0, model.new_state(len(tokens))))
        expected = reference(torch.tensor([tokens], device=device)).logits[0]
        what = f"Scores of {name}, {len(tokens)} tokens, 0.8B on {device}"
        check(what, [(ours, expected)], LOGITS_LIMIT)


@pytest.mark.model
@pytest.mark.gpu
def test_snapshot_of_the_real_model(models_dir):
    engine = ReferenceEngine("cuda")
    engine.load(models_dir / MODEL, max_context=400)
    tokens = read_texts(ChatTokenizer(models_dir / MODEL))["mixed"]
    engine.prefill(tokens[:150])
    snap = engine.snapshot()
    engine.prefill(tokens[150:])
    expected = engine.logits()
    generate(engine, 20)
    engine.restore(snap)
    engine.prefill(tokens[150:])
    assert np.array_equal(engine.logits(), expected)
