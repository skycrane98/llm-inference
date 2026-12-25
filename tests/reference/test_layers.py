"""Compares our PyTorch layers with Hugging Face's, one layer at a time on identical inputs.

All tests use the model's own precision: each step calculates in FP32 and stores its result in BF16.
To see the measured errors:

    uv run pytest tests/reference -s
"""

import pytest
import torch
from conftest import QWEN_27B, SAMPLE_TEXT
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from llm_inference.model.config import FULL_ATTENTION, load_config, parse_config
from llm_inference.model.tokenizer import ChatTokenizer
from llm_inference.model.weights import Checkpoint
from llm_inference.reference.layers import MLP, GatedAttention, KVCache, RMSNorm, rope_tables

# Largest accepted relative error in BF16. docs/steps/04-reference-attention.md explains where
# such errors come from and how these limits were chosen.
NORM_LIMIT = 0.0005
MLP_LIMIT = 0.001
ATTENTION_LIMIT = 0.005


def relative_error(ours: torch.Tensor, reference: torch.Tensor) -> float:
    """Length of the difference, divided by the length of the reference."""
    ours, reference = ours.double(), reference.double()
    return ((ours - reference).norm() / reference.norm()).item()


def check(what: str, pairs: list[tuple[torch.Tensor, torch.Tensor]], limit: float) -> None:
    """Compare (ours, reference) for a group of layers, and report the worst one."""
    worst = max(relative_error(ours, reference) for ours, reference in pairs)
    print(f"\n{what}: worst error {worst:.6f} over {len(pairs)} layers, limit {limit}")
    assert worst <= limit


def attend(attention, x, cos, sin, cache, prompt: int) -> torch.Tensor:
    """Process a prompt at once, then the remaining tokens one by one, as in real use."""
    outputs = [attention(x[:prompt], cos[:prompt], sin[:prompt], cache)]
    for i in range(prompt, x.shape[0]):
        outputs.append(attention(x[i : i + 1], cos[i : i + 1], sin[i : i + 1], cache))
    return torch.cat(outputs)


# --- The target model's exact sizes, with random weights. No downloads needed. ---
#
# In the 0.8B model 4 query heads share a key/value head, in the 27B 6 do. Testing only the small
# model could miss a mistake in the sharing.

TOKENS = 24


@pytest.fixture(scope="module")
def hf_config_27b():
    config = Qwen3_5TextConfig(**QWEN_27B["text_config"])
    config._attn_implementation = "eager"
    return config


def random_module(create) -> torch.nn.Module:
    with torch.device("meta"):  # skips Hugging Face's own slow initialization
        module = create()
    module = module.to_empty(device="cpu").to(torch.bfloat16)
    generator = torch.Generator().manual_seed(0)
    for parameter in module.parameters():
        parameter.data.normal_(std=0.02, generator=generator)
    return module.requires_grad_(False)


def random_input(hidden_size: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    return torch.randn(TOKENS, hidden_size, dtype=torch.bfloat16, generator=generator)


def test_mlp_at_27b_size(hf_config_27b):
    config = parse_config(QWEN_27B)
    reference = random_module(lambda: hf.Qwen3_5MLP(hf_config_27b, config.intermediate_size))
    x = random_input(config.hidden_size)
    check("MLP, 27B size", [(MLP(reference.get_parameter)(x), reference(x))], MLP_LIMIT)


def test_attention_at_27b_size(hf_config_27b):
    config = parse_config(QWEN_27B)
    reference = random_module(lambda: hf.Qwen3_5Attention(hf_config_27b, layer_idx=3))
    x = random_input(config.hidden_size)
    positions = torch.arange(TOKENS)
    hf_rope = hf.Qwen3_5TextRotaryEmbedding(hf_config_27b)(x[None], positions.view(1, 1, -1))
    mask = torch.full((TOKENS, TOKENS), float("-inf"), dtype=x.dtype).triu(1)
    expected, _ = reference(x[None], hf_rope, mask[None, None])

    attention = GatedAttention(config, reference.get_parameter)
    cos, sin = rope_tables(config, positions, x.dtype)
    cache = KVCache(config, TOKENS, x.dtype, "cpu")
    ours = attend(attention, x, cos, sin, cache, prompt=TOKENS // 2)
    check("Attention, 27B size", [(ours, expected[0])], ATTENTION_LIMIT)


def test_a_full_cache_is_an_error():
    config = parse_config(QWEN_27B)
    cache = KVCache(config, max_context=2, dtype=torch.bfloat16, device="cpu")
    new = torch.zeros(config.num_kv_heads, 3, config.head_dim)
    with pytest.raises(ValueError, match="do not fit"):
        cache.append(new, new)


# --- Every norm, MLP and attention layer of the real 0.8B model, on inputs from real text. ---


@pytest.fixture(scope="module")
def checkpoint(models_dir):
    folder = models_dir / "Qwen3.5-0.8B"
    return Checkpoint(folder, load_config(folder))


@pytest.fixture(scope="module", params=["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def recorded(request, models_dir):
    """Run Hugging Face's model once and keep what goes in and out of each part of a layer."""
    folder = models_dir / "Qwen3.5-0.8B"
    model = hf.Qwen3_5ForCausalLM.from_pretrained(
        folder, dtype=torch.bfloat16, attn_implementation="eager"
    ).to(request.param)
    records: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def record(name: str):
        def hook(module, args, kwargs, output):
            x = args[0] if args else kwargs["hidden_states"]
            y = output[0] if isinstance(output, tuple) else output
            records[name] = (x[0], y[0])  # [0] removes the batch dimension

        return hook

    for name, module in model.model.named_modules():
        if name.endswith(("layernorm", ".mlp", ".self_attn")):
            module.register_forward_hook(record(name), with_kwargs=True)
    tokens = torch.tensor([ChatTokenizer(folder).encode(SAMPLE_TEXT)], device=request.param)
    with torch.no_grad():
        model(tokens, use_cache=False)
    return records


def compare_all(what, ending, expected_count, limit, recorded, checkpoint, run) -> None:
    """Run our version of every recorded part whose name has this ending, and compare."""
    pairs = []
    for name, (x, reference) in recorded.items():
        if name.endswith(ending):

            def weights(short_name: str, name=name, device=x.device) -> torch.Tensor:
                return checkpoint.tensor(f"{name}.{short_name}", device)

            pairs.append((run(weights, x), reference))
    assert len(pairs) == expected_count
    check(f"{what}, 0.8B on {pairs[0][0].device.type}", pairs, limit)


@pytest.mark.model
def test_norms(recorded, checkpoint):
    config = checkpoint.config

    def run(weights, x):
        return RMSNorm(weights("weight"), config.rms_norm_eps)(x)

    count = 2 * config.num_layers
    compare_all("Norm", "layernorm", count, NORM_LIMIT, recorded, checkpoint, run)


@pytest.mark.model
def test_mlps(recorded, checkpoint):
    def run(weights, x):
        return MLP(weights)(x)

    count = checkpoint.config.num_layers
    compare_all("MLP", "mlp", count, MLP_LIMIT, recorded, checkpoint, run)


@pytest.mark.model
@pytest.mark.parametrize("cached", [False, True], ids=["whole text", "token by token"])
def test_attention(recorded, checkpoint, cached):
    config = checkpoint.config

    def run(weights, x):
        tokens = x.shape[0]
        cos, sin = rope_tables(config, torch.arange(tokens, device=x.device), x.dtype)
        cache = KVCache(config, tokens, x.dtype, x.device)
        prompt = tokens // 2 if cached else tokens
        return attend(GatedAttention(config, weights), x, cos, sin, cache, prompt)

    what = "Attention token by token" if cached else "Attention whole text"
    count = config.layer_types.count(FULL_ATTENTION)
    compare_all(what, "self_attn", count, ATTENTION_LIMIT, recorded, checkpoint, run)
