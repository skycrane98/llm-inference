"""The ordinary transformer layers of the model, in plain PyTorch.

This is the version that every faster one is compared with. It follows the order of operations in
Hugging Face's modeling_qwen3_5.py, because a different order rounds differently.

The engine handles one request at a time, so tensors have no batch dimension: `x` is
[tokens, hidden_size].
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F

from llm_inference.model.config import ModelConfig
from llm_inference.quant.int4 import Int4Matrix

# Returns one of a layer's tensors by its short name, for example "q_proj.weight".
# Matrices can also be INT4.
Weights = Callable[[str], torch.Tensor | Int4Matrix]


class Linear:
    """Multiplies by a weight matrix. The model has no bias terms in its projections."""

    def __init__(self, weight: torch.Tensor | Int4Matrix) -> None:
        self.weight = weight  # [outputs, inputs]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(self.weight, Int4Matrix):
            return self.weight.multiply(x)
        return F.linear(x, self.weight)


class RMSNorm:
    """Scales vectors to a root mean square of 1, then multiplies by (1 + weight).

    The "1 +" is easy to miss: the stored weights are differences from 1. The norm inside Gated
    DeltaNet stores ordinary weights instead.
    """

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        self.scale = 1.0 + weight.float()
        self.eps = eps

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # Squares of BF16 numbers lose too much precision, so this works in FP32.
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
        return (wide * self.scale).to(x.dtype)


class MLP:
    """Widens each token's vector, lets one half switch the other on and off, and narrows it."""

    def __init__(self, weights: Weights) -> None:
        self.gate = Linear(weights("gate_proj.weight"))
        self.up = Linear(weights("up_proj.weight"))
        self.down = Linear(weights("down_proj.weight"))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def rope_tables(
    config: ModelConfig, positions: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cos and sin of the rotation angles, each [tokens, rope_dim].

    Images would use three different positions per token (time, height, width). In text they are
    equal, which makes this ordinary RoPE.
    """
    steps = torch.arange(0, config.rope_dim, 2, dtype=torch.float32, device=positions.device)
    frequencies = 1.0 / (config.rope_theta ** (steps / config.rope_dim))
    angles = positions[:, None].float() * frequencies  # [tokens, rope_dim / 2]
    angles = torch.cat((angles, angles), dim=-1)
    # Compute in FP32 first: position numbers above 256 are not exact in BF16.
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first rope_dim dimensions of each head. The rest pass through unchanged.

    `x` is [heads, tokens, head_dim]. Dimension i is paired with dimension i + rope_dim / 2.
    """
    rope_dim = cos.shape[-1]
    rotated, unchanged = x[..., :rope_dim], x[..., rope_dim:]
    first, second = rotated.chunk(2, dim=-1)
    rotated = rotated * cos + torch.cat((-second, first), dim=-1) * sin
    return torch.cat((rotated, unchanged), dim=-1)


class KVCache:
    """Keys and values of all earlier tokens, for one attention layer.

    The memory for the longest allowed context is reserved once. The CUDA engine does the same,
    because growing a buffer means allocating and copying for every token.
    """

    def __init__(
        self, config: ModelConfig, max_context: int, dtype: torch.dtype, device: str | torch.device
    ) -> None:
        shape = (config.num_kv_heads, max_context, config.head_dim)
        self._keys = torch.zeros(shape, dtype=dtype, device=device)
        self._values = torch.zeros(shape, dtype=dtype, device=device)
        self.length = 0

    def append(self, keys: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Store new tokens and return all keys and values so far. Shapes: [heads, tokens, dim]."""
        end = self.length + keys.shape[1]
        if end > self._keys.shape[1]:
            raise ValueError(f"{end} tokens do not fit in a cache for {self._keys.shape[1]}")
        self._keys[:, self.length : end] = keys
        self._values[:, self.length : end] = values
        self.length = end
        return self._keys[:, :end], self._values[:, :end]


class GatedAttention:
    """Attention with normalized queries and keys, and a gate on the output."""

    def __init__(self, config: ModelConfig, weights: Weights) -> None:
        self.config = config
        self.q_proj = Linear(weights("q_proj.weight"))
        self.k_proj = Linear(weights("k_proj.weight"))
        self.v_proj = Linear(weights("v_proj.weight"))
        self.o_proj = Linear(weights("o_proj.weight"))
        self.q_norm = RMSNorm(weights("q_norm.weight"), config.rms_norm_eps)
        self.k_norm = RMSNorm(weights("k_norm.weight"), config.rms_norm_eps)

    def __call__(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache: KVCache
    ) -> torch.Tensor:
        """Process new tokens. `cos` and `sin` are the RoPE tables for their positions."""
        c = self.config
        tokens = x.shape[0]

        # q_proj gives each head its query and its gate side by side, so split per head and not
        # down the middle of the whole vector.
        queries, gate = self.q_proj(x).view(tokens, c.num_heads, 2 * c.head_dim).chunk(2, dim=-1)
        keys = self.k_proj(x).view(tokens, c.num_kv_heads, c.head_dim)
        values = self.v_proj(x).view(tokens, c.num_kv_heads, c.head_dim)

        # From here on: [heads, tokens, head_dim]
        queries = apply_rope(self.q_norm(queries).transpose(0, 1), cos, sin)
        keys = apply_rope(self.k_norm(keys).transpose(0, 1), cos, sin)
        keys, values = cache.append(keys, values.transpose(0, 1))
        keys, values = keys.to(x.dtype), values.to(x.dtype)  # the cache can be less precise

        # Several query heads share one key/value head.
        sharing = c.num_heads // c.num_kv_heads
        keys = keys.repeat_interleave(sharing, dim=0)
        values = values.repeat_interleave(sharing, dim=0)

        scores = queries @ keys.transpose(1, 2) * c.head_dim**-0.5
        # A token must not see later ones. New token i is number (earlier + i) in the cache.
        earlier = cache.length - tokens
        is_later = torch.ones_like(scores[0], dtype=torch.bool).triu(earlier + 1)
        scores = scores.masked_fill(is_later, float("-inf"))
        attention = scores.softmax(dim=-1, dtype=torch.float32).to(x.dtype)

        mixed = (attention @ values).transpose(0, 1)  # [tokens, heads, head_dim]
        return self.o_proj((mixed * gate.sigmoid()).reshape(tokens, -1))
