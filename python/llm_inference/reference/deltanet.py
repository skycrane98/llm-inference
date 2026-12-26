"""Gated DeltaNet, the model's linear attention, in plain PyTorch.

Ordinary attention keeps the keys and values of every token. This layer keeps one table of fixed
size per head instead, and updates it with each token. It follows the order of operations in
Hugging Face's modeling_qwen3_5.py, and processes the tokens one after the other. Hugging Face
does that only when generating, and handles a prompt in blocks of 64 tokens. Both are the same
formula.
"""

import torch
import torch.nn.functional as F

from llm_inference.model.config import ModelConfig
from llm_inference.reference.layers import Linear, Weights

# Not in config.json: Hugging Face's code has this number written into it too.
_L2_NORM_EPS = 1e-6


class DeltaNetState:
    """Everything one layer remembers of the earlier tokens. Its size never grows."""

    def __init__(self, config: ModelConfig, dtype: torch.dtype, device: str | torch.device) -> None:
        c = config
        # One table per value head, [heads, key_dim, value_dim]. Always FP32: every token changes
        # it a little, and BF16 would round each time. The output would then be wrong by up to 1.2%.
        self.memory = torch.zeros(
            (c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim),
            dtype=torch.float32,
            device=device,
        )
        # The convolution looks at the current token and a few before it. These are the ones before.
        channels = (
            2 * c.linear_num_key_heads * c.linear_key_head_dim
            + c.linear_num_value_heads * c.linear_value_head_dim
        )
        self.conv_inputs = torch.zeros(
            (c.linear_conv_width - 1, channels), dtype=dtype, device=device
        )

    def reset(self) -> None:
        self.memory.zero_()
        self.conv_inputs.zero_()


class GatedRMSNorm:
    """Scales each head's output to a root mean square of 1, then multiplies by weight and gate.

    Unlike the ordinary RMSNorm, this one multiplies by `weight` and not by (1 + weight).
    """

    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        self.weight = weight
        self.eps = eps

    def __call__(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        wide = x.float()
        wide = wide * torch.rsqrt(wide.pow(2).mean(-1, keepdim=True) + self.eps)
        # Hugging Face rounds here, before the gate, and once more at the end.
        scaled = self.weight * wide.to(x.dtype)
        return (scaled * F.silu(gate.float())).to(x.dtype)


def l2_normalize(x: torch.Tensor) -> torch.Tensor:
    """Scale vectors to length 1."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + _L2_NORM_EPS)


def update_and_read(
    memory: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay: torch.Tensor,
) -> torch.Tensor:
    """Process one token: change `memory` in place and return what `query` finds in it.

    `memory` is [heads, key_dim, value_dim]. `query` and `key` are [heads, key_dim], `value` is
    [heads, value_dim], `beta` and `decay` are [heads]. All are FP32.

    The order matters: forget, correct, and only then read. The token can find what it just wrote.
    """
    key = key[:, :, None]
    memory *= decay[:, None, None]
    # What the table already gives for this key. Only the difference to the new value is written.
    remembered = (memory * key).sum(dim=1)
    correction = (value - remembered) * beta[:, None]
    memory += key * correction[:, None, :]
    return (memory * query[:, :, None]).sum(dim=1)


class GatedDeltaNet:
    def __init__(self, config: ModelConfig, weights: Weights) -> None:
        self.config = config
        self.in_proj_qkv = Linear(weights("in_proj_qkv.weight"))
        self.in_proj_z = Linear(weights("in_proj_z.weight"))
        self.in_proj_a = Linear(weights("in_proj_a.weight"))
        self.in_proj_b = Linear(weights("in_proj_b.weight"))
        self.conv_weight = weights("conv1d.weight")  # [channels, 1, width]
        # Some published models store two of these in FP32 although the rest is BF16. Hugging Face
        # converts everything to BF16. Keeping FP32 here changes the output by up to 0.5%.
        dtype = self.in_proj_qkv.weight.dtype
        self.decay_speed = weights("A_log").to(dtype).float().exp()
        self.dt_bias = weights("dt_bias").to(dtype)
        self.norm = GatedRMSNorm(weights("norm.weight").to(dtype), config.rms_norm_eps)
        self.out_proj = Linear(weights("out_proj.weight"))

    def __call__(self, x: torch.Tensor, state: DeltaNetState) -> torch.Tensor:
        """Process new tokens, [tokens, hidden_size], and update the state."""
        c = self.config
        tokens = x.shape[0]

        mixed = self._convolve(self.in_proj_qkv(x), state)
        key_dim = c.linear_num_key_heads * c.linear_key_head_dim
        value_dim = c.linear_num_value_heads * c.linear_value_head_dim
        queries, keys, values = mixed.split([key_dim, key_dim, value_dim], dim=-1)
        queries = queries.view(tokens, c.linear_num_key_heads, c.linear_key_head_dim)
        keys = keys.view(tokens, c.linear_num_key_heads, c.linear_key_head_dim)
        values = values.view(tokens, c.linear_num_value_heads, c.linear_value_head_dim)

        beta = self.in_proj_b(x).sigmoid()  # how strongly to correct, 0 to 1
        # How much of the table to keep, 0 to 1. Both factors are positive, so exp() is below 1.
        decay = torch.exp(-self.decay_speed * F.softplus(self.in_proj_a(x).float() + self.dt_bias))

        # The table is FP32, so everything that touches it is too.
        queries = l2_normalize(queries.float()) / c.linear_key_head_dim**0.5
        keys = l2_normalize(keys.float())
        values, beta = values.float(), beta.float()

        # Several neighbouring value heads share one query/key head.
        sharing = c.linear_num_value_heads // c.linear_num_key_heads
        queries = queries.repeat_interleave(sharing, dim=1)
        keys = keys.repeat_interleave(sharing, dim=1)

        found = torch.empty_like(values)
        for i in range(tokens):
            found[i] = update_and_read(
                state.memory, queries[i], keys[i], values[i], beta[i], decay[i]
            )

        gate = self.in_proj_z(x).view_as(found)
        return self.out_proj(self.norm(found.to(x.dtype), gate).reshape(tokens, -1))

    def _convolve(self, x: torch.Tensor, state: DeltaNetState) -> torch.Tensor:
        """Mix each channel with the same channel of the few tokens before it.

        Without this, a token's query, key and value could depend only on the token itself.
        """
        inputs = torch.cat((state.conv_inputs, x))  # [earlier + tokens, channels]
        state.conv_inputs.copy_(inputs[x.shape[0] :])
        # groups = channels: every channel has its own weights and never sees the others.
        mixed = F.conv1d(inputs.T[None], self.conv_weight, groups=x.shape[1])
        return F.silu(mixed[0].T)
