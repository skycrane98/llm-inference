"""Our layers with every sum added in another order. Used to choose the error limits."""

import numpy as np
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


class OtherOrder(TorchFunctionMode):
    """Runs our layers with every sum added in another order, as a CUDA kernel would.

    The precision stays the same: sums in FP32, and the result rounded to BF16 once. Matrix
    products, convolutions and the sums inside DeltaNet are shuffled and split into 8 parts. The
    means inside the norms are added one number after the other, which is the least exact order.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear:
            return self._product(args[0], args[1].T)
        if func is torch.Tensor.__matmul__:
            return self._product(*args)
        if func is F.conv1d:
            return self._convolution(*args)
        if func is torch.Tensor.sum and "dim" in kwargs:
            return self._sum(args[0], **kwargs)
        if func is torch.Tensor.mean:
            return self._mean(args[0])
        return func(*args, **kwargs)

    def __init__(self) -> None:
        super().__init__()
        self._known_orders: dict[tuple[int, torch.device], torch.Tensor] = {}

    def _order(self, count: int, device: torch.device) -> torch.Tensor:
        key = (count, device)
        if key not in self._known_orders:
            order = torch.randperm(count, generator=torch.Generator().manual_seed(0))
            self._known_orders[key] = order.to(device)
        return self._known_orders[key]

    def _product(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        parts = self._order(a.shape[-1], a.device).tensor_split(8)
        return sum(a[..., p].float() @ b[..., p, :].float() for p in parts).to(a.dtype)

    def _sum(self, x: torch.Tensor, dim: int, keepdim: bool = False) -> torch.Tensor:
        dim = dim % x.dim()
        shuffled = x.index_select(dim, self._order(x.shape[dim], x.device))
        return shuffled.unflatten(dim, (8, -1)).sum(dim + 1).sum(dim, keepdim=keepdim)

    def _mean(self, x: torch.Tensor) -> torch.Tensor:
        # NumPy's accumulate really adds one after the other, in FP32. PyTorch's sum does not.
        running_total = np.add.accumulate(x.cpu().numpy(), axis=-1)
        return torch.from_numpy(running_total[..., -1:]).to(x.device) / x.shape[-1]

    def _convolution(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        width = weight.shape[-1]
        windows = x.float().unfold(-1, width, 1) * weight[:, 0, None].float()
        return sum(windows[..., i] for i in reversed(range(width))).to(x.dtype)
