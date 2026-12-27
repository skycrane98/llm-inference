"""The DeltaNet table for a whole chunk of tokens at once, instead of one after the other.

`update_and_read` in deltanet.py does this for every token t (the tables, keys and values are those
of one head, and a table row belongs to a number of the key):

    S(t) = decay(t) * S(t-1) + key(t) * correction(t)
    correction(t) = beta(t) * (value(t) - decay(t) * key(t) @ S(t-1))
    found(t) = query(t) @ S(t)

Written out, the table is the old one, faded, plus all corrections of the chunk so far:

    S(t) = D(t) * S(0) + sum over i <= t of D(t) / D(i) * key(i) * correction(i)

D(t) is the product of all decays from the first token of the chunk to t. Putting this into the
other two lines leaves only S(0), the table before the chunk:

    correction(t) = beta(t) * (value(t) - D(t) * key(t) @ S(0) - sum over i < t of A(t, i) * correction(i))
    found(t) = D(t) * query(t) @ S(0) + sum over i <= t of R(t, i) * correction(i)

    A(t, i) = D(t) / D(i) * key(t) @ key(i)
    R(t, i) = D(t) / D(i) * query(t) @ key(i)

A and R do not depend on the table, so they can be calculated for all chunks at the same time. The
first line still needs the corrections before it. But it is a system of linear equations with a
triangular matrix, and its solution W does not depend on the table either:

    (1 + beta * A) @ correction = beta * remainder    ->    correction = W @ remainder

So a chunk needs only matrix products, and only the table must wait for the chunk before it.
"""  # noqa: E501

import torch


def chunk_matrices(
    query: torch.Tensor, key: torch.Tensor, beta: torch.Tensor, decay_log: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """W and R, both [heads, tokens, tokens], and D, [heads, tokens], for one chunk.

    `query` and `key` are [heads, tokens, key_dim], `beta` and `decay_log` are [heads, tokens].
    """
    tokens = key.shape[1]
    # D(t) / D(i) is the product of the decays after i, up to t. Adding up only their logarithms is
    # exact. The difference of two sums from the start of the chunk is not: after some tokens that
    # forget very fast, both sums are large, and the last digits of the slow decays are lost.
    after = decay_log[:, :, None].expand(-1, -1, tokens).tril(-1)
    faded = after.cumsum(dim=1).exp().tril()
    a = (faded * (key @ key.mT)).tril(-1)
    r = (faded * (query @ key.mT)).tril()

    w = torch.zeros_like(a)
    for t in range(tokens):  # each row needs the rows before it
        row = -(a[:, t : t + 1, :t] @ w[:, :t])[:, 0]
        row[:, t] = 1
        w[:, t] = row * beta[:, t, None]
    return w, r, decay_log.cumsum(dim=1).exp()


def update_and_read_chunks(
    memory: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    beta: torch.Tensor,
    decay_log: torch.Tensor,
    chunk: int = 64,
) -> torch.Tensor:
    """Process many tokens: change `memory` in place and return what each token finds in it.

    The same as `update_and_read` for one token after the other. `memory` is [heads, key_dim,
    value_dim]. All others are [heads, tokens, ...], and `decay_log` is the logarithm of the decay.
    """
    found = []
    # The last chunk may be shorter.
    parts = (x.split(chunk, dim=1) for x in (query, key, value, beta, decay_log))
    for q, k, v, b, d in zip(*parts, strict=True):
        w, r, faded = chunk_matrices(q, k, b, d)
        remainder = v - faded[:, :, None] * (k @ memory)
        correction = w @ remainder
        found.append(faded[:, :, None] * (q @ memory) + r @ correction)
        after = d.roll(-1, dims=1)  # the decays after each token, up to the end
        after[:, -1] = 0
        to_the_end = after.flip(1).cumsum(dim=1).flip(1).exp()
        memory *= faded[:, -1, None, None]
        memory += (k * to_the_end[:, :, None]).mT @ correction
    return torch.cat(found, dim=1)
