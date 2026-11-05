"""Sampling helpers for the student model."""

from __future__ import annotations

import torch
from torch import Tensor


@torch.no_grad()
def generate(model, prompt: Tensor, max_new_tokens: int = 80, temperature: float = 0.8,
             top_k: int = 40, top_p: float = 0.95, stop_token: int | None = None) -> Tensor:
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    result = prompt
    cache = None
    for _ in range(max_new_tokens):
        context = result[:, -model.config.block_size:] if cache is None else result[:, -1:]
        logits, _, cache = model(context, cache=cache)
        scores = logits[:, -1, :] / temperature
        if top_k > 0:
            cutoff = torch.topk(scores, min(top_k, scores.size(-1))).values[:, -1, None]
            scores = scores.masked_fill(scores < cutoff, float("-inf"))
        if 0 < top_p < 1:
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)
            cumulative = torch.softmax(sorted_scores, dim=-1).cumsum(-1)
            remove = cumulative - torch.softmax(sorted_scores, dim=-1) >= top_p
            sorted_scores[remove] = float("-inf")
            scores = torch.full_like(scores, float("-inf")).scatter(1, sorted_indices, sorted_scores)
        next_token = torch.multinomial(torch.softmax(scores, dim=-1), num_samples=1)
        result = torch.cat((result, next_token), dim=1)
        if stop_token is not None and bool(torch.all(next_token == stop_token)):
            break
    return result

