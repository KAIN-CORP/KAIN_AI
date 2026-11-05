"""Mix human text and synthetic lessons under the configured cap."""

def mix_data(real: list[str], synthetic: list[str], max_synthetic_fraction: float = 0.5) -> list[str]:
    if not 0 <= max_synthetic_fraction <= 0.5:
        raise ValueError("max_synthetic_fraction must be between 0 and 0.5")
    if not real and synthetic:
        return []  # Never train on a synthetic-only corpus.
    if not synthetic:
        return list(real)
    real_tokens = sum(len(sample.split()) for sample in real)
    synthetic_budget = int(real_tokens * max_synthetic_fraction / max(1e-9, 1 - max_synthetic_fraction))
    accepted: list[str] = []
    used = 0
    for sample in synthetic:
        cost = len(sample.split())
        if cost and used + cost <= synthetic_budget:
            accepted.append(sample)
            used += cost
    return list(real) + accepted

