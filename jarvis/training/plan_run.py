"""Simple compute plan estimate; costs are user-supplied, never live prices."""

import argparse


def estimate(tokens: int, tokens_per_second: float, hourly_cost: float = 0.0) -> dict[str, float]:
    if tokens < 0 or tokens_per_second <= 0 or hourly_cost < 0:
        raise ValueError("Tokens and cost must be non-negative; speed must be positive.")
    hours = tokens / tokens_per_second / 3600
    return {"tokens": float(tokens), "hours": hours, "estimated_cost": hours * hourly_cost}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--tokens-per-second", type=float, default=1000)
    parser.add_argument("--hourly-cost", type=float, default=0)
    args = parser.parse_args()
    result = estimate(args.tokens, args.tokens_per_second, args.hourly_cost)
    print(f"Estimated time: {result['hours']:.2f} hours; estimated cost: ${result['estimated_cost']:.2f}.")
