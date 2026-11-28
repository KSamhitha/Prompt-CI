"""USD prices per 1M tokens, and cost estimates. Always price from the model that answered."""

# (input, output) USD per 1M tokens, Claude API first-party rates (checked 2026-11-23).
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-fable-5-1": (10.00, 50.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-4-7": (5.00, 25.00),
    "claude-opus-4-6": (5.00, 25.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.00, 5.00),
    # TypeSafe Jev via OpenRouter (openrouter.ai/typesafe/jev-1.14, checked 2026-11-27). Output is free.
    # Only a fallback: a Jev verdict is priced from the response's usage.cost when it has one.
    "typesafe/jev-1.14": (0.042, 0.00),
}

# Claude Haiku 5.5 is priced higher for prompts over 100K input tokens.
LONG_PROMPT_PRICING: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50)),
}


def _price(model: str) -> tuple[float, float] | None:
    if model in PRICING:
        return PRICING[model]
    # A dated or suffixed id (e.g. "claude-haiku-5-5-20261001") prices like its base model.
    for base in sorted(PRICING, key=len, reverse=True):
        if model.startswith(base + "-"):
            return PRICING[base]
    return None


def estimate_cost(model: str | None, input_tokens: int, output_tokens: int) -> float | None:
    """Cost in USD, or None when the model isn't in the price table."""
    if not model:
        return None
    price = _price(model)
    if price is None:
        return None
    long = LONG_PROMPT_PRICING.get(model)
    if long and input_tokens > long[0]:
        price = long[1]
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def budget_cost(model: str | None, input_tokens: int, output_tokens: int) -> float:
    """Cost charged against --max-cost. An unpriced model is charged at the highest known prices,
    so the guard still holds (over-counting is safer than not counting)."""
    cost = estimate_cost(model, input_tokens, output_tokens)
    if cost is not None:
        return cost
    max_in = max(p[0] for p in PRICING.values())
    max_out = max(p[1] for p in PRICING.values())
    return (input_tokens * max_in + output_tokens * max_out) / 1_000_000
