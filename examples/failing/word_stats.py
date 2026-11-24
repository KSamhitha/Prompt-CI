"""Target for the failing example: returns a dict, so checks can select fields like "words"."""


def analyse(input: str, vars: dict) -> dict:
    return {
        "output": {"text": input, "words": len(input.split()), "tags": input.lower().split()[:2]},
        "usage": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": "fake-word-stats"},
    }
