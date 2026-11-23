"""A fake "pipeline" for the python_target example: no API call, so it runs without a key.

A real project would point the suite at its own function, e.g. "app.roast:roast_for_eval",
and return the model's usage so prompt-ci can log tokens and cost.
"""


def shout(input: str, vars: dict) -> dict:
    suffix = vars.get("suffix", "")
    return {
        "output": input.upper() + suffix,
        "usage": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": "fake-uppercase"},
    }
