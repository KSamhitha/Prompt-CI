"""{{var}} placeholder rendering for prompt templates."""

import re

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class TemplateError(ValueError):
    pass


def placeholders(template: str) -> list[str]:
    """Placeholder names in order of first appearance."""
    seen: dict[str, None] = {}
    for m in PLACEHOLDER.finditer(template):
        seen.setdefault(m.group(1), None)
    return list(seen)


def render(template: str, values: dict[str, object]) -> str:
    """Fill every {{name}}. Raises TemplateError naming each placeholder that has no value."""
    missing = [name for name in placeholders(template) if name not in values]
    if missing:
        names = ", ".join(f"{{{{{n}}}}}" for n in missing)
        raise TemplateError(f"no value for placeholder(s) {names}; add them to the test's vars or defaults.vars")
    return PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)
