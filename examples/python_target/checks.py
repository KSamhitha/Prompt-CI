"""Custom checks for the python_target example.

A custom check is called as fn(output, test, context) and returns a bool, a (bool, detail) tuple
or a dict {"passed": bool, "detail": str}. context has the test's "input", "vars", "test_id" and
"suite_dir", so a check can compare the output against the test's own evidence.
"""


def ends_with_suffix(output, test, context):
    suffix = context["vars"].get("suffix", "")
    if output.endswith(suffix):
        return True, f"ends with {suffix!r}" if suffix else "no suffix expected"
    return False, f"expected the output to end with {suffix!r}; it ends with {output[-10:]!r}"
