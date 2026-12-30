import json
import re
import textwrap

from voltamax._candidate import decode
from voltamax._sandbox import GradingInfrastructureError, execute


_PYTHON_FENCE = re.compile(r"^[ \t]*```[ \t]*(?:python(?:3)?|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*\r?$",
                           re.MULTILINE | re.DOTALL | re.IGNORECASE)


def _unique_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON argument keys")
    return value


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _shape_equal(actual, expected):
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return type(actual) in (int, float) and actual == expected
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_shape_equal(actual[key], item) for key, item in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(_shape_equal(a, b) for a, b in zip(actual, expected))
    return actual == expected


def _tools(tool_calls, grader):
    expected = list(grader["calls"])
    if not isinstance(tool_calls, list) or len(tool_calls) != len(expected):
        return False, "incorrect number of tool calls"
    for call in tool_calls:
        try:
            function = call["function"]
            name, raw = function["name"], function["arguments"]
            if call.get("type", "function") != "function" or not isinstance(raw, str) or len(raw) > 16_384:
                return False, "invalid tool call"
            args = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        except (KeyError, TypeError, AttributeError, ValueError, RecursionError):
            return False, "invalid tool call"
        for index, item in enumerate(expected):
            if name == item["name"] and _shape_equal(args, item["arguments"]):
                expected.pop(index)
                break
        else:
            return False, "unexpected tool name or arguments"
    return True, "correct"


def _source(content, entry):
    fences = _PYTHON_FENCE.findall(content)
    if fences:
        definition = re.compile(rf"^[ \t]*def\s+{re.escape(entry)}\s*\(", re.MULTILINE)
        content = next((block for block in reversed(fences) if definition.search(block)), fences[-1])
    return textwrap.dedent(content.strip("\r\n"))


def _code(content, grader):
    if not isinstance(content, str) or not content.strip():
        return False, "missing Python solution"
    if len(content) > 131_072:
        return False, "source limit exceeded"
    entry = grader["entry"]
    source = _source(content, entry)
    for group in ("base", "plus"):
        inputs, expected = grader[group]["inputs"], grader[group]["expected"]
        if not inputs or len(inputs) != len(expected):
            raise GradingInfrastructureError(f"missing or inconsistent {group} code cases")
        outputs, failure = execute(source, entry, inputs)
        if failure:
            return False, f"{group}: {failure}"
        for index, (actual, packed) in enumerate(zip(outputs, expected), 1):
            if actual != decode(packed):
                return False, f"{group}: wrong result at case {index}"
    return True, "passed base and plus cases"


def grade(item, content, tool_calls) -> tuple[bool, str]:
    grader = item["grader"]
    kind = grader["kind"]
    if kind == "tools":
        return _tools(tool_calls, grader)
    if tool_calls:
        return False, "unexpected tool calls"
    if kind == "python":
        return _code(content, grader)
    raise GradingInfrastructureError(f"unknown grader: {kind!r}")
