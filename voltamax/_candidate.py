import json
import os
import resource
import sys


_SCALARS = (type(None), bool, int, float, str)


def encode(value):
    kind = type(value)
    if kind in _SCALARS:
        return value
    if kind is list:
        return [encode(item) for item in value]
    if kind is tuple:
        return {"tuple": [encode(item) for item in value]}
    if kind is set or kind is frozenset:
        return {"set": [encode(item) for item in value]}
    if kind is dict:
        return {"dict": [[encode(key), encode(item)] for key, item in value.items()]}
    raise TypeError("unsupported value type")


def decode(value):
    if type(value) in _SCALARS:
        return value
    if type(value) is list:
        return [decode(item) for item in value]
    if type(value) is dict and len(value) == 1:
        kind, items = next(iter(value.items()))
        if type(items) is list:
            if kind == "tuple":
                return tuple(decode(item) for item in items)
            if kind == "set":
                return set(decode(item) for item in items)
            if kind == "dict":
                return {decode(key): decode(item) for key, item in items}
    raise ValueError("invalid encoded value")


def _limits():
    for name, value in (
        (resource.RLIMIT_AS, 256 << 20),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_CPU, 3),
        (resource.RLIMIT_FSIZE, 1 << 20),
        (resource.RLIMIT_NOFILE, 32),
        (resource.RLIMIT_NPROC, 1),
        (resource.RLIMIT_STACK, 8 << 20),
    ):
        resource.setrlimit(name, (value, value))


def _run():
    _limits()
    request = json.load(sys.stdin)
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.close(0)
    os.dup2(2, 1)
    channel.write("READY\n")
    channel.flush()
    dumps = json.dumps
    pack = encode
    namespace = {"__name__": "__candidate__"}
    try:
        exec(compile(request["source"], "<candidate>", "exec"), namespace)
        function = namespace[request["entry"]]
        for args in request["inputs"]:
            value = pack(function(*decode(args)))
            channel.write(dumps(value, allow_nan=False, separators=(",", ":")) + "\n")
        channel.write("DONE\n")
        channel.flush()
    except BaseException:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(_run())
