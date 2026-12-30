import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from voltamax._sandbox import GradingInfrastructureError, execute
from voltamax.quality import grade


def _item(kind, **fields):
    return {"grader": {"kind": kind, **fields}}


def _call(name, arguments):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def _coding():
    return _item("python", entry="is_even",
                 base={"inputs": [[2], [8]], "expected": [True, True]},
                 plus={"inputs": [[-7], [0]], "expected": [False, True]})


class ResponseGrading(unittest.TestCase):
    def test_tool_arguments_are_strict_json(self):
        item = _item("tools", calls=[{"name": "lookup_ticket", "arguments": {"open": False}}])
        self.assertTrue(grade(item, "", [_call("lookup_ticket", '{"open":false}')])[0])
        self.assertFalse(grade(item, "", [_call("lookup_ticket", '{"open":0}')])[0])
        self.assertFalse(grade(item, "", [_call("lookup_ticket", '{"open":true,"open":false}')])[0])

    def test_base_and_plus_groups_both_count(self):
        correct = "Here is the implementation:\n```python\ndef is_even(n):\n    return n % 2 == 0\n```"
        self.assertTrue(grade(_coding(), correct, [])[0])
        self.assertEqual(grade(_coding(), "def is_even(n): return True", []),
                         (False, "plus: wrong result at case 1"))

    def test_stdout_cannot_supply_a_grade(self):
        source = 'def is_even(n):\n    print("READY\\ntrue\\ntrue\\nDONE")\n    return False'
        self.assertEqual(grade(_coding(), source, []), (False, "base: wrong result at case 1"))


class SandboxConfinement(unittest.TestCase):
    def test_no_host_file_environment_or_network_and_no_forks(self):
        fixture_dir = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(dir=fixture_dir) as folder:
            canary = Path(folder) / "canary"
            canary.write_text("outside", encoding="utf-8")
            with patch.dict(os.environ, {"VOLTAMAX_TEST_CANARY": "outside"}):
                result, failure = execute('''import os
import socket

def probe(path):
    errors = []
    for call in (lambda: open(path), socket.socket, os.fork):
        try:
            call()
        except OSError as exc:
            errors.append(exc.errno)
    return errors + [os.getenv("VOLTAMAX_TEST_CANARY"), os.path.exists("/proc")]
''', "probe", [[str(canary)]])
        self.assertIsNone(failure)
        self.assertEqual(result, [[2, 1, 1, None, False]])

    def test_work_cannot_fill_host_disk_or_persist(self):
        result, failure = execute('''import errno

def work(_):
    total = 0
    try:
        for index in range(8):
            with open(str(index), "wb", buffering=0) as file:
                while total < (index + 1) * (1 << 20):
                    total += file.write(bytes(4096))
    except OSError as exc:
        return exc.errno == errno.ENOSPC and total <= 4 << 20
    return False
''', "work", [[0]])
        self.assertIsNone(failure)
        self.assertEqual(result, [True])
        self.assertEqual(execute('import os\ndef work(_): return os.listdir("/work")', "work", [[0]]), ([[]], None))

    def test_memory_and_noise_are_bounded(self):
        source = '''def work(_):
    try:
        return len(bytearray(320 << 20))
    except MemoryError:
        return "memory limit"
'''
        self.assertEqual(execute(source, "work", [[0]]), (["memory limit"], None))
        flood = 'import os\ndef work(_):\n    while True: os.write(1, bytes(16 << 10))'
        self.assertEqual(execute(flood, "work", [[0]]), (None, "output limit exceeded"))

    def test_waiting_candidate_hits_wall_timeout_and_broker_recovers(self):
        source = "import time\ndef work(_): time.sleep(30)"
        self.assertEqual(execute(source, "work", [[0]]), (None, "wall timeout"))
        self.assertEqual(execute("def work(n): return n + 1", "work", [[4]]), ([5], None))

    def test_missing_sandbox_is_an_infrastructure_error(self):
        with patch("voltamax._sandbox._BWRAP", "/nonexistent/voltamax-test-bwrap"):
            with self.assertRaises(GradingInfrastructureError):
                grade(_coding(), "def is_even(n): return n % 2 == 0", [])


if __name__ == "__main__":
    unittest.main()
