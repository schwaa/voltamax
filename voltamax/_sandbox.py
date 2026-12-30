import ctypes
import errno
import functools
import json
import os
from pathlib import Path
import selectors
import signal
import subprocess
import time

from voltamax._candidate import decode


class GradingInfrastructureError(RuntimeError):
    pass


_BWRAP = "/usr/bin/bwrap"
_PYTHON = "/usr/bin/python3.12"
_STDLIB = Path("/usr/lib/python3.12")
_RUNNER = Path(__file__).with_name("_candidate.py").resolve()
_WALL_SECONDS = 4
_RESULT_BYTES = 2 << 20
_LOG_BYTES = 64 << 10
_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_EPERM = 0x00050000 | errno.EPERM
_DENIED = (
    "clone", "clone3", "fork", "vfork", "unshare", "setns", "socket", "socketpair",
    "ptrace", "process_vm_readv", "process_vm_writev", "pidfd_getfd", "open_by_handle_at",
    "bpf", "perf_event_open", "userfaultfd", "io_uring_setup", "io_uring_enter",
    "io_uring_register", "keyctl", "add_key", "request_key", "memfd_create", "flock",
    "inotify_init", "inotify_init1", "inotify_add_watch", "fanotify_init", "fanotify_mark",
)


@functools.lru_cache(maxsize=1)
def _mounts():
    targets = [_PYTHON, *(str(p) for p in sorted((_STDLIB / "lib-dynload").glob("*.so")))]
    try:
        result = subprocess.check_output(
            ["/usr/bin/ldd", *targets], stderr=subprocess.STDOUT, text=True,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}, timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise GradingInfrastructureError(f"cannot resolve sandbox Python runtime: {exc}") from exc
    libraries = set()
    for line in result.splitlines():
        if "=> not found" in line:
            raise GradingInfrastructureError(f"missing sandbox runtime dependency: {line.strip()}")
        parts = line.split("=>", 1)[-1].split()
        if len(parts) >= 2 and parts[0].startswith("/") and parts[-1].startswith("(0x"):
            libraries.add(parts[0])
    if not libraries:
        raise GradingInfrastructureError("no shared libraries found for sandbox Python runtime")
    paths = [_PYTHON, str(_STDLIB), *sorted(libraries)]
    return (*[arg for path in paths for arg in ("--ro-bind", path, path)],
            "--ro-bind", str(_RUNNER), "/runner.py")


def _memfd(name):
    return os.fdopen(os.memfd_create(name, os.MFD_CLOEXEC), "w+b", buffering=0)


def _seccomp(output_fd):
    library = ctypes.CDLL("libseccomp.so.2")
    library.seccomp_init.argtypes = (ctypes.c_uint32,)
    library.seccomp_init.restype = ctypes.c_void_p
    library.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    library.seccomp_rule_add.argtypes = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint)
    library.seccomp_export_bpf.argtypes = (ctypes.c_void_p, ctypes.c_int)
    library.seccomp_release.argtypes = (ctypes.c_void_p,)
    library.seccomp_release.restype = None
    context = library.seccomp_init(_SCMP_ACT_ALLOW)
    if not context:
        raise GradingInfrastructureError("could not initialize sandbox seccomp filter")
    try:
        for name in _DENIED:
            syscall = library.seccomp_syscall_resolve_name(name.encode())
            if syscall < 0 or library.seccomp_rule_add(context, _SCMP_ACT_EPERM, syscall, 0):
                raise GradingInfrastructureError(f"could not prohibit sandbox syscall {name}")
        if library.seccomp_export_bpf(context, output_fd):
            raise GradingInfrastructureError("could not export sandbox seccomp filter")
    finally:
        library.seccomp_release(context)


def _capture(process, deadline):
    output, diagnostics = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ, (output, _RESULT_BYTES))
        selector.register(process.stderr, selectors.EVENT_READ, (diagnostics, _LOG_BYTES))
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return output, diagnostics, "wall timeout"
            for key, _ in selector.select(remaining):
                data = os.read(key.fd, 16 << 10)
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                target, maximum = key.data
                if len(target) + len(data) > maximum:
                    return output, diagnostics, "output limit exceeded"
                target.extend(data)
    try:
        process.wait(max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return output, diagnostics, "wall timeout"
    return output, diagnostics, None


def _stop(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _command(filter_fd, runtime_files):
    runtime_mounts = [arg for path in runtime_files
                      for arg in ("--ro-bind", str(path), f"/runtime/{path.name}")]
    return [
        _BWRAP, "--unshare-user", "--unshare-pid", "--unshare-net", "--unshare-ipc",
        "--unshare-uts", "--unshare-cgroup", "--disable-userns", "--assert-userns-disabled",
        "--cap-drop", "ALL", "--die-with-parent", "--new-session", "--clearenv",
        "--hostname", "voltamax", "--setenv", "TMPDIR", "/work", "--setenv", "TZ", "UTC",
        *_mounts(), *runtime_mounts, "--perms", "0700", "--size", str(4 << 20), "--tmpfs", "/work",
        "--chdir", "/work", "--remount-ro", "/", "--seccomp", str(filter_fd), "--",
        _PYTHON, "-I", "-B", "-S", "-u", "/runner.py",
    ]


def execute(source, entry, inputs, *, runtime_files=()):
    try:
        with _memfd("voltamax-input") as payload, _memfd("voltamax-seccomp") as rules:
            payload.write(json.dumps({"source": source, "entry": entry, "inputs": inputs},
                                     allow_nan=False, separators=(",", ":")).encode())
            payload.seek(0)
            _seccomp(rules.fileno())
            rules.seek(0)
            command = _command(rules.fileno(), runtime_files)
            deadline = time.monotonic() + _WALL_SECONDS
            with subprocess.Popen(command, stdin=payload, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, start_new_session=True,
                                  pass_fds=(rules.fileno(),), env={}) as process:
                try:
                    output, diagnostics, failure = _capture(process, deadline)
                finally:
                    if process.returncode is None:
                        _stop(process)
    except OSError as exc:
        raise GradingInfrastructureError(f"cannot run Bubblewrap sandbox: {exc}") from exc
    if not output.startswith(b"READY\n"):
        detail = diagnostics.decode("utf-8", errors="replace").strip()
        raise GradingInfrastructureError(f"Bubblewrap worker did not start: {detail or failure or process.returncode}")
    if failure:
        return None, failure
    if process.returncode:
        return None, "candidate execution failed"
    lines = output.splitlines()
    if len(lines) != len(inputs) + 2 or lines[-1] != b"DONE":
        return None, "candidate did not return every result"
    try:
        return [decode(json.loads(line)) for line in lines[1:-1]], None
    except (ValueError, TypeError, RecursionError, OverflowError):
        return None, "invalid candidate result"
