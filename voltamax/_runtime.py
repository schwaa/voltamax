"""Checkout-local runtime paths, GPU lease, and pinned artifact verification."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import signal

ROOT = Path(__file__).resolve().parents[1]
RESERVE = 100 * 2**30
GPU_LOCK = ROOT / 'experiments' / 'gpu.lock'


@contextmanager
def _gpu_lease():
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(GPU_LOCK, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another VoltaMax runner holds the GPU lease at {GPU_LOCK}") from error
        yield
    finally:
        os.close(fd)


def _interrupt(signum, _frame):
    raise KeyboardInterrupt(f"received {signal.Signals(signum).name}")


def verify(path, shard):
    if path.stat().st_size != shard['bytes']:
        raise ValueError(f'{path.name}: expected {shard["bytes"]} bytes, found {path.stat().st_size}')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    if digest != shard['sha256']:
        raise ValueError(f'{path.name}: SHA-256 mismatch: {digest}')
    print(f'{path.name}: {shard["bytes"]} bytes, sha256 {digest}', flush=True)
