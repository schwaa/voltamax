"""Run the pinned single-GPU VoltaMax production profile."""
import argparse
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time

from ._request import exchange
from ._runtime import ROOT, _gpu_lease, _interrupt, verify
from .glimmer_download import model_spec
from .telemetry import _check_gpu

PORT = 8097
CONTEXTS = (262144, 131072)
SERVER = ROOT / 'build/llama-production/bin/llama-server'
TARGET = ROOT / 'models/derived/q6-q8-v1/Muse-Glimmer-1.5-30B-VM-Q6-Q8.gguf'
TARGET_SPEC = {
    'bytes': 24591589440,
    'sha256': '33057c4705093da150e10c8c678c5cb2903f3e21c49bf97b409a1645d957777a',
}
BWE = {
    'LLAMA_DFLASH2_FEAT_DEV': '1', 'LLAMA_DFLASH2_GREEDY': '1', 'LLAMA_SPEC_REJECTION': '0',
    'LLAMA_SPEC_COUPLED': '0', 'LLAMA_SPEC_PIPELINE': '0', 'LLAMA_BACKEND_TOPK': '1',
    'LLAMA_MMVQ_QPN': '68', 'LLAMA_MMVQ_QPN_FORCE': '64', 'LLAMA_QPN_DFLASH_FORCE': '64',
}


def _command(context, draft):
    return [str(SERVER), '--host', '127.0.0.1', '--port', str(PORT), '--alias', 'glimmer-mixed',
            '--model', str(TARGET), '--ctx-size', str(context), '--parallel', '1',
            '--device', 'CUDA0', '--gpu-layers', 'all', '--split-mode', 'none', '--fit', 'off',
            '--load-mode', 'mmap', '--flash-attn', 'auto', '--batch-size', '256', '--ubatch-size', '256',
            '--threads', '6', '--threads-batch', '6', '--cache-ram', '0', '--cache-prompt',
            '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--cache-type-k-draft', 'f16',
            '--cache-type-v-draft', 'f16', '--spec-type', 'draft-dflash2', '--spec-draft-model', str(draft),
            '--spec-draft-ngl', 'all', '--spec-draft-n-max', '15', '--no-context-shift', '--no-webui',
            '--no-warmup', '--jinja', '--metrics', '--slots', '--timeout', '1800', '--threads-http', '8',
            '--log-verbosity', '4']


def _request(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    with exchange(PORT, 'GET' if data is None else 'POST', path, time.monotonic() + 3, data) as response:
        return response.status, json.loads(response.read(1 << 20))


def _healthy():
    try:
        return _request('/health') == (200, {'status': 'ok'})
    except (OSError, http.client.HTTPException, ValueError):
        return False


def _notify(message):
    address = os.environ.get('NOTIFY_SOCKET')
    if address:
        address = '\0' + address[1:] if address.startswith('@') else address
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.sendto(message.encode(), address)


def _ready(server, context):
    deadline = time.monotonic() + 480
    while not _healthy():
        if server.poll() is not None:
            raise RuntimeError(f'native server exited during startup: {server.returncode}')
        if time.monotonic() >= deadline:
            raise TimeoutError('native server did not become healthy within 480 seconds')
        time.sleep(1)
    if server.poll() is not None:
        raise RuntimeError(f'native server exited before readiness: {server.returncode}')
    status, props = _request('/props')
    if (status != 200 or props.get('total_slots') != 1 or props.get('model_path') != str(TARGET)
            or props['default_generation_settings']['n_ctx'] != context):
        raise RuntimeError('native server does not expose the pinned target and single requested slot')
    status, response = _request('/apply-template', {
        'messages': [{'role': 'user', 'content': 'readiness'}], 'reasoning_effort': 'high',
    })
    if status != 400 or response.get('error', {}).get('message') != 'VoltaMax production requires reasoning_effort=low':
        raise RuntimeError('native VoltaMax admission policy is not active')
    _check_gpu(server.pid)


def _watch(server):
    failures = 0
    while True:
        try:
            code = server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if _healthy():
                if failures:
                    print('Native health recovered', flush=True)
                failures = 0
                _notify('WATCHDOG=1')
            else:
                failures += 1
                print(f'Native health probe failed ({failures}/3)', flush=True)
                if failures == 3:
                    raise RuntimeError('native HTTP health did not recover')
        else:
            raise RuntimeError(f'native server exited unexpectedly: {code}')


def _serve(context):
    with _gpu_lease():
        gpu = _check_gpu(None)
        if not os.access(SERVER, os.X_OK):
            raise RuntimeError(f'build the pinned native production server first: {SERVER}')
        _, draft, spec = model_spec('dflash2')
        verify(TARGET, TARGET_SPEC)
        verify(draft, spec)
        # Exclude caller-supplied llama.cpp switches and experimental environment variables.
        env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'CUDA_VISIBLE_DEVICES': gpu.uuid,
               'LD_LIBRARY_PATH': '/usr/local/cuda-12.9/lib64', 'VOLTAMAX_PRODUCTION': '1', **BWE}
        with subprocess.Popen(_command(context, draft), cwd=ROOT, env=env, stdin=subprocess.DEVNULL) as server:
            try:
                _ready(server, context)
                status = f'Ready: :{PORT}/v1, native PID {server.pid}, one {context}-token slot'
                print(status, flush=True)
                _notify(f'READY=1\nSTATUS={status}\nWATCHDOG=1')
                _watch(server)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--context', type=int, choices=CONTEXTS, default=CONTEXTS[0])
    parser.add_argument('--health', action='store_true', help='check the loopback API without acquiring the GPU')
    args = parser.parse_args()
    if args.health:
        return 0 if _healthy() else 1
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        _serve(args.context)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
        print(f'voltamax: {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
