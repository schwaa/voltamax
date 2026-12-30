"""Reproduce the stock E013 short-prompt coding screen on a private loopback server."""
import argparse
from contextlib import contextmanager, suppress
import hashlib
import http.client
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

from . import e010_dev_algo, e010_dev_state, e013_dev, e013_judge, stock_repo
from ._request import exchange
from ._runtime import ROOT, RESERVE, _gpu_lease, _interrupt, verify
from .production import BWE, SERVER, TARGET, TARGET_SPEC, _command, model_spec
from .telemetry import Telemetry, _check_gpu, assert_gpu_idle

_CONTEXT = 262_144
_TOKENS = 6144
_ANSWER_RESERVE = 3072
_SECONDS = 120
_SEEDS = (1214, 1215)
_SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64, 'min_p': 0.0}
_ANALYSIS = ' to=self<|message|>'
_FINAL = '<|eom|><|start|>assistant to=user<|message|>'
_HARMONY = ('<|start|>', '<|message|>', '<|eom|>', '<|eot|>')
_INSTRUCTION = 'Implement the requirements in the supplied Python repository. Return only a JSON object {"files":{"repo/path.py":"complete replacement source"}} in the final answer. Include only edited files; do not edit tests. No Markdown.'
_FIXTURES = (e010_dev_state, e010_dev_algo, e013_dev)
_COHORT_SHA256 = '69e3b2a9ae6eb5113324d727af2e7e7f1b32d12330de3b3e329acf47ccbba686'
_BYTE_LIMIT = 16 << 20


def _tasks():
    tasks = tuple(t | {'language': 'python'} for module in _FIXTURES[:2] for t in module.TASKS) + tuple(e013_dev.TASKS)
    if hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest() != _COHORT_SHA256:
        raise ValueError('fixtures do not match the seven development repositories from E013')
    stock_repo.validate(tasks)
    return tasks


def _write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def _file_sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _owns_listener(pid, port):
    proc = Path(f'/proc/{pid}')
    target = f'0100007F:{port:04X}'
    with suppress(FileNotFoundError, ProcessLookupError):
        with (proc / 'net/tcp').open() as stream:
            next(stream)
            listeners = {fields[9] for line in stream if (fields := line.split())[1] == target and fields[3] == '0A'}
        if listeners:
            for fd in (proc / 'fd').iterdir():
                with suppress(FileNotFoundError):
                    if (name := os.readlink(fd)).startswith('socket:[') and name[8:-1] in listeners:
                        return True
    return False


class _Native:
    def __init__(self, process, port):
        self.process = process
        self.port = port

    def request(self, path, deadline, payload=None):
        if self.process.poll() is not None or not _owns_listener(self.process.pid, self.port):
            raise RuntimeError('stock server lost its private loopback listener')
        body = json.dumps(payload).encode() if payload is not None else None
        with exchange(self.port, 'GET' if body is None else 'POST', path, deadline, body) as response:
            if path == '/health' and response.status == 503:
                return None
            if response.status != 200:
                raise RuntimeError(f'{path} HTTP {response.status}: {response.read(1024)!r}')
            raw = response.read(_BYTE_LIMIT + 1)
            if len(raw) > _BYTE_LIMIT:
                raise RuntimeError(f'{path} response exceeded its byte limit')
            return json.loads(raw)

    def ready(self):
        deadline = time.monotonic() + 900
        while (now := time.monotonic()) < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f'stock server exited during startup: {self.process.returncode}')
            if _owns_listener(self.process.pid, self.port):
                with suppress(OSError, http.client.HTTPException):
                    if self.request('/health', min(now + 1, deadline)) == {'status': 'ok'}:
                        return
            time.sleep(min(0.2, max(0, deadline - time.monotonic())))
        raise TimeoutError('stock server did not become healthy within 900 seconds')


def _payload(prompt, cap, reasoning, seed):
    return _SAMPLING | {'prompt': prompt, 'n_predict': cap, 'seed': seed,
                        'cache_prompt': False, 'preserved_tokens': _HARMONY,
                        'reasoning_budget_tokens': reasoning, 'reasoning_budget_start_tag': _ANALYSIS,
                        'reasoning_budget_end_tags': [_FINAL, '<|eom|>'], 'reasoning_budget_message': '',
                        'response_fields': ['content', 'stop_type', 'timings', 'tokens_predicted', 'truncated']}


def _final_object(content):
    _, marker, tail = content.rpartition('to=user<|message|>')
    if marker:
        content = tail.removesuffix('<|eot|>').removesuffix('<|eom|>')
    try:
        value = json.loads(content)
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _verify_reasoning(native, pending):
    deadline = time.monotonic() + 30
    prompt = native.request('/apply-template', deadline, {'reasoning_effort': 'xhigh', 'messages': [
        {'role': 'system', 'content': 'Think before answering; return JSON only in your final answer.'},
        {'role': 'user', 'content': 'If you need to write the requested response, return {"ready":true}.'},
    ]})['prompt']
    result = native.request('/completion', deadline, _payload(prompt, 64, 0, _SEEDS[0]))
    _write(pending / 'reasoning-reserve-smoke.json', result)
    if (not result['content'].startswith(_ANALYSIS + _FINAL)
            or _final_object(result['content']) != {'ready': True} or result['truncated']):
        raise RuntimeError('native zero-token reasoning smoke did not force a valid final answer')


def _markers(native):
    def tokenize(text):
        return native.request('/tokenize', time.monotonic() + 10,
                              {'content': text, 'add_special': False, 'parse_special': True})['tokens']

    return {'start': tokenize(_ANALYSIS), 'stop': tokenize('<|eom|>')[0],
            'final': tokenize(_FINAL), 'direct': tokenize(' to=user<|message|>')}


def _reasoning(result, markers):
    tokens = result['tokens']
    start, stop, final, direct = (markers[key] for key in ('start', 'stop', 'final', 'direct'))
    if tokens[:len(direct)] == direct:
        return 0
    offset = len(start)
    if tokens[:offset] != start or stop not in tokens[offset:]:
        return None
    end = tokens.index(stop, offset)
    return end - offset if tokens[end:end + len(final)] == final else None


def _transcripts(native):
    # Keep the same three stock requests before the coding screen, not the draft-off comparison.
    prompts = (
        ('greedy-code', 0.0, 1214, 'Complete this Python program without explaining it.\n\ndef merge_ranges(ranges):\n    out = []\n'),
        ('sampled-code', 1.0, 1215, 'Continue this Python program, without explaining it.\n\ndef stable_groups(rows):\n    groups = {}\n'),
        ('sampled-long', 1.0, 1214, 'The record key is orchard.\n' +
         'An ordinary log row records that one parcel went to the next bin.\n' * 200 +
         'Write a Python function to read the first key from a list of log lines.\n\ndef first_key(lines):\n'),
    )
    results = {}
    for name, temperature, seed, prompt in prompts:
        result = native.request('/completion', time.monotonic() + _SECONDS, {
            'prompt': prompt, 'n_predict': 96, 'ignore_eos': True, 'temperature': temperature,
            'top_k': 64, 'top_p': .95, 'seed': seed, 'cache_prompt': False, 'return_tokens': True,
            'response_fields': ['tokens', 'timings', 'tokens_predicted', 'truncated'],
        })
        t = result['timings']
        if (result['truncated'] or len(result['tokens']) != 96 or t['predicted_n'] != 96
                or result['tokens_predicted'] != 96 or t.get('cache_n', 0) != 0
                or (name == 'sampled-long' and t['prompt_n'] <= 2048)
                or not 0 <= t.get('draft_n_accepted', 0) <= t.get('draft_n', 0)):
            raise RuntimeError(f'incomplete, cached, truncated, or invalid stock transcript: {name}')
        results[name] = result
    return results


def _grade(task, files, suite):
    if task['language'] == 'python':
        return stock_repo.run_tests(files, task[suite])
    return e013_judge.run_tests(task, files, suite)


def _attempt(native, task, monitor, seed, markers):
    started = time.monotonic()
    deadline = started + _SECONDS
    language = {'python': 'Python', 'javascript': 'JavaScript', 'typescript': 'TypeScript', 'sql': 'SQL'}[task['language']]
    instruction = _INSTRUCTION
    if language != 'Python':
        instruction = instruction.replace('Python repository', f'{language} repository').replace('repo/path.py', 'repo/path')
    data = {'requirements': task['issue'], 'files': task['files'],
            'editable_paths': sorted(task['files'].keys() | task['fix'].keys()), 'public_tests': task['public']}
    messages = [{'role': 'system', 'content': instruction},
                {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]
    result = tokens = reason = None
    monitor.begin_request()
    try:
        prompt = native.request('/apply-template', deadline, {'messages': messages, 'reasoning_effort': 'low'})['prompt']
        payload = _payload(prompt, _TOKENS, _TOKENS - _ANSWER_RESERVE - 16, seed)
        payload['return_tokens'] = True
        payload['response_fields'].append('tokens')
        result = native.request('/completion', deadline, payload)
        tokens = result['tokens_predicted']
        t = result['timings']
        if (type(tokens) is not int or not 0 <= tokens <= _TOKENS or t['predicted_n'] != tokens
                or t.get('cache_n', 0) or not 0 <= t.get('draft_n_accepted', 0) <= t.get('draft_n', 0)):
            raise RuntimeError('invalid native coding counters or contaminated cache')
        reason = _reasoning(result, markers)
    except TimeoutError:
        pass
    finally:
        telemetry = monitor.end_request(tokens)
    final = (result is not None and not result['truncated'] and result['stop_type'] in ('eos', 'word'))
    files, parsed = stock_repo.candidate(task, _final_object(result['content']) if final else {})
    public = _grade(task, files, 'public') if parsed else None
    wall = time.monotonic() - started
    return {'id': task['id'], 'language': task['language'], 'seed': seed, 'scale': 0.0,
            'wall_s': wall, 'timed_out': result is None or wall > _SECONDS, 'result': result,
            'reasoning_tokens': reason, 'public': public, 'files': files,
            'peak_vram_bytes': telemetry['gpu']['vram_used_bytes']['peak']}


def _summary(rows):
    completed = [row['result']['timings'] for row in rows if row['result'] is not None]
    proposed = sum(t.get('draft_n', 0) for t in completed)
    accepted = sum(t.get('draft_n_accepted', 0) for t in completed)
    tokens = sum(t['predicted_n'] for t in completed)
    seconds = sum(t['predicted_ms'] for t in completed) / 1000
    prefill = sum(t['prompt_ms'] for t in completed) / 1000
    wall = sum(row['wall_s'] for row in rows)
    solved = sum(row['solved'] for row in rows)
    reasons = [r for row in rows if (r := row['reasoning_tokens']) is not None]
    peak = max((row['peak_vram_bytes'] for row in rows if row['peak_vram_bytes'] is not None), default=None)
    return {'attempted': len(rows), 'solved': solved, 'accuracy': solved / len(rows),
            'solves_per_min': solved * 60 / wall, 'decode_tok_s': tokens / seconds if seconds else None,
            'prefill_tok_s': sum(t['prompt_n'] for t in completed) / prefill if prefill else None,
            'draft_n': proposed, 'draft_accepted': accepted, 'draft_acceptance': accepted / proposed if proposed else None,
            'output_tokens': tokens, 'reasoning_tokens': sum(reasons), 'reasoning_counted': len(reasons),
            'timeouts': sum(row['timed_out'] for row in rows), 'peak_vram_bytes': peak}


def _argv(draft, port):
    argv = _command(_CONTEXT, draft)
    argv[argv.index('--host') + 1] = '127.0.0.1'
    argv[argv.index('--port') + 1] = str(port)
    for flag in ('--cache-prompt', '--metrics', '--slots'):
        argv.remove(flag)
    for flag in ('--timeout', '--threads-http'):
        i = argv.index(flag)
        del argv[i:i + 2]
    return argv


@contextmanager
def _serve(output, pending, tasks, draft, draft_spec):
    with _gpu_lease():
        gpu = _check_gpu(None)
        if not os.access(SERVER, os.X_OK):
            raise RuntimeError('build the pinned server with scripts/prepare-production.sh before running stock E013')
        verify(TARGET, TARGET_SPEC)
        verify(draft, draft_spec)
        env = {'PATH': '/usr/bin:/bin', 'LC_ALL': 'C', 'CUDA_VISIBLE_DEVICES': gpu.uuid,
               'LD_LIBRARY_PATH': '/usr/local/cuda-12.9/lib64', **BWE}
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
            reserved.bind(('127.0.0.1', 0))
            port = reserved.getsockname()[1]
            argv = _argv(draft, port)
            _write(output / 'plan.json', {'config': {'argv': argv, 'environment': env, 'sampling': _SAMPLING,
                   'artifacts': {'llama-server': {'path': str(SERVER), 'sha256': _file_sha(SERVER)},
                                 'target': {'path': str(TARGET), **TARGET_SPEC},
                                 'draft': {'path': str(draft), 'sha256': draft_spec['sha256']}}},
                   'cohort': _COHORT_SHA256, 'tasks': [t['id'] for t in tasks], 'seeds': _SEEDS,
                   'effort': 'low', 'time_cap': _SECONDS, 'output_cap': _TOKENS, 'answer_reserve': _ANSWER_RESERVE,
                   'modules': {Path(module.__file__).stem: _file_sha(module.__file__)
                               for module in (*_FIXTURES, e013_judge, stock_repo)} | {'stock': _file_sha(__file__)}})
        with (output / 'stock/server.log').open('xb') as log:
            process = subprocess.Popen(argv, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                native = _Native(process, port)
                native.ready()
                executable = Path(os.readlink(f'/proc/{process.pid}/exe'))
                if executable != SERVER.resolve():
                    raise RuntimeError('stock server executable did not match the pinned build path')
                monitor = Telemetry(process.pid)
                monitor.start()
                try:
                    props = native.request('/props', time.monotonic() + 10)
                    _write(pending / 'server-props.json', props)
                    if (Path(props['model_path']).resolve() != TARGET.resolve() or props['total_slots'] != 1
                            or props['default_generation_settings']['n_ctx'] != _CONTEXT):
                        raise RuntimeError('stock server did not load the pinned target and one full 256K slot')
                    _verify_reasoning(native, pending)
                    adapters = native.request('/lora-adapters', time.monotonic() + 30)
                    _write(pending / 'adapters.json', adapters)
                    if adapters != []:
                        raise RuntimeError('stock server unexpectedly loaded an adapter')
                    yield native, monitor
                    if process.poll() is not None or not _owns_listener(process.pid, port):
                        raise RuntimeError('stock server lost its private loopback listener')
                finally:
                    sampled = monitor.finish()
                    _write(pending / 'telemetry.json', sampled)
                    if sampled['nvml_shutdown_error']:
                        raise RuntimeError(sampled['nvml_shutdown_error'])
            finally:
                try:
                    if process.poll() is None:
                        with suppress(ProcessLookupError):
                            process.terminate()
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                    _write(pending / 'runtime.json', {'pid': process.pid, 'server_exit_code': process.returncode})
                finally:
                    assert_gpu_idle()


def _run(output, tasks):
    _, draft, draft_spec = model_spec('dflash2')
    pending = output / 'stock/results'
    output.mkdir(parents=True)
    pending.mkdir(parents=True)
    rows = []
    with _serve(output, pending, tasks, draft, draft_spec) as (native, monitor):
        markers = _markers(native)
        _write(output / 'reasoning-markers.json', markers)
        _write(pending / 'transcripts.json', _transcripts(native))
        for seed in _SEEDS:
            for task in tasks:
                row = _attempt(native, task, monitor, seed, markers)
                rows.append(row)
                _write(pending / f"online-{seed}-{task['id']}.json", row)
                print('E013 coded', 0.0, seed, task['id'], flush=True)

    by_id = {task['id']: task for task in tasks}
    for row in rows:
        public = row['public']
        hidden = _grade(by_id[row['id']], row['files'], 'hidden') if public and public['passed'] and not row['timed_out'] else None
        row.update(hidden=hidden, solved=bool(hidden and hidden['passed']))
        _write(pending / f"0.00-{row['seed']}-{row['id']}.json", row)
    summary = _summary(rows)
    summary['languages'] = {language: _summary([row for row in rows if row['language'] == language])
                            for language in sorted({row['language'] for row in rows})}
    summary['seed_scores'] = {str(seed): sum(row['solved'] for row in rows if row['seed'] == seed) for seed in _SEEDS}
    _write(output / 'summary.json', {'0.00': summary})
    print('E013 summary', json.dumps({'0.00': {k: v for k, v in summary.items() if k != 'languages'}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--output', type=Path, help='fresh directory under results/')
    mode.add_argument('--verify-fixtures', action='store_true', help='verify starter and reference behavior without a GPU')
    args = parser.parse_args()
    if args.output is not None:
        output = args.output.resolve()
        if not output.is_relative_to(ROOT / 'results') or output == ROOT / 'results' or output.exists():
            parser.error('require a fresh output path under results/')
        if shutil.disk_usage(ROOT).free < RESERVE:
            parser.error('retain at least 100 GiB free on the checkout filesystem')
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        tasks = _tasks()
        e013_judge.verify_runtime()
        if args.verify_fixtures:
            for task in tasks:
                check = stock_repo.verify_fixture if task['language'] == 'python' else e013_dev.verify_fixture
                check(task)
                print(task['id'], flush=True)
        else:
            _run(output, tasks)
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError, http.client.HTTPException) as error:
        print(f'voltamax: {error}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
