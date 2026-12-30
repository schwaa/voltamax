#!/usr/bin/env python3
"""Accept an already-running VoltaMax production service; never start a server."""

import argparse
import contextlib
import http.client
import json
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from voltamax._candidate import encode
from voltamax._request import exchange
from voltamax.quality import grade
from voltamax.telemetry import Telemetry


MODEL = 'glimmer-mixed'
WEIGHTS = Path('models/derived/q6-q8-v1/Muse-Glimmer-1.5-30B-VM-Q6-Q8.gguf')
PROFILES = {'primary': (262144, 261888), 'stock': (131072, 130816)}
MAX_OUTPUT = 4096
BOUNDARY_OUTPUT = 64
CHAT_PATH = '/v1/chat/completions'
MAX_BODY = 8 << 20
SHORT_TIMEOUT = 30


class AcceptanceError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AcceptanceError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def body(payload):
    return json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()


def rpc(port, path, payload=None, *, status=200, timeout=SHORT_TIMEOUT, raw=False):
    with exchange(port, 'GET' if payload is None else 'POST', path, time.monotonic() + timeout,
                  None if payload is None else body(payload)) as response:
        data = response.read(MAX_BODY + 1)
        require(len(data) <= MAX_BODY, f'{path}: response exceeds {MAX_BODY} bytes')
        require(response.status == status, f'{path}: expected HTTP {status}, got {response.status}: {data[:600]!r}')
        return data if raw else json.loads(data)


def chat(text, max_output, **options):
    return {'model': MODEL, 'messages': [{'role': 'user', 'content': text}], 'stream': True,
            'stream_options': {'include_usage': True}, 'max_completion_tokens': max_output,
            'temperature': 0, 'seed': 17, **options}


class Stream:
    """Keep the socket available for canceling even while native sends no headers."""

    def __init__(self, port, payload, timeout):
        self.connection = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
        data = body(payload)
        self.started = time.monotonic()
        self.deadline = self.started + timeout
        self.response = None
        self.remaining_bytes = MAX_BODY
        self.sock = None
        try:
            self.connection.connect()
            self.sock = self.connection.sock
            self.sock.settimeout(self.remaining())
            self.connection.request('POST', CHAT_PATH, data, {'Content-Type': 'application/json'})
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)
            self.sock = None
        if self.response is not None:
            self.response.close()
        self.connection.close()

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f'{CHAT_PATH}: streaming deadline expired')
        return remaining

    def events(self):
        self.sock.settimeout(self.remaining())
        self.response = self.connection.getresponse()
        if self.response.status != 200:
            raise AcceptanceError(f'{CHAT_PATH}: HTTP {self.response.status}: {self.response.read(1024)!r}')
        content_type = self.response.getheader('Content-Type', '').split(';', 1)[0].strip().lower()
        require(content_type == 'text/event-stream', f'expected text/event-stream, got {content_type!r}')
        lines = []
        while True:
            self.sock.settimeout(self.remaining())
            line = self.response.readline(self.remaining_bytes + 1)
            require(line, 'completion stream closed before [DONE]')
            self.remaining_bytes -= len(line)
            require(self.remaining_bytes >= 0, 'SSE response exceeded size limit')
            line = line.rstrip(b'\r\n')
            if line.startswith(b'data:'):
                lines.append(line[5:].removeprefix(b' '))
            elif not line and lines:
                data = b'\n'.join(lines)
                if data == b'[DONE]':
                    return
                event = json.loads(data)
                require(isinstance(event, dict) and 'error' not in event, f'native SSE error: {event!r}')
                require(event.get('model') == MODEL, f'unexpected stream model: {event.get("model")!r}')
                yield event
                lines.clear()


class Result:
    def __init__(self, stream):
        self.stream = stream
        self.events = stream.events()
        self.content = []
        self.calls = {}
        self.report = {}

    def update(self, event):
        choices = event['choices']
        require(len(choices) <= 1, 'expected a single streaming choice')
        for choice in choices:
            require(choice['index'] == 0, 'unexpected streaming choice index')
            delta = choice['delta']
            text = delta.get('content')
            if text:
                self.content.append(text)
            tool_calls = delta.get('tool_calls') or []
            if text or delta.get('reasoning_content') or tool_calls:
                if 'first_generated_delta_s' not in self.report:
                    self.report['first_generated_delta_s'] = time.monotonic() - self.stream.started
            for fragment in tool_calls:
                call = self.calls.setdefault(fragment['index'], {'type': 'function', 'id': '',
                                             'function': {'name': '', 'arguments': ''}})
                call['id'] += fragment.get('id') or ''
                for field, value in (fragment.get('function') or {}).items():
                    if field in call['function'] and value is not None:
                        call['function'][field] += value
            if choice.get('finish_reason') is not None:
                self.report['finish_reason'] = choice['finish_reason']
        for key in ('usage', 'timings'):
            if event.get(key) is not None:
                self.report[key] = event[key]

    def first_generated(self):
        for event in self.events:
            self.update(event)
            if 'first_generated_delta_s' in self.report:
                require('finish_reason' not in self.report, 'stream finished before live-generation probe')
                return self.report['first_generated_delta_s']
        raise AcceptanceError('stream ended without a generated delta')

    def complete(self, prompt_tokens, requested_output, budget):
        for event in self.events:
            self.update(event)
        self.report['elapsed_s'] = time.monotonic() - self.stream.started
        self.report['requested_output_tokens'] = requested_output
        self.report['requested_total_context'] = prompt_tokens + requested_output
        require('finish_reason' in self.report and 'first_generated_delta_s' in self.report,
                'completion lacks a generated delta or finish reason')
        usage = self.report.get('usage', {})
        require(usage.get('prompt_tokens') == prompt_tokens, f'native prompt accounting mismatch: {usage!r}')
        generated = usage.get('completion_tokens')
        require(type(generated) is int and 0 < generated <= requested_output, f'invalid output usage: {usage!r}')
        require(usage.get('total_tokens') == prompt_tokens + generated <= budget, f'invalid total usage: {usage!r}')
        timings = self.report.get('timings', {})
        if 'predicted_n' in timings:
            require(timings['predicted_n'] == generated, f'native generation count disagrees with usage: {timings!r}')
        return self.report

    @property
    def answer(self):
        return ''.join(self.content)

    @property
    def tool_calls(self):
        return [self.calls[index] for index in sorted(self.calls)]


def code_group(cases):
    return {'inputs': [encode((raw,)) for raw, _ in cases], 'expected': [encode(expected) for _, expected in cases]}


CODING_PROMPT = (
    'Implement Python def merge_intervals(intervals). Each input entry is a list [start, end] of ints with start < end. '
    'Return a list of [start, end] lists, sorted by start, representing their union. Merge intervals that overlap '
    'or touch at an endpoint. The input is unsorted, may contain repeated intervals, and may be empty. '
    'Return only the Python function (a Python code fence is OK); do not include test code.'
)
CODING_ITEM = {'grader': {'kind': 'python', 'entry': 'merge_intervals',
                         'base': code_group([([], []), ([[7, 9], [1, 4], [3, 6]], [[1, 6], [7, 9]])]),
                         'plus': code_group([([[-3, -1], [4, 7], [-5, -3], [4, 7], [2, 4]], [[-5, -1], [2, 7]]),
                                             ([[2, 4], [0, 10], [3, 5], [10, 12]], [[0, 12]])])}}
CODING_REFERENCE = '''def merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged
'''

TOOL = {'type': 'function', 'function': {'name': 'lookup_ticket', 'description': 'Look up a ticket by exact ID.',
        'parameters': {'type': 'object', 'properties': {'ticket_id': {'type': 'string'}},
                       'required': ['ticket_id'], 'additionalProperties': False}}}
TOOL_ITEM = {'grader': {'kind': 'tools', 'calls': [{'name': 'lookup_ticket', 'arguments': {'ticket_id': 'VM-17'}}]}}


class Acceptance:
    def __init__(self, args, report):
        self.args = args
        self.port = args.port
        self.report = report
        self.physical, self.budget = PROFILES[args.profile]
        self.slots_enabled = False

    def render(self, payload):
        return rpc(self.port, '/apply-template', payload)['prompt']

    def count(self, payload):
        tokens = rpc(self.port, '/tokenize', {'content': self.render(payload), 'add_special': True,
                                             'parse_special': True})['tokens']
        return len(tokens)

    def slots(self, active):
        if not self.slots_enabled:
            return {'available': False}
        slots = rpc(self.port, '/slots')
        require(isinstance(slots, list) and len(slots) == 1, 'expected exactly one native slot')
        slot = slots[0]
        require(slot['n_ctx'] == self.physical and slot['is_processing'] is active,
                f'unexpected native slot state: {slot["n_ctx"]}, {slot["is_processing"]}')
        return {'available': True, **{key: slot[key] for key in ('id', 'n_ctx', 'is_processing', 'speculative')}}

    def metrics(self, timeout=SHORT_TIMEOUT):
        names = {'requests_processing', 'requests_deferred', 'prompt_tokens_total', 'tokens_predicted_total'}
        values = {}
        for line in rpc(self.port, '/metrics', timeout=timeout, raw=True).decode().splitlines():
            if line.startswith('llamacpp:'):
                name, _, value = line.removeprefix('llamacpp:').partition(' ')
                if name in names:
                    values[name] = int(float(value))
        require(values.keys() == names, f'missing native metrics: {sorted(names - values.keys())}')
        return values

    def wait_metrics(self, processing, deferred, deadline):
        while (remaining := deadline - time.monotonic()) > 0:
            # Native scrape work is bounded by the caller's phase deadline.
            values = self.metrics(min(SHORT_TIMEOUT, remaining))
            if (values['requests_processing'], values['requests_deferred']) == (processing, deferred):
                return values
            time.sleep(min(0.05, max(0, deadline - time.monotonic())))
        raise AcceptanceError(f'native metrics did not show {processing} processing, {deferred} deferred')

    def profile(self):
        require(rpc(self.port, '/health').get('status') == 'ok', 'server health is not ok')
        models = rpc(self.port, '/v1/models')['data']
        require([model['id'] for model in models] == [MODEL], 'unexpected production model list')
        props = rpc(self.port, '/props')
        require(props['model_alias'] == MODEL and Path(props['model_path']).parts[-len(WEIGHTS.parts):] == WEIGHTS.parts,
                f'unexpected served model: {props["model_alias"]!r}, {props["model_path"]!r}')
        require(props['total_slots'] == 1 and props['default_generation_settings']['n_ctx'] == self.physical
                and models[0]['meta']['n_ctx'] == self.physical, 'wrong model/slot physical context or resident slot count')
        require(not props.get('is_sleeping'), 'production model is not resident')
        self.slots_enabled = props.get('endpoint_slots', False)
        small = chat('Reply with OK.', 8)
        default_prompt = self.render(small)
        require(default_prompt and default_prompt == self.render(small | {'reasoning_effort': 'low'}),
                'the default and explicit low templates differ')
        rejected = rpc(self.port, CHAT_PATH, small | {'reasoning_effort': 'high'}, status=400)
        require('error' in rejected, 'expected native HTTP 400 error for non-low reasoning')
        require('error' in rpc(self.port, CHAT_PATH, small | {'n': 2}, status=400), 'accepted multiple choices')
        require('error' in rpc(self.port, CHAT_PATH, small | {'max_completion_tokens': MAX_OUTPUT + 1}, status=400),
                'accepted output above the production cap')
        metrics = self.metrics()
        require(metrics['requests_processing'] == metrics['requests_deferred'] == 0,
                'service has preexisting inference traffic')
        return {'status': 'ok', 'model': MODEL, 'model_path': props['model_path'], 'build_info': props.get('build_info'),
                'physical_context': self.physical, 'context_budget': self.budget, 'default_output_tokens': MAX_OUTPUT,
                'max_output_tokens': MAX_OUTPUT, 'reasoning_effort': 'low', 'non_low_override': 'HTTP 400',
                'slots': self.slots(False), 'idle_metrics': metrics}

    def completed(self, payload, timeout=SHORT_TIMEOUT):
        n_prompt = self.count(payload)
        with Stream(self.port, payload, timeout) as stream:
            result = Result(stream)
            result.complete(n_prompt, payload['max_completion_tokens'], self.budget)
        return result

    def coding(self):
        result = self.completed(chat(CODING_PROMPT, 1024), timeout=180)
        passed, detail = grade(CODING_ITEM, result.answer, result.tool_calls)
        require(passed, f'generated coding solution failed Bubblewrap grading: {detail}')
        return {**result.report, 'case': 'merge_intervals', 'judge': 'Bubblewrap', 'passed': True}

    def tools(self):
        request = chat('Use lookup_ticket for VM-17, then reply only with the status code returned by the tool.',
                       256, tools=[TOOL], tool_choice='required', parallel_tool_calls=False)
        result = self.completed(request, timeout=90)
        calls = result.tool_calls
        passed, reason = grade(TOOL_ITEM, result.answer, calls)
        require(passed and calls[0]['id'] and result.report['finish_reason'] == 'tool_calls',
                f'invalid streamed tool call: {reason}')
        follow_up = request | {'tool_choice': 'none', 'messages': [*request['messages'],
                              {'role': 'assistant', 'content': result.answer or None, 'tool_calls': calls},
                              {'role': 'tool', 'name': 'lookup_ticket', 'tool_call_id': calls[0]['id'],
                               'content': 'Status code: VIOLET-27'}]}
        following = self.completed(follow_up, timeout=90)
        require(not following.tool_calls and following.answer.strip() == 'VIOLET-27',
                'assistant did not return the fixture tool result')
        return {'call': result.report, 'result_turn': following.report, 'tool_name': 'lookup_ticket', 'passed': True}

    def concurrency(self):
        first = chat('Print the positive integers in order, one per line, starting at 1. Do not stop early.', 256,
                     ignore_eos=True)
        second = chat('Reply briefly with the word SECOND.', 32)
        first_n, second_n = self.count(first), self.count(second)
        with Stream(self.port, first, 180) as active:
            generating = Result(active)
            generating.first_generated()
            with Stream(self.port, second, 180) as pending:
                queued = self.wait_metrics(1, 1, time.monotonic() + SHORT_TIMEOUT)
                generating.complete(first_n, first['max_completion_tokens'], self.budget)
                waiting = Result(pending)
                waiting.complete(second_n, second['max_completion_tokens'], self.budget)
        self.wait_metrics(0, 0, time.monotonic() + SHORT_TIMEOUT)
        return {'queue_observation': queued, 'first': generating.report, 'second': waiting.report}

    def boundary_payloads(self):
        prefix = 'The following repeated words are padding. At the end, print the integers starting at 1, one per line.\n'

        def candidate(piece, repeats, output=BOUNDARY_OUTPUT):
            payload = chat(prefix + piece * repeats + '\nNow begin the integer list.', output,
                           cache_prompt=False, ignore_eos=True)
            if output is None:
                del payload['max_completion_tokens']
            return payload

        for piece in (' apple', ' hello', ' word'):
            baseline = self.count(candidate(piece, 8)) - 8
            if self.count(candidate(piece, 16)) == baseline + 16:
                break
        else:
            raise AcceptanceError('could not calibrate a one-token padding unit')

        def exact(target, output=BOUNDARY_OUTPUT):
            repeats = target - baseline
            for _ in range(4):
                payload = candidate(piece, repeats, output)
                count = self.count(payload)
                if count == target:
                    return payload
                repeats += target - count
            raise AcceptanceError(f'could not construct exact native prompt length {target}; last count {count}')

        at_limit = self.budget - BOUNDARY_OUTPUT
        default_over = self.budget - MAX_OUTPUT + 1
        return exact(at_limit), exact(at_limit + 1), exact(default_over, None)

    def reject_context(self, payload, n_prompt, n_output):
        before = self.metrics()
        require(before['requests_processing'] == before['requests_deferred'] == 0,
                'context rejection probe requires an idle service')
        started = time.monotonic()
        response = rpc(self.port, CHAT_PATH, payload, status=400)
        elapsed = time.monotonic() - started
        error = response['error']
        expected = {'type': 'exceed_context_size_error', 'n_prompt_tokens': n_prompt, 'n_output_tokens': n_output,
                    'n_ctx': self.physical, 'context_budget': self.budget}
        require(all(error.get(key) == value for key, value in expected.items()),
                f'native rejection details do not match rendered budget: {error!r}')
        require(before == self.metrics(), 'context rejection touched native inference counters')
        return {'http_status': 400, 'elapsed_s': elapsed, 'error': error, 'metrics_unchanged': True}

    def boundary_and_cancellation(self, at_limit, above_limit, above_default):
        boundary = self.report['boundary'] = {}
        boundary['oversized'] = self.reject_context(above_limit, self.budget - BOUNDARY_OUTPUT + 1, BOUNDARY_OUTPUT)
        boundary['default_output_oversized'] = self.reject_context(above_default, self.budget - MAX_OUTPUT + 1, MAX_OUTPUT)
        blocker = chat('Print the positive integers in order, one per line, starting at 1. Do not stop early.',
                       MAX_OUTPUT, ignore_eos=True)
        following = chat('Reply briefly with OK.', 16)
        following_n = self.count(following)
        with Stream(self.port, blocker, 120) as stream:
            active = Result(stream)
            first_delta = active.first_generated()
            slot = self.slots(True)
            before = self.metrics()
            require(before['requests_processing'] == 1 and before['requests_deferred'] == 0,
                    'boundary blocker is not the only active native request')
            # Waiting for an HTTP result could consume the whole 256K prefill. Native deferral
            # proves this exact request passed admission; the active slot prevents its prefill.
            with contextlib.ExitStack() as pending:
                deferred = pending.enter_context(Stream(self.port, at_limit, SHORT_TIMEOUT))
                queued = self.wait_metrics(1, 1, deferred.deadline)
                for _ in range(2):
                    pending.enter_context(Stream(self.port, following, SHORT_TIMEOUT))
                saturated = self.wait_metrics(1, 3, deferred.deadline)
                rejected = rpc(self.port, CHAT_PATH, following, status=503)
                require(rejected['error']['message'] == 'VoltaMax chat queue is full; retry later',
                        'expected explicit queue backpressure')
                require(rpc(self.port, '/health').get('status') == 'ok', 'health unavailable at queue capacity')
            removed = self.wait_metrics(1, 0, time.monotonic() + SHORT_TIMEOUT)
            require(queued['prompt_tokens_total'] == saturated['prompt_tokens_total']
                    == removed['prompt_tokens_total'] == before['prompt_tokens_total']
                    and removed['tokens_predicted_total'] == before['tokens_predicted_total'],
                    'the deferred requests were not removed while the original request was still running')
            boundary['saturated_queue'] = {'queue_observation': saturated, 'extra_request_http_status': 503,
                                           'health': 'ok'}
            boundary['at_limit_deferred'] = {
                'rendered_prompt_tokens': self.budget - BOUNDARY_OUTPUT, 'requested_output_tokens': BOUNDARY_OUTPUT,
                'requested_total_context': self.budget, 'queue_observation': queued,
                'deferred_removed_before_prefill': True}
            # Close a stream after actual generated bytes, then immediately request short work.
            canceled_at = time.monotonic()
        with Stream(self.port, following, SHORT_TIMEOUT) as fast:
            result = Result(fast)
            result.complete(following_n, following['max_completion_tokens'], self.budget)
        recovered_s = time.monotonic() - canceled_at
        idle = self.wait_metrics(0, 0, time.monotonic() + SHORT_TIMEOUT)
        predicted_delta = idle['tokens_predicted_total'] - before['tokens_predicted_total']
        canceled_tokens = predicted_delta - result.report['usage']['completion_tokens']
        require(0 < canceled_tokens < MAX_OUTPUT, f'active stream did not stop before its limit: {canceled_tokens} tokens')
        return {'canceled_first_generated_delta_s': first_delta, 'slot_during_generation': slot,
                'canceled_generated_tokens_from_metrics': canceled_tokens,
                'following': result.report, 'seconds_from_disconnect_through_following_done': recovered_s,
                'slots_after': self.slots(False)}

    def full_context(self, payload):
        n_prompt = self.budget - BOUNDARY_OUTPUT
        with Stream(self.port, payload, self.args.full_timeout) as stream:
            result = Result(stream)
            result.complete(n_prompt, BOUNDARY_OUTPUT, self.budget)
        cached = result.report['usage'].get('prompt_tokens_details', {}).get('cached_tokens')
        require(cached == 0, f'full-context request was not cold: cached_tokens={cached!r}')
        require(result.report['usage']['completion_tokens'] == BOUNDARY_OUTPUT and result.report['finish_reason'] == 'length',
                'full-context request did not generate the entire reserved output')
        return {'status': 'completed', **result.report, 'slots_after': self.slots(False)}

    def run(self):
        for name, stage in [('profile', self.profile), ('coding', self.coding), ('tools', self.tools),
                            ('concurrency', self.concurrency)]:
            self.report['stage'] = name
            self.report[name] = stage()
        self.report['stage'] = 'boundary_payloads'
        at_limit, above_limit, above_default = self.boundary_payloads()
        self.report['stage'] = 'boundary_and_cancellation'
        self.report['cancellation'] = self.boundary_and_cancellation(at_limit, above_limit, above_default)
        self.report['stage'] = 'full_context'
        self.report['full_context'] = (self.full_context(at_limit) if self.args.full_context else
                                       {'status': 'not_requested'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pid', type=int, required=True, help='resident llama-server GPU PID (not the launcher)')
    parser.add_argument('--port', type=int, default=8097, help='native loopback HTTP port')
    parser.add_argument('--profile', choices=PROFILES, default='primary')
    parser.add_argument('--full-context', action='store_true', help='complete one cold at-budget context')
    parser.add_argument('--full-timeout', type=int, default=2400, help='cold completion timeout (minimum 1800 seconds)')
    parser.add_argument('--output', type=Path, required=True, help='fresh JSON report path')
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.suffix != '.json':
        parser.error('--output must be a JSON path')
    if args.pid <= 0 or not 1 <= args.port <= 65535 or args.full_timeout < 1800:
        parser.error('require a positive server PID, a valid port, and --full-timeout >= 1800')

    report = {'schema': 1, 'machine': socket.gethostname(), 'started_at': utc_now(), 'server_pid': args.pid,
              'endpoint': f'http://127.0.0.1:{args.port}/v1', 'requested_profile': args.profile,
              'stage': 'sandbox_reference', 'passed': False}
    with args.output.open('x', encoding='utf-8') as output:
        try:
            passed, detail = grade(CODING_ITEM, CODING_REFERENCE, [])
            require(passed, f'coding reference failed Bubblewrap grading: {detail}')
            report['stage'] = 'nvml_start'
            monitor = Telemetry(args.pid)
            monitor.start()
            try:
                Acceptance(args, report).run()
            finally:
                try:
                    report['telemetry'] = monitor.finish()
                except Exception as error:
                    report['telemetry_error'] = f'{type(error).__name__}: {error}'
            report['stage'] = 'nvml_finish'
            require('telemetry' in report, f'NVML telemetry failed: {report.get("telemetry_error")}')
            readings = report['telemetry']['gpu']
            require(readings['utilization_pct']['samples'] and readings['vram_used_bytes']['samples'],
                    'NVML did not return utilization and VRAM samples during acceptance')
            report.update(stage='complete', passed=True)
        except KeyboardInterrupt:
            report['error'] = 'Interrupted'
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
        finally:
            report['finished_at'] = utc_now()
            json.dump(report, output, indent=2, allow_nan=False)
            output.write('\n')
    if not report['passed']:
        print(f'FAIL ({report["stage"]}): {report["error"]}; report: {args.output}', file=sys.stderr)
        return 1
    print(f'PASS: {args.output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
