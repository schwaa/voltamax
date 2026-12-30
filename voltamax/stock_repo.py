"""Validate a complete-file patch and grade Python development repositories."""
import re

from ._candidate import encode
from ._sandbox import execute

_PATH = re.compile(r'repo/(?:[a-zA-Z_][\w-]*/)*[a-zA-Z_][\w-]*\.[a-zA-Z0-9]+', re.ASCII)
_MAX_FILE = 32 << 10
_MAX_TREE = 256 << 10
_RUN = '''
def check(files, tests):
    from pathlib import Path
    import sys
    for name, text in files.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    sys.path.insert(0, '.')
    try:
        exec(compile(tests, '<tests>', 'exec'), {'__name__': '__main__', '__file__': '<tests>'})
    except Exception as error:
        trace = error.__traceback__
        line = None
        while trace:
            if trace.tb_frame.f_code.co_filename == '<tests>':
                line = trace.tb_lineno
            trace = trace.tb_next
        return False, type(error).__name__, line, str(error)[:300]
    return True, None, None, None
'''


def validate(tasks):
    ids = set()
    for task in tasks:
        name = task['id']
        files, fix = task['files'], task['fix']
        if not re.fullmatch(r'[a-z0-9][a-z0-9_-]+', name) or name in ids:
            raise ValueError(f'invalid or duplicate task ID: {name}')
        ids.add(name)
        updated = files | fix
        if (len(fix) < 2 or not files or any(not _PATH.fullmatch(path) for path in updated)
                or sum(len(text.encode()) for text in updated.values()) > _MAX_TREE
                or any(len(text.encode()) > _MAX_FILE for text in updated.values())
                or sum(files.get(path) != text for path, text in fix.items()) < 2):
            raise ValueError(f'invalid multi-file fixture: {name}')


def candidate(task, answer):
    base = task['files']
    patch = answer.get('files') if answer.keys() == {'files'} else None
    if not isinstance(patch, dict) or not patch:
        return base, False
    paths = base.keys() | task['fix'].keys()
    sizes = {path: len(text.encode()) for path, text in base.items()}
    total = sum(sizes.values())
    for path, text in patch.items():
        if path not in paths or not isinstance(text, str):
            return base, False
        try:
            size = len(text.encode())
        except UnicodeEncodeError:
            return base, False
        total += size - sizes.get(path, 0)
        if size > _MAX_FILE or total > _MAX_TREE:
            return base, False
    return base | patch, True


def run_tests(files, tests):
    result, error = execute(_RUN, 'check', [encode((files, tests))])
    if error:
        return {'passed': False, 'failure': error}
    passed, kind, line, message = result[0]
    return {'passed': passed, 'exception': kind, 'line': line, 'message': message}


def verify_fixture(task):
    base, fixed = task['files'], task['files'] | task['fix']
    if run_tests(base, task['public'])['passed'] and run_tests(base, task['hidden'])['passed']:
        raise ValueError(f"{task['id']}: starter passes both suites")
    for group in ('public', 'hidden'):
        if not (result := run_tests(fixed, task[group]))['passed']:
            raise ValueError(f"{task['id']}: reference fails {group}: {result}")
