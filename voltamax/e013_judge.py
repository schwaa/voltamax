"""Run trusted E013 checks with isolated ECMAScript and SQLite interpreters."""
import functools
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile
import urllib.request
import zipfile

from ._candidate import encode
from ._runtime import ROOT
from ._sandbox import GradingInfrastructureError, execute

_RUNTIME = ROOT / 'build/e013-judge'
_QUICKJS = '_quickjs.cpython-312-x86_64-linux-gnu.so'
_COMPILER = 'typescript.js'
_TYPES = 'typescript-libs.json'
_PTHREAD = Path('/lib/x86_64-linux-gnu/libpthread.so.0')
_ARTIFACTS = {
    _QUICKJS: '81163b84268482864bd09e73e72617d724cf8148a8e730237cd0854ef9d27431',
    _COMPILER: '3ae902c92cc44dace175c0e69e13a4b0899f6983c6121d76b9ab8dd5795e7675',
    _TYPES: '265939c39c09d1a518e405bb9aaad8f0b607c3b12dc6b7bd1d07868b5276623e',
}
_RELEASES = {
    'quickjs': (
        'https://files.pythonhosted.org/packages/f5/cd/8fd683236b976487bbd4c99e24334b25fc0542367164f2348bca08572490/'
        'quickjs-1.19.4-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'ac4b6d40b90553e9b135b35b3eaca264d10cdf92bfafce36ed9fb9acfdc5b420',
    ),
    'typescript': (
        'https://registry.npmjs.org/typescript/-/typescript-5.9.3.tgz',
        '10e108c9cf7d5f2879053dff18515fb405abf2ccef63eaaf017d9c571687a1d3',
    ),
}
_LIB = re.compile(r'package/lib/lib\.(?:es5|es201[567](?:\.[a-z]+)*|decorators(?:\.legacy)?)\.d\.ts')


def _download(release):
    url, digest = _RELEASES[release]
    with urllib.request.urlopen(url, timeout=20) as response:
        data = response.read(8 << 20)
    if hashlib.sha256(data).hexdigest() != digest:
        raise GradingInfrastructureError(f'E013 runtime release checksum mismatch: {release}')
    return io.BytesIO(data)


def _prepare_runtime():
    _RUNTIME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=_RUNTIME) as pending:
        root = Path(pending)
        with zipfile.ZipFile(_download('quickjs')) as wheel:
            (root / _QUICKJS).write_bytes(wheel.read(_QUICKJS))
        with tarfile.open(fileobj=_download('typescript'), mode='r:gz') as archive:
            (root / _COMPILER).write_bytes(archive.extractfile('package/lib/' + _COMPILER).read())
            libs = {entry.name.rsplit('/', 1)[-1]: archive.extractfile(entry).read().decode('utf-8')
                    for entry in archive if _LIB.fullmatch(entry.name) and not entry.name.endswith('.full.d.ts')}
            (root / _TYPES).write_text(json.dumps(libs, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
                                       encoding='utf-8')
        for name, digest in _ARTIFACTS.items():
            path = root / name
            if _digest(path) != digest:
                raise GradingInfrastructureError(f'E013 extracted checksum mismatch: {name}')
            path.replace(_RUNTIME / name)


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@functools.lru_cache(maxsize=len(_ARTIFACTS))
def _verified(name):
    path = _RUNTIME / name
    try:
        matches = _digest(path) == _ARTIFACTS[name]
    except OSError as error:
        raise GradingInfrastructureError('prepare E013 runtimes: python -m voltamax.e013_judge') from error
    if not matches:
        raise GradingInfrastructureError(f'E013 runtime checksum mismatch: {path}')
    return path


def verify_runtime():
    for name in _ARTIFACTS:
        _verified(name)


_COMPILE = r'''
function compileWorkspace(rawFiles, rawLibs) {
    const files = new Map(Object.entries(JSON.parse(rawFiles)));
    const libs = new Map(Object.entries(JSON.parse(rawLibs)));
    const outputs = Object.create(null);
    const options = {strict: true, target: ts.ScriptTarget.ES2017, module: ts.ModuleKind.CommonJS,
                     moduleResolution: ts.ModuleResolutionKind.Node10, types: [], noEmitOnError: true};
    const readFile = name => files.get(name) ?? libs.get(name.slice(1));
    const host = {
        getSourceFile(name, target) {
            const text = readFile(name);
            return text === undefined ? undefined : ts.createSourceFile(name, text, target);
        },
        getDefaultLibFileName: () => '/lib.es2017.d.ts',
        getCurrentDirectory: () => '/',
        getCanonicalFileName: name => name,
        useCaseSensitiveFileNames: () => true,
        getNewLine: () => '\n',
        fileExists: name => readFile(name) !== undefined,
        readFile,
        writeFile: (name, text) => { outputs[name] = text; },
    };
    const program = ts.createProgram([...files.keys()], options, host);
    const errors = ts.getPreEmitDiagnostics(program);
    if (errors.length) {
        const diagnostic = errors[0];
        const location = diagnostic.file && diagnostic.file.getLineAndCharacterOfPosition(diagnostic.start);
        return JSON.stringify({error: ts.flattenDiagnosticMessageText(diagnostic.messageText, '\n'),
                               line: location ? location.line + 1 : null});
    }
    program.emit();
    delete outputs['/repo/_contracts.js'];
    return JSON.stringify({outputs});
}
'''

_LOADER = r'''
(rawSources => {
    const parse = JSON.parse, stringify = JSON.stringify;
    const sources = new Map(Object.entries(parse(rawSources)));
    const compiled = new Map(), modules = new Map();
    for (const [path, source] of sources) {
        compiled.set(path, new Function('require', 'module', 'exports', '"use strict";\n' + source));
    }
    const get = Map.prototype.get.bind(modules), set = Map.prototype.set.bind(modules);
    const code = Map.prototype.get.bind(compiled);
    function load(path) {
        const cached = get(path);
        if (cached) return cached.exports;
        const body = code(path);
        if (!body) throw new Error('unknown repository module: ' + path);
        const module = {exports: {}};
        set(path, module);
        body(name => {
            if (typeof name !== 'string' || !/^\.\/[\w-]+(?:\.[jt]s)?$/.test(name)) {
                throw new Error('only sibling repository modules may be required');
            }
            return load('/repo/' + name.slice(2).replace(/(?:\.[jt]s)?$/, '.js'));
        }, module, module.exports);
        return module.exports;
    }
    return (path, entry, rawArgs, identity) => {
        const args = parse(rawArgs);
        const original = identity === null ? undefined : args[identity[0]][identity[1]];
        const call = load(path)[entry];
        if (typeof call !== 'function') throw new Error('missing exported function: ' + entry);
        const result = call(...args);
        return stringify({args, result, undefined: result === undefined, same: result === original});
    };
})
'''

_CHECK = r'''
def check(language, files, tests, contract, compiler_source, loader_source, library):
    import ctypes
    import json
    from pathlib import Path
    import sqlite3
    import sys

    class TypescriptError(Exception):
        pass

    def context(seconds):
        ctypes.CDLL('/runtime/libpthread.so.0')
        sys.path.insert(0, '/runtime')
        try:
            import _quickjs
        finally:
            sys.path.pop(0)
        engine = _quickjs.Context()
        engine.set_memory_limit(128 << 20)
        engine.set_max_stack_size(1 << 20)
        engine.set_time_limit(seconds)
        return engine

    def js_workspace():
        sources = {'/' + name: text for name, text in files.items()}
        if language == 'typescript':
            if contract:
                sources['/repo/_contracts.ts'] = contract
            engine = context(2.5)
            engine.eval(Path('/runtime/typescript.js').read_text(encoding='utf-8'))
            engine.eval(compiler_source)
            compile_workspace = engine.get('compileWorkspace')
            result = json.loads(compile_workspace(json.dumps(sources), Path('/runtime/' + library).read_text(encoding='utf-8')))
            if 'error' in result:
                raise TypescriptError(result['error'], result['line'])
            sources = result['outputs']
            del compile_workspace, engine
        engine = context(1)
        load = engine.eval(loader_source)
        return engine, load(json.dumps(sources))

    def exercise(module, name, args, expected, *, identity=None, undefined=False):
        path = '/repo/' + module[:-3] + '.js'
        payload = json.dumps(args, allow_nan=False)
        index = None if identity is None else engine.parse_json(json.dumps(identity))
        output = json.loads(invoke(path, name, payload, index))
        assert output['undefined'] is undefined, f'{name}: wrong presence of result'
        def canonical(value):
            return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
        actual = output.get('result')
        assert canonical(actual) == canonical(expected), f'{name}: expected {expected!r}, received {actual!r}'
        assert identity is None or output['same'], f'{name}: result must be the original rule'
        assert canonical(output['args']) == canonical(args), f'{name}: input was mutated'

    def badges(accounts, events):
        db = sqlite3.connect(':memory:')
        db.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        db.setconfig(sqlite3.SQLITE_DBCONFIG_TRUSTED_SCHEMA, False)
        db.executescript("""
            CREATE TABLE accounts(account_id TEXT PRIMARY KEY);
            CREATE TABLE badge_events(event_id INTEGER PRIMARY KEY, account_id TEXT NOT NULL,
                                      badge TEXT NOT NULL, recorded_at INTEGER NOT NULL,
                                      action TEXT NOT NULL CHECK(action IN ('grant', 'revoke')));
        """)
        db.executemany('INSERT INTO accounts VALUES (?)', ((name,) for name in accounts))
        db.executemany('INSERT INTO badge_events VALUES (?, ?, ?, ?, ?)', events)
        for path, view in (('active.sql', 'active_badges'), ('summary.sql', 'badge_summary')):
            def authorize(action, first, second, database, source):
                allowed = (action == sqlite3.SQLITE_CREATE_VIEW and first == view and database == 'main'
                           or action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_READ)
                           and first == 'sqlite_master' and database == 'main')
                return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY
            db.set_authorizer(authorize)
            db.execute(files['repo/' + path])
            db.set_authorizer(None)
            assert db.execute('SELECT type FROM sqlite_master WHERE name = ?', (view,)).fetchone() == ('view',), view
        return db

    try:
        if language == 'sql':
            helpers = {'badges': badges}
        else:
            engine, invoke = js_workspace()
            helpers = {'exercise': exercise}
        exec(compile(tests, '<tests>', 'exec'), helpers)
    except TypescriptError as error:
        return False, type(error).__name__, error.args[1], error.args[0][:300]
    except Exception as error:
        line, trace = None, error.__traceback__
        while trace:
            if trace.tb_frame.f_code.co_filename == '<tests>':
                line = trace.tb_lineno
            trace = trace.tb_next
        return False, type(error).__name__, line, str(error)[:300]
    return True, None, None, None
'''


def run_tests(task, files, suite):
    language = task['language']
    names = {'sql': (), 'javascript': (_QUICKJS,), 'typescript': (_QUICKJS, _COMPILER, _TYPES)}[language]
    args = (language, files, task[suite], task.get('typing'), _COMPILE, _LOADER, _TYPES)
    runtime_files = (_PTHREAD, *map(_verified, names)) if names else ()
    result, error = execute(_CHECK, 'check', [encode(args)], runtime_files=runtime_files)
    if error:
        return {'passed': False, 'failure': error}
    passed, kind, line, message = result[0]
    return {'passed': passed, 'exception': kind, 'line': line, 'message': message}


if __name__ == '__main__':
    _prepare_runtime()
