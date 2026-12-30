import argparse
import fcntl
import json
import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

from ._runtime import RESERVE, ROOT, verify

NAMES = ('dflash2', 'bf16')


def model_spec(name):
    manifest = json.loads((ROOT / 'config/glimmer-models.json').read_text())
    metadata = manifest.pop('models')[name]
    folder = ROOT / 'models' / manifest['repository'].split('/')[-1] / manifest['revision']
    return manifest, folder / metadata['filename'], metadata


def _check_storage(folder, ai):
    if not folder.resolve().is_relative_to(ai.resolve()):
        raise ValueError(f'{folder}: model storage must be under {ai}')
    ancestor = folder
    while not ancestor.exists():
        ancestor = ancestor.parent
    if ancestor.stat().st_dev != ai.stat().st_dev:
        raise ValueError(f'{folder}: model storage must be on the {ai} filesystem')


def _size(path, *, partial=False):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or (partial and info.st_nlink != 1):
        raise ValueError(f'{path}: expected a regular {"unlinked-to-other-files " if partial else ""}file')
    return info.st_size


def _download(spec, path, metadata, partial, offset):
    url = (f'https://huggingface.co/{spec["repository"]}/resolve/{spec["revision"]}/'
           f'{metadata["filename"]}?download=true')
    for attempt in range(1, 7):
        if offset == metadata['bytes']:
            break
        print(f'{path.name}: download attempt {attempt}, offset {offset}', flush=True)
        proc = subprocess.run(['curl', '--silent', '--show-error', '--fail', '--location', '--connect-timeout', '20',
                               '--proto', '=https', '--proto-redir', '=https', '--speed-time', '120',
                               '--speed-limit', '16384', '--continue-at', '-', '--output', str(partial), url], check=False)
        offset = _size(partial, partial=True) or 0
        if offset == metadata['bytes']:
            break
        if offset > metadata['bytes']:
            raise ValueError(f'{partial}: larger than the pinned artifact')
        if attempt == 6:
            proc.check_returncode()
            break
        time.sleep(min(2**attempt, 30))
    verify(partial, metadata)
    os.link(partial, path)  # Atomic publication without replacing an existing destination.
    partial.unlink()


def _fetch(entries, verify_only, ai, *, reserve=RESERVE):
    _, first_path, first_metadata = entries[0]
    folder = first_path.parents[len(Path(first_metadata['filename']).parts) - 1]
    _check_storage(folder, ai)
    for _, path, _ in entries:
        _check_storage(path.parent, ai)
    folder.mkdir(parents=True, exist_ok=True)
    fd = os.open(folder / '.download.lock', os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'wb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = []
        for spec, path, metadata in entries:
            if _size(path) is not None or verify_only:
                verify(path, metadata)
                continue
            partial = path.with_suffix('.part')
            offset = _size(partial, partial=True) or 0
            if offset > metadata['bytes']:
                raise ValueError(f'{partial}: larger than the pinned artifact')
            pending.append((spec, path, metadata, partial, offset))
        needed = sum(metadata['bytes'] - offset for _, _, metadata, _, offset in pending)
        if pending and shutil.disk_usage(folder).free < needed + reserve:
            headroom = f' plus the {reserve // 2**30} GiB reserve' if reserve else ''
            raise ValueError(f'Download needs {needed} more bytes{headroom}')
        for spec, path, metadata, partial, offset in pending:
            path.parent.mkdir(parents=True, exist_ok=True)
            _download(spec, path, metadata, partial, offset)
        if reserve and shutil.disk_usage(folder).free < reserve:
            raise ValueError(f'Free storage has fallen below the {reserve // 2**30} GiB reserve')


def main():
    parser = argparse.ArgumentParser(description='Fetch pinned original Muse Glimmer 1.5 artifacts.')
    parser.add_argument('models', choices=NAMES, nargs='+')
    parser.add_argument('--verify-only', action='store_true', help='Verify existing files without downloading')
    parser.add_argument('--storage-root', type=Path, default=ROOT,
                        help='Require model paths to stay on this filesystem (default: checkout)')
    args = parser.parse_args()
    entries = [model_spec(name) for name in dict.fromkeys(args.models)]
    try:
        _fetch(entries, args.verify_only, args.storage_root)
    except BlockingIOError as exc:
        parser.exit(1, f'Glimmer download lock is busy: {exc}\n')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
