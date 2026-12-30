"""Stage the verified VoltaMax model release without quantizing."""
import argparse
import subprocess

from . import glimmer_download
from ._runtime import ROOT
from .production import TARGET, TARGET_SPEC

RELEASE = {
    'repository': 'zWarhammer/Muse-Glimmer-1.5-30B-VoltaMax-GGUF',
    'revision': '6f641d2a06e2f0bec9ddff30009518a5d555b55c',
}
PROJECTOR = {
    'filename': 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf',
    'bytes': 2055298080,
    'sha256': 'c4710bf65bd1434e801932207a8912944b0b00153c748949fd76b266f7e5eb48',
}


def stage(verify_only=False):
    _, draft, draft_spec = glimmer_download.model_spec('dflash2')
    projector = draft.parents[1] / PROJECTOR['filename']
    glimmer_download._fetch(
        [(RELEASE, TARGET, {**TARGET_SPEC, 'filename': TARGET.name})], verify_only, ROOT, reserve=0)
    # Use the same paths and download lock as the upstream drafter cache.
    glimmer_download._fetch(
        [(RELEASE, draft, draft_spec), (RELEASE, projector, PROJECTOR)], verify_only, ROOT, reserve=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='Verify staged files without downloading')
    args = parser.parse_args()
    try:
        stage(args.verify_only)
    except BlockingIOError as exc:
        parser.exit(1, f'Glimmer download lock is busy: {exc}\n')
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    main()
