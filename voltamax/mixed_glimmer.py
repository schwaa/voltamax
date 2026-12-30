import argparse
from contextlib import redirect_stdout
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import glimmer_download
from ._runtime import RESERVE, ROOT, verify

ATTENTION = r'^blk\.[0-9]+\.attn_(q|k|v|qkv|output|gate|qkv_gate)\.weight$'
FILENAME = 'Muse-Glimmer-1.5-30B-VM-Q6-Q8.gguf'


def _directory(name, storage_root):
    derived = ROOT / 'models' / 'derived'
    directory = derived / name
    if directory.parent != derived or directory.name == '..' or directory.is_symlink():
        raise ValueError('Mixed quant requires a real output directory under models/derived')
    glimmer_download._check_storage(directory, storage_root)
    return directory


def _verify_mixed(name, storage_root, expected_sha256):
    directory = _directory(name, storage_root)
    manifest = directory / 'manifest.json'
    if glimmer_download._size(manifest) is None:
        raise ValueError(f'{manifest}: missing mixed quant manifest')
    details = json.loads(manifest.read_text())
    _, _, bf16 = glimmer_download.model_spec('bf16')
    if (not isinstance(details, dict) or details.get('filename') != FILENAME or
            details.get('source_sha256') != bf16['sha256'] or
            type(details.get('bytes')) is not int or details['bytes'] <= 0 or
            not isinstance(details.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', details['sha256'])):
        raise ValueError(f'{manifest}: invalid mixed quant provenance')
    if expected_sha256 is not None and details['sha256'] != expected_sha256:
        raise ValueError(f'{manifest}: SHA-256 does not match the pinned mixed quant')
    target = directory / FILENAME
    if glimmer_download._size(target) is None:
        raise ValueError(f'{target}: missing mixed quant')
    verify(target, details)
    return manifest


def quantize(name, threads, *, quantizer, storage_root=ROOT, expected_sha256=None):
    _, source, details = glimmer_download.model_spec('bf16')
    if not quantizer.is_file():
        raise ValueError(f'Build the pinned CPU llama-quantize executable first: {quantizer} is missing')
    directory = _directory(name, storage_root)
    if directory.exists():
        raise ValueError(f'{directory}: refusing to overwrite existing mixed quant output')
    if shutil.disk_usage(storage_root).free < RESERVE + details['bytes']:
        raise ValueError('Insufficient storage above the 100 GiB reserve')
    glimmer_download._check_storage(source.parent, storage_root)
    if glimmer_download._size(source) is None:
        raise ValueError(f'{source}: missing pinned BF16 input')
    verify(source, details)
    directory.mkdir(parents=True)
    pending = directory / 'pending.gguf'
    target = directory / FILENAME
    argv = [str(quantizer), '--pure', '--output-tensor-type', 'q8_0', '--token-embedding-type', 'q8_0',
            '--tensor-type', f'{ATTENTION}=q8_0', '--max-buffer-size', '256',
            str(source), str(pending), 'Q6_K', str(threads)]
    with (directory / 'quantize.log').open('x') as output:
        subprocess.run(argv, stdout=output, stderr=subprocess.STDOUT, check=True)
    with pending.open('rb') as output:
        if output.read(4) != b'GGUF':
            raise ValueError('Quantizer did not emit a GGUF file')
        output.seek(0)
        digest = hashlib.file_digest(output, 'sha256').hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f'{pending}: SHA-256 mismatch: {digest}; expected {expected_sha256}')
    size = pending.stat().st_size
    pending.rename(target)
    manifest = directory / 'manifest.json'
    with manifest.open('x') as output:
        json.dump({'filename': target.name, 'bytes': size, 'sha256': digest, 'source_sha256': details['sha256'],
                   'argv': argv}, output, indent=2)
        output.write('\n')
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--threads', type=int, default=6, choices=range(1, 13))
    parser.add_argument('--storage-root', type=Path, default=ROOT,
                        help='Require model paths to stay on this filesystem (default: checkout)')
    parser.add_argument('--quantizer', type=lambda path: Path(path).absolute(),
                        help='Path to the pinned CPU llama-quantize executable (required to quantize)')
    parser.add_argument('--verify-only', action='store_true', help='Verify an existing mixed quant and its manifest')
    parser.add_argument('--expected-sha256', help='Require this exact mixed output SHA-256')
    args = parser.parse_args()
    if not args.verify_only and args.quantizer is None:
        parser.error('--quantizer is required unless --verify-only is set')
    if not re.fullmatch('[A-Za-z0-9_-]+', args.name):
        parser.error('name must contain only ASCII letters, digits, dashes and underscores')
    if args.expected_sha256 is not None and not re.fullmatch('[0-9a-f]{64}', args.expected_sha256):
        parser.error('--expected-sha256 must be 64 lowercase hexadecimal digits')
    try:
        with redirect_stdout(sys.stderr):
            if args.verify_only:
                manifest = _verify_mixed(args.name, args.storage_root, args.expected_sha256)
            else:
                manifest = quantize(args.name, args.threads, storage_root=args.storage_root,
                                    quantizer=args.quantizer, expected_sha256=args.expected_sha256)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f'{exc}\n')
    print(manifest)


if __name__ == '__main__':
    main()
