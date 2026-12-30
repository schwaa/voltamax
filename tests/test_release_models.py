import hashlib
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from voltamax import release_models as release
from voltamax.glimmer_download import model_spec


class ReleaseModelsTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        _, draft_path, draft_spec = model_spec('dflash2')
        self.target = root / release.TARGET.relative_to(release.ROOT)
        self.draft = root / draft_path.relative_to(release.ROOT)
        self.projector = self.draft.parents[1] / release.PROJECTOR['filename']
        self.files = {self.target: b'target GGUF', self.draft: b'draft GGUF', self.projector: b'projector GGUF'}

        def spec(path, filename):
            payload = self.files[path]
            return {'filename': filename, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}

        self.enterContext(patch.multiple(release, ROOT=root, TARGET=self.target,
                                        TARGET_SPEC=spec(self.target, self.target.name),
                                        PROJECTOR=spec(self.projector, self.projector.name)))
        self.enterContext(patch.object(release.glimmer_download, 'model_spec', return_value=(
            None, self.draft, spec(self.draft, draft_spec['filename']))))
        self.download = self.enterContext(patch.object(release.glimmer_download.subprocess, 'run'))

    def seed(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def test_published_package_resumes_and_preserves_existing_draft(self):
        self.seed(self.draft, self.files[self.draft])
        draft_inode = self.draft.stat().st_ino
        target_partial = self.target.with_suffix('.part')
        self.seed(target_partial, self.files[self.target][:3])
        downloads = []

        def curl(args, **kwargs):
            partial = Path(args[args.index('--output') + 1])
            offset = partial.stat().st_size if partial.exists() else 0
            downloads.append((args[-1], offset))
            with partial.open('ab') as stream:
                stream.write(self.files[partial.with_suffix('.gguf')][offset:])
            return subprocess.CompletedProcess(args, 0)

        self.download.side_effect = curl
        release.stage()
        base = f'https://huggingface.co/{release.RELEASE["repository"]}/resolve/{release.RELEASE["revision"]}'
        self.assertEqual(downloads, [(f'{base}/{self.target.name}?download=true', 3),
                                     (f'{base}/{self.projector.name}?download=true', 0)])
        for path, data in self.files.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertFalse(path.with_suffix('.part').exists())
        self.assertEqual(self.draft.stat().st_ino, draft_inode)
        self.download.reset_mock()
        release.stage()
        self.download.assert_not_called()

    def test_wrong_digest_prevents_publication(self):
        self.seed(self.target, self.files[self.target])
        draft_partial = self.draft.with_suffix('.part')
        payload = self.files[self.draft]
        self.seed(draft_partial, b'!' * len(payload))
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            release.stage()
        self.assertFalse(self.draft.exists())
        self.assertFalse(self.projector.exists())
        self.download.assert_not_called()

    def test_installed_same_size_corruption_is_not_silently_overwritten(self):
        data = b'!' * len(self.files[self.target])
        self.seed(self.target, data)
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            release.stage()
        self.assertEqual(self.target.read_bytes(), data)
        self.download.assert_not_called()

    def test_verify_only_does_not_fetch_missing_files(self):
        self.seed(self.target, self.files[self.target])
        with self.assertRaises(FileNotFoundError):
            release.stage(verify_only=True)
        self.download.assert_not_called()


if __name__ == '__main__':
    unittest.main()
