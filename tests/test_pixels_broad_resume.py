import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('broad_resume', ROOT / 'kaggle/pixels_broad/resume.py')
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)
spec = importlib.util.spec_from_file_location('broad_build', ROOT / 'kaggle/pixels_broad/build_kernel.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class ResumeInputsTests(unittest.TestCase):
    def fixture(self, root):
        checkpoint = root / 'previous/pixels-broad/checkpoint.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.touch()
        data = root / 'previous/broad-data'
        data.mkdir()
        for name in ('images.npy', 'index.jsonl', 'manifest.json'):
            (data / name).touch()
        return checkpoint, data

    def test_matching_attached_corpus(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            expected = self.fixture(root)
            self.assertEqual(resume.resume_inputs(root), expected)

    def test_missing_checkpoint_or_data_refuses_fresh_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, 'checkpoint'):
                resume.resume_inputs(root)
            checkpoint, data = self.fixture(root)
            (data / 'images.npy').unlink()
            with self.assertRaisesRegex(RuntimeError, 'refusing a fresh'):
                resume.resume_inputs(root)

    def test_ambiguous_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.fixture(root)
            other = root / 'other/pixels-broad/checkpoint.pt'
            other.parent.mkdir(parents=True)
            other.touch()
            with self.assertRaisesRegex(RuntimeError, 'found 2'):
                resume.resume_inputs(root)

    def test_resume_bundle_attaches_previous_run(self):
        with tempfile.TemporaryDirectory() as temp:
            import json
            out = builder.build(resume_from='keluscorp/kani-pixels-broad-v1', output=Path(temp))
            metadata = json.loads((out / 'kernel-metadata.json').read_text())
            self.assertEqual(metadata['kernel_sources'], ['keluscorp/kani-pixels-broad-v1'])
            self.assertNotEqual(metadata['id'], metadata['kernel_sources'][0])
            script = (out / 'kernel.py').read_text()
            compile(script, str(out / 'kernel.py'), 'exec')
            self.assertIn("'--resume'", script)
            self.assertIn('resume_inputs', script)

    def test_recovery_downloads_complete_files_and_builds_without_attachment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {name: 'https://example.invalid/' + name for name in resume.RECOVERY_FILES}
            def response(*args, **kwargs):
                stream = io.BytesIO(b'recovered')
                stream.headers = {'Content-Length': '9'}
                return stream
            with patch.object(resume.urllib.request, 'urlopen', side_effect=response):
                checkpoint, data = resume.fetch_resume_outputs(files, root / 'broad-data', root / 'checkpoint.pt')
            self.assertEqual(checkpoint.read_bytes(), b'recovered')
            self.assertEqual((data / 'images.npy').read_bytes(), b'recovered')
            out = builder.build('keluscorp/kani-pixels-broad-v1', root, files)
            import json
            self.assertEqual(json.loads((out / 'kernel-metadata.json').read_text())['kernel_sources'], [])
            script = (out / 'kernel.py').read_text()
            compile(script, 'kernel.py', 'exec')
            self.assertIn('checkpoint, data = fetch_resume_outputs(', script)

    def test_truncated_recovery_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            files = {name: 'https://example.invalid/' + name for name in resume.RECOVERY_FILES}
            stream = io.BytesIO(b'short')
            stream.headers = {'Content-Length': '100'}
            with patch.object(resume.urllib.request, 'urlopen', return_value=stream):
                with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                    resume.fetch_resume_outputs(files, root / 'data', root / 'checkpoint.pt')
            self.assertFalse((root / 'checkpoint.pt').exists())


if __name__ == '__main__':
    unittest.main()
