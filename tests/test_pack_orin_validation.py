"""Portable dataset copying: no CUDA, PyTorch or source dataset required."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/pack_orin_validation.py'
spec = importlib.util.spec_from_file_location('pack_orin_validation', SCRIPT)
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


class PortableBundleTest(unittest.TestCase):
    def fixture(self, root, schema=6):
        source = root / '源目录 with spaces'
        source.mkdir()
        calibration = source / 'calibration.json'
        calibration.write_text(json.dumps({
            'image_size': [640, 512], 'alpha': 0.9,
            'K_left': [], 'K_right': [], 'dist_left': [], 'dist_right': [],
            'R_left_to_right': [], 'T_left_to_right_m': [],
        }), encoding='utf-8')
        pseudo = source / 'pseudo'
        pseudo.mkdir()
        (pseudo / 'metadata.json').write_text(json.dumps({
            'alpha': 0.0, 'P_left': [[1]], 'P_right': [[2]],
        }), encoding='utf-8')
        lines = []
        for key in ('frame_b', 'frame_a'):
            values = [key]
            for name in pack.SCHEMAS[schema][1:]:
                directory = pseudo / 'disparity_left_npy' if name == 'disparity' else source / name
                # Same basename in different frames tests destination collision handling.
                path = directory / key / 'same.png' if name != 'disparity' else directory / (key + '.npy')
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((key + ':' + name + ':原样\x00').encode('utf-8'))
                values.append(path.relative_to(source).as_posix())
            lines.append('\t'.join(values))
        manifest = source / 'val.txt'
        manifest.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
        return source, manifest, calibration

    def args(self, manifest, calibration, output, *extra):
        return pack.build_parser().parse_args([
            '--val-manifest', str(manifest), '--calibration-file', str(calibration),
            '--output', str(output), *extra])

    def test_exact_copy_relocation_archive_and_cpp_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, manifest, calibration = self.fixture(root)
            # Geometry metadata is two parents above the source disparity files.
            args = self.args(manifest, calibration, root / 'bundle', '--archive')
            pack.package(args)
            relocated = root / 'moved_bundle'
            shutil.move(args.output, relocated)
            bundle = json.loads((relocated / 'bundle.json').read_text(encoding='utf-8'))
            self.assertEqual([s['key'] for s in bundle['samples']], ['frame_b', 'frame_a'])
            self.assertEqual(json.loads((relocated / 'calibration.json').read_text())['alpha'], 0)
            for entry in bundle['files']:
                data = (relocated / entry['path']).read_bytes()
                self.assertEqual(data, Path(entry['source']).read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry['sha256'])
            for sample in bundle['samples']:
                cfg_path = relocated / sample['cpp_config']
                cfg = json.loads(cfg_path.read_text())
                self.assertTrue((cfg_path.parent / cfg['left']).is_file())
                self.assertTrue((cfg_path.parent / cfg['right']).is_file())
                self.assertTrue((cfg_path.parent / cfg['calibration']).is_file())
                self.assertFalse(cfg['input_rectified'])
            readback, _ = pack.read_samples(relocated / 'val.txt')
            self.assertEqual(len(readback), 2)
            self.assertTrue(all(s['sparse_gt_depth'].is_file() for s in readback))
            compile((relocated / 'run_ffs_cpp.py').read_text(encoding='utf-8'), 'runner', 'exec')
            with tarfile.open(root / 'bundle.tar.gz') as archive:
                self.assertIn('bundle/bundle.json', archive.getnames())
            # Refuse mixing an old bundle with a newly selected split.
            with self.assertRaises(FileExistsError):
                pack.package(self.args(manifest, calibration, relocated))

    def test_missing_label_and_alpha_mismatch_fail_before_copy(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, manifest, calibration = self.fixture(root)
            output = root / 'bundle'
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                pack.package(self.args(manifest, calibration, output, '--alpha', '0.5'))
            samples, _ = pack.read_samples(manifest)
            samples[-1]['sparse_gt_depth'].unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'nothing copied'):
                pack.package(self.args(manifest, calibration, output))
            self.assertFalse(output.exists())

    def test_polar_fields_and_dry_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, manifest, calibration = self.fixture(root, schema=10)
            output = root / 'bundle'
            summary = pack.package(self.args(manifest, calibration, output, '--dry-run'))
            self.assertEqual(summary['samples'], 2)
            self.assertFalse(output.exists())
            pack.package(self.args(manifest, calibration, output))
            samples, schema = pack.read_samples(output / 'val.txt')
            self.assertEqual(len(schema), 10)
            self.assertTrue(samples[0]['nir_aolp'].is_file())

    def test_optional_reference_predictions_are_separate_from_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, manifest, calibration = self.fixture(root)
            ref = root / 'reference_model'
            for key in ('frame_b', 'frame_a'):
                for folder, suffix in (('disparity_npy', '_disp_px.npy'),
                                       ('depth_npy', '_depth_m.npy'), ('valid_mask', '_valid.png')):
                    path = ref / folder / (key + suffix)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b'server prediction')
            output = root / 'bundle'
            pack.package(self.args(manifest, calibration, output, '--reference-dir', str(ref)))
            bundle = json.loads((output / 'bundle.json').read_text(encoding='utf-8'))
            for sample in bundle['samples']:
                self.assertTrue(sample['disparity'].startswith('labels/'))
                prediction = output / sample['reference']['disparity']
                self.assertTrue(sample['reference']['disparity'].startswith('reference/'))
                self.assertEqual(prediction.read_bytes(), b'server prediction')

    def test_duplicate_keys_and_parent_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, manifest, _ = self.fixture(root)
            lines = manifest.read_text(encoding='utf-8-sig').splitlines()
            manifest.write_text(lines[0] + '\n' + lines[0] + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                pack.read_samples(manifest)
            manifest.write_text('../bad\t' + '\t'.join(['path'] * 5), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'unsafe'):
                pack.read_samples(manifest)


if __name__ == '__main__':
    unittest.main()
