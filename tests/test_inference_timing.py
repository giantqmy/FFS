"""CUDA timing and validation integration checks with a small stereo model."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
from inference_timing import CudaForwardTimer
from test_dolp_input_fusion import TinyStereo


def calibration_data():
    return {
        'image_size': [64, 64], 'alpha': 0.0,
        'K_left': [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
        'K_right': [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
        'dist_left': [0, 0, 0, 0, 0], 'dist_right': [0, 0, 0, 0, 0],
        'R_left_to_right': np.eye(3).tolist(), 'T_left_to_right_m': [-0.1, 0, 0],
    }


class TimingArgumentTests(unittest.TestCase):
    def test_invalid_timing_settings_and_iteration_override(self):
        from infer_rgb_nir_multi_model_val import parse_args
        for options in (['--benchmark-warmup', '-1'], ['--benchmark-repeats', '0'], ['--valid-iters', '0']):
            with self.assertRaises(SystemExit):
                parse_args(['--net', 'RGB/NIR', 'best.pt', *options])
        args = parse_args(['--net', 'RGB/NIR', 'best.pt', '--valid-iters', '8', '--no-previews'])
        self.assertEqual(args.valid_iters, 8)
        self.assertTrue(args.no_previews)
        with self.assertRaises(ValueError):
            CudaForwardTimer('cpu')


@unittest.skipUnless(torch.cuda.is_available(), 'Requires CUDA GPU for real event measurements')
class CudaTimingTests(unittest.TestCase):
    def test_warmup_per_shape_repeats_and_unchanged_predictions(self):
        device = torch.device('cuda:0')
        timer = CudaForwardTimer(device, warmup=2, repeats=3)
        self.assertEqual(timer.summary()['status'], 'not_measured')
        calls = []
        for size in (64, 64, 96):
            inputs = (torch.rand(1, 3, size, size, device=device),)
            def forward():
                calls.append(size)
                return inputs[0].square().mean(1, keepdim=True)
            with torch.inference_mode():
                expected = inputs[0].square().mean(1, keepdim=True)
                actual = timer(forward, inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(len(calls), 2*2 + 3*3)
        summary = timer.summary()
        self.assertEqual((summary['frames'], summary['timed_forwards']), (3, 9))
        self.assertEqual(len(summary['input_shapes']), 2)
        self.assertGreater(summary['gpu_mean_ms'], 0)
        self.assertAlmostEqual(summary['gpu_forward_fps'], 1000/summary['gpu_mean_ms'])
        with self.assertRaises(ValueError):
            timer(lambda: None, (torch.ones(1),))

    def test_pim_pair_uses_same_prediction_with_timer(self):
        from core.input_fusion_ffs import FastFoundationStereoInputPIM
        from infer_rgb_nir_pseudo_val import infer_pair
        from run_demo_rectified import load_calibration
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'calibration.json'
            path.write_text(json.dumps(calibration_data()), encoding='utf-8')
            calibration = load_calibration(path)
            model = FastFoundationStereoInputPIM(TinyStereo(), zero_dolp=True).cuda().eval()
            image = np.random.default_rng(17).integers(0, 255, (64, 64, 3), dtype=np.uint8)
            dolp = image[:, :, 0]
            arguments = (model, image, image, calibration, torch.device('cuda:0'), 2, dolp, dolp)
            expected = infer_pair(*arguments)
            timer = CudaForwardTimer('cuda:0', warmup=1, repeats=2)
            actual = infer_pair(*arguments, forward_runner=timer)
            np.testing.assert_array_equal(actual[2], expected[2])
            np.testing.assert_array_equal(actual[3], expected[3])
            self.assertEqual(len(timer.records[0]['input_shapes']), 4)

    def test_full_validation_writes_speed_and_reuse_does_not_report_cached_fps(self):
        import infer_rgb_nir_multi_model_val as evaluator
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calibration = root/'calibration.json'
            calibration.write_text(json.dumps(calibration_data()), encoding='utf-8')
            base = TinyStereo()
            base.args.mixed_precision = True
            base_path, checkpoint_path = root/'base.pth', root/'best.pt'
            torch.save(base, base_path)
            torch.save({'model': base.state_dict(), 'run_config': {'valid_iters': 2, 'max_disp': 32,
                        'rectification_alpha': 0.0}}, checkpoint_path)
            rgb, nir = root/'rgb.png', root/'nir.png'
            disp, mask, sparse = root/'disp.npy', root/'mask.png', root/'sparse.png'
            rng = np.random.default_rng(17)
            cv2.imwrite(str(rgb), rng.integers(0, 255, (64,64,3), dtype=np.uint8))
            cv2.imwrite(str(nir), rng.integers(0, 255, (64,64), dtype=np.uint8))
            np.save(disp, np.ones((64,64), np.float32))
            cv2.imwrite(str(mask), np.full((64,64), 255, dtype=np.uint8))
            points = np.zeros((64,64), dtype=np.uint16)
            points[32,32] = 256
            cv2.imwrite(str(sparse), points)
            manifest = root/'val.txt'
            manifest.write_text('\t'.join(map(str, ['frame', rgb, nir, disp, mask, sparse]))+'\n', encoding='utf-8')
            output = root/'out'
            arguments = ['evaluate', '--net', 'RGB/NIR', str(checkpoint_path), '--val-manifest', str(manifest),
                         '--base-model', str(base_path), '--calibration-file', str(calibration),
                         '--output-dir', str(output), '--benchmark-warmup', '1', '--benchmark-repeats', '2',
                         '--no-previews']
            with patch.object(sys, 'argv', arguments):
                evaluator.main()
            speed = json.loads((output/'inference_speed.json').read_text())['RGB/NIR']
            metrics = json.loads((output/'metrics.json').read_text())['models']['RGB/NIR']
            self.assertEqual(speed['status'], 'measured')
            self.assertEqual(speed['timed_forwards'], 2)
            self.assertEqual(speed['valid_iters'], 2)
            self.assertGreater(metrics['frames'][0]['gpu_forward_ms'], 0)
            self.assertEqual(len(metrics['frames'][0]['gpu_forward_measurements_ms']), 2)
            self.assertFalse(list((output/'preview').glob('*.png')))
            with patch.object(sys, 'argv', [*arguments, '--reuse-predictions']):
                evaluator.main()
            reused = json.loads((output/'inference_speed.json').read_text())['RGB/NIR']
            reused_metrics = json.loads((output/'metrics.json').read_text())['models']['RGB/NIR']
            self.assertEqual(reused['status'], 'not_measured')
            self.assertNotIn('gpu_forward_fps', reused)
            self.assertEqual(metrics['epe_px'], reused_metrics['epe_px'])
            self.assertEqual(metrics['val_depth_mae_m'], reused_metrics['val_depth_mae_m'])


if __name__ == '__main__':
    unittest.main()
