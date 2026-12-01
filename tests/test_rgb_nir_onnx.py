"""CPU/ORT checks for two-input fine-tuned ONNX export (no training data needed)."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))

from make_rgb_nir_onnx import (
    DEFAULT_OPSET, check_export_graph, checkpoint_kind, load_finetuned, TwoImageFFS, validate_ort,
    export_cost_volumes,
)
from test_dolp_input_fusion import TinyStereo
from core.input_fusion_ffs import FastFoundationStereoInputPIM
from core.rgb_nir_separate_features import SeparateRGBNIRFeatures


class RGBNIRExportTests(unittest.TestCase):
    def test_plugin_context_uses_real_gwc_for_parity_and_custom_node_for_export(self):
        import onnx
        import core.foundation_stereo as fs
        from make_single_onnx import _build_gwc_volume_onnx

        class CostVolume(nn.Module):
            def forward(self, left, right):
                return fs.build_gwc_volume_optimized_pytorch1(left, right, 6, 2, normalize=True)

        original = fs.build_gwc_volume_optimized_pytorch1
        left, right = torch.randn(1, 8, 3, 5), torch.randn(1, 8, 3, 5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gwc.onnx'
            with export_cost_volumes(gwc_plugin=True):
                eager = CostVolume()(left, right)
                torch.testing.assert_close(eager, _build_gwc_volume_onnx(left, right, 6, 2))
                self.assertGreater(eager.abs().sum().item(), 0)  # Not the zero tracing placeholder.
                torch.onnx.export(CostVolume(), (left, right), str(path), opset_version=16,
                                  input_names=['left', 'right'], output_names=['volume'], dynamo=False)
            self.assertIs(fs.build_gwc_volume_optimized_pytorch1, original)
            graph = onnx.load(path)
            onnx.checker.check_model(graph)
            nodes = [n for n in graph.graph.node if n.op_type == 'FFSGWCVolume']
            self.assertEqual(len(nodes), 1)
            self.assertEqual(nodes[0].domain, 'com.nvidia')
            self.assertEqual({a.name: onnx.helper.get_attribute_value(a) for a in nodes[0].attribute},
                             {'max_disp': 6, 'cv_group': 2, 'normalize': 1})

    def test_reject_measured_polarization_and_accept_zero_marker(self):
        self.assertEqual(checkpoint_kind({'feature.rgb_feature.weight': torch.ones(1)}), 'intensity-only')
        for state in ({'base_model.feature.fusion_left.weight': 1},
                      {'dual_cost_volume': True}, {'input_fusion_dolp': True}):
            with self.assertRaises(ValueError):
                checkpoint_kind(state)
        state = {'input_pim_zero_dolp': True, 'input_fusion_pim': True, 'input_fusion_dolp': True}
        self.assertEqual(checkpoint_kind(state), 'input-pim-zero-dolp')

    def test_restore_independent_encoders_and_nonzero_learned_fusion(self):
        with tempfile.TemporaryDirectory() as directory:
            base_path = Path(directory) / 'base.pth'
            checkpoint_path = Path(directory) / 'best.pt'
            torch.save(TinyStereo(), base_path)
            for zero in (False, True):
                model = TinyStereo()
                model.feature = SeparateRGBNIRFeatures(model.feature)
                with torch.no_grad():
                    model.feature.nir_feature.conv.weight.add_(0.5)
                if zero:
                    model = FastFoundationStereoInputPIM(model, zero_dolp=True)
                    nn.init.normal_(model.fusion_left.decoder[-1].weight, std=0.1)
                    nn.init.constant_(model.fusion_right.decoder[-1].bias, 0.3)
                model.eval()
                torch.save({'model': model.state_dict(),
                            'run_config': {'valid_iters': 2, 'max_disp': 32}}, checkpoint_path)
                restored, metadata = load_finetuned(checkpoint_path, base_path, torch.device('cpu'))
                left, right = (torch.rand(1, 3, 64, 64) * 255 for _ in range(2))
                with torch.no_grad():
                    if zero:
                        reference = model(left, right, torch.rand_like(left), torch.rand_like(right), test_mode=True)
                    else:
                        reference = model(left, right, test_mode=True)
                    wrapped = TwoImageFFS(restored, zero_dolp=zero)
                    torch.testing.assert_close(wrapped(left, right), reference, rtol=0, atol=0)
                self.assertTrue(metadata['separate_encoders'])
                with self.assertRaises(ValueError):
                    load_finetuned(checkpoint_path, base_path, torch.device('cpu'), max_disp=64)
                # Exercise the learned zero-DoLP fusion ops in ONNX Runtime, not only Python routing.
                if zero:
                    import onnx
                    output = Path(directory) / 'tiny.onnx'
                    torch.onnx.export(wrapped, (left, right), str(output), opset_version=DEFAULT_OPSET,
                                      input_names=['left_rgb', 'right_nir'], output_names=['disparity'],
                                      dynamo=False)
                    onnx.checker.check_model(str(output))
                    result = validate_ort(output, (left, right), reference, 1e-4, 1e-4)
                    self.assertLess(result['max_abs_error_px'], 1e-3)

    def test_layer_norm_decomposes_for_trt85_and_matches_pytorch(self):
        import numpy as np
        import onnxruntime as ort
        model = nn.LayerNorm(8, eps=1e-6).eval()
        with torch.no_grad():
            model.weight.copy_(torch.linspace(0.5, 1.5, 8))
            model.bias.copy_(torch.linspace(-0.2, 0.3, 8))
        # Include constant and nearly constant features, where epsilon matters most.
        values = torch.randn(2, 4, 8)
        values[0, 0] = 2.0
        values[0, 1] = 2.0 + torch.arange(8)*1e-5
        with tempfile.TemporaryDirectory() as directory:
            for opset in (16, 17):
                path = Path(directory) / f'layer_norm_{opset}.onnx'
                torch.onnx.export(model, values, str(path), opset_version=opset,
                                  input_names=['features'], output_names=['normalized'], dynamo=False)
                info = check_export_graph(path, opset)
                self.assertEqual(info['layer_normalization_nodes'], 0 if opset == 16 else 1)
                session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
                for tensor in (values, torch.randn_like(values)):
                    actual = session.run(None, {'features': tensor.numpy()})[0]
                    with torch.no_grad():
                        expected = model(tensor).numpy()
                    np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=1e-3)
        self.assertEqual(DEFAULT_OPSET, 16)

    def test_preprocessing_matches_rgb_nir_channels_and_padding(self):
        import cv2
        import numpy as np
        from run_rgb_nir_onnx import prepare_pair
        with tempfile.TemporaryDirectory() as directory:
            left_path, right_path = Path(directory)/'left.png', Path(directory)/'right.png'
            left = np.zeros((5, 7, 3), dtype=np.uint8)
            left[:] = [10, 20, 30]  # BGR file -> RGB tensor
            right = np.arange(35, dtype=np.uint8).reshape(5, 7)
            cv2.imwrite(str(left_path), left)
            cv2.imwrite(str(right_path), right)
            tensors, crop = prepare_pair(left_path, right_path, (8, 12))
            self.assertEqual(crop, (1, 2, 5, 7))
            np.testing.assert_array_equal(tensors[0][0, :, 0, 0], [30, 20, 10])
            for channel in range(3):
                np.testing.assert_array_equal(tensors[1][0, channel, 1:6, 2:9], right)
            with self.assertRaises(ValueError):
                prepare_pair(left_path, right_path, (4, 6))
            cv2.imwrite(str(right_path), right.astype(np.uint16)*256)
            with self.assertRaises(ValueError):
                prepare_pair(left_path, right_path, (8, 12))

    def test_shift_cost_volumes_match_native_including_disparities_wider_than_image(self):
        import torch.nn.functional as F
        from make_single_onnx import _build_gwc_volume_onnx, _build_concat_volume_onnx
        left, right = torch.randn(2, 8, 3, 5), torch.randn(2, 8, 3, 5)
        for d in (1, 3, 8):
            native_right = F.pad(right, (d-1, 0)).unfold(3, 5, 1).flip([3]).permute(0, 1, 3, 2, 4)
            native_left = left.unsqueeze(2).expand(2, 8, d, 3, 5)
            expected = torch.cat((native_left, native_right), dim=1)
            torch.testing.assert_close(_build_concat_volume_onnx(left, right, d), expected, rtol=0, atol=0)
            for normalize in (False, True):
                l = native_left.reshape(2, 2, 4, d, 3, 5)
                r = native_right.reshape(2, 2, 4, d, 3, 5)
                if normalize:
                    l, r = F.normalize(l, dim=2), F.normalize(r, dim=2)
                torch.testing.assert_close(_build_gwc_volume_onnx(left, right, d, 2, normalize),
                                           (l*r).sum(2), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
