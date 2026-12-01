"""Export fine-tuned RGB/NIR FFS as a two-image, fixed-shape ONNX graph."""
from __future__ import annotations

import os
os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# TensorRT 8.5 lacks the opset-17 LayerNormalization importer.
DEFAULT_OPSET = 16


def checkpoint_kind(state):
    """Only architectures whose trained inference needs no measured polarization."""
    if 'input_pim_zero_dolp' in state:
        if 'input_fusion_pim' not in state or 'input_fusion_dolp' not in state:
            raise ValueError('Incomplete zero-DoLP input-PIM checkpoint markers')
        return 'input-pim-zero-dolp'
    if any(k.startswith(('base_model.', 'fusion_left.', 'fusion_right.')) for k in state) or any(
        k in state for k in ('input_fusion_dolp', 'input_fusion_pim', 'dual_cost_volume')
    ):
        raise ValueError(
            'This checkpoint requires measured DoLP/AoLP. It cannot be exported faithfully '
            'with only RGB/NIR inputs. Use an intensity-only or trained zero-DoLP checkpoint.'
        )
    return 'intensity-only'


def load_finetuned(checkpoint_path, base_path, device, valid_iters=None, max_disp=None):
    # Import before unpickling so the upstream foundation_stereo_ori aliases exist.
    from core.foundation_stereo import FastFoundationStereo  # noqa: F401
    from core.input_fusion_ffs import FastFoundationStereoInputPIM
    from core.rgb_nir_separate_features import SeparateRGBNIRFeatures

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('model'), dict):
        raise ValueError('Expected best_model.pt/latest.pt containing a model state dict')
    state = checkpoint['model']
    kind = checkpoint_kind(state)
    config = checkpoint.get('run_config', {})
    model = torch.load(base_path, map_location='cpu', weights_only=False)
    if not isinstance(model, nn.Module):
        raise ValueError('--base-model must be the original serialized FFS module')
    base = model
    prefix = ''
    if kind == 'input-pim-zero-dolp':
        model = FastFoundationStereoInputPIM(base, zero_dolp=True)
        prefix = 'base_model.'
    separate = any(k.startswith(prefix + 'feature.rgb_feature.') for k in state)
    if separate:
        base.feature = SeparateRGBNIRFeatures(base.feature)
    # Fail on any missing or unexpected parameter instead of silently exporting pretrained weights.
    model.load_state_dict(state, strict=True)
    trained_max_disp = int(config.get('max_disp', base.args.max_disp))
    if max_disp is not None and max_disp != trained_max_disp:
        raise ValueError(f'Keep trained max_disp={trained_max_disp}; got {max_disp}')
    base.args.max_disp = trained_max_disp
    base.args.valid_iters = int(valid_iters if valid_iters is not None else config.get('valid_iters', 22))
    if base.args.valid_iters < 1:
        raise ValueError('valid-iters must be >= 1')
    base.args.mixed_precision = False
    base.args.low_memory = True
    # FP32 reference and ONNX; TensorRT chooses FP16 tactics later.
    return model.float().to(device).eval(), {
        'architecture': kind, 'separate_encoders': separate,
        'valid_iters': base.args.valid_iters, 'max_disp': trained_max_disp,
        'rectification_alpha': config.get('rectification_alpha'),
    }


class TwoImageFFS(nn.Module):
    def __init__(self, model, *, zero_dolp=False, low_memory=True):
        super().__init__()
        self.model = model
        self.zero_dolp = zero_dolp
        self.low_memory = low_memory

    def forward(self, left_rgb, right_nir):
        options = dict(iters=self.model.args.valid_iters, test_mode=True,
                       optimize_build_volume='pytorch1', low_memory=self.low_memory)
        if self.zero_dolp:
            # Preserve every learned fusion parameter; only the auxiliary input is constant.
            return self.model(left_rgb, right_nir, torch.zeros_like(left_rgb),
                              torch.zeros_like(right_nir), **options)
        return self.model(left_rgb, right_nir, **options)


@contextmanager
def export_cost_volumes(gwc_plugin=False):
    import core.foundation_stereo as fs
    from make_single_onnx import _build_gwc_volume_onnx, _build_concat_volume_onnx
    original = (fs.build_gwc_volume_optimized_pytorch1, fs.build_concat_volume_optimized_pytorch1)
    if gwc_plugin:
        from make_plugin_onnx import FFSGWCVolumeOp

        def build_plugin_gwc(left, right, maxdisp, num_groups, normalize=True):
            # Eager parity uses real GWC, never the custom op's shape placeholder.
            if not torch.onnx.is_in_onnx_export():
                return _build_gwc_volume_onnx(left, right, maxdisp, num_groups, normalize)
            return FFSGWCVolumeOp.apply(left, right, maxdisp, num_groups, int(bool(normalize)))

        fs.build_gwc_volume_optimized_pytorch1 = build_plugin_gwc
    else:
        fs.build_gwc_volume_optimized_pytorch1 = _build_gwc_volume_onnx
    fs.build_concat_volume_optimized_pytorch1 = _build_concat_volume_onnx
    try:
        yield
    finally:
        fs.build_gwc_volume_optimized_pytorch1, fs.build_concat_volume_optimized_pytorch1 = original


def validate_ort(path, inputs, expected, atol, rtol):
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    actual = session.run(['disparity'], {
        name: tensor.detach().cpu().numpy()
        for name, tensor in zip(('left_rgb', 'right_nir'), inputs)
    })[0]
    reference = expected.detach().cpu().numpy()
    np.testing.assert_allclose(actual, reference, atol=atol, rtol=rtol)
    return {'max_abs_error_px': float(np.max(np.abs(actual - reference))),
            'mean_abs_error_px': float(np.mean(np.abs(actual - reference))),
            'atol': atol, 'rtol': rtol}


def check_export_graph(path, opset):
    import onnx
    onnx.checker.check_model(str(path))
    model = onnx.load(str(path), load_external_data=False)
    actual_opset = next(item.version for item in model.opset_import if item.domain in ('', 'ai.onnx'))
    if actual_opset != opset:
        raise RuntimeError(f'Expected ONNX opset {opset}, found {actual_opset}')

    def count_layer_norm(nodes):
        count = 0
        for node in nodes:
            count += node.op_type == 'LayerNormalization'
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    count += count_layer_norm(attribute.g.node)
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    count += sum(count_layer_norm(graph.node) for graph in attribute.graphs)
        return count

    layer_norms = count_layer_norm(model.graph.node)
    layer_norms += sum(count_layer_norm(function.node) for function in model.functions)
    if opset == 16 and layer_norms:
        raise RuntimeError('Opset-16 graph still contains LayerNormalization; TensorRT 8.5 cannot import it')
    return {'opset': actual_opset, 'layer_normalization_nodes': layer_norms}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--base-model', type=Path,
                        default=ROOT / 'weights/23-36-37/model_best_bp2_serialize.pth')
    parser.add_argument('--output', type=Path, required=True, help='Output .onnx path')
    parser.add_argument('--height', type=int, required=True)
    parser.add_argument('--width', type=int, required=True)
    parser.add_argument('--valid-iters', type=int, help='Default: checkpoint training setting')
    parser.add_argument('--max-disp', type=int, help='Must equal checkpoint training setting')
    parser.add_argument('--opset', type=int, choices=(16, 17), default=DEFAULT_OPSET,
                        help='Default 16 for TensorRT 8.5; 17 needs a compatible newer parser')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--verify-ort', action='store_true', help='Compare exported graph with FP32 PyTorch')
    parser.add_argument('--gwc-plugin', action='store_true',
                        help='Export FFSGWCVolume custom node; requires Orin libffs_gwc_plugin.so')
    parser.add_argument('--sampling', choices=('gather', 'grid'), default='gather',
                        help='Refinement sampling: original gather or ONNX GridSample')
    parser.add_argument('--atol', type=float, default=1e-3)
    parser.add_argument('--rtol', type=float, default=1e-3)
    args = parser.parse_args(argv)
    if min(args.height, args.width) < 64 or args.height % 32 or args.width % 32:
        parser.error('height and width must be >= 64 and divisible by 32 (pad images externally)')
    if args.atol < 0 or args.rtol < 0 or not np.isfinite([args.atol, args.rtol]).all():
        parser.error('atol and rtol must be finite and >= 0')
    if args.output.suffix.lower() != '.onnx':
        parser.error('--output must end in .onnx')
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}; choose a new path')
    if args.gwc_plugin and args.verify_ort:
        parser.error('--verify-ort cannot execute the TensorRT GWC custom node; omit it for plugin export')
    import onnx
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model, metadata = load_finetuned(args.checkpoint, args.base_model, device,
                                     args.valid_iters, args.max_disp)
    print(f'Loaded {metadata["architecture"]}; separate_encoders={metadata["separate_encoders"]}; '
          f'iters={metadata["valid_iters"]}; max_disp={metadata["max_disp"]}', flush=True)
    wrapper = TwoImageFFS(model, zero_dolp=metadata['architecture'] == 'input-pim-zero-dolp').eval()
    # The base forward ORs its low_memory argument with args.low_memory.
    # Disable the hidden override so the wrapper selects either path explicitly.
    model.args.low_memory = False
    generator = torch.Generator(device=device).manual_seed(17)
    left = torch.rand(1, 3, args.height, args.width, generator=generator, device=device) * 255
    nir = torch.rand(1, 1, args.height, args.width, generator=generator, device=device) * 255
    inputs = (left, nir.repeat(1, 3, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        reference = wrapper(*inputs)
        if not torch.isfinite(reference).all():
            raise RuntimeError('Nonfinite FP32 reference prediction')
        wrapper.low_memory = args.sampling == 'gather'
        with export_cost_volumes(gwc_plugin=args.gwc_plugin):
            patched = wrapper(*inputs)
            torch.testing.assert_close(patched, reference, atol=args.atol, rtol=args.rtol)
            print(f'Exporting {args.height}x{args.width} -> {args.output}', flush=True)
            torch.onnx.export(wrapper, inputs, str(args.output), opset_version=args.opset,
                              input_names=['left_rgb', 'right_nir'], output_names=['disparity'],
                              do_constant_folding=True, dynamo=False)
    graph_info = check_export_graph(args.output, args.opset)
    exported = onnx.load(str(args.output), load_external_data=False)
    gwc_nodes = [node for node in exported.graph.node if node.op_type == 'FFSGWCVolume']
    if len(gwc_nodes) != int(args.gwc_plugin):
        raise RuntimeError(f'Expected {int(args.gwc_plugin)} GWC plugin nodes, found {len(gwc_nodes)}')
    base = model.base_model if metadata['architecture'] == 'input-pim-zero-dolp' else model
    grid_nodes = sum(node.op_type == 'GridSample' for node in exported.graph.node)
    expected_grid = 2 * int(base.args.corr_levels) * metadata['valid_iters'] if args.sampling == 'grid' else 0
    if grid_nodes != expected_grid:
        raise RuntimeError(f'Expected {expected_grid} GridSample nodes, found {grid_nodes}')
    graph_info.update({'gwc_plugin_nodes': len(gwc_nodes), 'grid_sample_nodes': grid_nodes})
    metadata.update({
        'checkpoint': str(args.checkpoint), 'base_model': str(args.base_model),
        'image_size': [args.height, args.width], 'batch_size': 1, 'opset': args.opset,
        'onnx_graph': graph_info,
        'sampling': args.sampling, 'gwc_plugin': 'FFSGWCVolume v1, namespace empty' if args.gwc_plugin else None,
        'inputs': ['left_rgb', 'right_nir'], 'input_layout': 'NCHW',
        'input_dtype': 'float32', 'input_range': [0, 255],
        'normalization': 'inside graph; do not normalize externally',
        'right_nir_channels': 'grayscale replicated to three channels',
        'rectification': 'external, using training calibration and alpha',
        'output': 'disparity in pixels on input grid; depth = rectified_fx * baseline_m / disparity',
        'cost_volume_pytorch_parity': {
            'max_abs_error_px': float((patched-reference).abs().max().item()),
            'mean_abs_error_px': float((patched-reference).abs().mean().item()),
            'comparison': 'native Gather vs chosen sampling + ONNX-compatible real GWC in PyTorch FP32; CUDA plugin not executed',
            'atol': args.atol, 'rtol': args.rtol,
        }, 'onnx_checker': 'passed',
        'ort_parity': validate_ort(args.output, inputs, reference, args.atol, args.rtol)
                      if args.verify_ort else 'not run',
        'tensorrt_validation': 'not run; build and compare on target Orin',
    })
    args.output.with_suffix('.yaml').write_text(yaml.safe_dump(metadata, allow_unicode=True), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f'ONNX: {args.output}')


if __name__ == '__main__':
    main()
