import argparse
import logging
import os
import sys

os.environ['TORCH_COMPILE_DISABLE'] = '1'
os.environ['TORCHDYNAMO_DISABLE'] = '1'

code_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f'{code_dir}/../')


def build_parser():
    parser = argparse.ArgumentParser(
        description='Export Fast-FoundationStereo as one ONNX with an FFSGWCVolume TensorRT plugin node')
    parser.add_argument('--model_dir', type=str,
                        default=f'{code_dir}/../weights/23-36-37/model_best_bp2_serialize.pth')
    parser.add_argument('--save_path', type=str, default=f'{code_dir}/../output_plugin_onnx')
    parser.add_argument('--height', type=int, default=608)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--valid_iters', type=int, default=8)
    parser.add_argument('--max_disp', type=int, default=192)
    parser.add_argument('--opset', type=int, choices=(16, 17), default=16,
                        help='Use opset 16 for JetPack 5 / TensorRT 8.5 compatibility')
    parser.add_argument('--onnx_name', type=str, default='fast_foundationstereo_plugin.onnx')
    parser.add_argument('--sampling', choices=('gather', 'grid'), default='gather',
                        help='Refinement sampling: gather (previous default) or ONNX GridSample')
    parser.add_argument('--verify-sampling', action='store_true',
                        help='Compare both sampling paths with real GWC in PyTorch FP32 before export')
    return parser


if any(arg in ('-h', '--help') for arg in sys.argv[1:]):
    build_parser().print_help()
    sys.exit(0)

import torch
import torch.nn as nn
import yaml
from omegaconf import OmegaConf
from torch.onnx import symbolic_helper

from core.foundation_stereo import TrtFeatureRunner, TrtPostRunner


class FFSGWCVolumeOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features_left_04, features_right_04, max_disp, cv_group, normalize):
        # ONNX export only needs a tensor with the correct static shape here.
        # symbolic() emits the TensorRT plugin node that computes the real volume.
        batch, _, height, width = features_left_04.shape
        return features_left_04.new_zeros(
            (batch, int(cv_group), int(max_disp), height, width)
        )

    @staticmethod
    def symbolic(g, features_left_04, features_right_04, max_disp, cv_group, normalize):
        def as_int(value):
            if isinstance(value, int):
                return value
            return symbolic_helper._parse_arg(value, 'i')

        max_disp = as_int(max_disp)
        cv_group = as_int(cv_group)
        normalize = as_int(normalize)
        out = g.op(
            'com.nvidia::FFSGWCVolume',
            features_left_04,
            features_right_04,
            max_disp_i=int(max_disp),
            cv_group_i=int(cv_group),
            normalize_i=int(normalize),
        )
        sizes = features_left_04.type().sizes()
        if sizes is not None and len(sizes) == 4:
            out.setType(features_left_04.type().with_sizes(
                [sizes[0], int(cv_group), int(max_disp), sizes[2], sizes[3]]))
        return out


class FastFoundationStereoPluginOnnx(nn.Module):
    def __init__(self, model, max_disp_levels, cv_group, normalize, sampling='gather'):
        super().__init__()
        self.feature_runner = TrtFeatureRunner(model)
        self.post_runner = TrtPostRunner(model, low_memory=(sampling == 'gather'))
        self.max_disp_levels = int(max_disp_levels)
        self.cv_group = int(cv_group)
        self.normalize = int(bool(normalize))

    @torch.no_grad()
    def forward(self, left, right):
        features_left_04, features_left_08, features_left_16, features_left_32, features_right_04, stem_2x = (
            self.feature_runner(left, right)
        )
        gwc_volume = FFSGWCVolumeOp.apply(
            features_left_04,
            features_right_04,
            self.max_disp_levels,
            self.cv_group,
            self.normalize,
        )
        disp = self.post_runner(
            features_left_04.float(),
            features_left_08.float(),
            features_left_16.float(),
            features_left_32.float(),
            features_right_04.float(),
            stem_2x.float(),
            gwc_volume.float(),
        )
        return disp


@torch.no_grad()
def verify_sampling(wrapper, left, right):
    # The custom autograd function above returns a shape placeholder, not GWC.
    # Verification must use actual correlation values so it tests real outputs.
    from core.submodule import build_gwc_volume_optimized_pytorch1
    post = wrapper.post_runner
    old_precision = post.args.mixed_precision
    old_sampling = post.low_memory
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_deterministic = torch.backends.cudnn.deterministic
    old_benchmark = torch.backends.cudnn.benchmark
    try:
        post.args.mixed_precision = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        features = tuple(t.float() for t in wrapper.feature_runner(left, right))
        gwc = build_gwc_volume_optimized_pytorch1(
            features[0], features[4], wrapper.max_disp_levels,
            wrapper.cv_group, normalize=bool(wrapper.normalize))
        post.low_memory = True
        gather = post(*features, gwc).float()
        post.low_memory = False
        grid = post(*features, gwc).float()
        error = (gather - grid).abs()
        torch.testing.assert_close(grid, gather, atol=0.002, rtol=0.001)
        result = {'max_abs_error_px': error.max().item(),
                  'mean_abs_error_px': error.mean().item(),
                  'atol': 0.002, 'rtol': 0.001, 'precision': 'PyTorch FP32',
                  'inputs': 'random raw 0..255 stereo; real GWC; not TensorRT plugin validation'}
        logging.info('Sampling parity passed: %s', result)
        return result
    finally:
        post.args.mixed_precision = old_precision
        post.low_memory = old_sampling
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.backends.cudnn.deterministic = old_deterministic
        torch.backends.cudnn.benchmark = old_benchmark


if __name__ == '__main__':
    args = build_parser().parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    assert args.height % 32 == 0 and args.width % 32 == 0, 'height and width must be divisible by 32'
    assert args.max_disp > 0 and args.max_disp % 4 == 0, 'max_disp must be a positive multiple of 4'
    os.makedirs(args.save_path, exist_ok=True)
    torch.autograd.set_grad_enabled(False)

    logging.info('Loading model: %s', args.model_dir)
    model = torch.load(args.model_dir, map_location='cpu', weights_only=False)
    model.args.max_disp = args.max_disp
    model.args.valid_iters = args.valid_iters
    model.cuda().eval()

    cv_group = int(getattr(model, 'cv_group', getattr(model.args, 'cv_group', 8)))
    normalize = bool(getattr(model.args, 'normalize', True))
    wrapper = FastFoundationStereoPluginOnnx(
        model,
        max_disp_levels=args.max_disp // 4,
        cv_group=cv_group,
        normalize=normalize,
        sampling=args.sampling,
    ).cuda().eval()

    torch.manual_seed(0)
    left = torch.rand(1, 3, args.height, args.width, device='cuda').float() * 255
    right = torch.rand(1, 3, args.height, args.width, device='cuda').float() * 255

    parity = verify_sampling(wrapper, left, right) if args.verify_sampling else 'not run'

    onnx_name = args.onnx_name if args.onnx_name.endswith('.onnx') else f'{args.onnx_name}.onnx'
    onnx_path = os.path.join(args.save_path, onnx_name)
    logging.info('Exporting plugin ONNX: %s', onnx_path)

    torch.onnx.export(
        wrapper,
        (left, right),
        onnx_path,
        opset_version=args.opset,
        input_names=['left_rgb', 'right_nir'],
        output_names=['disparity'],
        do_constant_folding=True,
        dynamo=False,
    )

    cfg = OmegaConf.to_container(model.args)
    cfg['image_size'] = [args.height, args.width]
    cfg['opset'] = args.opset
    cfg['sampling'] = args.sampling
    cfg['sampling_pytorch_parity'] = parity
    cfg['batch_size'] = 1
    cfg['inputs'] = ['left_rgb', 'right_nir']
    cfg['input_layout'] = 'NCHW'
    cfg['input_dtype'] = 'float32'
    cfg['input_range'] = [0, 255]
    cfg['normalization'] = 'inside graph; do not normalize externally'
    cfg['right_nir_channels'] = 'grayscale replicated to three channels'
    cfg['rectification'] = 'external, using camera calibration before inference'
    cfg['input_names'] = ['left_rgb', 'right_nir']
    cfg['output_name'] = 'disparity'
    cfg['gwc_plugin'] = 'FFSGWCVolume v1'
    cfg['cv_group'] = cv_group
    cfg['normalize'] = normalize
    with open(os.path.join(args.save_path, 'onnx.yaml'), 'w') as f:
        yaml.safe_dump(cfg, f)

    logging.info('ONNX model: %s', onnx_path)
    logging.info('Config    : %s', os.path.join(args.save_path, 'onnx.yaml'))
    import onnx
    graph = onnx.load(onnx_path)
    plugin_nodes = [node for node in graph.graph.node
                    if node.op_type == 'FFSGWCVolume' and node.domain == 'com.nvidia']
    if len(plugin_nodes) != 1:
        raise RuntimeError(f'Expected exactly one FFSGWCVolume node, found {len(plugin_nodes)}')
    if args.opset == 16 and any(node.op_type == 'LayerNormalization' for node in graph.graph.node):
        raise RuntimeError('opset 16 export unexpectedly contains LayerNormalization')
    grid_nodes = sum(node.op_type == 'GridSample' for node in graph.graph.node)
    expected_grid_nodes = 2 * int(model.args.corr_levels) * args.valid_iters if args.sampling == 'grid' else 0
    if grid_nodes != expected_grid_nodes:
        raise RuntimeError(f'Expected {expected_grid_nodes} GridSample nodes, found {grid_nodes}')
    onnx.checker.check_model(graph)
    logging.info('Verified ONNX: opset=%d, FFSGWCVolume nodes=%d', args.opset, len(plugin_nodes))
    logging.info('Sampling=%s, GridSample nodes=%d', args.sampling, grid_nodes)
    logging.info('Copy the ONNX and YAML to the Orin, then follow the GWC plugin build steps in the ffs_cpp README.')
