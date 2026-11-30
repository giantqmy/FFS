"""Infer rectified RGB/NIR with the two-input graph from make_rgb_nir_onnx.py."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import yaml


def prepare_pair(left_path, right_path, image_size):
    left = cv2.imread(str(left_path), cv2.IMREAD_UNCHANGED)
    right = cv2.imread(str(right_path), cv2.IMREAD_UNCHANGED)
    if left is None or right is None:
        raise ValueError('Cannot read rectified RGB/NIR files')
    if left.dtype != np.uint8 or right.dtype != np.uint8:
        raise ValueError('Expected uint8 0..255 images; convert sensor data with training preprocessing first')
    if left.ndim == 2:
        left = np.repeat(left[..., None], 3, axis=2)
    else:
        left = cv2.cvtColor(left[..., :3], cv2.COLOR_BGR2RGB)
    if right.ndim == 3:
        right = cv2.cvtColor(right[..., :3], cv2.COLOR_BGR2GRAY)
    right = np.repeat(right[..., None], 3, axis=2)
    if left.shape != right.shape:
        raise ValueError('Rectified RGB/NIR sizes must match')
    h, w = left.shape[:2]
    th, tw = image_size
    if h > th or w > tw:
        raise ValueError('Image exceeds exported shape; export a larger graph or rectify/resize externally')
    # Same symmetric replicate padding as FFS InputPadder. Do not stretch or rescale disparity.
    dh, dw = th - h, tw - w
    top, lft = dh // 2, dw // 2
    tensors = []
    for img in (left, right):
        padded = np.pad(img, ((top, dh-top), (lft, dw-lft), (0, 0)), mode='edge')
        tensors.append(np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32))
    return tensors, (top, lft, h, w)


class TensorRTRunner:
    def __init__(self, path):
        import tensorrt as trt
        import torch
        self.torch = torch
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError('Engine cannot be loaded; rebuild on this Orin/TensorRT version')
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        inputs = {n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT}
        outputs = set(names) - inputs
        if inputs != {'left_rgb', 'right_nir'} or outputs != {'disparity'}:
            raise ValueError(f'Wrong engine I/O: {inputs}, {outputs}')
        self.names = names

    def __call__(self, inputs):
        torch, trt = self.torch, self.trt
        tensors = {}
        for name, array in zip(('left_rgb', 'right_nir'), inputs):
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            tensors[name] = torch.from_numpy(array.astype(dtype, copy=False)).to('cuda').contiguous()
            self.context.set_input_shape(name, tuple(tensors[name].shape))
        shape = tuple(self.context.get_tensor_shape('disparity'))
        dtype = torch.from_numpy(np.empty((), dtype=trt.nptype(self.engine.get_tensor_dtype('disparity')))).dtype
        tensors['disparity'] = torch.empty(shape, device='cuda', dtype=dtype)
        for name in self.names:
            self.context.set_tensor_address(name, tensors[name].data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError('TensorRT execution failed')
        # Returning CPU data synchronizes execution before freeing input GPU buffers.
        return tensors['disparity'].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True, help='.onnx or .engine from two-input export')
    p.add_argument('--metadata', type=Path, required=True, help='YAML written alongside exported ONNX')
    p.add_argument('--left-rectified', type=Path, required=True)
    p.add_argument('--right-rectified', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--rectified-fx', type=float, help='Focal length in pixels at current rectified image size')
    p.add_argument('--baseline-m', type=float)
    args = p.parse_args()
    if (args.rectified_fx is None) != (args.baseline_m is None):
        p.error('Provide both --rectified-fx and --baseline-m to save metric depth')
    if args.rectified_fx is not None and (args.rectified_fx <= 0 or args.baseline_m <= 0):
        p.error('Focal length and baseline must be positive')
    metadata = yaml.safe_load(args.metadata.read_text(encoding='utf-8'))
    if metadata.get('inputs') != ['left_rgb', 'right_nir'] or metadata.get('input_range') != [0, 255]:
        raise ValueError('Metadata is not from make_rgb_nir_onnx.py')
    inputs, (top, lft, h, w) = prepare_pair(args.left_rectified, args.right_rectified, metadata['image_size'])
    if args.model.suffix == '.onnx':
        import onnxruntime as ort
        session = ort.InferenceSession(str(args.model), providers=['CPUExecutionProvider'])
        def runner(inputs):
            return session.run(['disparity'], dict(zip(('left_rgb', 'right_nir'), inputs)))[0]
    elif args.model.suffix == '.engine':
        runner = TensorRTRunner(args.model)
    else:
        p.error('--model must end in .onnx or .engine')
    started = time.perf_counter()
    disparity = runner(inputs)[0, 0, top:top+h, lft:lft+w]
    elapsed = time.perf_counter() - started
    valid = np.isfinite(disparity) & (disparity > 0)
    valid &= np.arange(w)[None, :] - disparity >= 0
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / 'disparity_pixels.npy', disparity)
    cv2.imwrite(str(args.output / 'valid_mask.png'), valid.astype(np.uint8)*255)
    if args.rectified_fx is not None:
        depth = np.zeros_like(disparity)
        depth[valid] = args.rectified_fx * args.baseline_m / disparity[valid]
        np.save(args.output / 'depth_meter.npy', depth)
    print(f'Saved {h}x{w} disparity to {args.output}; first inference including transfers: {elapsed:.3f}s')


if __name__ == '__main__':
    main()
