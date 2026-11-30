"""Warm up and time model forwards whose inputs already reside on a CUDA device."""
from __future__ import annotations

from collections import Counter
from time import perf_counter

import numpy as np
import torch


class CudaForwardTimer:
    """One timer per model. Runs under the caller's inference/autocast context.

    Each distinct input shape gets untimed warmup forwards before its first sample.
    CUDA events measure the forward interval on the current stream; synchronized
    host time is recorded separately. Neither includes input preparation or D2H.
    """

    def __init__(self, device, warmup=10, repeats=1):
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('CUDA timing requires a CUDA device')
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        if warmup < 0 or repeats < 1:
            raise ValueError('Require warmup >= 0 and repeats >= 1')
        self.warmup = warmup
        self.repeats = repeats
        self.warmed_shapes = set()
        self.records = []
        self._events = None

    def __call__(self, forward, inputs):
        if not inputs or any(tensor.device != self.device for tensor in inputs):
            raise ValueError('All model inputs must already be on the timer CUDA device')
        signature = tuple((tuple(tensor.shape), str(tensor.dtype)) for tensor in inputs)
        with torch.cuda.device(self.device):
            if self._events is None:
                self._events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                # CUDA events are initialized lazily; keep their first-use overhead untimed.
                stream = torch.cuda.current_stream(self.device)
                for event in self._events:
                    event.record(stream)
                self._events[-1].synchronize()
            if signature not in self.warmed_shapes:
                for _ in range(self.warmup):
                    forward()
                self.warmed_shapes.add(signature)
            # Finish padding, H2D and warmup before starting the forward measurement.
            torch.cuda.synchronize(self.device)
            start, end = self._events
            stream = torch.cuda.current_stream(self.device)
            gpu_times, host_times = [], []
            prediction = None
            for _ in range(self.repeats):
                start.record(stream)
                began = perf_counter()
                prediction = forward()
                end.record(stream)
                end.synchronize()
                host_times.append((perf_counter() - began) * 1000.0)
                gpu_times.append(float(start.elapsed_time(end)))
        if any(not np.isfinite(value) or value <= 0 for value in gpu_times):
            raise RuntimeError('Invalid CUDA event measurement')
        self.records.append({
            'input_shapes': [list(tensor.shape) for tensor in inputs],
            'gpu_forward_ms': gpu_times,
            'host_forward_ms': host_times,
        })
        return prediction

    def summary(self):
        if not self.records:
            return {'status': 'not_measured', 'reason': 'no model forwards were measured'}
        gpu = np.asarray([value for record in self.records for value in record['gpu_forward_ms']])
        host = np.asarray([value for record in self.records for value in record['host_forward_ms']])
        shapes = Counter(tuple(tuple(shape) for shape in record['input_shapes']) for record in self.records)
        return {
            'status': 'measured', 'backend': 'pytorch', 'device': str(self.device),
            'gpu_name': torch.cuda.get_device_name(self.device),
            'pytorch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
            'autocast_dtype': 'float16', 'batch_size': 1,
            'frames': len(self.records), 'timed_forwards': int(gpu.size),
            'warmup_per_input_shape': self.warmup, 'repeats_per_frame': self.repeats,
            'gpu_mean_ms': float(gpu.mean()), 'gpu_median_ms': float(np.median(gpu)),
            'gpu_p90_ms': float(np.percentile(gpu, 90)), 'gpu_p95_ms': float(np.percentile(gpu, 95)),
            'gpu_min_ms': float(gpu.min()), 'gpu_max_ms': float(gpu.max()),
            'gpu_forward_fps': float(1000.0 / gpu.mean()),
            'host_forward_mean_ms': float(host.mean()),
            'input_shapes': [{'tensors': [list(shape) for shape in signature], 'frames': count}
                             for signature, count in shapes.items()],
            'timing_scope': 'CUDA events around model forward on current stream; includes in-model normalization, '
                            'features, cost volume and refinement, plus any launch gaps; excludes image IO, '
                            'rectification, H2D, padding, D2H, metrics, visualization and writing',
            'host_timing_scope': 'synchronized wall time around forward and CUDA end event; excludes preprocessing/postprocessing',
            'warmup_note': 'warmup includes first-use compilation; a small/zero warmup may retain compilation overhead',
        }
