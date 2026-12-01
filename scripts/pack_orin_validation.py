#!/usr/bin/env python3
"""Copy a validation split into a portable Orin dataset, without loading models."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import tarfile


ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    6: ('key', 'rgb', 'nir', 'disparity', 'mask', 'sparse_gt_depth'),
    8: ('key', 'rgb', 'nir', 'rgb_dolp', 'nir_dolp', 'disparity', 'mask', 'sparse_gt_depth'),
    10: ('key', 'rgb', 'nir', 'rgb_dolp', 'nir_dolp', 'rgb_aolp', 'nir_aolp',
         'disparity', 'mask', 'sparse_gt_depth'),
}


def read_samples(manifest, source_root=None):
    """Relative source paths resolve against manifest.parent (or --source-root)."""
    samples, seen = [], set()
    base = source_root.resolve() if source_root else manifest.resolve().parent
    schema = None
    for number, line in enumerate(manifest.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        fields = line.strip().split('\t')
        if len(fields) not in SCHEMAS:
            raise ValueError(f'{manifest}:{number}: expected 6/8/10 tab-separated fields; got {len(fields)}')
        if schema is not None and schema != SCHEMAS[len(fields)]:
            raise ValueError(f'{manifest}:{number}: mixed manifest schemas')
        schema = SCHEMAS[len(fields)]
        key = fields[0]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', key) or key in ('.', '..'):
            raise ValueError(f'{manifest}:{number}: unsafe/unsupported sample key {key!r}')
        if key in seen:
            raise ValueError(f'{manifest}:{number}: duplicate sample key {key}')
        seen.add(key)
        sample = {'key': key}
        for name, value in zip(schema[1:], fields[1:]):
            if not value or value.lower() in ('none', 'null', '-'):
                raise ValueError(f'{key}: missing {name}')
            path = Path(value)
            sample[name] = (path if path.is_absolute() else base / path).resolve()
        samples.append(sample)
    if not samples:
        raise ValueError(f'Empty validation manifest: {manifest}')
    return samples, schema


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


RUNNER = '''#!/usr/bin/env python3
"""Run each packaged frame with the existing ffs_cpp CLI (one process per frame)."""
import argparse
import json
from pathlib import Path
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--binary', type=Path, required=True)
p.add_argument('--engine', type=Path, required=True)
p.add_argument('--metadata', type=Path, required=True)
p.add_argument('--warmup', type=int, default=0)
p.add_argument('--runs', type=int, default=1)
a = p.parse_args()
root = Path(__file__).resolve().parent
samples = json.loads((root / 'bundle.json').read_text(encoding='utf-8'))['samples']
for i, sample in enumerate(samples, 1):
    print(f"[{i}/{len(samples)}] {sample['key']}", flush=True)
    subprocess.run([str(a.binary.resolve()), '--config', str(root / sample['cpp_config']),
                    '--engine', str(a.engine.resolve()), '--metadata', str(a.metadata.resolve()),
                    '--warmup', str(a.warmup), '--runs', str(a.runs)], check=True)
print('Outputs:', root / 'predictions')
'''


BUNDLE_README = '''# Orin 验证集数据包

本目录仅复制原 val.txt 中的样本，顺序与清单一致，不重新划分、不缩放、不重新编码图像。

- raw/rgb、raw/nir：原始输入文件，按源文件逐字节复制。C++ 配置 input_rectified=false，按随包标定校正一次。
- labels/disparity：已在矫正左图网格上的伪视差（float NPY，像素单位），不是独立真实视差 GT，禁止再次 remap。
- labels/mask：对应伪视差有效掩码。
- labels/sparse_gt_depth：原始左相机网格的 uint16 LiDAR 深度 PNG，depth_m = uint16 / 256；0 无效。
  它不能直接与矫正网格上的预测逐像素比较。必须按服务器验证器的 rectify_sparse_left_depth 前向投影、旋转 Z、就近点冲突处理，不能只对深度图做普通 remap。
- calibration.json：源标定参数，alpha 设置为本数据包选定值；P/R 等伪标签几何元数据在 geometry/ 中。
- val.txt：原字段顺序，路径相对于本数据包根目录；可整体移动。旧 Python 验证器按当前工作目录解释相对路径，使用时需先 cd 到本目录。
- source_val.txt：源清单备份，绝对服务器路径仅作溯源，不用于板端加载。
- files.sha256：所有复制文件（不含派生 JSON/配置）的校验和；在本目录运行 sha256sum -c files.sha256。
- bundle.json：样本顺序、每列相对路径、文件大小、源路径和校验和。标定、标签几何参数必须与原服务器推理一致。
- cpp_configs/：每帧独立的 ffs_infer 配置（JSON 是合法 YAML），不依赖服务器绝对数据路径。
- reference/（可选）：服务器已有的预测；与 labels 中的 GT/伪标签分开存放，不会重新推理。

在 Orin 复制本目录后运行（路径按实际情况替换）：

```bash
python3 run_ffs_cpp.py --binary /home/lab622/ssd/qmy/ffs_cpp/build/ffs_infer --engine /path/to/model.engine --metadata /path/to/model.yaml
```

每帧的视差 NPY、深度 NPY、可视化 PNG 和运行信息位于 predictions/<key>/。
现有 ffs_cpp 右图按 NIR 灰度读取；本数据包适用于 RGB/NIR 双强度推理。
本批处理复用现有单帧 CLI，每帧重新加载 engine，适合精度与可视化对照，不应作为视频连续推理吞吐测试。

本批处理调用单帧 CLI，不汇总指标。更新 ffs_cpp 后可用 build/ffs_eval --val-manifest 本目录/val.txt --engine ... --metadata ... --output-dir ... 直接进行原生C++批量评估与可视化；无需先跑本批处理，详细说明见 ffs_cpp/EVALUATION_中文.md。
评估掉点时需保持相同 checkpoint、迭代数、尺寸、alpha、视差上限、深度范围及像素掩码；更换官方权重与微调权重造成的精度差异不应归为部署误差。
'''


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / 'output' / 'orin_val_bundle',
                   help='New directory; existing output is refused to avoid mixing splits')
    p.add_argument('--calibration-file', type=Path, default=ROOT / 'demo_data/rgb_nir_stereo_calibration.json')
    p.add_argument('--source-root', type=Path, help='Base for relative source paths; default: manifest directory')
    p.add_argument('--pseudo-metadata', type=Path, help='Override automatic disparity.parent.parent/metadata.json discovery')
    p.add_argument('--alpha', type=float, help='Required if no pseudo metadata exists; must agree with discovered metadata')
    p.add_argument('--reference-dir', type=Path,
                   help='Optional one-model server predictions directory containing disparity_npy/, depth_npy/, valid_mask/')
    p.add_argument('--archive', action='store_true', help='Also create OUTPUT.tar.gz for transfer')
    p.add_argument('--dry-run', action='store_true', help='Validate all paths/geometry metadata without copying')
    return p


def package(args):
    manifest = args.val_manifest.resolve()
    output = args.output.resolve()
    if output.exists() or (args.archive and Path(str(output) + '.tar.gz').exists()):
        raise FileExistsError(f'Refusing to overwrite existing bundle/archive: {output}')
    samples, schema = read_samples(manifest, args.source_root)
    calibration = json.loads(args.calibration_file.read_text(encoding='utf-8-sig'))
    if any(name not in calibration for name in (
            'image_size', 'K_left', 'K_right', 'dist_left', 'dist_right',
            'R_left_to_right', 'T_left_to_right_m')):
        raise ValueError('Incomplete RGB/NIR calibration')

    metadata_paths = ([args.pseudo_metadata.resolve()] if args.pseudo_metadata else
                      sorted({s['disparity'].parent.parent / 'metadata.json' for s in samples}))
    metadata = []
    for path in metadata_paths:
        if not path.is_file():
            if args.pseudo_metadata or args.alpha is None:
                raise FileNotFoundError(f'Missing pseudo metadata: {path}; pass --pseudo-metadata or explicit --alpha')
            continue
        data = json.loads(path.read_text(encoding='utf-8-sig'))
        if any(k not in data for k in ('alpha', 'P_left', 'P_right')):
            raise ValueError(f'Pseudo metadata lacks alpha/P_left/P_right: {path}')
        metadata.append((path, data))
    alphas = [float(data['alpha']) for _, data in metadata]
    if args.alpha is not None:
        alphas.append(args.alpha)
    if not alphas or not all(math.isfinite(a) and -1 <= a <= 1 for a in alphas):
        raise ValueError('Require a finite rectification alpha in [-1, 1]')
    alpha = alphas[0]
    if any(not math.isclose(a, alpha, rel_tol=0, abs_tol=1e-12) for a in alphas):
        raise ValueError(f'Conflicting rectification alpha values: {alphas}')
    if metadata and any(data[k] != metadata[0][1][k]
                        for _, data in metadata for k in ('P_left', 'P_right')):
        raise ValueError('Selected samples use different pseudo-label projection matrices')

    # Build and check the entire copy plan before creating the destination.
    plan = [(manifest, 'source_val.txt'), (args.calibration_file.resolve(), 'geometry/source_calibration.json')]
    for i, (path, _) in enumerate(metadata):
        plan.append((path, f'geometry/pseudo_metadata_{i:02d}.json'))
    packed_samples = []
    for sample in samples:
        key = sample['key']
        packed = {'key': key, 'cpp_config': f'cpp_configs/{key}.yaml'}
        for name in schema[1:]:
            source = sample[name]
            group = 'labels' if name in ('disparity', 'mask', 'sparse_gt_depth') else 'raw'
            destination = f'{group}/{name}/{key}/{source.name}'
            plan.append((source, destination))
            packed[name] = destination
        if args.reference_dir:
            packed['reference'] = {}
            for name, folder, suffix in (
                    ('disparity', 'disparity_npy', '_disp_px.npy'),
                    ('depth', 'depth_npy', '_depth_m.npy'),
                    ('mask', 'valid_mask', '_valid.png')):
                source = (args.reference_dir / folder / (key + suffix)).resolve()
                destination = f'reference/{folder}/{source.name}'
                plan.append((source, destination))
                packed['reference'][name] = destination
        packed_samples.append(packed)
    missing = [str(source) for source, _ in plan if not source.is_file()]
    if missing:
        raise FileNotFoundError('Missing source files (nothing copied):\n' + '\n'.join(missing[:20]))
    total_bytes = sum(source.stat().st_size for source, _ in plan)
    summary = {'samples': len(samples), 'files': len(plan), 'copy_bytes': total_bytes,
               'alpha': alpha, 'output': str(output), 'dry_run': args.dry_run}
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return summary

    output.mkdir(parents=True)
    inventory = []
    for i, (source, destination) in enumerate(plan, 1):
        target = output / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        inventory.append({'source': str(source), 'path': destination,
                          'bytes': target.stat().st_size, 'sha256': sha256(target)})
        if i % 50 == 0 or i == len(plan):
            print(f'Copied {i}/{len(plan)} files', flush=True)

    calibration['alpha'] = alpha
    (output / 'calibration.json').write_text(json.dumps(calibration, indent=2) + '\n', encoding='utf-8')
    lines = ['# ' + '\t'.join(schema)]
    for packed in packed_samples:
        lines.append('\t'.join(packed[name] for name in schema))
        config = {
            'engine': '/path/to/model.engine', 'metadata': '/path/to/model.yaml',
            'left': '../' + packed['rgb'], 'right': '../' + packed['nir'],
            'output': '../predictions/' + packed['key'], 'input_rectified': False,
            'calibration': '../calibration.json', 'alpha': alpha,
            'rectified_fx': 0.0, 'baseline_m': 0.0, 'warmup': 0, 'runs': 1,
        }
        config_path = output / packed['cpp_config']
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
    (output / 'val.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    bundle = {'version': 1, 'source_manifest': str(manifest), 'schema': schema,
              'sample_count': len(samples), 'rectification_alpha': alpha,
              'calibration': 'calibration.json', 'samples': packed_samples,
              'files': inventory, 'copy_bytes': total_bytes,
              'label_conventions': {'disparity': 'pseudo disparity, rectified left grid, pixels',
                                    'sparse_gt_depth': 'LiDAR depth, raw left grid, uint16 / 256 meters'},
              'reference_dir': str(args.reference_dir.resolve()) if args.reference_dir else None}
    (output / 'bundle.json').write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (output / 'files.sha256').write_text(''.join(f"{f['sha256']}  {f['path']}\n" for f in inventory), encoding='utf-8')
    (output / 'run_ffs_cpp.py').write_text(RUNNER, encoding='utf-8')
    (output / 'README_中文.md').write_text(BUNDLE_README, encoding='utf-8')
    if args.archive:
        archive_path = Path(str(output) + '.tar.gz')
        print(f'Creating archive: {archive_path}', flush=True)
        with tarfile.open(archive_path, 'w:gz') as archive:
            archive.add(output, arcname=output.name)
    print(f'Complete: {output}', flush=True)
    return summary


if __name__ == '__main__':
    try:
        package(build_parser().parse_args())
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
