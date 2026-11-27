"""Checks for sparse supervision, crop geometry, split isolation and training integration."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pseudo_lidar_loss import lidar_disparity_target, pseudo_lidar_sequence_loss
from finetune_rgb_nir_depth import sequence_loss
from finetune_rgb_nir_pseudo_disp import RGBNIRPseudoDisparityDataset
from stereo_crop_augmentation import RandomStereoCrop


def loss_args():
    return dict(focal_baseline=8.0, max_disp=32, min_depth=0.1,
                max_depth=200.0, gamma=0.9, lidar_weight=1.0)


class SparseLiDARLossTests(unittest.TestCase):
    def test_target_units_and_invalid_depth_or_correspondence_masks(self):
        depth = torch.tensor([[[[1., 1., float("nan"), 0., float("inf"), 201., 0.05, 2., 1.]]]])
        disp, mask = lidar_disparity_target(depth, 8., 32, 0.1, 200.)
        self.assertEqual(mask.nonzero()[:, -1].tolist(), [7, 8])
        self.assertEqual(disp[mask].tolist(), [4., 8.])
        _, mask = lidar_disparity_target(depth, 8., 8, 0.1, 200.)
        self.assertEqual(mask.nonzero()[:, -1].tolist(), [7])

    def test_conflicting_pseudo_removed_and_lidar_gradient_corrects_prediction(self):
        initial = torch.full((1, 1, 4, 8), 1., requires_grad=True)
        prediction = torch.full((1, 1, 8, 16), 4., requires_grad=True)
        pseudo = torch.full_like(prediction, 1.)
        valid = torch.ones_like(prediction, dtype=torch.bool)
        depth = torch.zeros_like(prediction)
        depth[..., 3, 10] = 1.
        total, details = pseudo_lidar_sequence_loss(initial, [prediction], pseudo, valid, depth, **loss_args())
        total.backward()
        self.assertEqual(details['lidar_valid_pixels'], 1)
        self.assertEqual(details['pseudo_pixels_replaced'], 1)
        self.assertLess(prediction.grad[..., 3, 10].item(), 0)
        self.assertGreater(prediction.grad[..., 3, 11].item(), 0)
        self.assertTrue(torch.isfinite(initial.grad).all())

    def test_sparse_point_survives_initial_supervision_and_does_not_need_pseudo_mask(self):
        initial = torch.full((1, 1, 2, 4), 1., requires_grad=True)
        prediction = torch.full((1, 1, 8, 16), 4., requires_grad=True)
        depth = torch.zeros_like(prediction)
        # A nearest-neighbor reduction to 2x4 would discard this point.
        depth[..., 3, 11] = 1.
        total, details = pseudo_lidar_sequence_loss(
            initial, [prediction], torch.zeros_like(prediction),
            torch.zeros_like(prediction, dtype=torch.bool), depth, **loss_args())
        self.assertAlmostEqual(details['loss_pseudo'], 0.)
        self.assertAlmostEqual(details['loss_lidar'], 7.5)
        total.backward()
        self.assertGreater(initial.grad.abs().sum().item(), 0)
        self.assertLess(prediction.grad[..., 3, 11].item(), 0)

    def test_weight_and_sparse_density_do_not_dilute_lidar_term(self):
        initial = torch.full((1, 1, 2, 4), 1.)
        prediction = torch.full((1, 1, 8, 16), 4.)
        depth = torch.zeros_like(prediction)
        depth[..., 3, 11] = 1.
        pseudo = torch.ones_like(prediction)
        valid = torch.ones_like(prediction, dtype=torch.bool)
        args = loss_args()
        first, a = pseudo_lidar_sequence_loss(initial, [prediction], pseudo, valid, depth, **args)
        args['lidar_weight'] = 2.
        second, b = pseudo_lidar_sequence_loss(initial, [prediction], pseudo, valid, depth, **args)
        self.assertAlmostEqual((second - first).item(), a['loss_lidar'], places=5)
        self.assertAlmostEqual(b['loss_lidar_weighted'], 2 * a['loss_lidar'])
        depth[..., 4, 12] = 1.
        _, c = pseudo_lidar_sequence_loss(initial, [prediction], pseudo, valid, depth, **args)
        self.assertEqual(c['lidar_valid_pixels'], 2)
        self.assertAlmostEqual(c['loss_lidar'], a['loss_lidar'])

    def test_empty_lidar_falls_back_to_original_pseudo_loss(self):
        initial = torch.ones(1, 1, 2, 4, requires_grad=True)
        prediction = torch.ones(1, 1, 8, 16, requires_grad=True)
        target = torch.full_like(prediction, 2.)
        valid = torch.ones_like(prediction, dtype=torch.bool)
        loss, details = pseudo_lidar_sequence_loss(initial, [prediction], target, valid,
                                                  torch.zeros_like(target), **loss_args())
        expected, _ = sequence_loss(initial, [prediction], target, valid, 0.9)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(details['lidar_valid_pixels'], 0)
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())

    def test_all_empty_masks_are_a_differentiable_noop(self):
        initial = torch.ones(1, 1, 2, 4, requires_grad=True)
        prediction = torch.ones(1, 1, 8, 16, requires_grad=True)
        loss, _ = pseudo_lidar_sequence_loss(initial, [prediction], torch.zeros_like(prediction),
                                             torch.zeros_like(prediction, dtype=torch.bool),
                                             torch.zeros_like(prediction), **loss_args())
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertIsNotNone(prediction.grad)

    def test_crop_uses_lidar_correspondence_independently_of_pseudo(self):
        image = torch.zeros(1, 3, 64, 96)
        pseudo = torch.ones(1, 1, 64, 96)
        depth = torch.ones_like(pseudo)  # disparity 8; pseudo disparity 1
        batch = dict(left=image, right=image, left_dolp=image, right_dolp=image,
                     disp=pseudo, valid=torch.ones_like(pseudo, dtype=torch.bool),
                     sparse_gt_depth=depth, key=['test'])
        cropped = RandomStereoCrop((64, 64))(batch, random.Random(17))
        target, valid = lidar_disparity_target(cropped['sparse_gt_depth'], 8, 32, 0.1, 200)
        self.assertEqual(tuple(target.shape), (1, 1, 64, 64))
        self.assertFalse(valid[..., :8].any())
        self.assertTrue(valid[..., 8:].all())

    def test_dataset_loads_only_enabled_split_lidar_and_projects_without_interpolation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ['rgb', 'nir', 'pseudo/disparity_left_npy', 'pseudo/valid_mask', 'lidar']:
                (root / name).mkdir(parents=True)
            yy, xx = np.indices((64, 64), dtype=np.float32)
            k = np.array([[8., 0., 0.], [0., 8., 0.], [0., 0., 1.]])
            calibration = dict(size=(64, 64), map_left=(xx, yy), map_right=(xx, yy),
                               K_left=k, dist_left=np.zeros(5), R1=np.eye(3),
                               P1=np.column_stack((k, np.zeros(3))), fx=8., baseline=1.)
            for name in ['train', 'val', 'unused']:
                cv2.imwrite(str(root / 'rgb' / f'{name}_S0_rgb.png'), np.zeros((64, 64, 3), np.uint8))
                cv2.imwrite(str(root / 'nir' / f'{name}_S0_nir.png'), np.zeros((64, 64), np.uint8))
                np.save(root / 'pseudo/disparity_left_npy' / f'{name}_disp_left_px.npy', np.ones((64, 64), np.float32))
                cv2.imwrite(str(root / 'pseudo/valid_mask' / f'{name}_valid_mask.png'), np.ones((64, 64), np.uint8)*255)
                depth = np.zeros((64, 64), np.uint16)
                depth[30, 30] = 256
                cv2.imwrite(str(root / 'lidar' / f'{name}_depth_gt_sparse_u16.png'), depth)
            dataset = RGBNIRPseudoDisparityDataset(root/'rgb', root/'nir', root/'pseudo', root/'lidar', calibration, 32)
            indices = {row[-1]: i for i, row in enumerate(dataset.samples)}
            dataset.set_sparse_eval_indices([indices['val']])
            self.assertEqual(dataset[indices['train']]['sparse_gt_depth'].sum().item(), 0)
            dataset.set_sparse_train_indices([indices['train']])
            for name in ['train', 'val']:
                sparse = dataset[indices[name]]['sparse_gt_depth']
                self.assertEqual(torch.count_nonzero(sparse).item(), 1)
                self.assertEqual(sparse[0, 30, 30].item(), 1.)
            self.assertEqual(dataset[indices['unused']]['sparse_gt_depth'].sum().item(), 0)
            with self.assertRaises(ValueError):
                dataset.set_sparse_train_indices([indices['val']])
            with self.assertRaises(ValueError):
                dataset.set_sparse_eval_indices([indices['train']])

    def test_validation_uses_original_pseudo_loss_even_with_lidar_training_enabled(self):
        from finetune_rgb_nir_pseudo_disp_pim_dolp import parse_args, run_phase
        from test_dolp_input_fusion import TinyStereo
        from core.input_fusion_ffs import FastFoundationStereoInputPIM
        from train import _config_tokens, load_profile

        required = ['--rgb-dolp-dir','left','--nir-dolp-dir','right','--pseudo-root','pseudo']
        defaults = _config_tokens(load_profile(ROOT / "configs/train.yaml", "dolp-input-pim-zero-lidar"))
        args = parse_args([*defaults, *required])
        self.assertEqual(args.lidar_loss_weight, 1.)
        self.assertTrue(args.zero_dolp and args.separate_encoders)
        self.assertEqual(args.epochs, 20)
        # No crop during validation; the chosen inputs produce valid disparities.
        args.random_crop = False
        args.valid_iters = 2
        model = FastFoundationStereoInputPIM(TinyStereo(), zero_dolp=True).eval()
        left = torch.rand(1, 3, 12, 16)*255
        right = torch.rand_like(left)*255
        depth = torch.full((1, 1, 12, 16), 2.)
        batch = dict(left=left, right=right, left_dolp=left, right_dolp=right,
                     disp=torch.ones_like(depth), valid=torch.ones_like(depth, dtype=torch.bool),
                     sparse_gt_depth=depth, key=['val'])
        init, predictions = model(left, right, left, right, iters=2)
        expected, _ = sequence_loss(init, predictions, batch['disp'], batch['valid'], args.gamma)
        result = run_phase(model, [batch], None, None, torch.device('cpu'), args,
                           dict(fx=8., baseline=1.), 1, 'val')
        self.assertAlmostEqual(result['val_loss'], expected.item(), places=5)
        self.assertEqual(result['val_sparse_gt_pixels'], 12*16)
        self.assertNotIn('val_loss_lidar', result)

    def test_real_and_zero_dolp_lidar_entries_match_except_for_zeroing(self):
        from finetune_rgb_nir_pseudo_disp_pim_dolp import parse_args
        from train import _config_tokens, load_profile

        required = ['--rgb-dolp-dir', 'left', '--nir-dolp-dir', 'right', '--pseudo-root', 'pseudo']
        real_defaults = _config_tokens(load_profile(ROOT / "configs/train.yaml", "dolp-input-pim-lidar"))
        zero_defaults = _config_tokens(load_profile(ROOT / "configs/train.yaml", "dolp-input-pim-zero-lidar"))
        real = parse_args([*real_defaults, *required])
        zero = parse_args([*zero_defaults, *required])

        self.assertEqual(real.architecture, zero.architecture)
        self.assertEqual(real.separate_encoders, zero.separate_encoders)
        self.assertEqual(real.epochs, zero.epochs)
        self.assertEqual(real.crop_size, zero.crop_size)
        self.assertEqual(real.lidar_loss_weight, zero.lidar_loss_weight)
        self.assertEqual(real.lidar_loss_type, 'disparity')
        self.assertTrue(real.random_crop and real.separate_encoders)
        self.assertFalse(real.zero_dolp)
        self.assertTrue(zero.zero_dolp)
        self.assertNotEqual(real.output, zero.output)

    def test_rgb_nir_only_lidar_entry_uses_matched_supervision_without_polar_inputs(self):
        from finetune_rgb_nir_pseudo_disp import parse_args
        from train import _config_tokens, load_profile

        defaults = _config_tokens(load_profile(ROOT / 'configs/train.yaml', 'rgb-nir-lidar-disparity'))
        args = parse_args([*defaults, '--pseudo-root', 'pseudo'])
        self.assertTrue(args.separate_encoders and args.random_crop)
        self.assertEqual(args.crop_size, [384, 512])
        self.assertEqual(args.epochs, 20)
        self.assertEqual(args.lidar_loss_weight, 1.0)
        self.assertEqual((args.lidar_min_depth, args.lidar_max_depth), (0.1, 200.0))
        self.assertIsNone(getattr(args, 'rgb_dolp_dir', None))


if __name__ == '__main__':
    unittest.main()
