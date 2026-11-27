"""Verify the r=5 neighborhood metric-depth objective and original pseudo loss."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

from pseudo_lidar_loss import local_lidar_depth_loss, pseudo_local_lidar_sequence_loss
from finetune_rgb_nir_depth import sequence_loss


def options():
    return dict(focal_baseline=8., max_disp=32, min_depth=0.1, max_depth=200., gamma=0.9)


class LocalDepthTests(unittest.TestCase):
    def test_radius_five_is_121_pairs_and_depth_error_in_metres(self):
        depth = torch.zeros(1, 1, 16, 24)
        depth[..., 8, 14] = 2.
        prediction = torch.full_like(depth, 2., requires_grad=True)  # Z=4m
        loss, details = local_lidar_depth_loss([prediction], depth, **options())
        self.assertEqual(details['lidar_valid_pixels'], 1)
        self.assertEqual(details['lidar_neighborhood_pairs'], 121)
        self.assertAlmostEqual(loss.item(), 2.)
        loss.backward()
        self.assertEqual(torch.count_nonzero(prediction.grad).item(), 121)
        self.assertLess(prediction.grad[..., 8, 14].item(), 0.)

    def test_absolute_error_before_reduction_not_error_of_average(self):
        depth = torch.zeros(1, 1, 1, 8)
        depth[..., 0, 5] = 2.
        prediction = torch.full_like(depth, 4.)
        prediction[..., 0, 4] = 8.  # Z=1
        prediction[..., 0, 6] = 8./3.  # Z=3
        loss, details = local_lidar_depth_loss([prediction], depth, radius=1, **options())
        self.assertEqual(details['lidar_neighborhood_pairs'], 3)
        self.assertAlmostEqual(loss.item(), 2./3., places=6)

    def test_overlapping_points_remain_separate_and_boundaries_are_not_padded(self):
        depth = torch.zeros(2, 1, 4, 12)
        depth[0, 0, 0, 5] = 2.
        depth[1, 0, 0, 5] = 4.
        depth[1, 0, 0, 6] = 2.
        prediction = torch.full_like(depth, 4.)  # Z=2
        loss, details = local_lidar_depth_loss([prediction], depth, radius=1, **options())
        self.assertEqual(details['lidar_neighborhood_pairs'], 18)
        self.assertAlmostEqual(loss.item(), 2./3., places=6)

    def test_original_pseudo_terms_masks_and_initial_gradient_are_exactly_preserved(self):
        init = torch.ones(1, 1, 4, 6, requires_grad=True)
        pred = torch.full((1, 1, 16, 24), 2., requires_grad=True)
        target = torch.ones_like(pred)
        valid = torch.ones_like(pred, dtype=torch.bool)
        depth = torch.zeros_like(pred)
        depth[..., 8, 14] = 2.
        old, old_details = sequence_loss(init, [pred], target, valid, 0.9)
        new, details = pseudo_local_lidar_sequence_loss(
            init, [pred], target, valid, depth, lidar_weight=0.02, **options())
        self.assertEqual(details['pseudo_pixels_replaced'], 0)
        self.assertEqual(details['loss_pseudo'], old.item())
        for name in ('loss_init_disp','loss_disp'):
            self.assertEqual(details[name], old_details[name])
        self.assertAlmostEqual(new.item(), old.item() + 0.04, places=5)
        old_grad, = torch.autograd.grad(old, init, retain_graph=True)
        new_grad, = torch.autograd.grad(new, init, retain_graph=True)
        torch.testing.assert_close(old_grad, new_grad, rtol=0, atol=0)
        self.assertTrue(valid.all())

    def test_iterative_gamma_weights_and_empty_lidar_noop(self):
        depth = torch.zeros(1, 1, 8, 16)
        depth[..., 4, 10] = 2.
        a = torch.full_like(depth, 2., requires_grad=True)  # error 2
        b = torch.full_like(depth, 4., requires_grad=True)  # error 0
        loss, _ = local_lidar_depth_loss([a, b], depth, radius=0, **options())
        self.assertAlmostEqual(loss.item(), 1.8, places=6)
        empty, details = local_lidar_depth_loss([a, b], torch.zeros_like(depth), **options())
        empty.backward()
        self.assertEqual(empty.item(), 0)
        self.assertEqual(details['lidar_neighborhood_pairs'], 0)
        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)

    def test_zero_negative_disparity_finite_and_nonfinite_prediction_fails(self):
        depth = torch.zeros(1, 1, 8, 16)
        depth[..., 4, 10] = 2.
        pred = torch.zeros_like(depth, requires_grad=True)
        loss, details = local_lidar_depth_loss([pred], depth, radius=0, **options())
        self.assertAlmostEqual(loss.item(), 78., places=5)
        self.assertEqual(details['lidar_neighborhood_pairs'], 1)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        with torch.no_grad():
            pred[..., 4, 10] = float('nan')
        with self.assertRaises(FloatingPointError):
            local_lidar_depth_loss([pred], depth, radius=0, **options())

    def test_training_and_validation_integration_and_entry_defaults(self):
        from train import _config_tokens, load_profile
        from finetune_rgb_nir_pseudo_disp_pim_dolp import parse_args, run_phase, build_optimizer
        from core.input_fusion_ffs import FastFoundationStereoInputPIM
        from test_dolp_input_fusion import TinyStereo
        defaults = _config_tokens(load_profile(ROOT / 'configs/train.yaml', 'dolp-input-pim-zero-local-depth'))
        args = parse_args([*defaults, '--rgb-dolp-dir', 'left', '--nir-dolp-dir', 'right',
                           '--pseudo-root', 'pseudo'])
        self.assertEqual((args.lidar_loss_type, args.lidar_radius, args.lidar_loss_weight),
                         ('local-depth', 5, 0.02))
        self.assertTrue(args.zero_dolp and args.separate_encoders)
        args.random_crop = False
        args.valid_iters = 2
        model = FastFoundationStereoInputPIM(TinyStereo(), zero_dolp=True)
        optimizer = build_optimizer(model, args)
        scaler = torch.amp.GradScaler('cuda', enabled=False)
        image = torch.rand(1, 3, 16, 24)*255
        depth = torch.zeros(1, 1, 16, 24)
        depth[..., 8, 14] = 2.
        batch = dict(left=image, right=image, left_dolp=image, right_dolp=image,
                     disp=torch.ones_like(depth), valid=torch.ones_like(depth, dtype=torch.bool),
                     sparse_gt_depth=depth, key=['test'])
        calibration = dict(fx=8., baseline=1.)
        result = run_phase(model, [batch], optimizer, scaler, torch.device('cpu'), args, calibration, 1, 'train')
        self.assertEqual(result['train_lidar_neighborhood_pairs'], 121)
        self.assertEqual(result['train_pseudo_pixels_replaced'], 0)
        self.assertAlmostEqual(result['train_loss'], result['train_loss_pseudo']+result['train_loss_lidar_weighted'], places=5)
        model.eval()
        init, preds = model(image,image,image,image,iters=2)
        expected, _ = sequence_loss(init,preds,batch['disp'],batch['valid'],args.gamma)
        val = run_phase(model, [batch], None, None, torch.device('cpu'), args, calibration, 1, 'val')
        self.assertAlmostEqual(val['val_loss'],expected.item(),places=5)
        self.assertNotIn('val_loss_lidar', val)


if __name__ == '__main__':
    unittest.main()
