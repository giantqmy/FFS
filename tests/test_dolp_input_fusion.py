"""CPU checks for the image-fusion ablation and checkpoint evaluator support."""

from __future__ import annotations

import argparse
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from core.input_fusion_ffs import FastFoundationStereoInputFusion, ShallowDoLPInputFusion
from core.rgb_nir_separate_features import SeparateRGBNIRFeatures


class TinyFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3, padding=1)
        self.d_out = [2]

    def forward(self, image):
        return [self.conv(image / 255.0)]


class TinyStereo(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature = TinyFeatures()
        self.args = SimpleNamespace(valid_iters=2, max_disp=32)

    def forward(self, left, right, *, iters=2, test_mode=False, **kwargs):
        batch = left.shape[0]
        features = self.feature(torch.cat((left, right), dim=0))[0]
        disparity = (features[:batch] - features[batch:]).mean(dim=1, keepdim=True)
        if test_mode:
            return disparity
        return disparity, [disparity] * iters


class InputFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.left = torch.rand(2, 3, 12, 16) * 255.0
        self.right = torch.rand_like(self.left) * 255.0
        self.dolp = torch.rand(2, 1, 12, 16) * 255.0

    def test_identity_preserves_baseline_including_black_and_white(self):
        fusion = ShallowDoLPInputFusion()
        self.left[:, :, 0, 0] = 0.0
        self.left[:, :, 0, 1] = 255.0
        torch.testing.assert_close(fusion(self.left, self.dolp), self.left, rtol=0, atol=0)
        base = TinyStereo()
        wrapped = FastFoundationStereoInputFusion(base)
        expected = base(self.left, self.right, test_mode=True)
        actual = wrapped(self.left, self.right, self.dolp, self.dolp, test_mode=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_grayscale_and_replicated_dolp_are_equivalent(self):
        fusion = ShallowDoLPInputFusion()
        nn.init.normal_(fusion.decoder[-1].weight, std=0.02)
        one_channel = fusion(self.left, self.dolp)
        replicated = fusion(self.left, self.dolp.repeat(1, 3, 1, 1))
        torch.testing.assert_close(one_channel, replicated, rtol=0, atol=0)

    def test_disparity_gradient_reaches_polar_encoder_after_identity_start(self):
        model = FastFoundationStereoInputFusion(TinyStereo())
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            _, predictions = model(self.left, self.right, self.dolp, self.dolp)
            loss = (predictions[-1] - 1.0).square().mean()
            loss.backward()
            if step == 0:
                self.assertGreater(model.fusion_left.decoder[-1].weight.grad.abs().sum().item(), 0)
            else:
                for fusion in (model.fusion_left, model.fusion_right):
                    gradient = fusion.dolp_encoder[0].weight.grad
                    self.assertTrue(torch.isfinite(gradient).all())
                    self.assertGreater(gradient.abs().sum().item(), 0)
            optimizer.step()
        with torch.no_grad():
            a = model.fusion_left(self.left, self.dolp)
            b = model.fusion_left(self.left, 255.0 - self.dolp)
        self.assertGreater((a - b).abs().max().item(), 0)

    def test_independent_ffs_encoders_without_extra_polar_ffs_encoder(self):
        model = FastFoundationStereoInputFusion(TinyStereo())
        model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
        feature = model.base_model.feature
        self.assertIsNot(feature.rgb_feature.conv.weight, feature.nir_feature.conv.weight)
        torch.testing.assert_close(feature.rgb_feature.conv.weight, feature.nir_feature.conv.weight)
        self.assertEqual(sum(isinstance(m, TinyFeatures) for m in model.modules()), 2)
        self.assertIsNot(model.fusion_left.image_encoder[0].weight,
                         model.fusion_right.image_encoder[0].weight)

    def test_residual_bound_and_input_validation(self):
        fusion = ShallowDoLPInputFusion()
        with torch.no_grad():
            fusion.decoder[-1].bias.fill_(100.0)
        output = fusion(self.left, self.dolp)
        self.assertTrue(torch.isfinite(output).all())
        self.assertGreaterEqual(output.min().item(), 0)
        self.assertLessEqual(output.max().item(), 255)
        self.assertLessEqual((output - self.left).abs().max().item(), 25.5001)
        for image, dolp in ((self.left[:, :1], self.dolp),
                            (self.left, self.dolp[:, :, :-1]),
                            (self.left, self.dolp.repeat(1, 2, 1, 1))):
            with self.assertRaises(ValueError):
                fusion(image, dolp)

    def test_checkpoint_roundtrip_in_both_evaluators(self):
        from infer_rgb_nir_multi_model_val import inspect_checkpoint, load_model
        from infer_rgb_nir_pseudo_val import load_model_and_settings

        for separate in (False, True):
            with self.subTest(separate=separate), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                base = TinyStereo()
                base_path = directory / "base.pth"
                torch.save(base, base_path)
                model = FastFoundationStereoInputFusion(base)
                if separate:
                    model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
                nn.init.normal_(model.fusion_left.decoder[-1].weight, std=0.01)
                checkpoint_path = directory / "checkpoint.pt"
                torch.save({"model": model.state_dict(), "run_config": {
                    "valid_iters": 2, "max_disp": 32, "rectification_alpha": 0.0,
                }}, checkpoint_path)
                args = argparse.Namespace(checkpoint=checkpoint_path, base_model=base_path,
                                          valid_iters=None, max_disp=None, alpha=None)
                info = inspect_checkpoint(checkpoint_path, args)
                self.assertEqual(info["model_type"], "input-fusion")
                self.assertEqual(info["separate_rgb_nir"], separate)
                self.assertTrue(info["is_pim"])
                self.assertFalse(info["is_polar_pim"])
                multi = load_model(info, checkpoint_path, base_path, torch.device("cpu"))
                single, _, _, _, requires_dolp = load_model_and_settings(args, torch.device("cpu"))
                self.assertTrue(requires_dolp)
                with torch.no_grad():
                    expected = model(self.left, self.right, self.dolp, self.dolp, test_mode=True)
                    for restored in (multi, single):
                        actual = restored(self.left, self.right, self.dolp, self.dolp, test_mode=True)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_feature_learning_rate_groups_cover_all_parameters_once(self):
        from finetune_rgb_nir_pseudo_disp_pim_dolp import build_optimizer

        model = FastFoundationStereoInputFusion(TinyStereo())
        model.base_model.feature = SeparateRGBNIRFeatures(model.base_model.feature)
        optimizer = build_optimizer(model, SimpleNamespace(feature_lr=1e-6, lr=1e-5,
                                                          weight_decay=1e-5))
        self.assertEqual([g["lr"] for g in optimizer.param_groups], [1e-6, 1e-5])
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in model.parameters()})
        self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]},
                         {id(p) for p in model.base_model.feature.parameters()})

    def test_entry_defaults_and_existing_architecture_detection(self):
        from finetune_rgb_nir_dolp_input_fusion_crop import DEFAULTS
        from finetune_rgb_nir_pseudo_disp_pim_dolp import parse_args
        from infer_rgb_nir_multi_model_val import inspect_checkpoint

        required = ["--rgb-dolp-dir", "left", "--nir-dolp-dir", "right", "--pseudo-root", "pseudo"]
        args = parse_args([*DEFAULTS, *required])
        self.assertEqual((args.architecture, args.epochs, args.crop_size),
                         ("input-fusion", 20, [384, 512]))
        self.assertTrue(args.separate_encoders and args.random_crop)
        self.assertEqual(parse_args([*DEFAULTS, *required, "--epochs", "2"]).epochs, 2)
        self.assertEqual(parse_args(required).architecture, "single-scale")
        self.assertEqual(parse_args(required).epochs, 5)
        cases = [
            ({"feature.rgb_feature.weight": torch.ones(1)}, "intensity-only", True),
            ({"base_model.feature.fusion_left.0.weight": torch.ones(1)}, "PIM", False),
            ({"dual_cost_volume": torch.tensor(True)}, "dual-cost", False),
            ({"dual_cost_volume": torch.tensor(True),
              "base_model.feature.rgb_feature.weight": torch.ones(1)}, "dual-cost", True),
        ]
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            for state, expected_type, separate in cases:
                torch.save({"model": state}, checkpoint)
                info = inspect_checkpoint(checkpoint, SimpleNamespace(valid_iters=None,
                                                                      max_disp=None, alpha=None))
                self.assertEqual(info["model_type"], expected_type)
                self.assertEqual(info["separate_rgb_nir"], separate)


if __name__ == "__main__":
    unittest.main()
