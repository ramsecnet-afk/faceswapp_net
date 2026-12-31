"""Regresiones de entrenamiento y composición con datos sintéticos."""

import unittest

import numpy as np
import torch

import apply_hybrid_swap as render
import train_hybrid as train
from hybrid_faceswap import feature_matching_loss, stft_ssim


class HybridTests(unittest.TestCase):
    def test_features_backpropagate_only_to_generated_image(self) -> None:
        real = torch.zeros(2, 1, requires_grad=True)
        fake = torch.ones(2, 1, requires_grad=True)
        loss = feature_matching_loss([[real]], [[fake]])
        self.assertTrue(loss.requires_grad)
        loss.backward()
        self.assertIsNone(real.grad)
        if fake.grad is None:
            self.fail("Falta el gradiente de las características generadas")
        self.assertGreater(fake.grad.abs().sum().item(), 0)

    def test_discriminator_learns_from_fake_without_training_generator(self) -> None:
        class Critic(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(0.25))

            def forward(self, x):
                return [x * self.weight], []

        critic = Critic()
        fake = torch.ones(1, requires_grad=True)
        self.assertTrue(hasattr(train, "critic_loss"))
        train.critic_loss(critic, torch.zeros(1), fake).backward()
        if critic.weight.grad is None:
            self.fail("Falta el gradiente del discriminador")
        self.assertAlmostEqual(critic.weight.grad.item(), 1.0)
        self.assertIsNone(fake.grad)

    def test_temporal_gap(self) -> None:
        train_set, val_set = train.split_tensors(torch.arange(100))
        self.assertEqual(val_set.tolist(), list(range(90, 100)))
        self.assertLessEqual(train_set[-1].item(), 81)

    def test_maximize_validation(self) -> None:
        self.assertTrue(hasattr(train, "is_better"))
        self.assertTrue(train.is_better(0.8, 0.05, 0.6))
        self.assertFalse(train.is_better(0.4, 0.05, 0.6))

    def test_ssim_identical_flat_face(self) -> None:
        x = torch.zeros(1, 3, 16, 16)
        self.assertAlmostEqual(stft_ssim(x, x).item(), 1, places=4)

    def test_no_face_keeps_current_frame(self) -> None:
        self.assertTrue(hasattr(render, "compose"))
        frame = np.full((96, 96, 3), 137, np.uint8)
        np.testing.assert_array_equal(render.compose(frame, None), frame)

    def test_mask_respects_occlusion_and_frame_edges(self) -> None:
        self.assertTrue(hasattr(render, "semantic_mask"))
        labels = np.full((256, 256), 3, np.uint8)
        labels[:, :90] = 4
        labels[120:160, 110:150] = 6
        mask = render.semantic_mask(labels, None)
        self.assertLess(mask[130, 130], 0.1)
        self.assertLess(mask[120, 70], 0.05)
        self.assertGreater(mask[100, 160], 0.85)
        self.assertEqual(mask[0].max(), 0)


if __name__ == "__main__":
    unittest.main()
