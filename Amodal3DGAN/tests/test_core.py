import unittest
from pathlib import Path

import torch

from model import Encoder, Generator, load_networks
from renderer import Renderer
from utils import mesh_surface, voxel_iou


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.renderer = Renderer("cpu")
        self.chair = torch.zeros(1, 32, 32, 32)
        self.chair[:, 5:26, 13:16, 5:26] = 1
        self.chair[:, 5:8, 16:29, 5:26] = 1
        self.views = self.renderer.views(self.chair, torch.tensor([[2, 8, 19]]))

    def test_exact_projection_match(self):
        loss, _ = self.renderer.loss(self.chair, self.views)
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_silhouette_gradients_reach_both_networks(self):
        generator, encoder = Generator(), Encoder()
        loss, _ = self.renderer.loss(generator(encoder(self.views)), self.views)
        loss.backward()
        for model in (generator, encoder):
            grad = next(model.parameters()).grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_view_order_and_checkpoint(self):
        path = Path(__file__).resolve().parents[1] / "best.pt"
        generator, encoder, _ = load_networks(path, "cpu")
        pred = generator(encoder(self.views))
        self.assertEqual(pred.shape, self.chair.shape)
        torch.testing.assert_close(pred, generator(encoder(self.views.flip(1))))
        self.assertFalse(torch.allclose(pred, generator(encoder(self.views[:, :1]))))

    def test_voxel_overlap_and_mesh(self):
        self.assertEqual(voxel_iou(self.chair, self.chair).item(), 1)
        self.assertEqual(voxel_iou(self.chair, 1 - self.chair).item(), 0)
        vertices, faces = mesh_surface(self.chair[0].numpy(), 0.5)
        self.assertGreater(len(faces), 0)
        self.assertLess(faces.max(), len(vertices))
