"""Differentiable orthographic projection and pose matching."""

import torch
import torch.nn.functional as F


class Renderer:
    """Project [batch, depth, up, right] grids into 32×32 silhouettes."""

    def __init__(self, device):
        self.angles = [(a, e) for e in (-20, 0, 20) for a in range(0, 360, 45)]
        radians = torch.deg2rad(torch.tensor(self.angles, device=device, dtype=torch.float32))
        self.yaw, self.tilt = [self.grid(t) for t in radians.T]

    @staticmethod
    def grid(t):
        c, s = t.cos(), t.sin()
        zero = torch.zeros_like(t)
        matrix = torch.stack([c, s, zero, -s, c, zero], 1).view(-1, 2, 3)
        return F.affine_grid(matrix, (len(t), 1, 44, 44), align_corners=False)

    def render(self, x, ids):
        device = x.device
        # Use CPU for grid_sample backward on MPS builds without that operation.
        yaw, tilt = self.yaw[ids], self.tilt[ids]
        if device.type == "mps" and torch.is_grad_enabled() and x.requires_grad:
            x, yaw, tilt = x.cpu(), yaw.cpu(), tilt.cpu()
        x = F.pad(x, (6, 6, 6, 6, 6, 6))
        x = F.grid_sample(x.transpose(1, 2), yaw, align_corners=False)
        x = F.grid_sample(x.permute(0, 3, 2, 1), tilt, align_corners=False)
        image = x.amax(2).transpose(1, 2).flip(1)
        masks = F.interpolate(image[:, None], size=32, mode="bilinear", align_corners=False)
        return masks[:, 0].to(device)

    def views(self, x, ids):
        b, k = ids.shape
        return self.render(x.repeat_interleave(k, 0), ids.flatten()).reshape(b, k, 32, 32)

    @torch.no_grad()
    def inputs(self, x, k, rng):
        ids = torch.rand(len(x), len(self.angles), generator=rng).argsort(1)[:, :k]
        return self.views(x, ids.to(x.device))

    @torch.no_grad()
    def match(self, x, targets):
        # Search without gradients, then render only the winning cameras in loss().
        scores = []
        for ids in torch.arange(len(self.angles), device=x.device).split(4):
            renders = self.views(x, ids[None].expand(len(x), -1))
            scores.append(image_error(renders[:, None], targets[:, :, None]))
        return torch.cat(scores, dim=2).argmin(2)

    def loss(self, x, targets):
        prediction = self.views(x, self.match(x, targets))
        return image_error(prediction, targets).mean(), prediction


def image_error(a, b):
    """Per-view L1 plus soft IoU error."""
    dims = (-2, -1)
    intersection = torch.minimum(a, b).sum(dims)
    union = torch.maximum(a, b).sum(dims)
    return (a - b).abs().mean(dims) + 1 - (intersection + 1e-6) / (union + 1e-6)
