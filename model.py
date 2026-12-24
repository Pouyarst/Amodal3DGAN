"""Small 32³ voxel GAN. The encoder sees an unordered set of silhouettes only."""

import torch
from torch import nn
from torch.nn.utils import spectral_norm

LATENT = 128


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]:
            layers += [nn.Conv2d(a, b, 4, 2, 1), nn.GroupNorm(4, b), nn.LeakyReLU(0.2)]
        self.features = nn.Sequential(*layers, nn.Flatten(), nn.Linear(512, LATENT))
        self.norm = nn.LayerNorm(LATENT)

    def forward(self, views):
        # Pool across views before normalization so input order is irrelevant.
        b, k, h, w = views.shape
        features = self.features(views.reshape(b * k, 1, h, w))
        return self.norm(features.reshape(b, k, -1).amax(1))


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LATENT, 64 * 4**3),
            nn.Unflatten(1, (64, 4, 4, 4)),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.ConvTranspose3d(64, 32, 4, 2, 1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.ConvTranspose3d(32, 16, 4, 2, 1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.ConvTranspose3d(16, 8, 4, 2, 1),
            nn.GroupNorm(2, 8),
            nn.ReLU(),
            nn.Conv3d(8, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        # Bias initial occupancy toward empty space.
        nn.init.constant_(self.net[-2].bias, -3.0)

    def forward(self, z):
        return self.net(z).squeeze(1)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]:
            layers += [spectral_norm(nn.Conv3d(a, b, 4, 2, 1)), nn.LeakyReLU(0.2)]
        self.net = nn.Sequential(*layers, nn.Flatten(), spectral_norm(nn.Linear(1024, 1)))

    def forward(self, x):
        return self.net(x.unsqueeze(1)).flatten()


def load_networks(checkpoint, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "G" in state and "E" in state:
        g_weights, e_weights = state["G"], state["E"]
    elif isinstance(state.get("models"), (tuple, list)) and len(state["models"]) == 3:
        g_weights, _, e_weights = state["models"]
    else:
        raise ValueError("Choose best.pt or latest.pt from Amodal3DGAN.")
    generator, encoder = Generator(), Encoder()
    try:
        generator.load_state_dict(g_weights)
        encoder.load_state_dict(e_weights)
    except RuntimeError as error:
        raise ValueError("These weights do not match this Amodal3DGAN architecture.") from error
    return generator.to(device).eval(), encoder.to(device).eval(), state["epoch"]
