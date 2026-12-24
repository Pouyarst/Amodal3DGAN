"""Chair data, metrics and export."""

import re
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat
from skimage.measure import marching_cubes


def device_for(name):
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def chairs(path):
    """Use one canonical orientation per chair. Return [N, depth, up, right]."""
    path = Path(path)
    archive = ZipFile(path) if path.is_file() else None
    try:
        names = archive.namelist() if archive else [str(p) for p in path.rglob("*.mat")]
        canonical = {}
        for name in sorted(names):
            match = re.fullmatch(r"chair_(\d+)_1\.mat", Path(name).name)
            if match and "__MACOSX" not in name:
                key = match[1]
                if key in canonical:
                    raise ValueError(f"Duplicate chair {key}. Select a single training archive.")
                canonical[key] = name
        if len(canonical) < 10:
            raise ValueError(
                "Expected the chair training ZIP or folder with chair_<id>_1.mat files."
            )
        data = []
        for name in canonical.values():
            source = BytesIO(archive.read(name)) if archive else name
            x = loadmat(source)["instance"]
            if x.shape == (30, 30, 30):
                x = np.pad(x, 1)
            if x.shape != (32, 32, 32) or not np.isin(x, [0, 1]).all() or not x.any():
                raise ValueError(f"Invalid binary chair volume in {name}")
            data.append(x.transpose(0, 2, 1))
    finally:
        if archive:
            archive.close()
    indices = np.random.default_rng(42).permutation(len(data))
    x = torch.from_numpy(np.stack(data)[indices].copy()).float()
    ids = np.array(list(canonical))[indices].tolist()
    n = max(1, round(len(x) * 0.1))
    return x[n:], x[:n], {"train": ids[n:], "validation": ids[:n]}


def occlude(images, rng):
    """Hide a patch of some inputs. The target stays the complete 2D silhouette."""
    x = images.clone()
    views = x.flatten(0, 1)
    for view, (apply, row, col) in zip(views, torch.rand(len(views), 3, generator=rng).tolist()):
        if apply < 0.35:
            i, j = int(5 + 14 * row), int(5 + 14 * col)
            view[i : i + 8, j : j + 8] = 0
    return x


def voxel_iou(pred, truth):
    p, t = pred >= 0.5, truth >= 0.5
    intersection = (p & t).flatten(1).sum(1)
    union = (p | t).flatten(1).sum(1)
    return intersection / union.clamp_min(1)


def save_grid(path, labels, columns):
    n = min(len(columns[0]), 8)
    page = Image.new("RGB", (132 * len(labels), 28 + n * 132), "white")
    draw = ImageDraw.Draw(page)
    for j, (name, images) in enumerate(zip(labels, columns)):
        draw.text((j * 132 + 6, 6), name, fill="black")
        for i, image in enumerate(images[:n].cpu()):
            tile = Image.fromarray((image.clamp(0, 1) * 255).byte().numpy())
            page.paste(
                tile.resize((128, 128), Image.Resampling.NEAREST), (132 * j + 2, 28 + 132 * i)
            )
    page.save(path)


def mesh_surface(occupancy, threshold):
    if occupancy.max() <= threshold:
        return np.empty((0, 3)), np.empty((0, 3), dtype=int)
    verts, faces, _, _ = marching_cubes(
        np.pad(occupancy, 1), level=threshold, gradient_direction="ascent"
    )
    # Reverse depth/up/right to x/y/z and reverse face winding to match.
    return verts[:, ::-1] - (occupancy.shape[0] + 1) / 2, faces[:, ::-1]


def save_comparisons(output, columns):
    for mask, label in [(False, "clear"), (True, "masked")]:
        page = Image.new("RGB", (880, 694), "white")
        draw = ImageDraw.Draw(page)
        font = ImageFont.load_default(size=24)
        headings = ["Reference", "Masked input" if mask else "Clear input", "1 view", "3 views"]
        keys = [(False, 0), (mask, 0), (mask, 1), (mask, 3)]
        if not mask:
            del headings[1], keys[1]
        for j, (title, key) in enumerate(zip(headings, keys)):
            x = 110 + 220 * j
            draw.text((x, 30), title, font=font, anchor="mm", fill="black")
            for i, tile in enumerate(columns[key]):
                page.paste(
                    tile.resize((192, 192), Image.Resampling.NEAREST), (x - 96, 60 + i * 212)
                )
        page.crop((0, 0, 220 * len(keys), 694)).save(output / f"{label}.png")
