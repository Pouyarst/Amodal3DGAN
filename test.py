"""Reconstruct one object from unposed masks or demonstrate a held-out chair."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageOps

from model import load_networks
from renderer import Renderer
from utils import chairs, device_for, mesh_surface, occlude, save_grid, voxel_iou


def read_mask(path):
    with Image.open(path) as im:
        mask = ImageOps.pad(im.convert("L"), (32, 32), method=Image.Resampling.BILINEAR)
        pixels = np.array(mask, dtype=np.float32) / 255
    if pixels.max() < 0.05 or pixels.min() > 0.95:
        raise ValueError(f"No usable foreground/background in {path}")
    return torch.from_numpy(pixels)


def mesh(path, volume, threshold):
    vertices, faces = mesh_surface(volume, threshold)
    if len(faces):
        trimesh.Trimesh(vertices / 32, faces, process=False).export(path)
    else:
        path.unlink(missing_ok=True)
        print(f"No surface at {threshold}. Saved continuous occupancy only.")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def main(args):
    device = device_for(args.device)
    G, E, epoch = load_networks(args.checkpoint, device)
    info = dict(epoch=epoch, device=str(device), threshold=args.threshold)
    truth = None
    if args.images:
        images = torch.stack([read_mask(p) for p in args.images])[None].to(device)
    else:
        _, val, ids = chairs(args.data)
        if not 0 <= args.index < len(val):
            raise ValueError(f"Choose a validation index in 0..{len(val) - 1}.")
        truth = val[args.index : args.index + 1].to(device)
        info["chair_id"] = ids["validation"][args.index]
        rng = torch.Generator().manual_seed(123 + args.index)
        images = occlude(Renderer(device).inputs(truth, 3, rng), rng)
    volume = G(E(images))
    if args.benchmark:
        for _ in range(5):
            G(E(images))
        sync(device)
        times = []
        for _ in range(50):
            tic = time.perf_counter()
            G(E(images))
            sync(device)
            times.append(1000 * (time.perf_counter() - tic))
        info["median_encoder_generator_ms"] = float(np.median(times))
    args.out.mkdir(exist_ok=True, parents=True)
    array = volume[0].cpu().numpy()
    np.save(args.out / "chair.npy", array)
    mesh(args.out / "chair.obj", array, args.threshold)
    labels = [f"Input {i + 1}" for i in range(images.size(1))] + ["Pred front", "Pred side"]
    columns = [*images.unbind(1), volume.amax(1).flip(1), volume.amax(3).transpose(1, 2).flip(1)]
    if truth is not None:
        info["voxel_iou"] = voxel_iou(volume >= args.threshold, truth).item()
        labels += ["True front", "True side"]
        columns += [truth.amax(1).flip(1), truth.amax(3).transpose(1, 2).flip(1)]
    save_grid(args.out / "result.png", labels, columns)
    (args.out / "result.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="best.pt", help="best.pt from this project")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", help="White-on-black silhouettes of the same chair")
    source.add_argument("--data", help="Original training ZIP for a validation demo")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--out", type=Path, default=Path("demo"))
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()
    if not 0 < args.threshold < 1:
        p.error("Choose a threshold strictly between zero and one.")
    main(args)
