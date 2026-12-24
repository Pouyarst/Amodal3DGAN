"""Measure whether predictions match held-out chairs, under synthetic occlusion."""

import argparse
import csv
from pathlib import Path

import torch
from PIL import Image

from model import load_networks
from renderer import Renderer
from utils import chairs, device_for, save_comparisons, voxel_iou


@torch.no_grad()
def evaluate(checkpoint, data, out, device, example=None):
    G, E, _ = load_networks(checkpoint, device)
    _, truth, split = chairs(data)
    renderer = Renderer(device)
    rng = torch.Generator().manual_seed(2026)
    cameras = torch.rand(len(truth), len(renderer.angles), generator=rng).argsort(1)[:, :3]
    views = torch.cat(
        [
            renderer.views(x.to(device), ids.to(device)).cpu()
            for x, ids in zip(truth.split(8), cameras.split(8))
        ]
    )
    if example is not None:
        i = split["validation"].index(example)
        columns = {}

        def tiles(images):
            return [Image.fromarray((x * 255).round().byte().numpy()) for x in images]

    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for k in (1, 2, 3):
        for blocked in (False, True):
            inputs = views[:, :k].clone()
            if blocked:
                inputs[..., 12:20, 12:20] = 0
            pred = torch.cat([G(E(x.to(device))).cpu() for x in inputs.split(8)])
            matched = voxel_iou(pred, truth)
            if example is not None and k in (1, 3):
                if k == 3:
                    columns[blocked, 0] = tiles(inputs[i])
                grids = (pred[i : i + 1] >= 0.5).float().to(device)
                projections = renderer.views(grids, cameras[i : i + 1].to(device))
                columns[blocked, k] = tiles(projections[0].cpu())
            # Compare with every other chair as a control.
            controls = [voxel_iou(pred.roll(i, 0), truth) for i in range(1, len(pred))]
            shuffled = (
                torch.stack(controls).mean(0)
                if controls
                else matched.new_full(matched.shape, float("nan"))
            )
            for name, a, b in zip(split["validation"], matched.tolist(), shuffled.tolist()):
                rows.append(
                    dict(chair_id=name, views=k, center_occlusion=blocked, iou=a, mismatched_iou=b)
                )
            print(
                f"views={k} | center occlusion {blocked} | mean IoU {matched.mean():.4f} | "
                f"mismatched {shuffled.mean():.4f} | gap {(matched - shuffled).mean():.4f}"
            )
    if example is not None:
        save_comparisons(out, columns)
    with (out / "evaluation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="best.pt")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    p.add_argument("--example", help="Validation chair ID for clear and masked comparisons")
    args = p.parse_args()
    evaluate(args.checkpoint, args.data, args.out, device_for(args.device), args.example)
