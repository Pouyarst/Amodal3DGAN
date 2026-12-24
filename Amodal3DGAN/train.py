"""Adversarial warm-up followed by joint training with silhouette supervision."""

import csv
import json
import time

import torch
from torch.nn import functional as F

from model import LATENT, Discriminator, Encoder, Generator
from renderer import Renderer
from utils import chairs, device_for, occlude, save_grid, voxel_iou


def step(real, models, optimizers, renderer, weight, rng):
    G, D, E = models
    ge_opt, d_opt = optimizers
    z = torch.randn(len(real), LATENT, generator=rng).to(real.device)
    if weight:
        count = int(torch.randint(1, 4, (), generator=rng))
        targets = renderer.inputs(real, count, rng)
        encoded = E(occlude(targets, rng))
        fake = G(torch.cat((z, encoded)))
    else:
        fake = G(z)

    # Noise prevents the discriminator from relying on binary vs. soft occupancy.
    d_opt.zero_grad(set_to_none=True)
    joint = torch.cat((real, fake.detach()))
    scores = D(joint + 0.05 * torch.randn_like(joint))
    d = (F.softplus(-scores[: len(real)]).mean() + F.softplus(scores[len(real) :]).mean()) / 2
    d.backward()
    d_opt.step()

    D.requires_grad_(False).eval()
    ge_opt.zero_grad(set_to_none=True)
    adv = F.softplus(-D(fake + 0.05 * torch.randn_like(fake))).mean()
    recon = real.new_zeros(())
    if weight:
        recon, _ = renderer.loss(fake[len(real) :], targets)
    loss = adv + weight * recon
    loss.backward()
    ge_opt.step()
    D.requires_grad_(True).train()
    return torch.stack([d.detach(), adv.detach(), recon.detach()])


@torch.no_grad()
def validate(models, renderer, val, out, epoch, conditional):
    G, _, E = models
    G.eval()
    E.eval()
    rng = torch.Generator().manual_seed(123)
    device = next(G.parameters()).device
    samples = G(torch.randn(8, LATENT, generator=rng).to(device))
    i, j = torch.triu_indices(8, 8, 1, device="cpu").to(device)
    diff = (samples[i] - samples[j]).abs().mean().item()
    unique = torch.unique((samples >= 0.5).flatten(1).cpu(), dim=0).size(0)

    def projections(x):
        return [x.amax(d).flip(1) if d == 1 else x.amax(d).transpose(1, 2).flip(1) for d in (1, 3)]

    save_grid(out / f"noise_{epoch:03d}.png", ["Front", "Side"], projections(samples))
    metrics = dict(
        latent_mae=diff, unique_of_8=unique, occupancy=(samples >= 0.5).float().mean().item()
    )
    if conditional:
        rows = []
        for batch in val.split(8):
            x = batch.to(device)
            targets = renderer.inputs(x, 3, rng)
            observed = occlude(targets, rng)
            pred = G(E(observed))
            error, renders = renderer.loss(pred, targets)
            rows.append((pred.cpu(), error.item() * len(x)))
            if len(rows) == 1:
                save_grid(
                    out / f"views_{epoch:03d}.png",
                    [
                        "Input 1",
                        "Input 2",
                        "Input 3",
                        "Target 1",
                        "Matched 1",
                        "Pred front",
                        "True front",
                        "Pred side",
                        "True side",
                    ],
                    [
                        *observed.unbind(1),
                        targets[:, 0],
                        renders[:, 0],
                        projections(pred)[0],
                        projections(x)[0],
                        projections(pred)[1],
                        projections(x)[1],
                    ],
                )
        y = torch.cat([pred for pred, _ in rows])
        metrics.update(
            val_2d=sum(e for _, e in rows) / len(val),
            val_iou=voxel_iou(y, val).mean().item(),
            shuffled_iou=voxel_iou(y.roll(1, 0), val).mean().item(),
            input_mae=(y - y.roll(1, 0)).abs().mean().item(),
        )
    G.train()
    E.train()
    return metrics


def train(args):
    if args.batch < 1 or args.epochs < 1 or args.warmup < 0 or args.weight <= 0:
        raise ValueError("Check batch, epochs, warmup and weight.")
    device = device_for(args.device)
    torch.manual_seed(42)
    data, val, ids = chairs(args.data)
    print(f"{device} | {len(data)} train / {len(val)} held out | 32³", flush=True)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    samples = out / "samples"
    samples.mkdir(exist_ok=True)
    checkpoint = out / "latest.pt"
    if not args.resume and any(
        (out / file).exists() for file in ("latest.pt", "best.pt", "metrics.csv")
    ):
        raise FileExistsError("Run already exists. Use --resume or choose a new --out.")
    models = G, D, E = [m.to(device) for m in (Generator(), Discriminator(), Encoder())]
    optimizers = (
        torch.optim.Adam([*G.parameters(), *E.parameters()], lr=5e-4, betas=(0.5, 0.999)),
        torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.999)),
    )
    renderer = Renderer(device)
    settings = dict(batch=args.batch, warmup=args.warmup, weight=args.weight)
    start, best = 0, float("inf")
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["settings"] != settings or state["ids"] != ids:
            raise ValueError("Use the original dataset, batch, warmup and weight to resume.")
        for net, weights in zip(models, state["models"]):
            net.load_state_dict(weights)
        for opt, weights in zip(optimizers, state["optimizers"]):
            opt.load_state_dict(weights)
        start, best = state["epoch"], state["best"]
    else:
        (out / "split.json").write_text(json.dumps(ids, indent=2))
        (out / "settings.json").write_text(json.dumps(settings, indent=2))
    fields = [
        "epoch",
        "stage",
        "D",
        "Gadv",
        "train_2d",
        "val_2d",
        "val_iou",
        "shuffled_iou",
        "input_mae",
        "latent_mae",
        "unique_of_8",
        "occupancy",
        "seconds",
    ]
    for epoch in range(start + 1, args.epochs + 1):
        tic = time.monotonic()
        rng = torch.Generator().manual_seed(42 + epoch)
        torch.manual_seed(42 + epoch)
        weight = args.weight if epoch > args.warmup else 0
        total = torch.zeros(3, device=device)
        for idx in torch.randperm(len(data), generator=rng).split(args.batch):
            total += len(idx) * step(
                data[idx].to(device), models, optimizers, renderer, weight, rng
            )
        if not torch.isfinite(total).all():
            raise FloatingPointError(
                "Non-finite training loss. Last complete checkpoint is preserved."
            )
        d, adv, recon = (total / len(data)).tolist()
        row = dict(
            epoch=epoch, stage="conditional" if weight else "warmup", D=d, Gadv=adv, train_2d=recon
        )
        row.update(validate(models, renderer, val, samples, epoch, bool(weight)))
        row["seconds"] = round(time.monotonic() - tic, 1)
        if weight and row["val_2d"] < best:
            best = row["val_2d"]
            torch.save({"G": G.state_dict(), "E": E.state_dict(), "epoch": epoch}, out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
        torch.save(
            dict(
                models=[m.state_dict() for m in models],
                optimizers=[opt.state_dict() for opt in optimizers],
                epoch=epoch,
                best=best,
                ids=ids,
                settings=settings,
            ),
            out / "latest.tmp",
        )
        (out / "latest.tmp").replace(checkpoint)
        log = out / "metrics.csv"
        with log.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(
            " | ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
            ),
            flush=True,
        )
