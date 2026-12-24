"""Reconstruct chairs from OBJ files using a saved Amodal3DGAN checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw

from model import load_networks
from utils import device_for, mesh_surface, save_comparisons

GRID = 32
FRAME = 44


def view_angles(count, offset):
    yaw_order = (0, 90, 225, 180, 45, 270, 135, 315)
    angles = [((yaw + offset) % 360, elevation) for elevation in (0, 20, -20) for yaw in yaw_order]
    return angles[:count]


def render(vertices, faces, yaw, elevation):
    """Project triangles at high resolution, then downsample to the model's grid."""
    a, e = np.deg2rad([yaw, elevation])
    x, y, z = vertices.T
    horizontal = np.cos(a) * x - np.sin(a) * z
    depth = np.sin(a) * x + np.cos(a) * z
    vertical = np.sin(e) * depth + np.cos(e) * y
    size = 256
    points = np.column_stack((horizontal, -vertical)) * (size / FRAME) + (size - 1) / 2
    points = points.round().astype(np.int32)
    image = Image.new("L", (size, size))
    draw = ImageDraw.Draw(image)
    for face in points[faces].reshape(-1, 6).tolist():
        draw.polygon(face, fill=255)
    return image.resize((GRID, GRID), Image.Resampling.BOX)


def save_comparison(path, reference, prediction, angles, has_mesh):
    width, header, row = 435, 29, 151
    page = Image.new("RGB", (width, header + row * len(angles)), "white")
    draw = ImageDraw.Draw(page)
    draw.text((10, 8), "Camera angles", fill="black")
    draw.text((155, 8), "Input silhouette", fill="black")
    draw.text((292, 8), "Reconstructed OBJ", fill="black")
    for i, (src, pred, (yaw, elev)) in enumerate(zip(reference, prediction, angles), 1):
        top = header + row * (i - 1)
        draw.text((10, top + 44), f"View {i:02d}\nYaw {yaw:g}°\nElevation {elev:g}°", fill="black")
        for left, image in ((146, src), (288, pred)):
            page.paste(image.resize((128, 128), Image.Resampling.NEAREST), (left, top + 7))
        if not has_mesh:
            draw.text((306, top + 62), "No surface", fill="white")
    page.save(path)


@torch.inference_mode()
def reconstruct_obj(path, output, networks, device, angles, up_axis, threshold, mask=False):
    source = trimesh.load(path, force="mesh", process=False, skip_materials=True)
    if not isinstance(source, trimesh.Trimesh) or len(source.faces) == 0:
        raise ValueError(f"{path} has no mesh faces.")
    vertices = np.asarray(source.vertices)
    if not np.isfinite(vertices).all():
        raise ValueError(f"{path} contains non-finite vertex coordinates.")
    # Convert Z-up inputs to the model's Y-up frame with a right-handed rotation.
    to_y_up = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]]) if up_axis == "z" else np.eye(3)
    vertices = vertices @ to_y_up.T
    low, high = vertices.min(0), vertices.max(0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError(f"{path} has zero size.")
    center = (low + high) / 2
    scale = 30 / extent
    canonical = (vertices - center) * scale
    original = [render(canonical, source.faces, *camera) for camera in angles]
    if mask:
        for image in original:
            image.paste(0, (12, 12, 20, 20))
    inputs = torch.from_numpy(np.stack([np.asarray(image) for image in original]))
    inputs = inputs.to(device=device, dtype=torch.float32).unsqueeze(0) / 255
    generator, encoder = networks
    occupancy = generator(encoder(inputs))[0].cpu().numpy()
    if not np.isfinite(occupancy).all():
        raise ValueError(f"The checkpoint produced non-finite occupancy for {path}.")
    generated_vertices, generated_faces = mesh_surface(occupancy, threshold)
    has_mesh = bool(len(generated_faces))
    predicted = [render(generated_vertices, generated_faces, *camera) for camera in angles]

    output.mkdir(parents=True, exist_ok=True)
    for i, (src, pred) in enumerate(zip(original, predicted), 1):
        src.save(output / f"input_{i:02d}.png")
        pred.save(output / f"generated_{i:02d}.png")
    save_comparison(output / "comparison.png", original, predicted, angles, has_mesh)
    np.save(output / "occupancy.npy", occupancy, allow_pickle=False)
    mesh_path = output / "generated.obj"
    if has_mesh:
        original_units = (generated_vertices / scale + center) @ to_y_up
        trimesh.Trimesh(original_units, generated_faces, process=False).export(mesh_path)
    else:
        mesh_path.unlink(missing_ok=True)
        print(f"{path.name}: no mesh at threshold {threshold:g}. Try a lower --threshold.")
    (output / "views.json").write_text(
        json.dumps(
            {
                "source_obj": str(path),
                "up_axis": up_axis,
                "threshold": threshold,
                "center_mask": mask,
                "mesh_exported": has_mesh,
                "views": [
                    {"view": i, "yaw": yaw, "elevation": elevation}
                    for i, (yaw, elevation) in enumerate(angles, 1)
                ],
            },
            indent=2,
        )
    )
    print(f"{path.name}: saved {len(angles)} render pairs to {output}")

    return original, generated_vertices, generated_faces


def compare_views(path, output, networks, device, angles, up_axis, threshold):
    """Render every reconstruction from the same three cameras."""
    columns = {}
    for mask in (False, True):
        for count in (1, 3):
            folder = output / (f"views_{count:02d}" + ("_masked" if mask else ""))
            inputs, vertices, faces = reconstruct_obj(
                path, folder, networks, device, angles[:count], up_axis, threshold, mask
            )
            if count == 3:
                columns[mask, 0] = inputs
            columns[mask, count] = [render(vertices, faces, *angle) for angle in angles]

    save_comparisons(output, columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("best.pt"), help="Amodal3DGAN best.pt or latest.pt"
    )
    parser.add_argument(
        "--obj", type=Path, nargs="+", required=True, help="One or more chair OBJ files"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--views", type=int, default=3, help="Number of distinct input views, 1–24")
    mode.add_argument(
        "--compare", action="store_true", help="Test one and three views with and without masking"
    )
    parser.add_argument(
        "--out", type=Path, default=Path("output"), help="Parent folder for the results"
    )
    parser.add_argument("--up-axis", choices=("y", "z"), default="y")
    parser.add_argument(
        "--azimuth-offset", type=float, default=0, help="Rotate all camera angles in degrees"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Occupancy threshold for mesh extraction"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    args = parser.parse_args()
    if not 1 <= args.views <= 24:
        parser.error("--views must be between 1 and 24. Amodal3DGAN was trained on 1–3 views.")
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be strictly between 0 and 1.")
    if not np.isfinite(args.azimuth_offset):
        parser.error("--azimuth-offset must be finite.")
    for path in args.obj:
        if path.suffix.lower() != ".obj" or not path.is_file():
            parser.error(f"Could not find an OBJ file at {path}")
    if len({path.stem for path in args.obj}) != len(args.obj):
        parser.error("Use distinct OBJ filenames so their result folders do not overlap.")
    device = device_for(args.device)
    generator, encoder, _ = load_networks(args.checkpoint, device)
    angles = view_angles(args.views, args.azimuth_offset)
    for path in args.obj:
        if args.compare:
            compare_views(
                path,
                args.out / path.stem,
                (generator, encoder),
                device,
                angles,
                args.up_axis,
                args.threshold,
            )
            continue
        reconstruct_obj(
            path,
            args.out / path.stem / f"views_{args.views:02d}",
            (generator, encoder),
            device,
            angles,
            args.up_axis,
            args.threshold,
        )


if __name__ == "__main__":
    main()
