# Amodal3DGAN

Amodal3DGAN takes **one to three silhouettes without camera poses** and predicts the entire chair, including hidden parts. This is amodal 3D reconstruction in a single forward pass on a 32³ voxel grid.

**[4.46 ms](results/benchmark.json) per chair** on an Apple Silicon CPU · Three views · Median of 50 warm passes through the encoder and generator, excluding preprocessing, rendering and mesh export.

## One view vs. three views

Validation chair **000001154**. The [five OBJ files](assets/chair-1154/) are shown at the same scale and angle. The reference mesh comes from the dataset’s voxel grid. The other four come from the model’s predictions at a 0.5 occupancy threshold.

![Reference mesh compared with one-view and three-view reconstructions using clear and masked inputs](assets/meshes.png)

## Silhouette comparisons

Each row shows a different camera angle. The one-view model receives only the top silhouette. The same model receives all three in the three-view run.

**Clear inputs**

![Original chair and reconstructions from one and three clear silhouettes](assets/clear.png)

**Masked inputs** · The center 8×8 pixels of each 32×32 input are hidden before inference.

![Original chair, masked silhouettes and reconstructions from one and three masked views](assets/masked.png)

With clear inputs, the extra views recover the opening in the backrest. Voxel IoU rises from **0.369 to 0.540**. With the center masked, it rises from **0.374 to 0.383**.

## How the GAN learns to reconstruct

1. **Learn a shape prior.** An unconditional 3D GAN generates chairs from noise. Its discriminator learns to distinguish generated volumes from real ones.
2. **Add views.** A shared encoder processes each silhouette. Max pooling combines views in any order. The same generator decodes these features into a chair.
3. **Render and compare.** Training renders silhouettes from real voxels, discards camera labels and masks parts of some inputs. For each complete target, it selects the closest of 24 views of the predicted chair. Gradients flow through the selected view.

**Encoder and generator loss** = 3D adversarial loss + 10 × 2D reconstruction loss. Reconstruction compares only silhouettes, using mean absolute pixel error plus 1 − soft IoU.

**Scaling up.** Automatic rendering and matching turn each new 3D shape into training examples without manual pose labels. This makes Amodal3DGAN a baseline for larger, multi-category models. Experiments so far cover synthetic chairs only.

## What changes as views arrive?

Rerun with the new views included. Three clear views improved IoU over one on **65 of 89** validation chairs. Voxel IoU is the intersection of occupied voxels divided by their union. Higher is better.

| Mean voxel IoU | 1 view | 2 views | 3 views |
|---|---:|---:|---:|
| Clear silhouettes | 0.3935 | 0.4240 | **0.4353** |
| Center 8×8 pixels hidden | 0.3245 | 0.3401 | **0.3511** |

[Per-chair results](results/evaluation.csv) · Epoch 50 · 799 training chairs · 89 validation chairs · 0.5 occupancy threshold

## Try it

Python 3.10+ · Included `best.pt` · Automatic device selection (MPS → CUDA → CPU)

```bash
python3 -m pip install -r requirements.txt
python3 test.py --images assets/view*.png --benchmark
```

Open `demo/chair.obj` and `demo/result.png`. Use centered, upright white silhouettes on black. Segment photos first.

**Reconstruct from an OBJ**

```bash
python3 test_chair_obj.py --obj chair.obj --compare
```

Find `clear.png`, `masked.png` and four runs with individual meshes in `output/chair/`. Replace `--compare` with `--views 3` for a single run. Add `--up-axis z` for Z-up meshes.

## Train and evaluate

Supply a ZIP or directory of `chair_<id>_1.mat` files with a binary `instance` array (30³ or 32³, height last). Dataset excluded.

```bash
python3 main.py --data train.zip --out runs/chairs --epochs 50
python3 evaluate.py --data train.zip --checkpoint runs/chairs/best.pt --out runs/chairs
```

To reproduce the silhouette comparisons with the included checkpoint, run `python3 evaluate.py --data train.zip --example 000001154 --device cpu --out demo`.

Add `--resume` to `main.py` to continue. [Colab](Amodal3DGAN.ipynb) runs the same scripts and saves checkpoints, metrics and samples to Drive.

Based on [3D-GAN](https://arxiv.org/abs/1610.07584) and inspired by [tf-3dgan](https://github.com/meetshah1995/tf-3dgan).
