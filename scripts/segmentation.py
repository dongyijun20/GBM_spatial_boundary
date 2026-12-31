"""Native-resolution H&E nucleus segmentation with the StarDist 2D_versatile_he model."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
from stardist import dist_to_coord
from stardist.nms import non_maximum_suppression, non_maximum_suppression_sparse
import tifffile

SIDE, HALO = 1024, 128
NMS = 0.30
WEIGHTS_SHA256 = "ce23a21f09511132c51e2c7b077054355b6b0c1cbece61066dd280054ee7178f"


def load_model(path):
    """Run the pretrained Keras convolution weights on CPU with PyTorch."""
    import torch
    import torch.nn.functional as F

    if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
        raise ValueError("Expected the original 2D_versatile_he weights_best.h5")
    weights = {}
    with h5py.File(path) as h:
        for key in h:
            if key in h[key]:
                group = h[key][key]
                kernel = torch.from_numpy(group["kernel:0"][:]).permute(3, 2, 0, 1)
                weights[key] = (kernel, torch.from_numpy(group["bias:0"][:]))

    def conv(x, key):
        w, b = weights[key]
        y = F.conv2d(x, w, b, padding=w.shape[-1] // 2)
        return y if key in ("prob", "dist") else y.relu_()

    @torch.inference_mode()
    def predict(tile):
        x = torch.from_numpy(tile).permute(2, 0, 1).unsqueeze(0)
        x = F.max_pool2d(conv(conv(x, "conv2d_1"), "conv2d_2"), 2)
        skips = []
        for j in range(3):
            x = conv(conv(x, f"down_level_{j}_no_0"), f"down_level_{j}_no_1")
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = conv(conv(x, "middle_0"), "middle_2")
        for j in (2, 1, 0):
            x = torch.cat((F.interpolate(x, scale_factor=2, mode="nearest"), skips.pop()), dim=1)
            x = conv(conv(x, f"up_level_{j}_no_0"), f"up_level_{j}_no_2")
        x = conv(x, "features")
        prob = conv(x, "prob").sigmoid()[0, 0].numpy()
        dist = conv(x, "dist")[0].clamp_min_(1e-3).permute(1, 2, 0).numpy()
        return prob, dist

    return predict


def percentiles(rgb):
    """Exact linear P5 and P90 over all pixels and channels in the capture."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected a nonempty H x W x 3 uint8 RGB image")
    hist = np.zeros(256, dtype=np.int64)
    for y in range(0, len(rgb), 128):
        hist += np.bincount(rgb[y:y+128].ravel(), minlength=256)
    ranks = (rgb.size - 1) * np.array([5., 90.]) / 100
    below, above = np.searchsorted(hist.cumsum(), [np.floor(ranks), np.ceil(ranks)], side="right")
    lo, hi = below + (above - below) * (ranks - np.floor(ranks))
    if hi <= lo:
        raise ValueError("Whole-capture P90 must exceed P5 for normalization")
    return lo, hi


def crop(rgb, x, y):
    height, width = rgb.shape[:2]
    left, top = x - HALO, y - HALO
    right, bottom = x + SIDE + HALO, y + SIDE + HALO
    tile = rgb[max(0, top):bottom, max(0, left):right]
    padding = ((max(0, -top), max(0, bottom - height)),
               (max(0, -left), max(0, right - width)), (0, 0))
    return np.pad(tile, padding, mode="reflect")


def segment(rgb, predict):
    """Return selected nuclei in native image (column, row) pixels."""
    lo, hi = percentiles(rgb)
    height, width = rgb.shape[:2]
    rows = []
    for y in range(0, height, SIDE):
        for x in range(0, width, SIDE):
            tile = crop(rgb, x, y).astype(np.float32)
            prob, dist = predict((tile - np.float32(lo)) / np.float32(hi - lo))
            if not np.isfinite(prob).all() or not np.isfinite(dist).all():
                raise ValueError("Nonfinite network output")
            rc, score, rays = non_maximum_suppression(
                dist, prob, grid=(2, 2), prob_thresh=0.10, nms_thresh=NMS)
            rc = (rc + [y - HALO, x - HALO]).astype(np.int32)
            keep = ((rc[:, 0] >= y) & (rc[:, 0] < min(y + SIDE, height))
                    & (rc[:, 1] >= x) & (rc[:, 1] < min(x + SIDE, width)))
            rows.append((rc[keep], score[keep], rays[keep]))

    # Resolve overlaps across tile seams before assigning capture-local IDs.
    rc, score, rays = map(np.concatenate, zip(*rows))
    order = np.lexsort((rc[:, 1], rc[:, 0]))
    if len(order):
        rc, score, rays, _ = non_maximum_suppression_sparse(
            rays[order], score[order], rc[order], nms_thresh=NMS)
    order = np.lexsort((rc[:, 1], rc[:, 0]))
    # Keep the one-based row numbers from the full 0.10 candidate set.
    ids = np.flatnonzero(score[order] > np.float32(0.40))
    idx = order[ids]
    vertices = dist_to_coord(rays[idx], rc[idx])[:, ::-1, :].transpose(0, 2, 1)
    return dict(nucleus_id=ids + 1, xy=vertices.astype(np.float64),
                point=rc[idx, ::-1], prob=score[idx])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Full-resolution RGB TIFF")
    parser.add_argument("--weights", type=Path, required=True, help="2D_versatile_he weights_best.h5")
    parser.add_argument("--output", type=Path, required=True, help="New NPZ file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    try:
        rgb = tifffile.memmap(args.image, mode="r")
    except ValueError:  # Compressed and tiled images require decoding.
        rgb = tifffile.imread(args.image)
    nuclei = segment(rgb, load_model(args.weights))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **nuclei)
    print(f"Saved {len(nuclei['prob'])} nuclei to {args.output}")


if __name__ == "__main__":
    main()
